"""Reproduce the three recognition contrasts in Supplement S7.3."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pyreadstat
from scipy.stats import ttest_1samp

ROOT = Path(__file__).resolve().parents[2]


class FigshareArchive(io.RawIOBase):
    """Read ZIP members through byte ranges, without fetching the EEG signals."""

    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = max(0, (0, self.position, self.size)[whence] + offset)
        return self.position

    def read(self, size=-1):
        start = self.position
        end = self.size if size < 0 else min(self.size, start + size)
        if start >= end:
            return b""
        if end - start > 8_000_000:
            raise ValueError("ZIP request exceeds the source metadata size")
        url = f"{self.url}?range={start}-{end - 1}"
        request = Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
        with urlopen(request, timeout=40) as response:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end - 1}/{self.size}":
                raise OSError("This host did not return the requested byte range. Use --source with the official ZIP.")
            data = response.read()
        if len(data) != end - start:
            raise OSError("Incomplete archive byte range")
        self.position = end
        return data


def source_bytes(item, local_source):
    if local_source and local_source.suffix.lower() == ".sav":
        data = local_source.read_bytes()
    else:
        source = local_source or FigshareArchive(item["range_url"], item["bytes"])
        if local_source and local_source.stat().st_size != item["bytes"]:
            raise ValueError("Local ERP_Test.zip has a different size from the published archive")
        with ZipFile(source) as archive:
            data = archive.read(item["behavior_member"])
    if hashlib.sha256(data).hexdigest() != item["behavior_member_sha256"]:
        raise ValueError("The Ordin behavior file differs from the pinned version")
    return data


def summarize(source, item):
    contrasts = [("W_PH", "W_Ph"), ("W_NW", "W_NW"), ("PH_NW", "Ph_NW")]
    names = [c for c, _ in contrasts]
    table, _ = pyreadstat.read_sav(source, usecols=["Participant", *names])
    ids = table["Participant"].str.strip()
    # The archived choice analysis used this subset of the source cohort.
    cohort = table.loc[~ids.isin(["", "030T", "036T"]) & ids.notna()]
    counts = cohort.drop_duplicates().set_index("Participant").sort_index()
    if len(counts) != 28 or not counts.index.is_unique or counts.isna().any().any():
        raise ValueError("The recognition source does not match the 28-participant cohort")
    totals = counts[names].sum()
    if totals.astype(int).tolist() != item["preferred_choices"]:
        raise ValueError("Choice counts differ from the archived analysis")

    rng = np.random.default_rng(724120)
    out = {}
    for column, key in contrasts:
        rates = counts[column].to_numpy() / 24
        bootstrap = rng.choice(rates, (20_000, len(rates))).mean(axis=1)
        out[key] = {
            "n_subjects": len(rates),
            "n_pairs_per_subject": 24,
            "mean": float(rates.mean()),
            "ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
            "ttest_p": float(ttest_1samp(rates, 0.5).pvalue),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Use a local copy of ERP_Test.zip or the specified SPSS member.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    item = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))["ordin"]
    with tempfile.TemporaryDirectory(prefix="ordin_behaviour_") as temporary:
        path = Path(temporary) / "recognition.sav"
        path.write_bytes(source_bytes(item, args.source))
        result = summarize(path, item)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
