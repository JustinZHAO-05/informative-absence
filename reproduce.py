"""Recompute the paper's analyses using the pinned source data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def original_inputs(directory):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    for item in manifest["inputs"]:
        path = directory / item["name"]
        if not path.is_file():
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as part:
                request = Request(item["url"], headers={"User-Agent": "InformativeAbsence/1.0"})
                try:
                    with urlopen(request, timeout=120) as response:
                        shutil.copyfileobj(response, part)
                except Exception:
                    part.close()
                    Path(part.name).unlink(missing_ok=True)
                    raise
            downloaded = Path(part.name)
            try:
                if downloaded.stat().st_size != item["bytes"] or digest(downloaded) != item["sha256"]:
                    raise ValueError(f"Source download differs from pinned input: {item['name']}")
                downloaded.replace(path)
            finally:
                downloaded.unlink(missing_ok=True)
        if path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
            raise ValueError(f"Input differs from pinned version: {path}")
    return manifest


def unpack(archive, directory):
    directory.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z:
        for member in z.infolist():
            if not (directory / member.filename).resolve().is_relative_to(directory.resolve()):
                raise ValueError(f"Archive member is outside input directory: {member.filename}")
        z.extractall(directory)


def copy_results(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.is_file():
            shutil.copy2(path, destination / path.name)


def reproduce(args):
    original_inputs(args.data_dir.resolve())
    data = args.data_dir.resolve()
    output = args.output.resolve()
    if output == ROOT or ROOT in output.parents and output.parts[len(ROOT.parts)] in {"code", "analysis", "manuscript", "results", "figures", "tests"}:
        raise ValueError("Choose a separate output directory, for example build/")
    output.mkdir(parents=True, exist_ok=True)
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    results = output / "results"
    results.mkdir(exist_ok=True)
    env = {**os.environ, "PYTHONUTF8": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

    def run(script, *arguments, cwd=None, interpreter=sys.executable, stdout=None):
        report = logs / (script.stem + ".log")
        with report.open("w", encoding="utf-8") as log:
            r = subprocess.run([interpreter, str(script), *map(str, arguments)],
                               cwd=cwd, env=env, stdout=stdout or log,
                               stderr=log if stdout else subprocess.STDOUT)
        if r.returncode:
            raise RuntimeError(f"{script.name} exited with {r.returncode}. See {report}")
        print(f"Completed {script.name}", flush=True)

    with tempfile.TemporaryDirectory(prefix="informative_absence_") as scratch:
        workspace = Path(scratch)
        analyses = workspace / "analysis"
        shutil.copytree(ROOT / "code", workspace / "code")
        shutil.copytree(ROOT / "analysis", analyses)
        code = workspace / "code"
        working_data = workspace / "data"
        working_data.mkdir()
        corpus = [data / f"childes_{split}.conllu" for split in ("train", "dev", "test")]
        for path in corpus:
            shutil.copy2(path, working_data / path.name)
        unpack(data / "OSF_Submission1.zip", working_data / "samara")
        unpack(data / "AAA_CLASS_R_Analyses.zip", working_data / "ambridge")

        # The existing scripts locate inputs relative to their study directories.
        # Stage those directories so reproducible outputs never replace tracked results.
        retained = workspace / "round6"
        shutil.copytree(code / "retained", retained / "code")
        (retained / "data").mkdir()
        (retained / "results").mkdir()
        for path in corpus:
            shutil.copy2(path, retained / "data" / path.name)
        shutil.copytree(working_data / "samara", retained / "data" / "samara")
        run(code / "run_existing.py", retained, logs / "retained", cwd=workspace)
        copy_results(retained / "results", results / "round6")

        for name in ("final_corpus.py", "cross_corpus.py"):
            shutil.copy2(code / name, workspace / name)
            run(workspace / name, cwd=workspace)
        copy_results(workspace / "final" / "results", results / "corpus")

        run(code / "scb" / "experiment_context_bridge.py", "--seeds", "30", "--output", results / "scb", cwd=workspace)
        run(code / "scb" / "experiment_theory_verification.py", cwd=workspace)
        shutil.copy2(code / "scb" / "theory_verification.csv", results / "scb")
        if args.ordin_pairs:
            shutil.copy2(args.ordin_pairs.resolve(), code / "scb" / "ordin_recognition_pairs.csv")
            run(code / "scb" / "experiment_human_ordin.py", cwd=workspace)
            for name in ("ordin_subject_reanalysis.csv", "ordin_reanalysis_summary.json"):
                shutil.copy2(code / "scb" / name, results / "scb")
        else:
            source = ("--source", args.ordin_source.resolve()) if args.ordin_source else ()
            run(ROOT / "code" / "scb" / "ordin_aggregate.py", *source,
                "--output", results / "scb" / "ordin_reanalysis_summary.json", cwd=workspace)

        if args.gru:
            run(code / "scb" / "experiment_gru_rival.py", "--seeds", "6", "--epochs", "18", "--n", "4000", "--noise", ".35", "--output", results / "scb", cwd=workspace)

        opportunity = workspace / "opportunity"
        shutil.copytree(code / "theory", opportunity / "code")
        (opportunity / "results").mkdir()
        shutil.copy2(ROOT / "results" / "samara_training_design_metadata.csv", opportunity / "results")
        for name in ("theory_experiments.py", "identifiability.py", "samara_design_audit.py", "samara_design_rank.py"):
            run(opportunity / "code" / name, cwd=workspace)
        copy_results(opportunity / "results", results / "theory")

        # These scripts resolve their result roots from the code directory.
        (workspace / "results").mkdir(exist_ok=True)
        run(code / "calibration.py", results, cwd=workspace)
        run(code / "finite_sample_recovery.py", cwd=workspace)
        copy_results(workspace / "results" / "extension", results)
        run(code / "samara.py", working_data / "samara" / "OSF_Submission1", results, cwd=workspace)
        binary = working_data / "ambridge" / "CLASS_R_Analyses" / "BinaryJudgmentsAndProduction" / "BinaryModeling"
        run(code / "ambridge.py", binary, results, cwd=workspace)
        run(code / "weighting.py", results, cwd=workspace)
        shutil.copytree(results, workspace / "results", dirs_exist_ok=True)
        run(code / "check_results.py", cwd=workspace)
        shutil.copy2(workspace / "results" / "recomputed_checks.json", results)

        with (analyses / "paired_judgment_production.json").open("w", encoding="utf-8") as json_output:
            run(analyses / "paired_judgment_production.mjs", results / "samara_predictions.csv",
                results / "samara_participants.csv", cwd=workspace, interpreter=args.node, stdout=json_output)
        shutil.copy2(analyses / "paired_judgment_production.json", results)
        if not args.skip_figures:
            run(code / "figures.py", cwd=workspace)
            run(code / "supplementary_bridge.py", cwd=workspace)
            figure_dir = output / "analysis_figures"
            figure_dir.mkdir(exist_ok=True)
            renumber = {"FigureS1": "FigureS3", "FigureS2": "FigureS4",
                        "FigureS3": "FigureS5", "FigureS4": "FigureS1"}
            for file in (workspace / "figures").iterdir():
                shutil.copy2(file, figure_dir / (renumber.get(file.stem, file.stem) + file.suffix))
            run(analyses / "plot_judgment_production.py", cwd=workspace)
            shutil.copy2(workspace / "FigureS2.pdf", figure_dir / "FigureS2.pdf")
            shutil.copy2(workspace / "results" / "figure_evidence.csv", results)
    print(f"Results in {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="Pinned files are downloaded into this directory when absent.")
    parser.add_argument("--output", type=Path, default=ROOT / "build")
    ordin = parser.add_mutually_exclusive_group()
    ordin.add_argument("--ordin-pairs", type=Path, help="Use an existing local Ordin choice table.")
    ordin.add_argument("--ordin-source", type=Path, help="Read Ordin contrasts from a local ERP_Test.zip or the pinned SPSS file.")
    parser.add_argument("--node", default="node", help="Node.js executable used for the paired bootstrap.")
    parser.add_argument("--gru", action="store_true", help="Run the supplementary GRU comparison (requires PyTorch).")
    parser.add_argument("--skip-figures", action="store_true", help="Compute analysis tables without rendering figures.")
    reproduce(parser.parse_args())
