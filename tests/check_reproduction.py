"""Check manuscript results against a completed reproduction run."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def check(results):
    def table(name):
        return pd.read_csv(results / name)

    def record(name):
        return json.loads((results / name).read_text(encoding="utf-8"))

    scb = table("scb/synthetic_context_bridge_summary.csv")
    bridge = scb.query("n == 120 and noise == 0.2 and method == 'bridge'")
    np.testing.assert_allclose(bridge["mean"], [0.9445987654320989], atol=1e-12)
    diversity = table("theory/diversity_likelihoods.csv").set_index("contexts")
    cols = ["fixed", "local_persistent", "shared_uncertain"]
    gains = np.log(diversity.loc[1, cols] / diversity.loc[16, cols])
    np.testing.assert_allclose(gains, [0, 2.116867912659312, 0.638776008561749], atol=1e-10)
    calibration = table("calibration_observation_models.csv").query("selection == 1 and positive_probes in [0, 3, 6]")
    np.testing.assert_allclose(calibration.posterior, [.695, .265, .040], atol=.00051)
    assert record("theory/theory_audit.json")["first_integer_reversal"] == 6
    recovery = table("theory/q_r_recovery.csv").set_index("n")
    np.testing.assert_allclose(recovery.loc[512, ["q_mae", "r_mae"]], [.0165104492, .0292485077], atol=1e-9)
    paired = record("paired_judgment_production.json")
    assert (paired["n_participants"], paired["n_productions"]) == (399, 3162)
    np.testing.assert_allclose([p["participant_equal"]["point"] for p in paired["paired"]],
                               [.0345, .0311], atol=.000051)
    corpus = table("corpus/conditional_permutation.csv").query("statistic == 'zero_cells'").set_index("role")
    np.testing.assert_array_equal(corpus.loc[["adult", "child"], "observed"], [195, 295])
    transfer = table("round6/bridge_rate_summary.csv").set_index("role")
    np.testing.assert_allclose(transfer.loc[["adult", "child"], "gain_nats_token"],
                               [-.0003294371, -.0039554103], atol=1e-10)
    ambridge = table("ambridge_summary.csv")
    assert ambridge.trials.drop_duplicates().sum() == 13169
    hindi = ambridge.query("language == 'Hindi' and comparison == 'semantics_plus_shrinkage/additive' and weighting == 'verb_equal'")
    np.testing.assert_allclose(hindi.mean_gain, [.00290], atol=.000015)
    ordin = record("scb/ordin_reanalysis_summary.json")
    for contrast, count in (("W_Ph", 375), ("W_NW", 445), ("Ph_NW", 423)):
        assert ordin[contrast]["n_subjects"] == 28
        np.testing.assert_allclose(ordin[contrast]["mean"], count / (28 * 24), atol=1e-12)
    assert record("recomputed_checks.json")["all_checks_passed"]
    print("Passed the manuscript-result checks for Figures 1–7 and the Ordin contrasts.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    check(cli.parse_args().results)
