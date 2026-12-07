# From Novel Combinations to Informative Absence

Research code and reproduction materials for Yanzhe Zhao's study of structural generalization and learning from the absence of linguistic forms. The theory links structural permission, communicative opportunity, and form choice through a generative Bayesian model.

## Reproduce the analyses

Use Python 3.12 and Node.js. From the repository root, in a fresh environment:

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The command downloads the pinned source files listed in [inputs.json](inputs.json), recomputes the analyses, and writes outputs to `build/results/` and `build/analysis_figures/`. Use `--data-dir PATH` to reuse a directory containing the original OSF archives and CHILDES files. To reproduce Ordin's recognition contrasts, the command reads the small SPSS behavior table inside the Figshare recognition archive using byte ranges. You can also provide the official ZIP or the named SPSS file with `--ordin-source PATH`.

The archived GRU comparison is an optional part of the workflow. Install a compatible CPU build of PyTorch and pass `--gru` to fit the six grammars. The saved synthetic GRU trials and the exact exposure settings are in [results](results/). The command `python tests/check_reproduction.py build/results` checks the principal claims against the resulting files.

## Find the analysis behind each figure

| Figure | Analysis entry points (called by `reproduce.py`) |
| --- | --- |
| 1 | [Artificial grammars, SCB, continuation noise and scrambling](code/scb/experiment_context_bridge.py) and [population separation law](code/scb/experiment_theory_verification.py) |
| 2 | [Omission likelihoods and context refinement](code/theory/theory_experiments.py) and [joint asymptotics](code/retained/joint_hierarchical_law.py) |
| 3 | [Positive calibration under effective-use and scene-label observations](code/calibration.py), and [structural-support reversal](code/theory/theory_experiments.py) |
| 4 | [Opportunity and choice information matrices and parameter recovery](code/theory/identifiability.py) and [model recovery across allocations](code/finite_sample_recovery.py) |
| 5 | [Randomized training-condition contrasts](code/retained/human_fingerprints.py), [judgment-to-production model](code/samara.py), and [paired bootstrap](analysis/paired_judgment_production.mjs) |
| 6 | [CHILDES source-held-out prediction and conditional randomization](code/final_corpus.py) and [corpus holdouts](code/cross_corpus.py) |
| 7 | [Lexical transfer](code/retained/context_bridge_rates.py), [syntactic-profile control](code/retained/syntax_signature_transfer.py), and [five-language comparison](code/ambridge.py) with the [softmax learner](code/published_network.py) |
| Supplement | [Ordin recognition contrasts](code/scb/ordin_aggregate.py), [ordinal judgments](code/retained/ordinal_comparison.py), [complete absence](code/retained/corpus_opportunities.py), [temporal order](code/retained/order_permutation.py), and [renewal thresholds](code/retained/renewal_threshold.py) |

The manuscript uses the finished figure layouts in [manuscript/figures](manuscript/figures/). The plotting scripts produce analysis views of the same calculations, and the cross-task plot reproduces Figure S2. The illustrative layouts and article can be built from the [LaTeX sources](manuscript/) with pdfLaTeX.

## Inputs and licensing

[DATA.md](DATA.md) lists the source datasets, the recognition-stage SPSS file and the provenance of the analysis. The MIT license applies to the research code. The manuscript and finished graphics carry their own credits, and the original datasets are governed by their source terms. Reproducing participant-level predictions downloads the original data to your machine.
