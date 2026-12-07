# Paired judgment–production analysis

The production model in [code/samara.py](../code/samara.py) regenerates the held-out predictions and participant summaries from the Samara OSF archive. `reproduce.py` passes these summaries to `paired_judgment_production.mjs` to compute participant-equal and production-weighted differences between restricted and alternating rating models using 20,000 paired bootstrap resamples.

The script reconstructs each participant holdout fold's linear predictor by regressing the saved restricted-model logits on experiment-by-condition indicators and the novel, attested, and restricted ratings. At a shared rating, the script adds the recovered slope times the change from each learner's rating to their saved logit. It converts the result back to probability and averages across learners within condition. The plotted points give the observed proportions within rating bins. The curves retain other recorded predictor values.

A saved aggregate JSON accompanies the script. Running `python analysis/plot_judgment_production.py` draws Figure S2 from it. Run `python reproduce.py` to repeat the model fits, bootstrap, and rendering from the original data.
