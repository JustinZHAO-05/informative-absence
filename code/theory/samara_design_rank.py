"""Exact design-rank audit for Samara et al. exposure reconstruction.
Uses the published aggregate training counts; no new participant outcomes.
"""
import numpy as np, pandas as pd
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
DF=pd.read_csv(BASE/'results/samara_training_design_metadata.csv')
# every experiment has a single total exposure and restricted-item exposure;
# if arbitrary experiment effects are allowed, a dose regressor adds no rank.
X=pd.get_dummies(DF.experiment, dtype=float).values
for col in ['total_training_trials','restricted_train_per_word','alternating_train_per_form']:
 v=DF[col].to_numpy().reshape(-1,1)
 print(col,'base',np.linalg.matrix_rank(X),'plus exposure',np.linalg.matrix_rank(np.c_[X,v]))
 assert np.linalg.matrix_rank(X)==np.linalg.matrix_rank(np.c_[X,v])
# Counterfactual lack of contextual diversity manipulation within experiment.
assert not any(DF.experiment.duplicated())  # one aggregate exposure design per experiment
# Variation in word class exposures is not variation in opportunities for the same target form.
summary={'experiment_dummies_rank':int(np.linalg.matrix_rank(X)),
 'rank_with_dose_column':int(np.linalg.matrix_rank(np.c_[X,DF.restricted_train_per_word])),
 'n_experiments':len(DF),
 'unique_restricted_exposure_counts':sorted(map(int,DF.restricted_train_per_word.unique())),
 'context_diversity_manipulated_within_experiment':False,
 'meaning_opportunity_independent_of_randomized_condition':False,
 'conclusion':'Training exposure and context diversity effects are not separately identifiable from experiment fixed effects in the published aggregate design; no individual training history was recovered.'}
import json
(BASE/'results'/'samara_rank_audit.json').write_text(json.dumps(summary,indent=2))
print(summary)
