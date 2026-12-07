"""Audit matching of known published training exposure counts to test-design cells.
Expected source: Samara archived all_judgment_data.csv; runs on remote filesystem.
"""
from pathlib import Path
import numpy as np,pandas as pd,json
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
# Source metadata from accepted manuscript and published article, not inferred per subject.
source=[('exp1','verb',192,64,32,32),('exp2','verb',192,64,32,32),('exp3','verb',384,128,64,64),('exp4','noun',168,56,28,28),('exp5','noun',168,56,28,28)]
df=pd.DataFrame(source,columns=['experiment','lexical_domain','total_training_trials','restricted_train_per_word','alternating_train_per_form','test_novel_train_count'])
df['test_novel_train_count']=0
df.to_csv(OUT/'samara_training_design_metadata.csv',index=False)
# When all restricted expressions have same exposure in a given experiment,
# there is no within-condition context-diversity manipulation.
df['context_diversity_levels_within_experiment']=1
assert df['restricted_train_per_word'].nunique()==3
# Design-based possible identifiability lower bound: only 3 dose levels across 5 experiments.
(OUT/'samara_train_design_audit.json').write_text(json.dumps({'source':'Samara et al. 2025 published methods / Manchester accepted manuscript','explicit_individual_train_history_in_primary_OSF_archive':False,'training_trial_order_in_primary_OSF_archive':False,'meaning_label_for_preemption':'causal (verbs) or plural (nouns), same for competing particles','meaning_label_for_entrenchment':'one particle causal/noncausal or singular/plural, hence not interchangeable','separately_manipulated_context_diversity':False,'separately_manipulated_q_and_r':False,'scope':'Design-level exposure summary only; does not reconstruct individual latent learner states.'},indent=2))
print(df.to_string(index=False))
