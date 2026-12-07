"""Recompute the retained supplementary analyses from the original inputs."""
from pathlib import Path
import subprocess,sys,json,os
root=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=True)
scripts=['human_fingerprints.py','ordinal_comparison.py','corpus_opportunities.py','opportunity_robustness.py','nested_uncertainty.py','syntax_control.py','sequential_opportunities.py','order_permutation.py','context_bridge_rates.py','syntax_signature_transfer.py','theory_checks.py','renewal_threshold.py','hierarchical_absence.py','joint_hierarchical_law.py','final_numerical_audit.py']
records=[]
for name in scripts:
    with (out/(name+'.log')).open('w',encoding='utf-8') as f:
        r=subprocess.run([sys.executable,str(root/'code'/name)],cwd=root,stdout=f,stderr=subprocess.STDOUT)
    records.append({'script':name,'returncode':r.returncode});(out/'recomputed.json').write_text(json.dumps(records,indent=2))
    print(name,r.returncode,flush=True)
    if r.returncode:raise SystemExit(r.returncode)
