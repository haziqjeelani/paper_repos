"""Bounded two-gate reproduction; does not install packages or publish anything."""
import argparse,os,subprocess,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['gate1','gate2'],required=True);p.add_argument('--processes',type=int,default=4);a=p.parse_args()
 env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR='/tmp/se-repair-mpl')
 jobs=[('verify_repair_contracts.py',[]),('full_comparison.py',['--n-runs','300','--processes',str(a.processes)]),('learned_edge_baseline.py',['--processes',str(a.processes)]),('random_order_sensitivity.py',['--processes',str(a.processes)]),('mechanism_overlap.py',[]),('regime_replication.py',[]),('analysis.py',[])] if a.stage=='gate1' else [('controlled_mechanism.py',[]),('build_mechanism_assets.py',[])]
 if a.stage=='gate2':
  receipt=ROOT/'results/gate1_summary.json'
  if not receipt.exists() or not json.loads(receipt.read_text()).get('gate1_contracts_pass'):raise SystemExit('Complete and assess gate1 first.')
 for script,args in jobs:
  print('RUN',script,flush=True);subprocess.run([sys.executable,'-u',str(ROOT/'src'/script)]+args,cwd=ROOT,env=env,check=True)

if __name__=='__main__':main()
