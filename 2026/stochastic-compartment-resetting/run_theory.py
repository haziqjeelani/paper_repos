import csv
import json
from pathlib import Path
import numpy as np
import networkx as nx
from scipy.linalg import eigvals
from spatial_theory import movement, invasion_threshold, stage_jacobian, pair_transmission

HERE=Path(__file__).resolve().parent


def graph(label):
    if label.startswith('ring'): return nx.cycle_graph(int(label[4:]))
    if label.startswith('star'): return nx.star_graph(int(label[4:])-1)
    if label.startswith('path'): return nx.path_graph(int(label[4:]))
    if label.startswith('ba'): return nx.barabasi_albert_graph(int(label[2:]),2,501)
    raise ValueError(label)


def run():
    rows=[];checks=[]
    for label in ['path3','ring16','star16','ring64','ba64']:
        G=graph(label)
        for w in [.05,1.]:
            for target in ['stationary','uniform']:
                for r in [0,.1,1.]:
                    Q,p,pi=movement(G,w,r,target)
                    bc,K=invasion_threshold(Q,p,len(G))
                    row=dict(graph=label,n=len(G),move_rate=w,target=target,reset_rate=r,
                             invasion_beta=bc,occupancy_beta=1/(len(G)*7*np.dot(p,p)),
                             stationary_residual=float(np.max(abs(p@Q))),pi_difference=float(np.max(abs(p-pi))))
                    if len(G)<=16:
                        prob,contact=pair_transmission(Q,p,.3)
                        row.update(pair_probability=prob,mean_contact=contact)
                        growth=float(max(eigvals(stage_jacobian(Q,p,len(G),bc)).real))
                        row['jacobian_at_invasion']=growth;checks.append(abs(growth)<1e-9)
                    rows.append(row)
    keys=sorted(set().union(*(r.keys() for r in rows)))
    with (HERE/'theory.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    status=dict(rows=len(rows),jacobian_checks=len(checks),all_pass=all(checks),
                max_stationary_residual=max(r['stationary_residual'] for r in rows),
                description='Deterministic closure calculations, not many-walker threshold estimates')
    (HERE/'theory_verification.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status,indent=2))


if __name__=='__main__':run()
