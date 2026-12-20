"""One prospective mechanism gate, frozen in revision_2026-10-15/PROTOCOL.md.

No graph/parameter search. Exact small-graph validation, one primary test,
fixed sensitivities and a separate original-simulator check.
"""
from functools import lru_cache
from pathlib import Path
import hashlib,json,math,time
import networkx as nx
import numpy as np
import pandas as pd
from full_comparison import RESULTS_DIR
from se_maximizer import compute_se_fast
from mechanism_overlap import se_initial_scores
from epidemic_sim import run_epidemic_ensemble
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=RESULTS_DIR/'controlled_mechanism'
SEED=4_042_000


def fixture(m):
    g=nx.disjoint_union(nx.complete_graph(m),nx.complete_graph(m))
    g.add_edges_from([(0,m),(1,m+1)])
    cross=g.copy();cross.remove_edge(0,m)
    inside=g.copy();inside.remove_edge(0,1)
    assert nx.is_connected(cross) and nx.is_connected(inside)
    assert sorted(dict(cross.degree()).values())==sorted(dict(inside.degree()).values())
    assert abs(compute_se_fast(cross)-compute_se_fast(inside))<1e-12
    edges,scores,_=se_initial_scores(g)
    top={frozenset(e) for e,s in zip(edges,scores) if abs(s-scores.max())<1e-12}
    expected={frozenset(e) for e in [(0,m),(1,m+1),(0,1),(m,m+1)]}
    assert top==expected,(m,top)
    return g,cross,inside


def exact_gamma_one(g,p):
    n=len(g);full=(1<<n)-1
    adj=tuple(sum(1<<v for v in g[u]) for u in range(n))
    @lru_cache(None)
    def f(s,i):
        if not i:return (n-s.bit_count())/n
        probs=[]
        for v in range(n):
            if s>>v&1:
                q=1-(1-p)**((adj[v]&i).bit_count())
                if q:probs.append((1<<v,q))
        total=0.
        for mask in range(1<<len(probs)):
            new=0;prob=1.
            for k,(bit,q) in enumerate(probs):
                if mask>>k&1:new|=bit;prob*=q
                else:prob*=1-q
            total+=prob*f(s^new,new)
        return total
    return float(np.mean([f(full^(1<<v),1<<v) for v in range(n)]))


def paired_sim(m,beta,gamma,n,seed):
    """Same synchronous SIR law; aggregate independent contacts per susceptible.

    Clique-specific neighbor counts are exact, not a mean-field approximation.
    Uniforms are independent across vertices/steps/trials and shared across arms.
    """
    rng=np.random.default_rng(seed);ans=[[],[]];width=2*m
    for start in range(0,n,512):
        size=min(512,n-start);seed_nodes=rng.integers(width,size=size)
        states=[]
        for arm in range(2):
            s=np.ones((size,width),dtype=bool);i=np.zeros_like(s)
            i[np.arange(size),seed_nodes]=True;s[i]=False;states.append([s,i])
        for step in range(1000):
            if not any(i.any() for s,i in states):break
            u=rng.random((size,width));recover=rng.random((size,width)) if gamma<1 else None
            for arm,(s,i) in enumerate(states):
                k=np.empty((size,width),dtype=np.int16)
                k[:,:m]=i[:,:m].sum(axis=1)[:,None];k[:,m:]=i[:,m:].sum(axis=1)[:,None]
                # The second cross edge survives in both arms.
                k[:,1]+=i[:,m+1];k[:,m+1]+=i[:,1]
                if arm==1:  # internal deletion: both cross edges, minus 0--1
                    k[:,0]+=i[:,m];k[:,m]+=i[:,0]
                    k[:,0]-=i[:,1];k[:,1]-=i[:,0]
                q=-np.expm1(k*np.log1p(-beta))
                newly=s & (u<q)
                states[arm][1]=newly if gamma==1 else newly | (i & (recover>=gamma))
                s[newly]=False
        else:raise RuntimeError('SIR did not reach extinction within frozen horizon')
        for arm,(s,i) in enumerate(states):ans[arm].extend(1-s.sum(axis=1)/width)
    return np.asarray(ans[0]),np.asarray(ans[1])


def cell(m,p,gamma,n,seed):
    fixture(m)
    beta=p*gamma/(1-p*(1-gamma))
    cross,inside=paired_sim(m,beta,gamma,n,seed)
    delta=inside-cross
    error=4*m*(m-1)*(1-p*p)**(m-4) if gamma==1 else None
    return dict(m=m,p=p,beta=beta,gamma=gamma,n=n,
        cross_mean=float(cross.mean()),internal_mean=float(inside.mean()),
        delta=float(delta.mean()),mc_se=float(delta.std(ddof=1)/np.sqrt(n)),
        limit=p*(1-p)/2 if gamma==1 else None,finite_error_bound=error,
        lower99=float(delta.mean()-np.sqrt(2*np.log(100)/n))),cross,inside


def main():
    OUT.mkdir(exist_ok=True);started=time.time()
    # Exact validation before the primary test; this does not choose parameters.
    validation=[]
    for k,p in enumerate([.25,.5,.75]):
        _,gc,gi=fixture(4)
        exact=[exact_gamma_one(g,p) for g in [gc,gi]]
        c,i=paired_sim(4,p,1,16384,SEED+100+k)
        radius=np.sqrt(np.log(24/.01)/(2*16384))
        for arm,arr,target in zip(['cross','internal'],[c,i],exact):
            assert abs(arr.mean()-target)<=radius,(arm,p,arr.mean(),target)
            validation.append(dict(engine='batched',p=p,arm=arm,exact=target,estimate=float(arr.mean()),simultaneous_radius=float(radius)))
        for arm,g,target in zip(['cross','internal'],[gc,gi],exact):
            r=run_epidemic_ensemble(g,p,1,n_runs=4096,seed=SEED+200+k,return_raw=True)
            rad=np.sqrt(np.log(24/.01)/(2*4096))
            assert abs(r['outbreak_size_mean']-target)<=rad
            validation.append(dict(engine='original',p=p,arm=arm,exact=target,estimate=float(r['outbreak_size_mean']),simultaneous_radius=float(rad)))
    primary,c,i=cell(64,.5,1,16384,SEED)
    np.savez_compressed(OUT/'primary_pairs.npz',cross=c,internal=i)
    primary['theoretical_lower']=primary['limit']-primary['finite_error_bound']
    primary['pass']=primary['theoretical_lower']>.10 and primary['lower99']>.08
    rows=[]
    for m in [4,8,16,32,64]:
        for p in [.25,.5,.75]:
            r,c,i=cell(m,p,1,2048,SEED+1000+len(rows));rows.append(r)
    for m in [8,32,64]:
        for p in [.25,.5,.75]:
            r,c,i=cell(m,p,.1,2048,SEED+2000+len(rows));rows.append(r)
    df=pd.DataFrame(rows);df.to_csv(OUT/'fixed_sensitivities.csv',index=False)
    result=dict(primary=primary,validation=validation,gate2_technical_pass=bool(primary['pass']),
        scope='Objective ambiguity for this construction; not an impossibility result for topology-aware tie resolution.',
        protocol_sha256=hashlib.sha256((Path(__file__).resolve().parents[1]/'revision_2026-10-15/PROTOCOL.md').read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),runtime_seconds=time.time()-started)
    (OUT/'gate2_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    fig,ax=plt.subplots(figsize=(6.3,3.8))
    for p in [.25,.5,.75]:
        s=df[(df.p==p)&(df.gamma==1)]
        ax.errorbar(s.m,100*s.delta,yerr=1.96*100*s.mc_se,marker='o',label=f'p={p}')
        ax.axhline(100*p*(1-p)/2,linestyle=':',alpha=.5)
    ax.set_xlabel('Clique size m');ax.set_ylabel('Internal minus cross deletion\n(final infected fraction, percentage points)')
    ax.set_xscale('log',base=2);ax.legend(title='One-step infection duration')
    fig.tight_layout();fig.savefig(OUT/'mechanism_gap.png',dpi=190);plt.close(fig)
    macro={'MechanismMean':f"{100*primary['delta']:.2f}",'MechanismLower':f"{100*primary['lower99']:.2f}",
           'MechanismTheoryLower':f"{100*primary['theoretical_lower']:.2f}"}
    (OUT/'mechanism_macros.tex').write_text('\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in macro.items())+'\n')
    print(json.dumps(result,indent=2))
    assert primary['pass'],'Frozen mechanism gate failed; do not tune or extend.'


if __name__=='__main__':main()
