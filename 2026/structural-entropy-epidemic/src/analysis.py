"""Repair analysis: network-level inference, explicit contracts, generated prose inputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp, wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from full_comparison import RESULTS_DIR, load_all_networks, spectral_radius, EVALUATION_SEED

LABELS={'se_max':'SE-max','degree_product':'Degree-product','spectral':'Spectral',
        'betweenness':'Betweenness','info_flow':'Information-flow','random':'Random',
        'learned_gbm':'Learned GBM'}
REGIMES=[('nominal_1p5','newman',1.5),('nominal_2p5','newman',2.5),('simulated','sim_bisect',1.5)]


def ci(values):
    x=np.asarray(values,dtype=float)
    rng=np.random.default_rng(20261015)
    means=x[rng.integers(0,len(x),(10000,len(x)))].mean(axis=1)
    return float(x.mean()),*[float(v) for v in np.quantile(means,[.025,.975])]


def paired(a,b):
    x=(a-b).to_numpy()
    mean,lo,hi=ci(x)
    return dict(mean_pp=mean,lo=lo,hi=hi,n_networks=len(x),
        p_t=float(ttest_1samp(x,0).pvalue) if np.std(x)>0 else 1.,
        p_w=float(wilcoxon(x).pvalue) if np.any(x) else 1.)


def table(data,filename,caption,label,index=False):
    data=data.replace({**LABELS,'betweenness_adaptive':'Adaptive betweenness',
        'nominal_1p5':'Nominal 1.5','nominal_2p5':'Nominal 2.5','simulated':'Takeoff calibrated'})
    data=data.rename(columns={'regime':'Regime','mean_pp':'Mean (pp)','lo':'Lower','hi':'Upper',
        'network':'Network','budget_frac':'Budget','mean':'Mean','std':'SD','min':'Min','max':'Max',
        'objective':'Objective','outbreak_reduction_pct':'Reduction (\\%)'})
    body=data.to_latex(index=index,escape=False,float_format=lambda x:f'{x:.3f}').replace('_',r'\_')
    (RESULTS_DIR/filename).write_text('\\begin{table}[!htbp]\n\\centering\\small\n'+
        '\\caption{'+caption+'}\\label{'+label+'}\n\\begin{adjustbox}{max width=\\linewidth}\n'+body+'\\end{adjustbox}\n\\end{table}\n')


def fmt(v):
    return f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'


def main():
    d=pd.read_csv(RESULTS_DIR/'full_comparison_results.csv')
    assert len(d)==513 and not d.duplicated(['network','objective','budget_frac','R0_target','calib_method']).any()
    assert np.isfinite(d[['outbreak_mean','lambda_max_before','lambda_max_after']]).all().all()
    assert (d.edges_removed==d.edges_requested).all()
    md=json.loads((RESULTS_DIR/'repair_metadata.json').read_text())
    assert md['calibration_seed']+md['calibration_n']<=md['evaluation_seed']
    for name,g in load_all_networks().items():
        assert np.isclose(spectral_radius(g),d[d.network==name].lambda_max_before.iloc[0])
        arrays=np.load(RESULTS_DIR/'raw_outbreaks'/f'{name}.npz')
        assert len(arrays.files)==57 and all(len(arrays[k])==300 for k in arrays.files)
    summary,contrasts=[],[]
    byreg={}
    objects=list(LABELS)[:6]
    for key,method,r0 in REGIMES:
        x=d[(d.calib_method==method)&(d.R0_target==r0)&(d.objective!='none')]
        wide=x.pivot_table(index='network',columns='objective',values='outbreak_reduction_pct')
        byreg[key]=wide
        for obj in objects:
            mean,lo,hi=ci(wide[obj]);summary.append(dict(regime=key,objective=obj,mean=mean,lo=lo,hi=hi))
        for obj in objects:
            if obj!='se_max':contrasts.append(dict(regime=key,comparator=obj,**paired(wide.se_max,wide[obj])))
    s=pd.DataFrame(summary);c=pd.DataFrame(contrasts)
    s.to_csv(RESULTS_DIR/'network_summary.csv',index=False);c.to_csv(RESULTS_DIR/'network_contrasts.csv',index=False)
    rows=[]
    for obj in objects:
        r={'Objective':LABELS[obj]}
        for key,_,_ in REGIMES:
            z=s[(s.regime==key)&(s.objective==obj)].iloc[0];r[{'nominal_1p5':'Nominal 1.5','nominal_2p5':'Nominal 2.5','simulated':'Takeoff calibrated'}[key]]=fmt([z['mean'],z.lo,z.hi])
        rows.append(r)
    table(pd.DataFrame(rows),'table_main_reduction.tex',
        'Mean relative outbreak-size reduction (percentage points), averaging budgets within each network. Brackets are 95\\% percentile intervals from resampling nine networks; they are not equivalence bounds. Nominal regimes retain the original approximate calibration.', 'tab:main-reduction')
    pc=c[c.comparator.isin(['degree_product','spectral'])].copy()
    pc['Contrast']=pc.comparator.map(lambda x:'SE - '+LABELS[x]);pc['Mean [95\\% CI]']=pc.apply(lambda r:fmt([r.mean_pp,r.lo,r.hi]),axis=1)
    table(pc[['regime','Contrast','Mean [95\\% CI]']],'table_paired.tex',
        'SE-max minus comparator in relative reduction, using nine network means per regime. No equivalence or cross-regime dominance is inferred.', 'tab:paired')
    baseline=d[d.objective=='none']
    val=[]
    for name in sorted(d.network.unique()):
        row={'Network':name}
        for key,method,r0 in REGIMES:
            z=baseline[(baseline.network==name)&(baseline.calib_method==method)&(baseline.R0_target==r0)].iloc[0]
            row[key]=f'{z.takeoff_prob:.3f}'
        val.append(row)
    table(pd.DataFrame(val),'table_r0_validation.tex',
        'Takeoff probability on 300 final-evaluation realizations per network and regime. The 200 calibration realizations use disjoint seeds. Takeoff means more than 5\\% ever infected.', 'tab:r0-validation')
    rand=pd.read_csv(RESULTS_DIR/'random_order_sensitivity.csv')
    assert len(rand)==270 and rand.order.nunique()==10
    assert (rand.evaluation_seed==EVALUATION_SEED).all()
    random_net=rand.groupby('network').outbreak_reduction_pct.mean()
    random_contrast=paired(byreg['simulated'].se_max,random_net)
    spread=rand.groupby(['network','budget_frac']).outbreak_reduction_pct.agg(['mean','std','min','max']).reset_index()
    spread.to_csv(RESULTS_DIR/'random_order_summary.csv',index=False)
    table(spread,'table_random_orders.tex',
        'Random-removal sensitivity: ten orders per network/budget in the simulation-calibrated regime, each evaluated with 300 shared disease seeds. The standard deviation is between intervention orders, not a standard error from 3000 independent epidemics.', 'tab:random-orders')
    rank=pd.read_csv(RESULTS_DIR/'mechanism_rank_correlation.csv')
    jac=pd.read_csv(RESULTS_DIR/'mechanism_jaccard.csv')
    learned=pd.read_csv(RESULTS_DIR/'learned_baseline_results.csv')
    assert len(learned)==81
    lc=[]
    for key,method,r0 in REGIMES:
        x=learned[(learned.calib_method==method)&(learned.R0_target==r0)].groupby('network').outbreak_reduction_pct.mean()
        lc.append(dict(regime=key,**paired(x,byreg[key].se_max)))
    lct=pd.DataFrame(lc);lct.to_csv(RESULTS_DIR/'learned_network_contrasts.csv',index=False)
    table(lct[['regime','mean_pp','lo','hi']],'table_learned_baseline.tex',
        'Learned GBM minus SE-max in relative reduction, nine held-out-network means per regime. Training labels and final outcomes use disjoint random streams.', 'tab:learned-baseline')
    rr=pd.read_csv(RESULTS_DIR/'regime_replication.csv')
    rt=rr.groupby('objective').outbreak_reduction_pct.mean().reset_index()
    table(rt,'table_regime_replication.tex','Deep-regime sensitivity on two networks and five fixed transmission probabilities. This is a sensitivity check, not independent confirmation across new datasets.','tab:regime-replication')
    fig,axes=plt.subplots(1,3,figsize=(11,3.4),sharey=True)
    for ax,(key,method,r0) in zip(axes,REGIMES):
        x=d[(d.calib_method==method)&(d.R0_target==r0)&(d.objective!='none')]
        for obj in objects:
            z=x[x.objective==obj];ax.scatter(z.lambda_max_reduction_pct,z.outbreak_reduction_pct,s=10,alpha=.65,label=LABELS[obj])
        ax.set_title(key.replace('_',' '));ax.set_xlabel('Unweighted spectral-radius reduction (%)')
    axes[0].set_ylabel('Relative outbreak reduction (%)');axes[-1].legend(fontsize=7,loc='best')
    fig.tight_layout();fig.savefig(RESULTS_DIR/'fig_mechanism.png',dpi=180);plt.close(fig)
    sim=baseline[baseline.calib_method=='sim_bisect']
    output=dict(gate1_contracts_pass=True,n_cells=len(d),n_networks=9,
        network_contrasts=contrasts,learned_minus_se=lc,
        se_minus_random_ten_orders=random_contrast,
        minimum_score_rho=float(rank.spearman_rho_se_vs_degprod.min()),
        mean_jaccard=jac.filter(like='jaccard_').mean().to_dict(),
        independent_sim_takeoff_range=[float(sim.takeoff_prob.min()),float(sim.takeoff_prob.max())],
        calibration_and_evaluation_disjoint=True,
        regime_mean_reductions=rt.set_index('objective').outbreak_reduction_pct.to_dict())
    nominal=d[(d.calib_method=='newman') & (d.objective!='none')].pivot_table(
        index='network',columns='objective',values='outbreak_reduction_pct')
    output['nominal_aggregate_contrasts']={obj:paired(nominal.se_max,nominal[obj]) for obj in ['degree_product','spectral']}
    def contrast_text(r):
        return f"{r['mean_pp']:+.2f} [95\\% CI {r['lo']:+.2f}, {r['hi']:+.2f}]"
    macro={
        'DegreeContrast':contrast_text(output['nominal_aggregate_contrasts']['degree_product']),
        'SpectralContrast':contrast_text(output['nominal_aggregate_contrasts']['spectral']),
        'RandomContrast':contrast_text(random_contrast),
        'ScoreRhoMin':f"{output['minimum_score_rho']:.4f}",
        'JaccardDegree':f"{output['mean_jaccard']['jaccard_degree_product']:.3f}",
        'JaccardSpectral':f"{output['mean_jaccard']['jaccard_spectral']:.3f}",
        'TakeoffMin':f"{sim.takeoff_prob.min():.3f}", 'TakeoffMax':f"{sim.takeoff_prob.max():.3f}",
    }
    (RESULTS_DIR/'repair_macros.tex').write_text('% Generated from corrected saved results by analysis.py\n'+
        '\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in macro.items())+'\n')
    (RESULTS_DIR/'gate1_summary.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))


if __name__=='__main__':
    main()
