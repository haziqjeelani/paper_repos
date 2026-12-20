"""Generate presentation assets from frozen Gate 2 outputs; no new experiments."""
import json
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis import table
from controlled_mechanism import fixture,OUT


def main():
 j=json.loads((OUT/'gate2_summary.json').read_text());v=pd.DataFrame(j['validation'])
 w=v.pivot_table(index=['p','arm'],columns='engine',values='estimate').reset_index()
 ex=v.groupby(['p','arm']).exact.first().reset_index();w=w.merge(ex,on=['p','arm'])
 table(w.rename(columns={'p':'p','arm':'Deletion','batched':'Batched','original':'Original','exact':'Exact'}),'table_controlled_validation.tex',
       'Exact eight-node expectations and Monte Carlo validation. Each batched estimate uses 16384 trials; each original-simulator estimate uses 4096. All twelve comparisons pass the frozen simultaneous concentration checks. Differences are Monte Carlo error, not fitted corrections.','tab:controlled-validation')
 d=pd.read_csv(OUT/'fixed_sensitivities.csv')
 show=d[['m','p','gamma','beta','delta','mc_se']].copy();show['delta']*=100;show['mc_se']*=100
 table(show.rename(columns={'delta':'Gap (pp)','mc_se':'MC SE (pp)'}),'table_controlled_sensitivities.tex',
       'Entire frozen sensitivity grid; 2048 paired trials per cell. Gaps are internal minus cross deletion in absolute final infected fraction, expressed in percentage points. The finite-size theorem applies to gamma=1 only. Other recovery settings are descriptive checks.','tab:controlled-sensitivities')
 fig,ax=plt.subplots(figsize=(6.3,3.6))
 for p in [.25,.5,.75]:
  s=d[(d.p==p)&(d.gamma==1)]
  ax.errorbar(s.m,100*s.delta,yerr=1.96*100*s.mc_se,marker='o',label=f'p={p}')
  ax.axhline(100*p*(1-p)/2,linestyle=':',alpha=.5)
 ax.set_xlabel('Clique size m');ax.set_ylabel('Internal minus cross deletion\n(final infected fraction, percentage points)')
 ax.set_xscale('log',base=2);ax.legend(fontsize=8,title='Gamma = 1');fig.tight_layout();fig.savefig(OUT/'mechanism_gap.png',dpi=190);plt.close(fig)
 g,_,_=fixture(4)
 pos={0:(-.6,.38),1:(-.6,-.38),2:(-1.9,.65),3:(-1.9,-.65),
      4:(.6,.38),5:(.6,-.38),6:(1.9,.65),7:(1.9,-.65)}
 fig,axs=plt.subplots(1,2,figsize=(6.3,2.5))
 for ax,removed,title in zip(axs,[(0,4),(0,1)],['Remove a cross edge','Remove an internal port edge']):
  kept=[e for e in g.edges if frozenset(e)!=frozenset(removed)]
  nx.draw_networkx_edges(g,pos,edgelist=kept,ax=ax,width=1,edge_color='#9aa6af')
  nx.draw_networkx_edges(g,pos,edgelist=[removed],ax=ax,width=2,edge_color='#b33b36',style='dashed')
  nx.draw_networkx_nodes(g,pos,node_size=80,node_color=['#4477aa']*4+['#228833']*4,ax=ax)
  ax.set_title(title,fontsize=10);ax.axis('off')
 fig.tight_layout();fig.savefig(OUT/'construction.png',dpi=200);plt.close(fig)
 print('Generated validation/sensitivity tables and mechanism figures from frozen outputs.')

if __name__=='__main__':main()
