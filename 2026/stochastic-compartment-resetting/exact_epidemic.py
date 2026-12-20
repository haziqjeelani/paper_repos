"""Independent continuous-time labeled SEIRD process with scheduled gamma clocks.

No legacy walker/simulation methods are used. Recovereds' irrelevant mobility is
marginalized out: only S/E/I move, without changing infection or S/E/I paths.
Resetting does not restart scheduled disease transitions. Seed-contact traces
measure available S-I contact, censored by infection; beta-zero shadow runs instead
measure unabsorbed contact to all initially susceptible walkers.
"""
from __future__ import annotations
import heapq
import math
import bisect
import numpy as np
import networkx as nx

S,E,I,R,D = range(5)


class Fenwick:
    def __init__(self, values):
        self.values = list(map(int, values)); self.tree = [0]*(len(values)+1)
        self.total = 0
        for i,v in enumerate(values):
            self._add(i,int(v)); self.total += int(v)

    def _add(self, index, amount):
        i=index+1
        while i<len(self.tree):
            self.tree[i]+=amount; i+=i & -i

    def set(self, index, value):
        value=int(value); delta=value-self.values[index]
        self.values[index]=value;self.total+=delta;self._add(index,delta)

    def select(self, value):
        """Return smallest index whose cumulative weight exceeds 0<=value<total."""
        if not 0<=value<self.total:raise ValueError('Selection outside total weight')
        index=0;bit=1<<(len(self.values).bit_length()-1)
        while bit:
            nxt=index+bit
            if nxt<len(self.tree) and self.tree[nxt]<=value:
                index=nxt;value-=self.tree[nxt]
            bit>>=1
        return index


class Uniforms:
    """Buffered iid uniform draws; gamma clocks use the same seeded RNG separately."""
    def __init__(self, rng):self.rng=rng;self.values=[];self.index=0
    def next(self):
        if self.index==len(self.values):self.values=self.rng.random(8192).tolist();self.index=0
        value=self.values[self.index];self.index+=1;return value


class Network:
    def __init__(self, G):
        if G.is_directed() or not nx.is_connected(G):raise ValueError('Connected undirected graph required')
        A=nx.to_numpy_array(G,weight='weight');self.n=len(A)
        if np.any(A<0) or not np.allclose(A,A.T):raise ValueError('Nonnegative symmetric weights required')
        strength=A.sum(axis=1)
        if np.any(strength<=0):raise ValueError('Positive strengths required')
        self.pi=(strength/strength.sum()).tolist();self.stationary=np.cumsum(self.pi).tolist()
        self.stationary[-1]=1.
        self.neighbors=[];self.cumulative=[]
        for row in A:
            ns=np.flatnonzero(row>0);weights=row[ns]
            self.neighbors.append(ns.tolist())
            self.cumulative.append(None if np.all(weights==weights[0]) else np.cumsum(weights/weights.sum()).tolist())
        for cumulative in self.cumulative:
            if cumulative is not None:cumulative[-1]=1.

    def reset(self,u):return bisect.bisect_right(self.stationary,u)
    def move(self,node,u):
        ns=self.neighbors[node];cum=self.cumulative[node]
        return ns[min(int(u*len(ns)),len(ns)-1)] if cum is None else ns[bisect.bisect_right(cum,u)]


def simulate(network, *, population=None, beta=.4, move_rate=.05, reset_rate=0.,
             shape_e=3., mean_e=5., shape_i=4., mean_i=7., mortality=.01,
             max_time=300., seed=1, initial_positions=None, trace=True,
             stop_after_first=False, debug=False):
    if min(beta,move_rate,reset_rate)<0 or min(shape_e,mean_e,shape_i,mean_i,max_time)<=0:
        raise ValueError('Invalid rates/clocks/horizon')
    if not 0<=mortality<=1:raise ValueError('Invalid terminal death probability')
    N=network.n if population is None else int(population)
    if N<1:raise ValueError('Need a positive population')
    rng=np.random.default_rng(seed)
    nodes=(rng.choice(network.n,size=N,p=network.pi).tolist() if initial_positions is None
           else list(map(int,initial_positions)))
    if len(nodes)!=N or any(not 0<=j<network.n for j in nodes):raise ValueError('Invalid positions')
    state=[S]*N;state[0]=I;parent=[-1]*N;generation=[-1]*N;generation[0]=0
    counts=[N-1,0,1,0,0];n_ever=1;events=0
    active=list(range(N));active_index=list(range(N));bucket_index=[0]*N
    sus=[[] for _ in range(network.n)];inf=[[] for _ in range(network.n)]
    for uid,node in enumerate(nodes):
        bucket=inf[node] if uid==0 else sus[node]
        bucket_index[uid]=len(bucket);bucket.append(uid)
    pairs=Fenwick([len(sus[j])*len(inf[j]) for j in range(network.n)])
    recovery=float(rng.gamma(shape_i,mean_i/shape_i));queue=[(recovery,0,R)]
    uniform=Uniforms(rng);t=0.;seed_children=0
    doses=np.zeros(N);open_contacts={};episodes=0

    def remove(bucket,uid):
        idx=bucket_index[uid];last=bucket.pop()
        if idx<len(bucket):bucket[idx]=last;bucket_index[last]=idx

    def append(bucket,uid):bucket_index[uid]=len(bucket);bucket.append(uid)

    def refresh_pairs(node):pairs.set(node,len(sus[node])*len(inf[node]))

    def refresh_trace(now):
        nonlocal episodes
        contacts=set(sus[nodes[0]]) if state[0]==I else set()
        for uid in list(open_contacts):
            if uid not in contacts:doses[uid]+=now-open_contacts.pop(uid)
        for uid in contacts:
            if uid not in open_contacts:open_contacts[uid]=now;episodes+=1

    if trace:refresh_trace(0.)
    while counts[E]+counts[I]>0:
        mobility=len(active)*(move_rate+reset_rate)
        hazard=mobility+beta*pairs.total
        stochastic=t-math.log(max(uniform.next(),1e-300))/hazard if hazard else math.inf
        scheduled=queue[0][0] if queue else math.inf
        nxt=min(stochastic,scheduled)
        if nxt>max_time:t=max_time;break
        t=nxt
        if scheduled<=stochastic:
            _,uid,dest=heapq.heappop(queue);node=nodes[uid]
            if dest==I:
                if state[uid]!=E:raise RuntimeError('Stale onset event')
                state[uid]=I;counts[E]-=1;counts[I]+=1;append(inf[node],uid)
                heapq.heappush(queue,(t+float(rng.gamma(shape_i,mean_i/shape_i)),uid,R))
            else:
                if state[uid]!=I:raise RuntimeError('Stale recovery event')
                remove(inf[node],uid);counts[I]-=1
                terminal=D if uniform.next()<mortality else R
                state[uid]=terminal;counts[terminal]+=1
                idx=active_index[uid];last=active.pop()
                if idx<len(active):active[idx]=last;active_index[last]=idx
            refresh_pairs(node)
        else:
            selected=uniform.next()*hazard
            if selected<mobility:
                per=move_rate+reset_rate
                idx=min(int(selected/per),len(active)-1);uid=active[idx]
                do_move=selected-idx*per<move_rate
                old=nodes[uid]
                node=network.move(old,uniform.next()) if do_move else network.reset(uniform.next())
                if node!=old:
                    if state[uid]==S:remove(sus[old],uid);append(sus[node],uid)
                    elif state[uid]==I:remove(inf[old],uid);append(inf[node],uid)
                    nodes[uid]=node;refresh_pairs(old);refresh_pairs(node)
            else:
                # Mark one S-I pair under the common beta hazard at this node.
                node=pairs.select(min(int((selected-mobility)/beta),pairs.total-1))
                uid=sus[node][int(uniform.next()*len(sus[node]))]
                source=inf[node][int(uniform.next()*len(inf[node]))]
                parent[uid]=source;generation[uid]=generation[source]+1
                if source==0:seed_children+=1
                remove(sus[node],uid);state[uid]=E;counts[S]-=1;counts[E]+=1;n_ever+=1
                heapq.heappush(queue,(t+float(rng.gamma(shape_e,mean_e/shape_e)),uid,I))
                refresh_pairs(node)
        events+=1
        if trace:refresh_trace(t)
        if debug:
            assert [state.count(j) for j in range(5)]==counts
            assert pairs.total==sum(len(sus[j])*len(inf[j]) for j in range(network.n))
            assert len(active)==counts[S]+counts[E]+counts[I]
            assert all(state[u]==S and nodes[u]==j for j,bucket in enumerate(sus) for u in bucket)
            assert all(state[u]==I and nodes[u]==j for j,bucket in enumerate(inf) for u in bucket)
        if stop_after_first and n_ever>1:break
    if trace:
        for uid,start in open_contacts.items():doses[uid]+=t-start
    assert sum(counts)==N and min(counts)>=0 and n_ever==N-counts[S]
    distinct=int(np.count_nonzero(doses>0))
    result=dict(population=N,ever_infected=n_ever,outbreak=int(n_ever>=math.ceil(.05*N)),
                final_EI=counts[E]+counts[I],duration=t,events=events,counts_conserved=1,
                seed_duration=recovery,seed_observed_time=min(recovery,t),seed_children=seed_children,
                seed_distinct_partners=distinct,seed_contact_episodes=episodes,
                seed_contact_total=float(doses.sum()),seed_contact_square_sum=float(doses@doses),
                seed_potential_infections=float((-np.expm1(-.4*doses)).sum()),
                max_generation=max(generation))
    return result
