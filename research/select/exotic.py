import sys,itertools; sys.path.insert(0,'.'); import numpy as np,pandas as pd; from src.tickets import order_probs
from value import bs
r=sys.argv[1][0]; part=int(sys.argv[2])
d=pd.read_pickle(f'd_{r}.pkl'); d=d[d.Y==part]; p=pd.read_pickle(f'p_{r}.pkl'); p=p[p.rid.isin(set(d.rid))]
K={'馬連':0,'ワイド':1,'三連複':2,'馬単':3,'三連単':4}; P={}
for a,k,c,v in p[['rid','k','c','pay']].itertuples(index=False):
    if k not in K: continue
    t=tuple(int(x) for x in c.split('-')) if c else (); t=tuple(sorted(t)) if K[k]<3 else t; P.setdefault((a,K[k]),{})[t]=v
TK=[.775,.775,.75,.75,.725]; out=[]
for rid,g in d.groupby('rid',sort=False):
    b=g['馬番'].values; n=len(b)
    if n<5: continue
    A,M=order_probs(g.bl.values),order_probs(g.mk.values); a2,m2=A.sum(2),M.sum(2); ymd=(g.Y.iloc[0],g.ym.iloc[0])
    i,j=np.triu_indices(n,1); 
    pa,pm=a2[i,j]+a2[j,i],m2[i,j]+m2[j,i]; q=P.get((rid,0),{})
    if q:
        for z in np.where(pa/pm*TK[0]>=.9)[0]: out.append((rid,*ymd,0,pa[z]/pm[z]*TK[0],pm[z],q.get(tuple(sorted((b[i[z]],b[j[z]]))),0)))
    q=P.get((rid,3),{})
    if q:
        R=a2/np.where(m2>0,m2,1)*TK[3]
        for x,y in zip(*np.where((R>=.9)&(m2>0))): out.append((rid,*ymd,3,R[x,y],m2[x,y],q.get((b[x],b[y]),0)))
    q=P.get((rid,2),{})
    if q:
        S=lambda X:sum(np.transpose(X,t) for t in itertools.permutations(range(3))); SA,SM=S(A),S(M); R=SA/np.where(SM>0,SM,1)*TK[2]
        for x,y,z in zip(*np.where((R>=.9)&(SM>0))):
            if x<y<z: out.append((rid,*ymd,2,R[x,y,z],SM[x,y,z],q.get(tuple(sorted((b[x],b[y],b[z]))),0)))
pd.DataFrame(out,columns=['rid','Y','ym','k','ev','pm','pay']).to_pickle(f'x_{r}_{part}.pkl')
