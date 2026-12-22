import sys,itertools; sys.path.insert(0,'.'); import numpy as np,pandas as pd; from value import bs
r=sys.argv[1]; d=pd.read_pickle(f'd_{r}.pkl'); p=pd.read_pickle(f'p_{r}.pkl'); K=('馬連','ワイド','三連複'); P={}
for a,k,c,v in p[p.k.isin(K)][['rid','k','c','pay']].itertuples(index=False):
    if c: P.setdefault((a,k),{})[tuple(sorted(int(x) for x in c.split('-')))]=v
out=[]
for rid,g in d.groupby('rid',sort=False):
    if len(g)<7: continue
    q,w,t=(P.get((rid,k)) for k in K)
    if not(q and w and t): continue
    def plan(o,g,tag):
        b=[int(x) for x in o['馬番']]; h=b[0]; M=g['馬番'].values[np.argsort(-g.mk.values,kind='stable')]; fr={int(x):i+1 for i,x in enumerate(M)}
        A=[x for x in b[1:6]]; ana=[x for x in b[1:7] if fr[x]>=6]; J=lambda s:sum(t.get(tuple(sorted(x)),0) for x in s); u=lambda s:sum(q.get(tuple(sorted(x)),0) for x in s); W=lambda s:sum(w.get(tuple(sorted(x)),0) for x in s)
        X={'単':(1,o.tan.iloc[0]),'複':(1,o.fk.iloc[0]),'馬連◎-〇':(1,u([(h,b[1])])),'馬連◎-〇▲':(2,u([(h,x) for x in A[:2]])),'馬連◎-5頭':(5,u([(h,x) for x in A])),'馬連◎-3〜6番手':(4,u([(h,x) for x in A[1:]])),'ワイド◎-〇▲':(2,W([(h,x) for x in A[:2]]))}
        s={tuple(sorted((h,a,c))) for a in A[:2] for c in A if c!=a}; X['三連複◎-〇▲-相手5頭']=(len(s),J(s))
        s={tuple(sorted((h,a,c))) for a in A[:2] for c in ana if c!=a}
        if s: X['三連複◎-〇▲-穴(6人気以下・AI7位内)']=(len(s),J(s))
        if ana: X['馬連◎-穴']=(len(ana),u([(h,x) for x in ana])); X['ワイド◎-穴']=(len(ana),W([(h,x) for x in ana])); X['複 穴']=(len(ana),g.set_index('馬番').fk.reindex(ana).sum())
        s={tuple(sorted((h,b[1],c))) for c in A[1:]}; X['三連複◎〇-4頭']=(len(s),J(s))
        for k,(n,v) in X.items(): out.append((tag,k,rid,g.Y.iloc[0],h==M[0],n,v))
    plan(g.sort_values('ai',ascending=False,kind='stable'),g,'AI'); plan(g.sort_values('mk',ascending=False,kind='stable'),g,'人気順')
x=pd.DataFrame(out,columns=['tag','k','rid','Y','fv','n','v']); print('=====',r,x.rid.nunique()); rg=np.random.default_rng(0)
def s(t):
    a,b=t.v.values,t.n.values; i=[rg.multinomial(len(a),np.ones(len(a))/len(a)) for _ in range(800)]; z=np.array([(c@a)/(c@b) for c in i]); y=(t.groupby('Y').v.sum()/t.groupby('Y').n.sum()).round(0).astype(int).tolist()
    return f'{a.sum()/b.sum():.0f} [{np.quantile(z,.025):.0f}-{np.quantile(z,.975):.0f}] 当{100*(a>0).mean():.0f}% 点{b.mean():.1f} 年{y}'
for k in x.k.unique():
    t=x[x.k==k]; A=t[t.tag=='AI']; print(k,'|',s(A),'| 不一致',s(A[~A.fv]),'| 一致',f'{A[A.fv].v.sum()/A[A.fv].n.sum():.0f}','| 人気順で同じ形',f"{t[t.tag!='AI'].v.sum()/t[t.tag!='AI'].n.sum():.0f}")
