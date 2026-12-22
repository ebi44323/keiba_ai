import sys,itertools; import numpy as np,pandas as pd; r=sys.argv[1]
d=pd.read_pickle(f'd_{r}.pkl'); p=pd.read_pickle(f'p_{r}.pkl'); P={}
for a,k,c,v in p[p.k.isin(('馬連','三連複'))][['rid','k','c','pay']].itertuples(index=False):
    if c: P.setdefault((a,k),{})[tuple(sorted(int(x) for x in c.split('-')))]=v
out=[]
for rid,g in d.groupby('rid',sort=False):
    q,t=P.get((rid,'馬連')),P.get((rid,'三連複'))
    if len(g)<7 or not(q and t): continue
    g=g.sort_values('ai',ascending=False,kind='stable'); b=g['馬番'].astype(int).tolist(); o=g['単勝'].tolist(); h=b[0]; M=g['馬番'].values[np.argsort(-g.mk.values,kind='stable')]; fr={int(x):i+1 for i,x in enumerate(M)}; e=dict(zip(b,(g.ai*g['単勝']).tolist())); od=dict(zip(b,o))
    ana=[x for x in b[1:7] if fr[x]>=6]; two={'〇▲固定':b[1:3],'〇▲△からAI期待値の高い2頭':sorted(b[1:4],key=lambda x:-e[x])[:2],'〇▲△からオッズの高い2頭':sorted(b[1:4],key=lambda x:-od[x])[:2],'〇▲△からオッズの低い2頭':sorted(b[1:4],key=lambda x:od[x])[:2]}
    for k,A in two.items():
        out.append((k+' 馬連◎-2頭',rid,g.Y.iloc[0],h==M[0],2,sum(q.get(tuple(sorted((h,x))),0) for x in A)))
        s={tuple(sorted((h,a,c))) for a in A for c in ana if c!=a}
        if s: out.append((k+' 三連複◎-2頭-穴',rid,g.Y.iloc[0],h==M[0],len(s),sum(t.get(x,0) for x in s)))
x=pd.DataFrame(out,columns=['k','rid','Y','fv','n','v']); rg=np.random.default_rng(0); print('==',r)
for k,t in x.groupby('k',sort=False):
    for l,z in(('全',t),('不一致',t[~t.fv])):
        a,b=z.v.values,z.n.values; w=[(c@a)/(c@b) for c in (rg.multinomial(len(a),np.ones(len(a))/len(a)) for _ in range(600))]; y=(z.groupby('Y').v.sum()/z.groupby('Y').n.sum()).round(0).astype(int).tolist(); h=a>0; L=c=0
        for i in h: c=0 if i else c+1; L=max(L,c)
        print(k,l,f'{a.sum()/b.sum():.0f} [{np.quantile(w,.025):.0f}-{np.quantile(w,.975):.0f}] 当{100*h.mean():.0f}% 点{b.mean():.1f} 年{y} 最長連敗{L}')
