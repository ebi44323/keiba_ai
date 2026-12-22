import numpy as np,pandas as pd; from stress import f
rg=np.random.default_rng(3)
def st(t):
    m=t.groupby('ym').tan.agg(['sum','size']); h=(t.tan>0).values; L=c=0
    for x in h: c=0 if x else c+1; L=max(L,c)
    return f' 月100超{100*(m["sum"]/m["size"]>100).mean():.0f}% 最長連敗{L} 月{m["size"].mean():.0f}R'
for r,n in(('J','JRA'),('N','南関東'),('B','ばんえい')):
    d=pd.read_pickle(f'd_{r}.pkl'); d['be']=d.bl*d['単勝']; d['RR']=d.rid.str[-2:].astype(int); g=d.groupby('rid'); T=d.loc[g.ai.idxmax()].copy(); fav=d.loc[g.mk.idxmax()].set_index('rid')['馬番']; T['fv']=T['馬番']==T.rid.map(fav); N=len(T)
    print('=====',n,N); print('◎全部',f(T),st(T)); print('一致',f(T[T.fv]),st(T[T.fv])); A=T[~T.fv]; print('不一致',round(len(A)/N,2),f(A),st(A)); print('  複勝 一致',f(T[T.fv],'fk'),'/ 不一致',f(A,'fk'))
    print('  不一致 後半R(10-12)',f(A[A.RR>=10])); 
    for lo,hi in((0,3),(3,5),(5,10),(10,999)): print('  不一致 単勝',lo,hi,f(A[(A['単勝']>=lo)&(A['単勝']<hi)]))
    x=d[d.be>=.9]; b=x.loc[x.groupby('rid').be.idxmax()]; print('混ぜ期待値.9以上から1頭',round(len(b)/N,2),f(b),st(b)); q=T[T.be>=.9]; print('◎で.9以上',round(len(q)/N,2),f(q),st(q)); q=T[T.be<.8]; print('◎で.8未満',round(len(q)/N,2),f(q)); print('  全馬.9以上 10-12R',f(x[x.RR>=10]))
    s=T.tan.where(~T.fv); D=[]; z=(T.tan.values,T.fv.values)
    for _ in range(1500): i=rg.integers(0,N,N); D.append(z[0][i][~z[1][i]].mean()-z[0][i][z[1][i]].mean())
    print('不一致−一致',np.round([np.mean(D),*np.quantile(D,[.025,.975])],1),'プラスの確率',np.mean(np.array(D)>0))
