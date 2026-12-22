import sys; sys.path.insert(0,'/home/user/keiba_ai'); import numpy as np,pandas as pd; from src import jra_ai as J; from scipy.optimize import minimize
S='/tmp/claude-0/s/371934634539/scratchpad/'; r=sys.argv[1]; d=pd.read_pickle(f'd_{r}.pkl'); rg=np.random.default_rng(0)
c=['rid','場','sf','距離','馬場','レース名','頭数','cls']; 
t=pd.read_pickle(S+('w3/tab3.pkl' if r=='J' else 'nk4/tab.pkl')); t['rid']=t.rid.astype(str); R=t[c+['年齢']].groupby('rid').agg({**{x:'first' for x in c[1:]},'年齢':['min','max']}); R.columns=['場','sf','距離','馬場','レース名','頭数','cls','amin','amax']
nm=R['レース名'].astype(str); G={}
G['全部']=nm.notna(); two=R.amax==2; G['2歳']=two; G['3歳限定']=(R.amin==3)&(R.amax==3); G['3歳以上・4歳以上']=R.amax>3
if r=='J':
    G['新馬']=nm.str.contains('新馬|メイクデビュー'); G['未勝利']=nm.str.contains('未勝利')
    print('cls',R.cls.value_counts().to_dict(),'sf',R.sf.value_counts().to_dict(),'馬場',R['馬場'].value_counts().to_dict())
    G['芝']=R.sf==R.sf.mode()[0]; 
    for s in R.sf.dropna().unique(): G[f'sf={s}']=R.sf==s
    for k in sorted(R.cls.dropna().unique()): G[f'クラス{k}']=(R.cls==k)
    for a,b,l in((0,1400,'〜1400'),(1401,1800,'1401〜1800'),(1801,9999,'1801〜')):
        for s in R.sf.dropna().unique(): G[f'{l}・sf={s}']=(R.sf==s)&R['距離'].between(a,b)
else:
    G['重賞・オープン級以外']=~nm.str.contains('Jpn|重賞'); q=R.cls.rank(pct=True); G['下級(クラス下位1/3)']=q<=1/3; G['中級']=(q>1/3)&(q<=2/3); G['上級(上位1/3)']=q>2/3
    for a,b,l in((0,1000,'〜1000'),(1001,1400,'1001〜1400'),(1401,1600,'1401〜1600'),(1601,9999,'1601〜')): G[l]=R['距離'].between(a,b)
    G['10-12R']=pd.Series(R.index.str[-2:].astype(int)>=10,index=R.index)
for k in sorted(R['馬場'].dropna().unique()): G[f'馬場{k}']=R['馬場']==k
for k in R['場'].dropna().unique(): G[f'場{k}']=R['場']==k
for a,b in((0,10),(11,14),(15,18)): G[f'頭数{a}-{b}']=R['頭数'].between(a,b)
g=d.groupby('rid'); T=d.loc[g.ai.idxmax()].set_index('rid'); F=d.loc[g.mk.idxmax()].set_index('rid'); W=d[d['着順']==1].drop_duplicates('rid').set_index('rid').reindex(T.index); gain=np.log(W.bl)-np.log(W.mk); dif=T.tan-F.tan; ne=T['馬番']!=F['馬番']
print('%s | AI重み(t) | 市場+AI改善×1000 [95] 年 | ◎勝率 予想 1人気 | ◎単 1人気単 差[95] 年差 | ◎複 1人気複 | 違うR ◎単 年'%r)
for k,m in G.items():
    i=T.index[m.reindex(T.index).fillna(False).values.astype(bool)]
    if len(i)<250: continue
    x=d[d.rid.isin(set(i))]; s,n=J.groups(x.rid); w=(x['着順']==1).values; A,B=np.log(x.mk.values),np.log(x.ai.values); f=lambda b:-np.log(J.race_softmax(b[0]*A+b[1]*B,s,n)[w]).sum(); o=minimize(f,[.9,.15],method='BFGS'); se=np.sqrt(o.hess_inv[1,1])
    bs=lambda v:np.quantile([v[rg.integers(0,len(v),len(v))].mean() for _ in range(500)],[.025,.975]); v=gain[i].values*1000; u=dif[i].values; Y=T.Y[i]; j=i[ne[i].values]
    print('%-22s %5d | %.2f (%.1f) | %.1f [%.1f,%.1f] %s | %.1f %.1f %.1f | %.0f %.0f %+.0f[%.0f,%.0f] %s | %.0f %.0f | %d R %.0f %s'%(k,len(i),o.x[1],o.x[1]/se,v.mean(),*bs(v),(gain[i]*1000).groupby(Y).mean().round(1).tolist(),100*(T['着順'][i]==1).mean(),100*T.ai[i].mean(),100*(F['着順'][i]==1).mean(),T.tan[i].mean(),F.tan[i].mean(),u.mean(),*bs(u),dif[i].groupby(Y).mean().round(0).astype(int).tolist(),T.fk[i].mean(),F.fk[i].mean(),len(j),T.tan[j].mean(),T.tan[j].groupby(T.Y[j]).mean().round(0).astype(int).tolist()))
