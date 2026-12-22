# 当日前半(〜7R)の結果 → 9R以降の予想に足しになるか。AI(学習外)の勝率を土台にした条件付きロジットで測る
import numpy as np,pandas as pd
from scipy.optimize import minimize
o=pd.read_pickle('oos_all.pkl'); t=pd.read_pickle('tab.pkl')
t=t[t['日付']>='2024-01-01']
d=t.merge(o[['rid','馬番','ai','m','Y']],on=['rid','馬番'],how='left')
d['R']=d.rid.str[-2:].astype(int); d['key']=d['日付'].astype(str)+d['場']
d['g']=(d['馬番']-1)/(d['頭数']-1).clip(lower=1)
d['ry']=d['RTp'].sub(d['RT']).clip(-1.5,1.5)            # 力から見込まれる走りとの差
d['ry']-=d.groupby('rid')['ry'].transform('mean')
e=d.groupby('rid')['crm']; d['pos']=d['crm'].fillna(.5); d['pos']-=d.groupby('rid')['pos'].transform('mean')
d['g0']=d['g']-.5
CUT=7
early=d[(d.R<=CUT)&(d.sf<2)&d.ry.notna()].copy()
early['c0']=early['c1']-.5
def slope(x,c):
    a=x[c]*x['ry']; b=x[c]**2
    return pd.DataFrame({'k':x['key'],'sf':x['sf'],'a':a,'b':b}).groupby(['k','sf']).sum()
F=slope(early,'c0'); G=slope(early,'g0')
base={}
for nm,S in (('F',F),('G',G)):
    base[nm]=S.groupby('sf')['a'].sum()/S.groupby('sf')['b'].sum()
def shr(S,nm,lam):
    s=S.reset_index(); m=s['sf'].map(base[nm]); s['v']=(s['a']-m*s['b'])/(s['b']+lam); return s.set_index(['k','sf'])['v']
late=d[(d.R>=9)&d.ai.notna()&(d.sf<2)].copy()
ix=pd.MultiIndex.from_frame(late[['key','sf']])
for lam in (3,):
    late['bF']=shr(F,'F',lam).reindex(ix).values; late['bG']=shr(G,'G',lam).reindex(ix).values
late['x_front']=late['bF'].fillna(0)*late['pos']; late['x_gate']=late['bG'].fillna(0)*late['g0']
# 騎手・厩舎・父の当日
al=d[(d.R<=CUT)&d.ry.notna()]
for c,n in (('騎手','x_jk'),('調教師','x_tr'),('父','x_si')):
    s=al.groupby(['日付',c])['ry'].agg(['sum','count']); v=s['sum']/(s['count']+2)
    late[n]=v.reindex(pd.MultiIndex.from_frame(late[['日付',c]])).fillna(0).values
# 父は同じ馬場面だけ
s=al.groupby(['key','sf','父'])['ry'].agg(['sum','count']); v=s['sum']/(s['count']+2)
late['x_sis']=v.reindex(pd.MultiIndex.from_frame(late[['key','sf','父']])).fillna(0).values
late.to_pickle('late.pkl')
late=late.sort_values(['日付','rid','馬番'])
def fit(x,cols,off):
    s=x.groupby('rid',sort=False).ngroup().values; n=s.max()+1; X=x[cols].values; y=(x['着順']==1).values; O=np.log(x[off].clip(1e-6).values)
    def f(b):
        z=O*b[0]+X@b[1:]; mx=np.full(n,-1e9); np.maximum.at(mx,s,z); ez=np.exp(z-mx[s]); Z=np.bincount(s,ez,n); p=ez/Z[s]
        g=np.r_[(O*(p-y)).sum(),X.T@(p-y)]; return -np.log(p[y]+1e-12).sum()+.5*(b[1:]**2).sum()*0, g
    r=minimize(f,np.r_[1,np.zeros(len(cols))],jac=True,method='BFGS'); return r.x,np.sqrt(np.diag(r.hess_inv)),r.fun,n
ok=late.groupby('rid')['着順'].transform(lambda s:(s==1).sum())==1; late=late[ok]
b0=fit(late,[],'ai'); print('R',b0[3],'LL',b0[2]/b0[3])
for off in('ai','m'):
  for c in ('x_front','x_gate','x_jk','x_tr','x_si','x_sis'):
    L=late[late[off].notna()]; L=L[L.groupby('rid')[off].transform('sum')>.98]
    r0=fit(L,[],off); r=fit(L,[c],off); ys=[fit(L[L['日付'].dt.year==y],[c],off)[0][1]/L[c].std()**-1 for y in (2024,2025,2026)]
    print(off,c,'係数×SD %.3f z=%.1f LL改善/R %.5f'%(r[0][1]*L[c].std(),r[0][1]/r[1][1],(r0[2]-r[2])/r[3]),'年',np.round(ys,3))
