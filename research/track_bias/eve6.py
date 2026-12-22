src=open('eve4.py').read().split("def sums(mode")[0]; exec(src)
T=pd.read_pickle('tab.pkl'); T=T[(T.sf<2)].copy(); T['R']=T.rid.str[-2:].astype(int)
T['ry']=(T.RTp-T.RT).clip(-1.5,1.5); T['ry']-=T.groupby('rid').ry.transform('mean'); T['g0']=(T['馬番']-1)/(T['頭数']-1).clip(lower=1)-.5; T['c0']=T.c1-.5
q=T[T.ry.notna()&T.c0.notna()]; a=q.assign(a=q.c0*q.ry-q.sf.map(bf)*q.c0**2,b=q.c0**2,c=q.g0*q.ry-pd.Series([bg.get(k,0) for k in zip(q['場'],q.sf)],index=q.index)*q.g0**2,e=q.g0**2)
S=a.groupby(['日付','場','sf'])[['a','b','c','e']].sum(); rr=a.groupby(['日付','場','sf','rid'])[['a','b','c','e']].sum().reset_index()
rr=rr.merge(S.reset_index(),on=['日付','場','sf'],suffixes=('','_d'))
for k in 'abce': rr[k]=rr[k+'_d']-rr[k]            # 自分のレースは除く
rr['Fd']=rr.a/(rr.b+10); rr['Gd']=rr.c/(rr.e+10)
T=T.merge(rr[['rid','Fd','Gd']],on='rid',how='left'); T['luckF']=T.Fd*T.c0; T['luckG']=T.Gd*T.g0
T=T.sort_values(['馬ID','日付','rid']); g=T.groupby(['馬ID','sf'])
for k in ('luckF','luckG'):
    T[k+'1']=g[k].shift(1).fillna(0); T[k+'3']=sum(g[k].shift(i).fillna(0) for i in (1,2,3))
L=allr.merge(T[['rid','馬番','luckF1','luckG1','luckF3','luckG3']],on=['rid','馬番']).sort_values(['日付','rid','馬番'])
print(L.rid.nunique())
for off in ('ai','m'):
    Q=L[L.groupby('rid')[off].transform(lambda v:v.notna().all())]; r1=fit(Q,[],off)
    for c in ('luckF1','luckG1','luckF3','luckG3'):
        q=fit(Q,[c],off); print(off,c,'z %.1f dLL %.5f'%(q[0][1]/q[1][1],(r1[2]-q[2])/q[3]),[round(fit(Q[Q['日付'].dt.year==y],[c],off)[0][1],2) for y in (2024,2025,2026)])
