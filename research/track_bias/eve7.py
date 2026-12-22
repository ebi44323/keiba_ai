src=open('eve5.py').read().split("for tf,tg in")[0]; exec(src)
L=allr.merge(sums(2,7),on='rid').sort_values(['日付','rid','馬番']).reset_index(drop=True); lam=20
L['F']=L.a/(L.b+lam); L['G']=L.c/(L.e+lam); L['XF']=L.F*L.pos; L['XG']=L.G*L.g0
q=fit(L,['XF','XG'],'ai'); print('係数',q[0],q[1])
u=L.drop_duplicates('rid'); print((u.F*q[0][1]).describe(percentiles=[.05,.15,.5,.85,.95])); print((u.G*q[0][2]).describe(percentiles=[.05,.15,.5,.85,.95]))
# 3着内率の較正と、偏りの強さ別の「内/外」「前/後」の実際
L['eG']=L.G*q[0][2]; L['side']=np.where(L.g0<-.25,'内',np.where(L.g0>.25,'外','中'))
L['b3']=(L['着順']<=3)*1; L['vote']=1/L['単勝']; L['ex']=L.ai
for lo,hi in ((-9,-.25),(-.25,-.1),(-.1,.1),(.1,.25),(.25,9)):
    x=L[(L.eG>lo)&(L.eG<=hi)]; g=x.groupby('side'); print(lo,hi,x.rid.nunique(),{k:(round(100*(v['着順']==1).mean(),1),round(100*v.ai.mean(),1),round(100*v.m.mean(),1),round((v['単勝']*100*(v['着順']==1)).mean()),round(v.fp.mean())) for k,v in g})
print({k:round(float(v),4) for k,v in bf.items()}); print({f'{a}{b}':round(float(v),4) for (a,b),v in bg.items()})
