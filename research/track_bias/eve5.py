import sys
src=open('eve4.py').read().split("mode=sys.argv[1]")[0]; exec(src)
# 全履歴で偏りの和を作る（2023年末ぶんも前の開催として使えるように t2 と合わせる）
f2=pd.concat([t2.assign(R=t2.rid.str[-2:].astype(int))[['日付','場','sf','R','rid','c0','g0','ry']],f[['日付','場','sf','R','rid','c0','g0','ry']]])
r=f2.assign(af=f2.c0*f2.ry,bf=f2.c0**2,ag=f2.g0*f2.ry,bg=f2.g0**2).groupby(['日付','場','sf','R','rid'])[['af','bf','ag','bg']].sum().reset_index()
mode=sys.argv[1]
def sums(tf,tg):
    out=[]
    for (v,s),x in r.groupby(['場','sf']):
        D=x['日付'].values.astype('datetime64[D]').astype(int); Rr=x.R.values; A=x[['af','bf','ag','bg']].values.copy()
        A[:,0]-=bf[s]*A[:,1]; A[:,2]-=bg.get((v,s),0)*A[:,3]
        for i in np.flatnonzero(D>=np.datetime64('2024-01-01').astype(int)):
            j0=np.searchsorted(D,D[i]-150); q=slice(j0,np.searchsorted(D,D[i]+1)); dd=D[i]-D[q]
            use=(dd>0)|((dd==0)&((Rr[q]<=7) if mode=='eve' else (Rr[q]<=Rr[i]-2) if mode=='pre' else np.zeros(len(dd),bool)))
            wf=use*np.exp(-dd/tf); wg=use*np.exp(-dd/tg); a=A[q]
            out.append([x.rid.values[i],use.sum(),(wf*a[:,0]).sum(),(wf*a[:,1]).sum(),(wg*a[:,2]).sum(),(wg*a[:,3]).sum()])
    return pd.DataFrame(out,columns=['rid','n','a','b','c','e'])
for tf,tg in ((2,2),(2,7),(7,7),(7,20),(7,60),(20,20),(20,60)):
    L=allr.merge(sums(tf,tg),on='rid')
    if mode=='eve': L=L[L.R>=9]
    L=L.sort_values(['日付','rid','馬番']).reset_index(drop=True); lam=20
    L['XF']=L.a/(L.b+lam)*L.pos; L['XG']=L.c/(L.e+lam)*L.g0
    r1=fit(L,[],'ai'); q=fit(L,['XF','XG'],'ai'); L['p2']=np.nan
    for a,b in zip(CUTS[:-1],CUTS[1:]):
        tr=L[L['日付']<a]; te=(L['日付']>=a)&(L['日付']<b); c=fit(tr,['XF','XG'],'ai')[0]
        e=np.exp(np.log(L.loc[te,'ai'].clip(1e-6))+L.loc[te,['XF','XG']].values@c[1:]); L.loc[te,'p2']=e/e.groupby(L.loc[te,'rid']).transform('sum')
    Q=L[L.p2.notna()]; w=Q[Q['着順']==1]; dl=np.log(w.p2)-np.log(w.ai)
    ch=(Q.groupby('rid').p2.idxmax()!=Q.groupby('rid').ai.idxmax()); C=Q[Q.rid.isin(ch[ch].index)]
    qm=fit(L[L.groupby('rid').m.transform(lambda v:v.notna().all())],['XF','XG'],'m')
    print(mode,tf,tg,'R',Q.rid.nunique(),'dLL %.5f 係数'%((r1[2]-q[2])/q[3]),np.round(q[0],2),'z',np.round(q[0][1:]/q[1][1:],1),'市場の上z',np.round(qm[0][1:]/qm[1][1:],1),'WF %.5f'%dl.mean(),dl.groupby(w['日付'].dt.year).mean().round(4).to_dict(),'◎',np.round(rep(Q,'ai'),1),np.round(rep(Q,'p2'),1),int(ch.sum()),np.round(rep(C,'ai'),0),np.round(rep(C,'p2'),0),flush=True)
