import sys
src=open('eve3.py').read().split("for mode in ('eve'")[0]; exec(src)
# 基準は2024年より前だけで決める（先の情報を使わない）
r0=f[f['日付']<'2024-01-01'] if (f['日付']<'2024-01-01').any() else None
t2=pd.read_pickle('tab.pkl'); t2=t2[(t2['日付']<'2024-01-01')&(t2.sf<2)&t2.RTp.notna()]
t2['ry']=(t2.RTp-t2.RT).clip(-1.5,1.5); t2['ry']-=t2.groupby('rid').ry.transform('mean'); t2['g0']=(t2['馬番']-1)/(t2['頭数']-1)-.5; t2['c0']=t2.c1-.5
bf={s:(x.c0*x.ry).sum()/(x.c0**2).sum() for s,x in t2.groupby('sf')}
bg={k:(x.g0*x.ry).sum()/((x.g0**2).sum()+20) for k,x in t2.groupby(['場','sf'])}
print('基準 前',bf); print({k:round(v,3) for k,v in bg.items()})
def sums(mode,wp):
    out=[]
    for (v,s),x in r.groupby(['場','sf']):
        D=x['日付'].values; Rr=x.R.values; A=x[['af','bf','ag','bg']].values
        for i in range(len(x)):
            same=(D==D[i])&((Rr<=7) if mode=='eve' else (Rr<=Rr[i]-2) if mode=='pre' else False)
            prev=(D<D[i])&(D>=D[i]-np.timedelta64(2,'D')); S=A[same].sum(0)+wp*A[prev].sum(0)
            out.append([x.rid.values[i],same.sum()+prev.sum(),S[0]-bf[s]*S[1],S[1],S[2]-bg.get((v,s),0)*S[3],S[3]])
    return pd.DataFrame(out,columns=['rid','n','a','b','c','e'])
mode=sys.argv[1]
for wp in (.5,1):
    T=sums(mode,wp); L0=allr.merge(T,on='rid'); 
    if mode=='eve': L0=L0[L0.R>=9]
    L0=L0[L0.n>=1].sort_values(['日付','rid','馬番']).reset_index(drop=True); L0.to_pickle(f'S_{mode}_{wp}.pkl')
    for lam in (3,8,20,50):
        L=L0.copy(); L['XF']=L.a/(L.b+lam)*L.pos; L['XG']=L.c/(L.e+lam)*L.g0
        r1=fit(L,[],'ai'); q=fit(L,['XF','XG'],'ai'); 
        L['p2']=np.nan
        for a,b in zip(CUTS[:-1],CUTS[1:]):
            tr=L[L['日付']<a]; te=(L['日付']>=a)&(L['日付']<b); c=fit(tr,['XF','XG'],'ai')[0]
            e=np.exp(np.log(L.loc[te,'ai'].clip(1e-6))+L.loc[te,['XF','XG']].values@c[1:]); L.loc[te,'p2']=e/e.groupby(L.loc[te,'rid']).transform('sum')
        Q=L[L.p2.notna()]; w=Q[Q['着順']==1]; dl=np.log(w.p2)-np.log(w.ai)
        ch=(Q.groupby('rid').p2.idxmax()!=Q.groupby('rid').ai.idxmax()); C=Q[Q.rid.isin(ch[ch].index)]
        print(mode,wp,lam,'全体 dLL %.5f 係数'%((r1[2]-q[2])/q[3]),np.round(q[0],2),'z',np.round(q[0][1:]/q[1][1:],1),'WF %.5f'%dl.mean(),dl.groupby(w['日付'].dt.year).mean().round(4).to_dict(),'◎',np.round(rep(Q,'ai'),1),np.round(rep(Q,'p2'),1),int(ch.sum()),np.round(rep(C,'ai'),0),np.round(rep(C,'p2'),0),flush=True)
