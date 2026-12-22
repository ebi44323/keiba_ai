src=open('eve1.py').read().split("CUT=7")[0]; exec(src)
exec("def fit"+open('eve1.py').read().split("def fit")[1].split("ok=late")[0])
B0=pd.read_pickle('biasB.pkl')
f=d[(d.sf<2)&d.ry.notna()].copy(); f['c0']=f['c1']-.5
r=f.assign(af=f.c0*f.ry,bf=f.c0**2,ag=f.g0*f.ry,bg=f.g0**2).groupby(['日付','場','sf','R','rid'])[['af','bf','ag','bg']].sum().reset_index()
bf={s:x.af.sum()/x.bf.sum() for s,x in r.groupby('sf')}; bgv={k:x.ag.sum()/(x.bg.sum()+20) for k,x in r.groupby(['場','sf'])}
def table(mode):
    out=[]
    for (v,s),x in r.groupby(['場','sf']):
        D=x['日付'].values; Rr=x.R.values; A=x[['af','bf','ag','bg']].values
        for i in range(len(x)):
            if mode=='eve': same=(D==D[i])&(Rr<=7)          # 14:30時点でそろっている分
            elif mode=='pre': same=(D==D[i])&(Rr<=Rr[i]-2)   # 直前予想
            else: same=np.zeros(len(D),bool)                 # 朝刊(前日だけ)
            prev=(D<D[i])&(D>=D[i]-np.timedelta64(2,'D'))
            S=A[same].sum(0)+.7*A[prev].sum(0)
            out.append([x.rid.values[i],same.sum(),prev.sum(),(S[0]-bf[s]*S[1])/(S[1]+3),(S[2]-bgv[(v,s)]*S[3])/(S[3]+3)])
    return pd.DataFrame(out,columns=['rid','ns','np','F','G'])
allr=d[d.ai.notna()&(d.sf<2)]
ok=allr.groupby('rid')['着順'].transform(lambda s:(s==1).sum())==1; allr=allr[ok]
CUTS=pd.to_datetime(['2024-07-01','2025-01-01','2025-07-01','2026-01-01','2026-07-01','2027-01-01'])
def rep(Q,p):
    i=Q.groupby('rid')[p].idxmax(); w=Q.loc[i]; return 100*(w['着順']==1).mean(),100*(w['着順']<=3).mean(),(w['単勝']*100*(w['着順']==1)).mean(),w.fp.mean()
for mode in ('eve','pre','morn'):
    T=table(mode); L=allr.merge(T,on='rid')
    if mode=='eve': L=L[L.R>=9]
    L=L[(L.ns+L.np)>=1].sort_values(['日付','rid','馬番']).reset_index(drop=True)
    L['XF']=L.F*L.pos; L['XG']=L.G*L.g0
    L['p2']=np.nan
    for a,b in zip(CUTS[:-1],CUTS[1:]):
        tr=L[L['日付']<a]; te=(L['日付']>=a)&(L['日付']<b)
        q=fit(tr,['XF','XG'],'ai')[0]; z=np.log(L.loc[te,'ai'].clip(1e-6))+L.loc[te,['XF','XG']].values@q[1:]
        e=np.exp(z); L.loc[te,'p2']=e/e.groupby(L.loc[te,'rid']).transform('sum')
    Q=L[L.p2.notna()]; w=Q[Q['着順']==1]
    dl=np.log(w.p2)-np.log(w.ai); rng=np.random.default_rng(0); bs=[dl.sample(frac=1,replace=True,random_state=int(k)).mean() for k in range(500)]
    ch=(Q.groupby('rid').p2.idxmax()!=Q.groupby('rid').ai.idxmax()); 
    print(mode,'R',Q.rid.nunique(),'係数',np.round(q,3),'LL改善 %.5f [%.5f %.5f]'%(dl.mean(),*np.percentile(bs,[2.5,97.5])),'年',dl.groupby(w['日付'].dt.year).mean().round(5).to_dict())
    print('  元',np.round(rep(Q,'ai'),1),'新',np.round(rep(Q,'p2'),1),'◎入替',ch.sum())
    C=Q[Q.rid.isin(ch[ch].index)]; print('  入替R: 旧',np.round(rep(C,'ai'),1),'新',np.round(rep(C,'p2'),1),'勝率の動き 中央値%.3f 95%%点%.3f'%((Q.p2-Q.ai).abs().median(),(Q.p2-Q.ai).abs().quantile(.95)))
    L.to_pickle(f'L_{mode}.pkl')
