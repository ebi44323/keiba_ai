import sys; sys.path.insert(0,'.'); import re
s=open('research/select/tags.py').read(); sys.argv=['x','J']; i=s.index("if r=='J':\n    sh('被害'"); import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(s[:s.index("P=d.p_着順; N=")])
P=d.p_着順; f=pd.read_pickle(S+'feat.pkl')[['レースID','馬番','単勝','着順','日付','調教師','騎手ID','前走騎手ID','馬ID']]
t0=pd.read_pickle(S+'w3/tab3.pkl')[['rid','馬番','馬ID','日付','sf','年齢','騎手','調教師','頭数','着順']]; t0['rid']=t0.rid.astype(str); t0['馬番']=t0['馬番'].astype(int); f['rid']=f['レースID'].astype(str).str.replace('.0',''); f['馬番']=f['馬番'].astype(int); t0=t0.merge(f[['rid','馬番','単勝']].drop_duplicates(['rid','馬番']),on=['rid','馬番'],how='left'); t0['日付']=pd.to_datetime(t0['日付']); t0=t0[(t0.sf!=2)&t0['単勝'].notna()&t0['着順'].notna()].sort_values(['馬ID','日付','rid'],kind='stable')
g=t0.groupby('馬ID'); t0['pj']=g['騎手'].shift(1); t0['ps']=g['sf'].shift(1); t0['y']=(t0['着順']<=3)*1.; t0['e']=t0['y']-t0.groupby([pd.qcut(t0['単勝'],40,duplicates='drop').cat.codes,pd.cut(t0['頭数'],[0,10,14,18]).cat.codes])['y'].transform('mean')
C={'乗り替わり':t0.pj.notna()&(t0.pj!=t0['騎手']),'ダート':t0.sf==1,'5歳以上':t0['年齢']>=5,'芝→ダ':(t0.sf==1)&(t0.ps==0),'2歳':t0['年齢']==2}
nk=d['pop']; allbad=pd.Series(False,index=d.index)
for k,m in C.items():
    x=t0[m]; bad=pd.Series(False,index=d.index); good=bad.copy(); inc=d[['rid','馬番']].merge(x[['rid','馬番']].assign(i=1),on=['rid','馬番'],how='left').i.notna().values
    for Y in(2024,2025,2026):
        q=x[x['日付'].dt.year<Y].groupby('調教師').e.agg(['sum','size']); q=q[q['size']>=(30 if k in('芝→ダ','2歳') else 60)]; z=q['sum']/(q['size']+50); lo,hi=z.quantile([.2,.8]); yy=(d['日付'].dt.year==Y).values
        bad|=yy&d['調教師'].isin(z[z<=lo].index); good|=yy&d['調教師'].isin(z[z>=hi].index)
    lim=(nk>=4) if k!='5歳以上' else True
    if k!='2歳': bad=bad&inc&lim; allbad|=bad; sh('苦手 '+k,bad)
    if k=='芝→ダ': sh('得意 '+k,good&inc&(nk<=6))
    if k=='2歳': sh('得意 '+k,good&inc&(nk>=4))
sh('苦手 どれか',allbad)
