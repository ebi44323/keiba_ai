import sys; sys.path.insert(0,'.'); import numpy as np,pandas as pd; from scipy.optimize import minimize; from src import jra_ai as J
S='data/'
def norm(c):
    return '-'.join(str(int(x)) for x in str(c).replace('－','-').replace('→','-').replace(' ','-').split('-') if x.strip().isdigit())
def pay(p,src):
    p=p.copy(); p.columns=['rid','k','c','pay']; p['rid']=p.rid.astype(str); return p
P={}
a=pd.read_csv('payouts.csv',dtype=str); b=pd.read_csv('/home/user/keiba_ai/payouts_exotic.csv',dtype=str); P['J']=pd.concat([pay(a,0),pay(b,0)])
P['N']=pay(pd.read_pickle(S+'nar_all/nar_pay.pkl'),0); P['B']=pay(pd.read_pickle(S+'ban/nar_pay.pkl'),0)
o={}
v=pd.read_pickle(S+'w3/oos_v3.pkl'); v['rid']=v.rid.astype(str); o['J']=v[['rid','馬番','日付','着順','ai','単勝','cls']]
for r,d,f in(('N','nk4','nar_all/nar_rows.pkl'),('B','bn','ban/nar_rows.pkl')):
    x=pd.concat([pd.read_pickle(S+f'{d}/out/oos_all_{y}_3.pkl') for y in(2024,2025,2026)]); q=pd.read_pickle(S+f)[['rid','馬番','単勝','R']]; q['馬番']=q['馬番'].astype(float); x['馬番']=x['馬番'].astype(float); x=x.drop(columns=[c for c in('単勝',) if c in x]).merge(q,on=['rid','馬番'],how='left'); o[r]=x[['rid','馬番','日付','着順','ai','単勝','R']]
for r in o:
    d=o[r].copy(); d['馬番']=d['馬番'].astype(int); ok=d.groupby('rid')['単勝'].transform(lambda s:s.notna().all())&(d.groupby('rid')['着順'].transform(lambda s:(s==1).sum())==1); print(r,d.rid.nunique(),ok.groupby(d.rid).first().mean().round(3)); d=d[ok]
    p=P[r]; p['c']=p.c.map(norm); p['pay']=pd.to_numeric(p.pay.astype(str).str.replace(',',''),errors='coerce'); print(p.k.value_counts().to_dict())
    p=p[p.rid.isin(set(d.rid))]
    for k,n in(('単勝','tan'),('複勝','fk')): 
        m=p[p.k==k].drop_duplicates(['rid','c']).copy(); m['馬番']=m.c.astype(int); d=d.merge(m[['rid','馬番','pay']].rename(columns={'pay':n}),on=['rid','馬番'],how='left')
    has=d.groupby('rid').tan.transform('count')>0; print(r,'払戻あり',has.groupby(d.rid).first().mean().round(3)); d=d[has]; d[['tan','fk']]=d[['tan','fk']].fillna(0)
    d['ai']/=d.groupby('rid').ai.transform('sum'); q=1/d['単勝'].clip(lower=1.0); d['mk']=q/q.groupby(d.rid).transform('sum'); d['Y']=pd.to_datetime(d['日付']).dt.year; d['ym']=pd.to_datetime(d['日付']).dt.strftime('%Y%m'); d=d.sort_values(['日付','rid','馬番'],kind='stable').reset_index(drop=True)
    d['bl']=np.nan
    for Y in(2024,2025,2026):
        t=d[d.Y!=Y]; s,n=J.groups(t.rid); w=(t['着順']==1).values; A,B=np.log(t.mk.values),np.log(t.ai.values); f=lambda b:-np.log(J.race_softmax(b[0]*A+b[1]*B,s,n)[w]).mean(); m=minimize(f,[1,.1],method='Nelder-Mead'); e=d.Y==Y; s2,n2=J.groups(d.rid[e]); z=m.x[0]*np.log(d.mk[e].values)+m.x[1]*np.log(d.ai[e].values); d.loc[e,'bl']=J.race_softmax(z,s2,n2)
        W=e&(d['着順']==1); print(r,Y,'重み',m.x.round(3),'LL AI %.4f 市場 %.4f 混ぜ %.4f'%tuple(-np.log(d.loc[W,c]).mean() for c in('ai','mk','bl')))
    d.to_pickle(f'd_{r}.pkl'); p[p.k.isin(['馬連','ワイド','三連複','三連単','馬単','３連複','３連単'])].to_pickle(f'p_{r}.pkl')
