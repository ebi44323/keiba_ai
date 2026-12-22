import sys; sys.path.insert(0,'.'); import numpy as np,pandas as pd
from src import nankan_power as NP
S='data/'
hist=pd.read_csv(S+'nankan_hist.csv.gz',dtype={c:str for c in('rid','馬ID','騎手','調教師','騎手ID')}); h=NP.prep(hist); H=NP.hidden_trouble(h); print(H['種類'].value_counts().to_dict()); print(H.sample(6,random_state=2)[['種類','メモ']].values.tolist())
d=pd.read_pickle(S+'d_N.pkl'); d['rid']=d.rid.astype(str); d['n']=d.groupby('rid')['馬番'].transform('size'); d['rk']=d.groupby('rid').ai.rank(ascending=False,method='first'); d['pop']=d.groupby('rid').mk.rank(ascending=False,method='first')
b=pd.qcut(d['単勝'],40,duplicates='drop').cat.codes; f=pd.cut(d.n,[0,10,14,18]).cat.codes
for c in('tan','fk'): d['e'+c]=d.groupby([b,f])[c].transform('mean')
h=h.sort_values(['馬ID','日付','rid'],kind='stable'); g=h.groupby('馬ID'); h['prid']=g.rid.shift(1); h['pd']=g['日付'].shift(1); h['pf']=g['着順'].shift(1); h['ph']=g['頭数'].shift(1); h['gap']=(h['日付']-h.pd).dt.days; h['馬番']=h['馬番'].astype(int)
p=h[['rid','馬番','馬ID','prid','gap','pf','ph','距離']].merge(H.rename(columns={'rid':'prid'})[['prid','馬ID','種類']],on=['prid','馬ID'],how='left')
d=d.merge(p[['rid','馬番','prid','gap','pf','ph','種類']],on=['rid','馬番'],how='left'); d['種類']=d['種類'].fillna(''); d['Y']=d.rid.str[:4]; rg=np.random.default_rng(0); days=d.rid.str[:4].add(d.rid.str[6:10]).nunique()
def one(x):
    if len(x)<60: return f'{len(x):>5}頭 -'
    q=x.groupby('rid')[['fk','efk']].sum().assign(k=x.groupby('rid').size()).values; W=np.array([q[rg.integers(0,len(q),len(q))].sum(0) for _ in range(500)]); D=(W[:,0]-W[:,1])/W[:,2]
    yy=(x.groupby('Y').fk.mean()-x.groupby('Y').efk.mean()).round(0).astype(int).tolist(); return f'{len(x):>5}頭 複{x.fk.mean():.0f}/{x.efk.mean():.0f}(上{100*(D>0).mean():.0f}% {yy}) 単{x.tan.mean():.0f}/{x.etan.mean():.0f}'
def sh(l,m): print(f'{l:<12} 1日{m.sum()/days:.1f} | 全 {one(d[m])} | AI1-3 {one(d[m&(d.rk<=3)])} | AI4-5 {one(d[m&d.rk.between(4,5)])} | AI6- {one(d[m&(d.rk>=6)])}')
K=d['種類'].str.split('・'); has=lambda *k: K.map(lambda z:any(a in z for a in k))
U=d['種類']!=''
R=U&(d.gap<=120); sh('採用: 全体',R); sh('採用: AI4番手以下',R&(d.rk>3)); 
for k in('展開','馬場','位置取り'): sh(k+' AI4-',has(k)&R&(d.rk>3))
sh('10-12R AI4-',R&(d.rk>3)&d.rid.str[10:].isin(['10','11','12'])); sh('6番人気以下 AI4-',R&(d.rk>3)&(d['pop']>=6))
