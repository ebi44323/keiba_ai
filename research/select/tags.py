import sys; sys.path.insert(0,'/home/user/keiba_ai'); import numpy as np,pandas as pd
S='/tmp/claude-0/s/371934634539/scratchpad/'; r=sys.argv[1]; d=pd.read_pickle(f'd_{r}.pkl'); d['n']=d.groupby('rid')['馬番'].transform('size'); d['rk']=d.groupby('rid').ai.rank(ascending=False,method='first'); d['pop']=d.groupby('rid').mk.rank(ascending=False,method='first')
b=pd.qcut(d['単勝'],40,duplicates='drop').cat.codes; f=pd.cut(d.n,[0,10,14,18]).cat.codes
for c in('tan','fk'): d['e'+c]=d.groupby([b,f])[c].transform('mean')
t=pd.read_pickle(S+({'J':'w3/tab3.pkl','N':'nk4/tab.pkl','B':'bn/tab.pkl'}[r])); t['rid']=t.rid.astype(str); t['馬番']=t['馬番'].astype(int); t['日付']=pd.to_datetime(t['日付'])
if r=='N':
    h=pd.read_csv(S+'lsout/nankan_hist.csv.gz',usecols=['rid','pace'],dtype={'rid':str}).drop_duplicates('rid').set_index('rid').pace; t['pace']=t.rid.map(h); q=t.drop_duplicates('rid')[['rid','場','距離','pace']]; q['z']=(q.pace-q.groupby(['場','距離']).pace.transform('mean'))/q.groupby(['場','距離']).pace.transform('std'); z=q.set_index('rid').z; print('pace有',z.notna().mean(), '勝ち馬の1角位置との相関', np.corrcoef(*t[(t['着順']==1)&t.rid.map(z).notna()&t.c1.notna()].assign(z=lambda x:x.rid.map(z))[['z','c1']].values.T)[0,1]); t['pz']=-t.rid.map(z)
keep=['rid','馬番','馬ID','日付','着順','差','頭数','sf','場','距離','馬場','体重','騎手','調教師','斤量','性','年齢','父','c1','c4','pz','hit','late','sick','aff']+(['所属'] if r=='N' else [])
t=t[keep].sort_values(['馬ID','日付','rid'],kind='stable'); t['fin']=(t['着順']-1)/(t['頭数']-1).clip(lower=1); g=t.groupby('馬ID')
for c in['着順','差','頭数','sf','場','日付','体重','騎手','調教師','c1','c4','pz','fin','hit','late','sick']: t['p_'+c]=g[c].shift(1)
t['p2_差']=g['差'].shift(2); t['p2_日付']=g['日付'].shift(2); t['hab']=g['c1'].transform(lambda x:x.shift(2).rolling(4,min_periods=2).mean()) if r!='B' else np.nan
t['dk']=t['斤量']-t.groupby('rid')['斤量'].transform('mean'); t['mixed']=t.groupby('rid')['性'].transform(lambda x:(x!=1).any())
# 当日の馬場の偏り（前残りの傾き・本番と同じ作り方）
v=t.dropna(subset=['c4','fin']); v=v[v.sf!=2] if r=='J' else v; q=v.assign(a=v.c4-v.groupby('rid').c4.transform('mean'),y=v.fin-v.groupby('rid').fin.transform('mean')); q['ay']=q.a*q.y; q['aa']=q.a**2; R=q.groupby('rid').agg(ay=('ay','sum'),aa=('aa','sum'),場=('場','first'),sf=('sf','first'),距離=('距離','first'),日付=('日付','first'),pz=('pz','first')); R['fa']=R.ay/R.aa.replace(0,np.nan); R['res']=R.fa-R.groupby(['場','sf','距離']).fa.transform('mean'); ok=R.res.notna()&R.pz.notna()
if ok.sum()>500:
    B=np.polyfit(R.pz[ok],R.res[ok],1); R['res']-=np.polyval(B,R.pz.fillna(0)); print('馬場の傾き×ペースの係数',B)
G=R.groupby(['日付','場','sf']).res; cnt=G.transform('count')-1; R['day']=((G.transform('sum')-R.res)/cnt.replace(0,np.nan)).where(cnt>=4); t['p_rid']=g['rid'].shift(1); t['p_day']=t.p_rid.map(R.day)
d=d.merge(t.drop(columns=['日付','着順','頭数']),on=['rid','馬番'],how='left'); d['日付']=pd.to_datetime(d['日付']); d['gap']=(d['日付']-d.p_日付).dt.days; rg=np.random.default_rng(0)
def one(x):
    if len(x)<60: return f'{len(x):>5}頭 -'
    q=x.groupby('rid')[['fk','efk']].sum().assign(k=x.groupby('rid').size()).values; W=np.array([q[rg.integers(0,len(q),len(q))].sum(0) for _ in range(500)]); D=(W[:,0]-W[:,1])/W[:,2]; yy=(x.groupby('Y').fk.mean()-x.groupby('Y').efk.mean()).round(0).astype(int).tolist()
    return f'{len(x):>5}頭 複{x.fk.mean():.0f}/{x.efk.mean():.0f}({x.fk.mean()-x.efk.mean():+.0f} 上{100*(D>0).mean():.0f}% {yy}) 単{x.tan.mean():.0f}/{x.etan.mean():.0f}'
days=d['日付'].nunique()
def sh(l,m):
    m=pd.Series(m,index=d.index).fillna(False).astype(bool); print(f'{l:<22} 1日{m.sum()/days:.1f} | 全 {one(d[m])} | AI1-3 {one(d[m&(d.rk<=3)])} | AI4-5 {one(d[m&d.rk.between(4,5)])} | AI6- {one(d[m&(d.rk>=6)])}')
P=d.p_着順; N=d.p_頭数; T3=d.rk<=3; mare=d['性']==1; bad=(P>=6)&(P>=np.ceil(N/2)); print('=====',r,'日数',days,'性',d['性'].value_counts().to_dict())
sh('巻返(6着以下・後ろ半分)',bad); sh('巻返 半年以内',bad&(d.gap<=180)); sh('6着以下',P>=6); sh('前走負け×2-3人気',(P>=7)&d['pop'].between(2,3)); sh('前走1着×2-8人気',(P==1)&d['pop'].between(2,8))
if r!='B':
    a1=(d.p_c1<=.25)&(d.p_pz>=1)&(d.p_fin*0+P/N>=.5); a1s=(d.p_c1<=.15)&(d.p_pz>=1.5)&(P/N>=.5); a2=d.p_day.between(-.3,-.1)&(d.p_c4<=.3)&(d.p_fin>=.4)&~a1; a3=(P>=10)&(d.p_差<=1.0); a4=(d.hab<=.3)&(d.p_c1>=.75)&(d.p_fin>=.5)&(N>=8)&(d.gap<=120)
    if r=='J': a3=a3&(d.sf==0); a4=a4&(d.sf==0)
    U=a1|a2|a3|a4; sh('展開負け',a1); sh('展開負け強',a1s); sh('馬場負け',a2); sh('着順ほど負けてない',a3); sh('位置取り負け',a4); sh('見えない不利(どれか)',U); sh('  展開・馬場・位置',a1|a2|a4); sh('楽逃げ好走',(d.p_c1<=.15)&(d.p_pz<=-1.5)&(P/N<.3)); sh('展開負け(半分以下でない全先行速い)',(d.p_c1<=.25)&(d.p_pz>=1))
if r=='J':
    sh('被害',d.p_hit==1); sh('疾病',d.p_sick==1); sh('軽量',d.dk<=-2); w3=d['場'].isin(['京都','阪神','中京']); c5=(d.rk<=5)|(d['pop']<=5); sh('西遠征',(d['aff']==0)&w3&c5); sh('西遠征(aff=1)',(d['aff']==1)&w3&c5); sh('滞在人気',d['場'].isin(['札幌','函館','小倉'])&(d.p_場==d['場'])&(d.gap<=60)&(d['pop']<=6)); sh('冬の牝馬',d['日付'].dt.month.isin([12,1,2])&d.mixed&mare&(d['年齢']>=3)&(d['pop']<=5)); sh('半年休み人気',(d.gap>=180)&(d['pop']<=6)); sh('転厩休み明け',(d.gap>=90)&(d.p_調教師!=d['調教師'])&(d['pop']>=9))
    pp=pd.read_pickle(S+'w3/tab3.pkl')
    fx=pd.read_pickle(S+'fz2.pkl')[['rid','馬番','人気']]; fx['rid']=fx.rid.astype(str); fx=fx.dropna().drop_duplicates(['rid','馬番']); fx['馬番']=fx['馬番'].astype(int); z=t[['rid','馬番','馬ID','日付']].merge(fx,on=['rid','馬番'],how='left').sort_values(['馬ID','日付','rid'],kind='stable'); z['pn']=z.groupby('馬ID')['人気'].shift(1); d['pn']=d[['rid','馬番']].merge(z[['rid','馬番','pn']],on=['rid','馬番'],how='left')['pn'].values; sh('前走1人気負け',(d.pn==1)&(P>=4)&d['pop'].between(2,6))
if r=='N':
    dw=d['体重']-d.p_体重; sh('体重+6〜11',dw.between(6,11)); sh('連闘',d.gap.between(1,10)); sh('叩き2',(d.gap<63)&((d.p_日付-d.p2_日付).dt.days>=63)); sh('前走逃げて1-2着',(d.p_c1*N<=1.01)&(P<=2)); sh('前走大差負け',((d.p_差>=4)|((d.p_差>=3)&(d.p2_差<=1)))&(d.gap<=120)); sh('牝馬の人気馬',d.mixed&mare&(d['年齢']>=3)&(d['pop']<=5)); own=d['所属'].map({'浦和':42,'船橋':43,'大井':44,'川崎':45}); sh('浦和へ遠征',(d['場'].astype(float)==42)&own.notna()&(own!=42)); sh('船橋短距離外枠',(d['場'].astype(float)==43)&d['距離'].isin([1000,1200])&(d['馬番']/d.n>.75)); sh('7歳以上',d['年齢']>=7)
    from src.nankan import sire_dirt_rate as sd; q=d['父'].map({x:sd(x) for x in d['父'].dropna().unique()}); sh('ダート血統',q>=.7); sh('芝血統',q<.5)
