# 逃げ・先行と予想した馬の「行けた／行けなかった」: 読めるか・勝率は・AIと市場は織り込んでいるか
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score as A
o=pd.read_pickle('oos.pkl').rename(columns=lambda c:c[2:] if c[:2]=='m_' else c);o['rid']=o.rid.astype(str);o=o.sort_values(['馬ID','日付'])
o['r']=o.c1-o.nn;o['bad']=((o.r>.35)).astype(float).where(o.c1.notna());g=o.groupby('馬ID')
o['hn']=g.cumcount();o['hb']=g.bad.transform(lambda x:x.shift().rolling(8,1).sum()).fillna(0);o['hs']=g.r.transform(lambda x:x.shift().rolling(8,2).std());o['hr']=g.r.transform(lambda x:x.shift().rolling(8,1).mean()).fillna(0)
o['b1']=g.bad.shift().fillna(0)
# 騎手の失敗率（前日まで）
o=o.sort_values('日付');q=o.groupby('騎手').bad;o['jb']=(q.cumsum()-o.bad.fillna(0)+20*.1)/(q.cumcount()+20)
d=pd.read_pickle('sc/d.pkl').merge(o[['rid','馬番','hn','hb','hs','hr','b1','jb']],on=['rid','馬番'],how='left')
d['pk']=d.groupby('rid').nn.rank(method='first');d['ak']=d.groupby('rid').c1.rank(method='min');d['win']=(d['着順']==1)*1.;d['h3']=(d['着順']<=3)*1.
def rep(n,m):
    x=d[m];print(f'{n:34s}{len(x):6d} 勝{x.win.mean()*100:5.1f} AI{x.ai.mean()*100:5.1f} 市場{x.mk.mean()*100:5.1f} 単回{(x["単勝"]*x.win).mean()*100:4.0f} 複回{x.fp.fillna(0).mean():4.0f}')
L=d.pk==1
for n,m in(('先頭予想の馬 全部',L),(' 1角先頭',L&(d.ak==1)),(' 1角2〜3番手',L&d.ak.between(2,3)),(' それより後ろ(〜半分)',L&(d.ak>3)&(d.c1<.5)),(' 後ろ半分（行けなかった）',L&(d.c1>=.5))):rep(n,m)
print('行けなかった率',(d[L].c1>=.5).mean().round(3));x=d[L&(d.hn>=2)]
print('行けない を読めるか AUC: 過去の失敗回数 %.3f / 位置のぶれ %.3f / 前走失敗 %.3f / 騎手 %.3f / 予想位置 %.3f'%tuple(A(x.c1>=.5,x[c].fillna(x[c].median())) for c in('hb','hs','b1','jb','nn')))
for n,m in(('先頭予想×過去8走で失敗0',L&(d.hb==0)&(d.hn>=3)),('先頭予想×失敗1',L&(d.hb==1)),('先頭予想×失敗2以上',L&(d.hb>=2)),('前4割予想×失敗0',(d.nn<.4)&(d.hb==0)&(d.hn>=3)),('前4割予想×失敗1',(d.nn<.4)&(d.hb==1)),('前4割予想×失敗2以上',(d.nn<.4)&(d.hb>=2))):
    rep(n,m);print('      実際に後ろ半分になった率 %.1f%%'%((d[m].c1>=.5).mean()*100))
# 先頭予想の馬に失敗ぐせがあるレースの、ほかの馬
r=d[L].set_index('rid');d['Lhb']=d.rid.map(r.hb);d['Lbad']=d.rid.map(r.c1>=.5)
for n,m in(('逃げ馬が危ないレースの2番手予想',(d.pk==2)&(d.Lhb>=1)),('    安全なレースの2番手予想',(d.pk==2)&(d.Lhb==0)),('  （答え）逃げ失敗時の2番手予想',(d.pk==2)&d.Lbad),('  （答え）逃げ成功時の2番手予想',(d.pk==2)&~d.Lbad),('  （答え）逃げ失敗時の後方予想',(d.nn>.6)&d.Lbad),('  （答え）逃げ成功時の後方予想',(d.nn>.6)&~d.Lbad)):rep(n,m)
d.to_pickle('sc/e.pkl')
