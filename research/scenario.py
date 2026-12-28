# 展開を複数想定: 位置が決まったときの勝率モデル → 位置を200通り引いて平均。半年を1つずつ外して学習・測定
import sys,numpy as np,pandas as pd,lightgbm as lgb
h=int(sys.argv[1]);d=pd.read_pickle('sc/e.pkl');
d=d.sort_values(['日付','rid','馬番']).reset_index(drop=True);d['c1']=d.c1.fillna(d.nn)
n=d.groupby('rid')['馬番'].transform('size').values;d['b']=np.log(d.ai);d['vc']=d['場'].astype('category').cat.codes
d['hs_']=d.hs.fillna(d.hs.median());B=['b','sf','距離','vc','頭数','crm','nn','wet','年齢','ag1']
def st(x):return np.flatnonzero(np.r_[True,x.rid.values[1:]!=x.rid.values[:-1]])
def feat(x,c):  # c: 1角の位置(値) → レース内の順位・前の頭数・前後との差・流れ
    s=st(x);z=np.repeat(np.arange(len(s)),np.diff(np.r_[s,len(x)]));N=np.diff(np.r_[s,len(x)])[z]
    o=np.lexsort((c,z));rk=np.empty(len(x));rk[o]=np.arange(len(x))-s[z[o]];p=rk/(N-1)
    f=x[B].copy();f['p']=p;f['dp']=p-x.nn.values;f['lead']=(rk==0)*1
    # 前に行きたい馬が実際に前へ行った数 / 力のある馬が前にいるか / 逃げた馬はもともとの逃げ馬か
    w=x.ai.values;f['spd']=np.add.reduceat((p<.3)*(x.nn.values<.35),s)[z];f['fa']=np.add.reduceat(w*(p<.3),s)[z];f['ln']=np.add.reduceat((rk==0)*x.nn.values,s)[z];f['la']=np.add.reduceat((rk==0)*w,s)[z]
    f['corr']=np.add.reduceat((p-.5)*(x.nn.values-.5),s)[z];return f.astype('float32')
def sm(z,s,l):
    z=z-np.repeat(np.maximum.reduceat(z,s),l);e=np.exp(z);return e/np.repeat(np.add.reduceat(e,s),l)
def fit(F,x,R=250,lr=.04):
    s=st(x);l=np.diff(np.r_[s,len(x)]);y=x.win.values;ini=x.b.values
    def ob(p,_):q=sm(p,s,l);return q-y,np.maximum(q*(1-q),1e-3)
    ds=lgb.Dataset(F,y,init_score=ini);return lgb.train(dict(objective=ob,learning_rate=lr,num_leaves=15,min_child_samples=300,feature_fraction=.6,bagging_fraction=.7,bagging_freq=1,lambda_l2=20,num_threads=1,verbosity=-1,seed=1),ds,R)
tr,te=d[d.half!=h].reset_index(drop=True),d[d.half==h].reset_index(drop=True);s=st(te);l=np.diff(np.r_[s,len(te)]);W=te.win.values==1
LL=lambda p:np.log(np.maximum(p[W],1e-9));b=te.b.values;rng=np.random.default_rng(h);res={}
res['AI']=LL(sm(b,s,l))
G=B+['hb','hs_','hr','hn','jb'];m0=fit(tr[G].astype('float32'),tr,120);res['直接（位置の予想と失敗ぐせを材料に）']=LL(sm(b+m0.predict(te[G].astype('float32')),s,l))
M=fit(feat(tr,tr.c1.values),tr);res['答え（実際の1角の位置）']=LL(sm(b+M.predict(feat(te,te.c1.values)),s,l));res['1通りだけ（予想どおりの隊列）']=LL(sm(b+M.predict(feat(te,te.nn.values)),s,l))
# 位置の散らばり: 予想位置×ぶれの大きさ(3段) の帯ごとの実際の外れから引く
qb=np.quantile(tr.nn,np.linspace(0,1,13)[1:-1]);hq=np.quantile(tr.hs_,[.33,.67]);key=lambda x:np.digitize(x.nn,qb)*3+np.digitize(x.hs_,hq)
kt,ke=key(tr),key(te);rs=(tr.c1-tr.nn).values;pool={k:rs[kt==k] for k in range(36)}
def draw():
    e=np.empty(len(te))
    for k in range(36):
        i=ke==k
        if i.any():e[i]=rng.choice(pool[k],i.sum())
    return te.nn.values+e
K=int(sys.argv[2]);P=np.zeros(len(te));P2=np.zeros(len(te));cp=np.zeros(len(te))
for k in range(K):
    p=sm(b+M.predict(feat(te,draw())),s,l);P+=p;P2+=p*p
P/=K;res[f'{K}通りの展開を平均']=LL(P)
te['P']=P;te['Psd']=np.sqrt(np.maximum(P2/K-P*P,0));te[['rid','馬番','P','Psd']].to_pickle(f'sc/p{h}.pkl')
# AI の勝率に混ぜる重みは後でまとめて
r=pd.DataFrame(res);r['Y']=te['日付'][W].dt.year.values;r.to_pickle(f'sc/r{h}.pkl');print(h,{k:round(-v.mean(),4) for k,v in res.items()},flush=True)
