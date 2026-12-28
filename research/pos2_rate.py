# 1角の位置の「前に行く力」: 馬・騎手・厩舎・父・枠を同時に、相手関係込みで日ごとに更新
import numpy as np,pandas as pd
def rate(t,kh=.9,kj=.06,kt=.04,ks=.03,kc=.05,n0=1.2,kmin=.22,cj=1.5,ct=1.5,cs=1.5,cc=1.5,gap=0.):
    """t: 日付順の平地の表。返り値: 各行の前日までの EH EJ ET ES EC と 見込み位置 ex、残差 er"""
    n=len(t);jid,_=pd.factorize(t['騎手']);tid,_=pd.factorize(t['調教師']);hid,_=pd.factorize(t['馬ID'])
    sid,_=pd.factorize(t['父'].astype(str)+t.sf.astype(str))
    pinb=np.minimum((t['馬番']-1)/(t['頭数']-1).clip(lower=1)*4,3.999).astype(int)
    cid,_=pd.factorize(t['場'].astype(str)+'_'+t.sf.astype(str)+'_'+t['距離'].astype(str)+'_'+pinb.astype(str))
    H=np.zeros(hid.max()+1);NH=np.zeros(len(H));J=np.zeros(jid.max()+1);T=np.zeros(tid.max()+1);SI=np.zeros(sid.max()+1);C=np.zeros(cid.max()+1)
    NJ=np.zeros(len(J));NT=np.zeros(len(T));NS=np.zeros(len(SI));NC=np.zeros(len(C))
    o=np.zeros((n,8));y=t.c1.values.astype(float);day=t['日付'].values
    rr=pd.factorize(t.rid)[0];st=np.r_[0,np.flatnonzero(np.diff(rr))+1,n]
    ds=day[st[:-1]];db=np.r_[0,np.flatnonzero(ds[1:]!=ds[:-1])+1,len(ds)]
    for a,b in zip(db[:-1],db[1:]):
        L=[]
        for r in range(a,b):
            s=slice(st[r],st[r+1]);h,j,tr,si,c=hid[s],jid[s],tid[s],sid[s],cid[s]
            new=NH[h]==0
            base=np.where(new,SI[si],H[h])
            z=base+J[j]+T[tr]+C[c]
            m=len(z)
            if m<2:continue
            P=1/(1+np.exp(z[:,None]-z[None,:]));ex=(P.sum(1)-.5)/(m-1)
            o[s]=np.c_[base,J[j],T[tr],SI[si],C[c],ex,NH[h],y[s]-ex]
            ok=~np.isnan(y[s]);d=np.where(ok,ex-y[s],0.)
            L.append((h,j,tr,si,c,d,base,ok))
        for h,j,tr,si,c,d,base,ok in L:
            k=np.maximum(kh*2.5/(NH[h]+n0),kmin*2.5)
            H[h]=base+k*d;NH[h]+=ok
            np.add.at(NJ,j,1);np.add.at(J,j,np.maximum(kj,cj/(NJ[j]+25))*d)
            np.add.at(NT,tr,1);np.add.at(T,tr,np.maximum(kt,ct/(NT[tr]+30))*d)
            np.add.at(NS,si,1);np.add.at(SI,si,np.maximum(ks,cs/(NS[si]+30))*d)
            np.add.at(NC,c,1);np.add.at(C,c,np.maximum(kc,cc/(NC[c]+30))*d)
    return pd.DataFrame(o,columns=['EH','EJ','ET','ES','EC','ex','EN','er'],index=t.index)
if __name__=='__main__':
    import sys,time,itertools
    t=pd.read_pickle('../w3/tab3.pkl');t=t[t.sf<2].sort_values(['日付','rid','馬番']).reset_index(drop=True);t.to_pickle('t.pkl')
    v=(t['日付']>='2023-01-01')&(t['日付']<'2024-01-01')&t.c1.notna()
    print(len(t),'cr1',t[v][['c1','cr1','crm','c1mean']].corr().iloc[0].round(3).tolist())
    t0=time.time();r=rate(t);print(time.time()-t0,np.corrcoef(r.ex[v],t.c1[v])[0,1])
