import numpy as np,pandas as pd,sys,warnings;warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/user/keiba_ai')
from src import jra_ai as J
from pos2_rate import rate
B=dict(kh=1.6,kj=.01,kt=.02,ks=0,kc=.01,n0=2.5,cj=3.5,ct=5,cs=1.5,cc=.7)
def past(t,keys,val,k,mask=None,hl=None):
    """keys ごとの前日までの平均（k でなます）"""
    v=t[val].where(mask) if mask is not None else t[val]
    a=pd.DataFrame({'g':t.groupby(keys,sort=False).ngroup(),'d':t['日付'],'s':v.fillna(0.),'n':v.notna()*1.})
    if hl:w=2.**((a.d-pd.Timestamp('2022-01-01')).dt.days/hl);a['s']*=w;a['n']*=w
    q=a.groupby(['g','d'])[['s','n']].sum().reset_index();c=q.groupby('g')[['s','n']].cumsum()-q[['s','n']]
    ww=2.**((q.d-pd.Timestamp('2022-01-01')).dt.days/hl) if hl else 1.
    q['o']=c.s/(c.n+k*ww);return a[['g','d']].merge(q[['g','d','o']],on=['g','d'],how='left').o.values
def feats(t):
    r=rate(t,kmin=.7,**B);r2=rate(t,kmin=.25,**B);t=t.copy();nw=[]
    def add(n,v):t[n]=np.asarray(v,float);nw.append(n)
    for c in('EH','EJ','ET','ES','EC','ex','EN'):add(c,r[c])
    add('EH2',r2.EH);add('ex2',r2.ex);t['er']=r.er;t['z']=r.EH+r.EJ+r.ET+r.EC;add('zz',t.z)
    g=t.groupby('馬ID',sort=False)
    for k in(1,2,3):add(f'er{k}',g.er.shift(k))
    add('EJp1',g.EJ.shift(1));add('dEJ',t.EJ-t.EJp1)
    add('hj',past(t,['馬ID','騎手'],'er',1.));add('hd',past(t,['馬ID','sf','dB'],'er',1.));add('hv',past(t,['馬ID','場','sf'],'er',1.))
    # 騎手: 前に行ける馬／後ろの馬に乗ったとき・逃げ・外枠・最近
    fr=t.ex<.35;t['lead']=(t.c1<=.5/(t['頭数']-1).clip(lower=1))*1.;p=np.exp(-1.6*np.log(t.ex.clip(.02,1)));t['le']=t.lead-p/p.groupby(t.rid).transform('sum')
    add('Jf',past(t,['騎手'],'er',40,fr));add('Jb',past(t,['騎手'],'er',40,t.ex>.55));add('Jl',past(t,['騎手'],'le',60));add('Jr60',past(t,['騎手'],'er',40,None,120))
    add('Jo',past(t,['騎手'],'er',40,t.pin>.66));add('Jsf',past(t,['騎手','sf'],'er',40));add('Jd',past(t,['騎手','sf','dB'],'er',40));add('JT_',past(t,['騎手','調教師'],'er',15))
    add('Tr60',past(t,['調教師'],'er',40,None,200));add('Jn',past(t,['騎手'],'er',40,t.Jnew==1))
    # 前半の速さ: 流れ×位置
    t['es']=t.pz.fillna(0)-3.*(t.c1-.5);g=t.groupby('馬ID',sort=False)
    e=np.stack([g.es.shift(k).values for k in(1,2,3,4,5)],1);add('es1',e[:,0]);add('esm',np.nanmean(e,1));add('esx',np.nanmax(e,1))
    # レースの中: 先頭候補・隣の馬
    st=np.r_[0,np.flatnonzero(np.diff(pd.factorize(t.rid)[0]))+1,len(t)];z=t.z.values;o=np.full((len(t),13),np.nan)
    for a,b in zip(st[:-1],st[1:]):
        q=z[a:b];m=b-a;w=np.exp(1.5*(q-q.max()));w/=w.sum();s=np.sort(q)[::-1]
        for i in range(m):
            x=q[i];ins=q[max(0,i-3):i];ou=q[i+1:i+4]
            o[a+i]=[q[i-1]-x if i else np.nan,q[i-2]-x if i>1 else np.nan,q[i+1]-x if i<m-1 else np.nan,q[i+2]-x if i<m-2 else np.nan,(q[:i]>x).sum(),(q[i+1:]>x).sum(),
                    (s[1] if x==s[0] and m>1 else s[0])-x,s[min(3,m-1)]-x,w[i],ins.max()-x if len(ins) else np.nan,ou.max()-x if len(ou) else np.nan,(q>x).mean(),x-q.mean()]
    for i,n in enumerate(['in1','in2','ou1','ou2','nin','nou','gtop','g4','shr','inm','oum','kz','zm']):add(n,o[:,i])
    add('fldz',t.z.groupby(t.rid).transform('std'))
    for c in('late1','laten','stay','n365b','hit1','dkin','wt1','sfchg','Jnew','dwt','fin1','push','month','pz1','pc1'):
        nw.append(c)
    return t,list(dict.fromkeys(nw))
if __name__=='__main__':
    t=pd.read_pickle('t.pkl');t,nw=feats(t);x=J.pos_design(t)
    k=['rid','日付','馬ID','馬番','騎手','sf','距離','場','頭数','着順','c1','crm','er','z','lead']
    f=t[[c for c in nw if c not in x]].astype('float32')
    pd.concat([t[k].reset_index(drop=True).add_prefix('m_'),x.reset_index(drop=True),f.reset_index(drop=True)],axis=1).to_pickle('f.pkl');pd.to_pickle(list(f.columns),'nw.pkl');print(len(f.columns))
