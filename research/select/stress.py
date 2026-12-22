import numpy as np,pandas as pd; from value import bs
rng=np.random.default_rng(1)
def f(t,c='tan'):
    if len(t)<40: return f'{len(t)}点'
    y=t.groupby('Y')[c].mean().round(0).astype(int).tolist(); a,b,q=bs(t[c].values,t.rid.values); return f'{len(t)}点 的中{100*(t[c]>0).mean():.1f}% 回収{t[c].mean():.0f} [{a:.0f}-{b:.0f}] 100超{q}% 年{y}'
if __name__=='__main__':
  for r,n in(('J','JRA'),('N','南関東'),('B','ばんえい')):
      d=pd.read_pickle(f'd_{r}.pkl'); d['be']=d.bl*d['単勝']; print('=====',n)
      for T in(2025,2026):
          g=[(d[(d.Y<T)&(d.be>=th)].tan.mean(),th) for th in(.8,.85,.9,.95,1) if ((d.Y<T)&(d.be>=th)).sum()>=1000]; th=max(g)[1]; print(f'{T}年: 前の年で選んだ基準{th} →',f(d[(d.Y==T)&(d.be>=th)]))
      for s in(.1,.2,.3):
          R=[]
          for k in range(20):
              o=d['単勝']*np.exp(rng.normal(0,s,len(d))); q=1/o.clip(lower=1); mk=q/q.groupby(d.rid).transform('sum'); z=np.log(mk)*(np.log(d.bl)*0+ .88)+np.log(d.ai)*{'J':.13,'N':.18,'B':.34}[r]; w=np.exp(z); w/=w.groupby(d.rid).transform('sum'); e=w*o; R.append([d.tan[e>=t].mean() for t in(.9,.95,1)])
          print(f'締切までにオッズが±{int(s*100)}%動く: 基準.9/.95/1 の回収',np.mean(R,0).round(1))
      print('オッズの条件なし 全馬',f(d)); 
  