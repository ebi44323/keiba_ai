import sys; import numpy as np,pandas as pd
rng=np.random.default_rng(0)
def bs(x,rid,B=2000):
    g=pd.DataFrame({'r':rid,'p':x}).groupby('r').p.agg(['sum','size']); a,n=g['sum'].values,g['size'].values; i=rng.integers(0,len(a),(B,len(a))) if len(a)<3000 else None
    if i is None:
        w=np.array([ (lambda c:(c@a)/(c@n))(rng.multinomial(len(a),np.ones(len(a))/len(a))) for _ in range(B)])
    else: w=a[i].sum(1)/n[i].sum(1)
    return np.quantile(w,.025).round(0),np.quantile(w,.975).round(0),round(100*(w>100).mean(),1)
def row(t,c,lab):
    if len(t)<60: print(f'  {lab}: {len(t)}点'); return
    y=t.groupby('Y')[c].mean().round(0).astype(int).to_dict(); m=t.groupby('ym')[c].mean(); print(f"  {lab}: {len(t)}点 的中{100*(t[c]>0).mean():.1f}% 回収{t[c].mean():.1f} 区間/100超{bs(t[c].values,t.rid.values)} 年{y} 月100超{100*(m>100).mean():.0f}% 平均配当{t[c][t[c]>0].mean():.0f}")
nm={'J':'JRA','N':'南関東','B':'ばんえい'}
for r in (sys.argv[1] if __name__=="__main__" else ""):
    d=pd.read_pickle(f'd_{r}.pkl'); print('=====',nm[r],d.rid.nunique()); 
    d['rk']=d.groupby('rid').ai.rank(ascending=False,method='first'); d['mr']=d.groupby('rid').mk.rank(ascending=False,method='first')
    t=d[d.rk==1].copy(); f=d[d.mr==1].set_index('rid')
    print('[回避] ◎の勝率帯ごと'); 
    for lo,hi in((0,.2),(.2,.3),(.3,.4),(.4,.5),(.5,1)):
        x=t[(t.ai>=lo)&(t.ai<hi)]; 
        if len(x): z=f.loc[x.rid]; print(f"  {lo}-{hi}: {len(x)}R ◎勝{100*(x['着順']==1).mean():.0f} 3内{100*(x['着順']<=3).mean():.0f} 単{x.tan.mean():.0f} 複{x.fk.mean():.0f} | 同じRの1番人気 勝{100*(z['着順']==1).mean():.0f} 単{z.tan.mean():.0f} 複{z.fk.mean():.0f} | 年複{x.groupby('Y').fk.mean().round(0).astype(int).tolist()} 年単{x.groupby('Y').tan.mean().round(0).astype(int).tolist()}")
    print('[AI単独の期待値] 単勝'); d['ev']=d.ai*d['単勝']
    for lo,hi in((0,.6),(.6,.8),(.8,1),(1,1.3),(1.3,1.8),(1.8,3),(3,99)): row(d[(d.ev>=lo)&(d.ev<hi)],'tan',f'AI期待値{lo}-{hi}')
    print('  うちAI上位5頭で1.5以上'); row(d[(d.ev>=1.5)&(d.rk<=5)],'tan','単'); row(d[(d.ev>=1.5)&(d.rk<=5)],'fk','複'); row(d[(d.ev>=1.2)&(d.rk<=2)],'tan','AI2番手まで・1.2以上 単')
    print('[混ぜた勝率の期待値] 単勝'); d['be']=d.bl*d['単勝']
    for th in(.8,.85,.9,.95,1,1.05,1.1): row(d[d.be>=th],'tan',f'≥{th}')
    for lo,hi in((1,3),(3,7),(7,15),(15,50),(50,999)): row(d[(d.be>=.95)&(d['単勝']>=lo)&(d['単勝']<hi)],'tan',f'≥.95 単勝{lo}-{hi}倍')
    x=d[d.be>=.95]; b=x.loc[x.groupby('rid').be.idxmax()]; row(b,'tan','1Rで一番高い1頭(≥.95)'); row(b,'fk','同 複勝'); print('   買うR割合',round(b.rid.nunique()/d.rid.nunique(),3))
