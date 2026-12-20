# うちの目モデル: 市場の勝率（確定オッズ）を出発点（init_score）にして、そこからのずれだけを学習する
# 使い方: python research/ume_model.py <research/walkforward.py が作る特徴量キャッシュ feat.pkl> [出力.pkl]
# U2=血統・体・日程・レース条件だけ / ALL2=全特徴量。どちらも 母系・母父系・父系（値の種類が多いカテゴリ）は外す。
import sys,numpy as np,pandas as pd,lightgbm as lgb,warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
from src.features_engine import NUM_FEATURES, CAT_FEATURES, TE_COLS
df=pd.read_pickle(sys.argv[1] if len(sys.argv)>1 else 'feat.pkl'); df['日付']=pd.to_datetime(df['日付'])
for c in ['着順','単勝','馬番','出走頭数','距離']: df[c]=pd.to_numeric(df[c],errors='coerce')
df=df.dropna(subset=['着順','単勝']).copy(); df=df[df.単勝>0]
df['rid']=df['レースID'].astype(str).str.replace(r'\.0$','',regex=True)
df=df[df.groupby('rid').着順.transform(lambda s:(s==1).sum())==1]
df['win']=(df.着順==1).astype(int); df['馬券内']=(df.着順<=3).astype(int)
for c in NUM_FEATURES: df[c]=pd.to_numeric(df[c],errors='coerce') if c in df.columns else np.nan
for c in CAT_FEATURES:
    if c not in df.columns: df[c]='不明'
    df[c]=df[c].fillna('不明').astype(str)
mk=1/df.単勝; df['pm']=mk/mk.groupby(df.rid).transform('sum'); df['init']=np.log(df.pm/(1-df.pm))
df=df.sort_values(['日付','rid','馬番']).reset_index(drop=True)
BLOOD=['父系','母系','母父系','父_TE','母父_TE','血統距離適性スコア','父_重馬場_着順パーセント']
BODY=['馬体重_num','馬体重増減','休養日数','長期休養フラグ','年齢','キャリア数','新馬フラグ','斤量','斤量差','斤量_前走差']
CTX=['競馬場','芝/ダート','距離','馬場','レースクラスコード','出走頭数']
P=dict(objective='binary',learning_rate=0.02,num_leaves=15,min_data_in_leaf=400,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,lambda_l2=10,cat_smooth=50,min_data_per_group=200,verbose=-1,seed=7)
CUTS=['2024-01-01','2024-07-01','2025-01-01','2025-07-01','2026-01-01','2026-07-01','2027-01-01']
res=[]
for variant in ['U2','ALL2']:
    for a,b in zip(CUTS[:-1],CUTS[1:]):
        tr=df[df.日付<a].copy(); te=df[(df.日付>=a)&(df.日付<b)].copy()
        gm=tr.馬券内.mean()
        for col in TE_COLS:
            m=tr.groupby(col).馬券内.mean().to_dict()
            for d in (tr,te): d[col+'_TE']=d[col].map(m).astype(float).fillna(gm)
        DROP={'母系','母父系','父系'}
        if variant=='U2': feats=[f for f in BLOOD+BODY+CTX if f not in DROP]
        else: feats=[f for f in dict.fromkeys(CAT_FEATURES+list(NUM_FEATURES)+[c+'_TE' for c in TE_COLS]+CTX) if f not in DROP]
        feats=[f for f in feats if f in tr.columns]
        cats=[f for f in feats if f in CAT_FEATURES or f in ('競馬場','芝/ダート','馬場')]
        for c in cats:
            tr[c]=tr[c].astype(str).astype('category'); te[c]=pd.Categorical(te[c].astype(str),categories=tr[c].cat.categories)
        va_cut=pd.Timestamp(a)-pd.Timedelta(days=180)
        fit,va=tr[tr.日付<va_cut],tr[tr.日付>=va_cut]
        dtr=lgb.Dataset(fit[feats],fit.win,init_score=fit.init,categorical_feature=cats,free_raw_data=False)
        dva=lgb.Dataset(va[feats],va.win,init_score=va.init,categorical_feature=cats,reference=dtr)
        m=lgb.train(P,dtr,1500,valid_sets=[dva],callbacks=[lgb.early_stopping(100,verbose=False)])
        bi=m.best_iteration
        # 決めた本数で全学習期間を学習し直す
        dall=lgb.Dataset(tr[feats],tr.win,init_score=tr.init,categorical_feature=cats)
        m=lgb.train(P,dall,max(bi,20))
        raw=te.init+m.predict(te[feats],raw_score=True)
        q=1/(1+np.exp(-raw)); te['p']=q/q.groupby(te.rid).transform('sum')
        te['variant']=variant; te['fold']=a
        res.append(te[['rid','日付','馬番','着順','win','馬券内','単勝','pm','p','variant','fold','芝/ダート','レースクラスコード']])
        ll=lambda col: -np.log(te.loc[te.win==1,col]).mean()
        print(f'{variant} {a} 本数{bi:4d} logloss 市場 {ll("pm"):.4f} うちの目 {ll("p"):.4f} 差 {ll("pm")-ll("p"):+.4f}',flush=True)
        if a=='2026-07-01':
            imp=pd.Series(m.feature_importance('gain'),index=feats); print((imp/imp.sum()*100).sort_values(ascending=False).round(1).head(12).to_string())
pd.concat(res).to_pickle((sys.argv[2] if len(sys.argv)>2 else 'ume_pred.pkl'))
