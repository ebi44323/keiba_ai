"""ばんえいの AI v2（2026-12-22〜）: 相手関係の力・斤量・時計・騎手や厩舎の近況を、結果の蓄積から作る。

v1（src/banei_ai.py）は馬柱1枚（前5走の秒差など）しか見ておらず、「誰に何秒負けたのか」を知らなかった。
v2 は 2023〜の全レースの結果から、レースごとに相手の強さ・秒差・斤量差（10kg＝0.5秒ぶん）で力を更新する。
力は速く動くもの（RT）とゆっくり動くもの（RT2）の2本。ほかは src/nankan_power.py（南関東 v2）と同じ部品。
結果ページの通過順・上りは netkeiba の地方版に無く、当日の馬体重は投稿の時刻に出ていないことがあるので使わない。
単勝オッズ・人気も使わない（ユーザー方針）。検証は docs/nankan_ai2_2026-12-22.md。
"""
import json
import os
import re
import warnings

import numpy as np
import pandas as pd

from src import banei_ai as B
from src import jra_ai as J
from src.nankan_power import to_sec, with_form

VERSION = 1
HIST_FILE = 'banei_hist.csv.gz'
STATE_FILE = 'banei_state.pkl'
MODEL_DIR = os.path.join(B.ROOT, 'banei_ai2')
HIST_COLS = ['rid', '馬番', '枠番', '着順', '馬ID', '性齢', '斤量', '騎手', '騎手ID', '調教師', '秒', '体重', '水分', 'レース名']
KG = .05                                       # 斤量10kg ＝ 力 0.05（0.5秒）
FAST = dict(QN=.2, GN=.01, CAP=2.)
SLOW = dict(QN=.03, GN=.004, CAP=1.)
NOISE, S0, NEWD = .8, 1.5, -.3


def parse_result(html: str, rid: str) -> pd.DataFrame:
    tb = re.search(r'id="All_Result_Table".*?</table>', html or '', re.S)
    if not tb:
        return pd.DataFrame(columns=HIST_COLS)
    m = re.search(r'水分量\s*[:：]\s*([\d.]+)', B._txt(html[html.find('RaceData01'):][:1500]))
    water = float(m.group(1)) if m else np.nan
    m = re.search(r'class="RaceName">(.*?)</div>', html, re.S)
    name = B._txt(m.group(1)) if m else ''
    rows = []
    for r in re.findall(r'<tr[^>]*>(.*?)</tr>', tb.group(0), re.S)[1:]:
        g = lambda p, d='': (lambda k: k.group(1).strip() if k else d)(re.search(p, r, re.S))      # noqa: E731,B023
        no = re.findall(r'<td class="Num[^"]*">\s*<div>(\d+)</div>', r)
        rk = g(r'class="Rank">([^<]*)<')
        if len(no) < 2 or not rk.isdigit():
            continue
        t = re.findall(r'class="RaceTime">([^<]*)<', r)
        rows.append({'rid': rid, '馬番': int(no[1]), '枠番': int(no[0]), '着順': int(rk), '馬ID': g(r'/horse/(\w+)'),
                     '性齢': g(r'Detail_Left">\s*([^<\s]+)'), '斤量': pd.to_numeric(g(r'JockeyWeight">([\d.]+)'), errors='coerce'),
                     '騎手': B._txt(g(r'class="Jockey">(.*?)</td>')), '騎手ID': g(r'/jockey/(?:result/recent/)?(\w+)'),
                     '調教師': g(r'class="Trainer">.*?title="([^"]*)"'), '秒': to_sec(t[0]) if t else np.nan,
                     '体重': pd.to_numeric(g(r'class="Weight">\s*(\d+)'), errors='coerce'), '水分': water, 'レース名': name})
    return pd.DataFrame(rows, columns=HIST_COLS)


def _common(h):
    h['場'], h['sf'], h['距離'] = '65', 1, 1000.
    h['馬場'] = np.digitize(h['水分'].fillna(2), [1.5, 2.5, 3.5]).astype(float)
    h['騎手'] = h['騎手'].map(J.clean_name).str[:3]
    h['調教師'] = h['調教師'].map(B.trainer_key)
    h['父'], h['母父'], h['aff'], h['cls'] = '', '', np.nan, np.nan
    g = h.groupby('rid')
    h['dw'] = (h['斤量'] - g['斤量'].transform('mean')) / 10
    for c in J.EV:
        h[c] = 0.0
    h = J._keys(h)
    h['dB'] = np.digitize(h['斤量'], [550, 600, 650, 700])        # 距離はいつも200mなので、斤量の段階を代わりに使う
    return h


def prep(hist):
    h = hist.copy()
    h['rid'] = h['rid'].astype(str)
    h['日付'] = pd.to_datetime(h['rid'].str[:4] + h['rid'].str[6:10], format='%Y%m%d')
    for c in ('馬ID', '騎手', '調教師', 'レース名', '性齢'):
        h[c] = h[c].fillna('').astype(str)
    for c in ('馬番', '枠番', '着順', '斤量', '秒', '体重', '水分'):
        h[c] = pd.to_numeric(h[c], errors='coerce').astype(float)
    h['年齢'] = pd.to_numeric(h['性齢'].str.extract(r'(\d+)')[0], errors='coerce')
    h['性'] = h['性齢'].str[0].map({'牡': 0, '牝': 1, 'セ': 2})
    h = h[h['着順'].notna()].drop_duplicates(['rid', '馬番']).sort_values(['日付', 'rid', '馬番']).reset_index(drop=True)
    h['秒'] = h['秒'].where(h['秒'] > 0)
    g = h.groupby('rid')
    h['頭数'] = g['馬番'].transform('size')
    h['差'] = (h['秒'] - g['秒'].transform('min')).clip(0, 60) / 10
    for c in ('c1', 'c4', '上り', '上順', 'pace'):
        h[c] = np.nan
    h = _common(h)
    h['秒'] = h['秒'] / 10 - KG * (h['斤量'] - 600) / 10          # 時計は斤量のぶんを引いてから比べる
    return h


def _prior(r, v, last, day, kn_default, GN):
    miss = np.isnan(r)
    kn = r[~miss].mean() if (~miss).any() else kn_default
    r, v = np.where(miss, kn + NEWD, r), np.where(miss, S0, v)
    return r, np.minimum(v + GN * np.where(np.isnan(last), 0, day - last), S0), miss


def rate(h, QN, GN, CAP):
    ids, u = pd.factorize(h['馬ID'])
    m, dw = h['差'].values, h['dw'].values * KG
    day = (h['日付'] - J.DAY0).dt.days.values.astype(float)
    rid = pd.factorize(h['rid'])[0]
    st = np.r_[0, np.flatnonzero(np.diff(rid)) + 1]
    en = np.r_[st[1:], len(h)]
    R, V, last = (np.full(len(u), np.nan) for _ in range(3))
    pre, prv, perf = (np.full(len(h), np.nan) for _ in range(3))
    for a, b in zip(st, en):
        ix = np.arange(a, b)
        hh = ids[ix]
        r, v, miss = _prior(R[hh], V[hh], last[hh], day[a], 0.0, GN)
        pre[ix], prv[ix] = r, np.where(miss, np.nan, v)
        ok = np.isfinite(m[ix])
        if ok.sum() < 4:
            continue
        w = 1 / (v[ok] + NOISE)
        run = np.sum(w * (r - dw[ix] + m[ix])[ok]) / w.sum() - m[ix] + dw[ix]
        p = np.maximum(run, r - CAP)
        K = v / (v + NOISE)
        R[hh[ok]], V[hh[ok]], last[hh] = (r + K * (p - r))[ok], ((1 - K) * v + QN)[ok], day[a]
        perf[ix] = np.where(ok, run, np.nan)
    return pre, prv, perf, pd.DataFrame({'R': R, 'V': V, 'last': last}, index=u)


_BAD = {'oik', 'sf', 'aff', 'away', 'sfchg', 'late1', 'hit1', 'sick1', 'laten', 'Si', 'BMS', 'SiDeb', 'SiWet', 'Sw', 'Sd', 'cls', 'dcls',
        '距離', 'd_dist', 'psf', 'stay', 'UPmean', 'UPmax'}
_NEW = ['RT2', 'dadj', 'RT2max', 'dw', 'z_RT2', 'z_dadj', 'z_RT2max', 'k_RT2', 'k_dadj', 'k_RT2max', 'k_dw']
POWER_FEATS = [c for c in J.FEATS if c not in J.POS and (c[2:] if c[:2] in ('z_', 'k_') else c) not in _BAD] + _NEW
_TODAY = {'P_体重', 'P_増減', 'P_負担率', 'P_体重前走差'}          # 投稿の時刻には出ていないことがある


def page_features(df):
    X = B.features(df)
    X = X[[c for c in X.columns if c not in B.CAT_COLS]].astype(float)
    X.columns = ['P_' + c for c in X.columns]
    return X.drop(columns=[c for c in _TODAY if c in X.columns])


def _finish(d):
    d = d.copy()
    q = d.groupby('rid')
    for c in ('RT2', 'dadj', 'RT2max'):
        d['z_' + c] = d[c] - q[c].transform('mean')
    for c in ('RT2', 'dadj', 'RT2max', 'dw'):
        d['k_' + c] = q[c].rank(pct=True)
    return d


def build(hist):
    h = prep(hist)
    h['RT'], h['RTv'], h['RTp'], hs = rate(h, **FAST)
    h['RT2'], _, h['RTp2'], hs2 = rate(h, **SLOW)
    h['inc'] = (h['RTp'] - h['RT']).clip(-2, 2) * .3
    h['dadj'] = h['RT'] - KG * h['dw']
    h['TF'], h['pz'], h['upx'] = J.time_figure(h), np.nan, np.nan
    h['res'], h['lv'], h['deb'] = (h['RTp'] - h['RT']).clip(-2, 2), h['RTp'].clip(-3, 3), h['RTv'].isna()
    h = h.sort_values(['馬ID', '日付', 'rid'], kind='stable').reset_index(drop=True)
    h['sty'], h['dv'] = 4, np.nan
    h, tabs = J._tables_history(h)
    h['dbt'] = h['deb'].astype(int)
    k, J.KRT = J.KRT, 1.0                       # 1着になりやすさの見込みは、ばんえいの力の幅（1.0）で作る
    try:
        h['ew'], h['e3'] = J.over_expected(h.assign(RT=h['dadj']))
    finally:
        J.KRT = k
    h, dec = J._decay_history(h)
    h['RT2max'] = h.groupby('馬ID', sort=False)['RTp2'].transform(lambda x: x.shift(1).rolling(10, min_periods=1).max())
    d = J.horse_features(h)
    d = J.aftermath(d, d).copy()
    d['oik'] = np.nan
    d = _finish(J.race_features(d.sort_values(['日付', 'rid', '馬番']).reset_index(drop=True)))
    runs = h[J.RUN_COLS + ['dB', 'wet', '調教師', 'e3', 'RTp2', 'RT2']].copy()
    return d, {'version': VERSION, 'runs': runs, 'fast': hs, 'slow': hs2, 'tabs': tabs, 'dec': dec, 'data_max': str(h['日付'].max().date())}


def features_from_state(e, state, date):
    """本番: 1レース分。e の列: rid 馬ID 馬番 枠番 斤量 騎手 調教師 水分 性 年齢 レース名。"""
    date = pd.Timestamp(date)
    e = e.reset_index(drop=True).copy()
    e['oik'], e['日付'], e['頭数'], e['_o'] = np.nan, date, len(e), np.arange(len(e))
    e = _common(e)
    day = float((date - J.DAY0).days)
    runs = state['runs']
    mine = runs[runs['馬ID'].isin(e['馬ID'])]
    past = mine[mine['日付'] < date]
    out = {}
    for key, col, par in (('fast', 'RT', FAST), ('slow', 'RT2', SLOW)):
        hs = state[key].reindex(e['馬ID'])
        r, v, la = (hs[c].values.astype(float).copy() for c in ('R', 'V', 'last'))
        out[col], vv, miss = _prior(r, v, la, day, 0.0, par['GN'])
        if col == 'RT':
            e['RTv'], e['dbt'] = np.where(miss, np.nan, vv), miss.astype(int)
    e['RT'], e['RT2'] = out['RT'], out['RT2']
    e['dadj'] = e['RT'] - KG * e['dw']
    e['sty'] = 4
    e = J._tables_lookup(e, state['tabs'])
    e = J._decay_lookup(e, state['dec'], int(day))
    mx = past.sort_values(['日付', 'rid']).groupby('馬ID')['RTp2'].apply(lambda x: x.tail(10).max()) if len(past) else {}
    e['RT2max'] = e['馬ID'].map(mx).astype(float)
    x = J.horse_features(pd.concat([past.drop(columns=['調教師', 'e3', 'RTp2', 'RT2']), e], ignore_index=True))
    x = J.aftermath(x, runs)
    x = x[x['_o'].notna()].sort_values('_o').reset_index(drop=True)
    return _finish(J.race_features(x))


_M = {}


def load_model():
    if 'm' not in _M:
        try:
            import lightgbm as lgb
            meta = json.load(open(os.path.join(MODEL_DIR, 'meta.json'), encoding='utf-8'))
            _M['m'] = (meta, [lgb.Booster(model_file=os.path.join(MODEL_DIR, f)) for f in meta['files']]) if meta['version'] == VERSION else None
        except Exception:
            _M['m'] = None
    return _M['m']


def load_state():
    if 's' not in _M:
        _M['s'] = None
        try:
            import pickle
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(repo_id=os.environ['HF_REPO_ID'], filename=STATE_FILE, repo_type='dataset', token=os.environ.get('HF_TOKEN'))
            s = pickle.load(open(p, 'rb'))
            _M['s'] = s if s.get('version') == VERSION else None
        except Exception as e:
            print(f'ばんえいの表が読めません（{e}）。馬柱だけの AI を使います。')
    return _M['s']


def entries(horses, pg, rid):
    p = pg.set_index('馬番')
    return pd.DataFrame([{
        'rid': rid, '馬ID': h['馬ID'], '馬番': float(h['馬番']), '枠番': float(h.get('枠番') or np.nan), '斤量': float(p.loc[h['馬番'], '斤量']),
        '騎手': str(h.get('騎手') or p.loc[h['馬番'], '騎手']), '調教師': str(p.loc[h['馬番'], '調教師']), '水分': float(p.loc[h['馬番'], '水分']),
        '性': {'牡': 0, '牝': 1, 'セ': 2}.get(h['性齢'][:1], np.nan), '年齢': float(h['年齢'] or np.nan), 'レース名': h.get('レース名', '')} for h in horses])


def predict(horses, past_html, rid, state=None, model=None) -> dict:
    """→ {馬番: {'w': 勝率, 't': 3着内率, 'rt': 力（斤量のぶんを引いたもの）, 'tf': 時計指数, 'jf'/'sf': 騎手・厩舎の調子}}。使えなければ {}。"""
    model, state = model or load_model(), state or load_state()
    if not model or not state or not past_html:
        return {}
    meta, boosters = model
    pg = B.parse_page(past_html, rid)
    ok = set(pg.loc[~pg['取消'], '馬番']) if len(pg) else set()
    hs = [h for h in horses if not h.get('取消') and h['馬番'] in ok and h.get('馬ID')]
    if len(hs) < 2:
        return {}
    pg = pg[pg['馬番'].isin([h['馬番'] for h in hs])].reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        date = f'{rid[:4]}-{rid[6:8]}-{rid[8:10]}'
        x = features_from_state(entries(hs, pg, rid), state, date)
        P = page_features(pg)
        P.index = pg['馬番'].astype(int)
        P = P.reindex(x['馬番'].astype(int)).reset_index(drop=True)
        z = J.raw_score(boosters, pd.concat([x, P], axis=1)[meta['feats']].astype('float32'))
    n = len(x)
    w = J.race_softmax(meta['k'] * z, np.array([0]), np.array([n]))
    t = J.place_prob(w, np.full(n, n), meta['place'])
    t = np.maximum(np.clip(t * min(3, n) / t.sum(), 0, .97), w)
    f = lambda v: None if v != v else round(float(v), 2)                                    # noqa: E731
    out = {int(b): {'w': float(a), 't': float(c), 'rt': f(r), 'tf': f(tf)} for b, a, c, r, tf in zip(x['馬番'], w, t, x['dadj'], x['TFmean'])}
    return with_form(out, x, state['runs'], date)
