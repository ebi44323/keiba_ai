"""1角の位置の予想（表示専用・JRA の平地・v2026-12-28b・docs/position_2026-12-28.md）

隊列予想図と 🏃今回は前に行けそう のタグだけに使う。勝率・◎には使わない（勝率の AI に入れても良くならなかった）。
馬・騎手・厩舎・父・枠×コースの「前に行く力」を、相手関係込みで日ごとに更新する。実際の位置との相関は学習外で 0.59
（src/jra_ai.py の位置モデルは 0.56・過去3走の平均は 0.48）。オッズは使わない。

表とモデルは1つのファイル FILE にまとめて build_jra_ai.py が毎週作る（HF Hub）。読めなければ None を返し、呼び出し側は jra_ai の位置を使う。
学習（history）と本番（online）が同じ値になることは tests/test_smoke.py: test_jra_pos で確かめている。
"""
import numpy as np
import pandas as pd

from src import jra_ai as J

VERSION = '1'
FILE = 'jra_pos.pkl'
FRONT, BACK = .40, .45              # 🏃: 過去3走の1角の平均が BACK 以上（後ろ寄り）で、予想が FRONT 未満
SD = {0: .257, 1: .244}             # 予想の帯（学習外の1標準偏差・芝/ダ）

# 更新の速さ（2023年だけで決めた）。kmin が大きいほど最近の走りを重く見る
KH, N0, KJ, KT, KC = 1.6, 2.5, .01, .02, .01
KMIN = (.7, .25)
P0 = pd.Timestamp('2022-01-01')

# 騎手・厩舎・馬×条件ごとの「見込みの位置からのずれ」: 名前 → (キー, 値, 条件の列, なまし, 半減日数)
TAB = {
    'hj': (['馬ID', '騎手'], 'er', None, 1, None), 'hd': (['馬ID', 'sf', 'dB'], 'er', None, 1, None), 'hv': (['馬ID', '場', 'sf'], 'er', None, 1, None),
    'Jf': (['騎手'], 'er', 'mf', 40, None), 'Jb': (['騎手'], 'er', 'mb', 40, None), 'Jl': (['騎手'], 'le', None, 60, None),
    'Jr60': (['騎手'], 'er', None, 40, 120), 'Jo': (['騎手'], 'er', 'mo', 40, None), 'Jsf': (['騎手', 'sf'], 'er', None, 40, None),
    'Jd': (['騎手', 'sf', 'dB'], 'er', None, 40, None), 'JT_': (['騎手', '調教師'], 'er', None, 15, None),
    'Tr60': (['調教師'], 'er', None, 40, 200), 'Jn': (['騎手'], 'er', 'mn', 40, None)}
RATED = ['EH', 'EJ', 'ET', 'ES', 'EC', 'ex', 'EN', 'EH2', 'ex2', 'zz']
LAST = ['er1', 'er2', 'er3', 'EJp1', 'dEJ', 'es1', 'esm', 'esx']
NEAR = ['in1', 'in2', 'ou1', 'ou2', 'nin', 'nou', 'gtop', 'g4', 'shr', 'inm', 'oum', 'kz', 'zm', 'fldz']
MORE = ['late1', 'laten', 'stay', 'n365b', 'hit1', 'dkin', 'sfchg', 'Jnew', 'dwt', 'fin1', 'push', 'month', 'pz1', 'pc1']
FEATS = J.PF + RATED + list(TAB) + LAST + NEAR + MORE


def _keys(t):
    """(父のキー, 場×芝ダ×距離×馬番の内外 のキー)"""
    pin = np.minimum((t['馬番'] - 1) / (t['頭数'] - 1).clip(lower=1) * 4, 3.999).astype(int).astype(str)
    sf = t['sf'].astype(int).astype(str)
    return t['父'].astype(str) + '|' + sf, t['場'].astype(str) + '|' + sf + '|' + t['距離'].astype(int).astype(str) + '|' + pin


def _expect(z):
    """前に行く力 z から見込みの位置（0=先頭〜1=最後方）: 自分より前に行く相手の割合。"""
    p = 1 / (1 + np.exp(z[:, None] - z[None, :]))
    return (p.sum(1) - .5) / max(len(z) - 1, 1)


def _rate(t, kmin):
    """日付順の表 t の各行に前日までの力を付け、最後の表も返す。"""
    sk, ck = _keys(t)
    (h, hu), (j, ju), (r, ru), (s, su), (c, cu) = [pd.factorize(x) for x in (t['馬ID'], t['騎手'], t['調教師'], sk, ck)]
    v = {k: np.zeros(len(u)) for k, u in zip('hjrsc', (hu, ju, ru, su, cu))}
    m = {k: np.zeros(len(u)) for k, u in zip('hjrsc', (hu, ju, ru, su, cu))}
    y = t['c1'].values.astype(float)
    st = np.r_[0, np.flatnonzero(np.diff(pd.factorize(t['rid'])[0])) + 1, len(t)]
    day = t['日付'].values[st[:-1]]
    db = np.r_[0, np.flatnonzero(day[1:] != day[:-1]) + 1, len(day)]
    o = np.zeros((len(t), 8))
    for a, b in zip(db[:-1], db[1:]):
        todo = []
        for q in range(a, b):
            x = slice(st[q], st[q + 1])
            base = np.where(m['h'][h[x]] == 0, v['s'][s[x]], v['h'][h[x]])
            z = base + v['j'][j[x]] + v['r'][r[x]] + v['c'][c[x]]
            ex = _expect(z)
            o[x] = np.c_[base, v['j'][j[x]], v['r'][r[x]], v['s'][s[x]], v['c'][c[x]], ex, m['h'][h[x]], y[x] - ex]
            ok = ~np.isnan(y[x])
            todo.append((x, np.where(ok, ex - y[x], 0.), base, ok))
        for x, d, base, ok in todo:
            i = h[x]
            v['h'][i] = base + np.maximum(KH * 2.5 / (m['h'][i] + N0), kmin * 2.5) * d
            m['h'][i] += ok
            for k, i, lo, cc, ad in (('j', j[x], KJ, 3.5, 25), ('r', r[x], KT, 5, 30), ('s', s[x], 0, 1.5, 30), ('c', c[x], KC, .7, 30)):
                np.add.at(m[k], i, 1)
                np.add.at(v[k], i, np.maximum(lo, cc / (m[k][i] + ad)) * d)
    n = m['h'] > 0
    state = {'h': dict(zip(hu[n], zip(v['h'][n], m['h'][n]))), **{k: dict(zip(u, v[k])) for k, u in zip('jrsc', (ju, ru, su, cu))}}
    return pd.DataFrame(o, columns=['EH', 'EJ', 'ET', 'ES', 'EC', 'ex', 'EN', 'er'], index=t.index), state


def _near(t):
    """隣の馬・先頭候補との差（t は レース→馬番 の順）。"""
    st = np.r_[0, np.flatnonzero(np.diff(pd.factorize(t['rid'])[0])) + 1, len(t)]
    z, o = t['zz'].values, np.full((len(t), len(NEAR)), np.nan)
    for a, b in zip(st[:-1], st[1:]):
        q, m = z[a:b], b - a
        w = np.exp(1.5 * (q - q.max()))
        w, s, sd = w / w.sum(), np.sort(q)[::-1], (q.std(ddof=1) if m > 1 else np.nan)
        for i in range(m):
            x, l, r = q[i], q[max(0, i - 3):i], q[i + 1:i + 4]
            o[a + i] = [q[i - 1] - x if i else np.nan, q[i - 2] - x if i > 1 else np.nan, r[0] - x if len(r) else np.nan,
                        r[1] - x if len(r) > 1 else np.nan, (q[:i] > x).sum(), (q[i + 1:] > x).sum(),
                        (s[1] if x == s[0] and m > 1 else s[0]) - x, s[min(3, m - 1)] - x, w[i], l.max() - x if len(l) else np.nan,
                        r.max() - x if len(r) else np.nan, (q > x).mean(), x - q.mean(), sd]
    return pd.DataFrame(o, columns=NEAR, index=t.index)


def _design(t):
    p = J.pos_design(t)
    return pd.concat([p, t[[c for c in FEATS if c not in p.columns]].astype('float32')], axis=1)[FEATS]


def history(d: pd.DataFrame):
    """jra_ai.build の表 d → (平地だけの表＋材料, 本番用の表)。どの材料も前日までの結果だけで作る。"""
    t = d[d['sf'] < 2].sort_values(['日付', 'rid', '馬番'], kind='stable').reset_index(drop=True)
    (a, s1), (b, s2) = _rate(t, KMIN[0]), _rate(t, KMIN[1])
    for c in ('EH', 'EJ', 'ET', 'ES', 'EC', 'ex', 'EN', 'er'):
        t[c] = a[c]
    t['EH2'], t['ex2'] = b['EH'], b['ex']
    t['zz'] = t['EH'] + t['EJ'] + t['ET'] + t['EC']
    # その走の結果から後の走に渡すもの
    lead = (t['c1'] <= .5 / (t['頭数'] - 1).clip(lower=1)) * 1.
    p = np.exp(-1.6 * np.log(t['ex'].clip(.02, 1)))
    t['le'] = lead - p / p.groupby(t['rid']).transform('sum')
    t['es'] = t['pz'].fillna(0) - 3. * (t['c1'] - .5)
    t['mf'], t['mb'], t['mo'], t['mn'] = t['ex'] < .35, t['ex'] > .55, t['pin'] > .66, t['Jnew'] == 1
    tabs, day = {}, (t['日付'] - P0).dt.days
    for n, (ks, val, mask, k, hl) in TAB.items():
        v = t[val].where(t[mask]) if mask else t[val]
        w = 2. ** (day / hl) if hl else 1.
        x = pd.DataFrame({'g': t.groupby(ks, sort=False).ngroup(), 'd': day, 's': v.fillna(0.) * w, 'n': v.notna() * w})
        q = x.groupby(['g', 'd'])[['s', 'n']].sum().reset_index()
        cu = q.groupby('g')[['s', 'n']].cumsum()
        be = cu - q[['s', 'n']]
        q['o'] = be['s'] / (be['n'] + k * (2. ** (q['d'] / hl) if hl else 1.))
        t[n] = x[['g', 'd']].merge(q[['g', 'd', 'o']], on=['g', 'd'], how='left')['o'].values
        key = t[ks].assign(g=x['g']).drop_duplicates('g').sort_values('g')
        e = q[['g']].assign(s=cu['s'], n=cu['n']).drop_duplicates('g', keep='last').sort_values('g')
        tabs[n] = {tuple(a): (float(b), float(c)) for a, b, c in zip(key[ks].itertuples(index=False, name=None), e['s'], e['n']) if c}
    g = t.groupby('馬ID', sort=False)
    for i in (1, 2, 3):
        t[f'er{i}'] = g['er'].shift(i)
    t['EJp1'] = g['EJ'].shift(1)
    t['dEJ'] = t['EJ'] - t['EJp1']
    e = pd.concat([g['es'].shift(i) for i in range(1, 6)], axis=1)
    t['es1'], t['esm'], t['esx'] = e.iloc[:, 0], e.mean(axis=1), e.max(axis=1)
    t = pd.concat([t, _near(t)], axis=1)
    last = t.groupby('馬ID', sort=False).tail(5)
    last = {k: (x['er'].tolist()[::-1], x['EJ'].iloc[-1], x['es'].tolist()[::-1]) for k, x in last.groupby('馬ID', sort=False)[['er', 'EJ', 'es']]}
    return t, {'rate': (s1, s2), 'tabs': tabs, 'last': last, 'data_max': str(t['日付'].max().date())}


def online(x: pd.DataFrame, state: dict, date) -> pd.DataFrame:
    """1レース分。x は jra_ai.features_from_state の表。行の順番は保つ。"""
    day = (pd.Timestamp(date) - P0).days
    t = x.sort_values('馬番', kind='stable').copy()
    sk, ck = _keys(t)
    for i, s in enumerate(state['rate']):
        hv = [s['h'].get(k) for k in t['馬ID']]
        si = np.array([s['s'].get(k, 0.) for k in sk])
        base = np.array([q if h is None else h[0] for h, q in zip(hv, si)])
        j, r, c = [np.array([s[k].get(u, 0.) for u in col]) for k, col in (('j', t['騎手']), ('r', t['調教師']), ('c', ck))]
        ex = _expect(base + j + r + c)
        if i == 0:
            t['EH'], t['EJ'], t['ET'], t['ES'], t['EC'], t['ex'] = base, j, r, si, c, ex
            t['EN'], t['zz'] = [0. if h is None else h[1] for h in hv], base + j + r + c
        else:
            t['EH2'], t['ex2'] = base, ex
    for n, (ks, _v, _m, k, hl) in TAB.items():
        kk = k * (2. ** (day / hl) if hl else 1.)
        sn = [state['tabs'][n].get(u, (0., 0.)) for u in t[ks].itertuples(index=False, name=None)]
        t[n] = [s / (m + kk) for s, m in sn]
    la = [state['last'].get(k, ([], np.nan, [])) for k in t['馬ID']]
    for i in (1, 2, 3):
        t[f'er{i}'] = [a[0][i - 1] if len(a[0]) >= i else np.nan for a in la]
    t['EJp1'] = [a[1] for a in la]
    t['dEJ'] = t['EJ'] - t['EJp1']
    e = pd.DataFrame([(a[2] + [np.nan] * 5)[:5] for a in la], index=t.index, dtype=float)
    t['es1'], t['esm'], t['esx'] = e.iloc[:, 0], e.mean(axis=1), e.max(axis=1)
    return pd.concat([t, _near(t)], axis=1).loc[x.index]


def fit(t: pd.DataFrame, threads=0) -> list:
    """2つのモデルの平均で予想する。"""
    import lightgbm as lgb
    t = t[t['c1'].notna()]
    X, y = _design(t), t['c1'].astype(float)
    return [lgb.train(dict(J.PPARAMS, num_threads=threads, **kw), lgb.Dataset(X, y), n) for kw, n in (
        (dict(seed=1), 300), (dict(seed=2, learning_rate=.03, min_child_samples=100, feature_fraction=.35), 600))]


def make(d: pd.DataFrame, threads=0) -> dict:
    """build_jra_ai.py から。表とモデルをまとめたもの。"""
    t, st = history(d)
    return {'version': VERSION, 'feats': FEATS, 'state': st, 'models': [m.model_to_string() for m in fit(t, threads)]}


def predict(x: pd.DataFrame, b: dict, date) -> np.ndarray:
    X = _design(online(x, b['state'], date))
    return np.clip(np.mean([m.predict(X) for m in b['models']], axis=0), 0, 1)


def to_front(crm, pp) -> list:
    """🏃 ふだんは後ろなのに、今回は前に行けそう。"""
    return [bool(a >= BACK and p < FRONT) for a, p in zip(np.asarray(crm, float), np.asarray(pp, float))]


_CACHE = {}


def unpack(blob: bytes) -> dict:
    import gzip
    import pickle
    import lightgbm as lgb
    b = pickle.loads(gzip.decompress(blob))
    if b.get('version') != VERSION or b.get('feats') != FEATS:
        raise ValueError('1角の位置の表とコードの版が合っていない')
    b['models'] = [lgb.Booster(model_str=m) for m in b['models']]
    return b


def load(local_dir: str = ''):
    """表とモデル。無ければ None（隊列予想図は jra_ai の位置モデルで出す・🏃 は出ない）。"""
    import logging
    import os
    import time
    if 't' in _CACHE and time.time() - _CACHE['t'] < 6 * 3600:
        return _CACHE['v']
    v = None
    local_dir = local_dir or os.environ.get('JRA_AI_DIR', '')
    try:
        if local_dir:
            path = os.path.join(local_dir, FILE)
        else:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(os.environ['HF_REPO_ID'], FILE, repo_type='dataset', token=os.environ['HF_TOKEN'])
        with open(path, 'rb') as f:
            v = unpack(f.read())
    except Exception as e:
        logging.getLogger('keiba_ebye').warning(f'1角の位置の表を読めない（いつもの位置モデルで出す）: {e}')
    _CACHE.update(v=v, t=time.time())
    return v
