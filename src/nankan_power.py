"""南関東の AI v2（2026-12-22〜）: 馬の力・時計・騎手や厩舎の近況を、結果の蓄積から作る。

v1（src/nankan_ai.py）は馬柱1枚（前5走の着順・着差）しか見ておらず、「誰に負けたのか」「その日の馬場でその時計は速いのか」を知らなかった。
v2 は JRA の予想AI（src/jra_ai.py）と同じ部品で、南関東4場の全レースの結果から
  - 相手関係のレーティング（力 RT）… レースごとに相手の強さと着差（1000mあたりの秒）で更新。中央からの転入馬は中央での力から換算して始める
  - 時計指数 TF … 同じコースの時計から、その日の馬場の速さと相手の強さを差し引く
  - 騎手・厩舎・父の「結果 − 力から見た見込み」を最近ほど重く見た値、レースの流れ、1角の位置の予想
を作り、v1 の馬柱の項目（他場の走りはこちらにしか無い）と合わせて学習する。単勝オッズ・人気は使わない（ユーザー方針）。

本番: 毎朝 build_nankan_state.py が前日までの結果を足して表（nankan_state.pkl）を作り直し、HF Hub に置く。
モデルは nankan_ai2/ のテキスト（作り直しは research/nankan2_train.py）。検証は docs/nankan_ai2_2026-12-22.md。
"""
import json
import os
import re
import warnings

import numpy as np
import pandas as pd

from src import jra_ai as J
from src import nankan_ai as N

VERSION = 1
HIST_FILE = 'nankan_hist.csv.gz'      # HF Hub。結果の蓄積（1頭1行）
STATE_FILE = 'nankan_state.pkl'       # HF Hub。本番で引く表（毎朝）
MODEL_DIR = os.path.join(N.ROOT, 'nankan_ai2')
HIDDEN_KEEP = 200                     # 見えない不利の表に残す日数
PLACES = ('42', '43', '44', '45')
ANCHOR, QN, GN, NOISE, CAP, S0, WJ = 6.0, .05, .003, .15, .75, 1.6, .4     # 2023後半〜2024 で当てはめ
HIST_COLS = ['rid', '馬番', '枠番', '着順', '馬ID', '性齢', '斤量', '騎手', '騎手名', '調教師', '調教師名', '秒', 'c1', 'c4', '上り', '体重',
             '父', '母父', '距離', '馬場', 'レース名', 'cls', 'prize', 'y2', 'y3', 'pace']


# ─────────────────────────── 結果ページ → 1頭1行 ───────────────────────────
def to_sec(t):
    m = re.match(r'^(?:(\d+):)?(\d+(?:\.\d+)?)$', str(t).strip())
    return int(m.group(1) or 0) * 60 + float(m.group(2)) if m else np.nan


def corner_rank(text: str) -> dict:
    """'11,(9,12),3-7' → {馬番: 順位}。かっこの中（並んでいる馬）は同じ順位＝前にいる頭数＋1（db.netkeiba の通過と同じ数え方）。"""
    out, n = {}, 0
    for grp in re.findall(r'\([^)]*\)|\d+', text):
        no = [int(x) for x in re.findall(r'\d+', grp)]
        for x in no:
            out[x] = n + 1
        n += len(no)
    return out


def front_pace(laps, dist) -> float:
    """前半600m（短い距離は半分まで）の 1000m あたりの秒。laps は 200m ごと（最初だけ端数のことがある）。"""
    if len(laps) < 4 or not dist == dist:
        return np.nan
    first = dist - 200 * (len(laps) - 1)
    if not 50 <= first <= 200:
        return np.nan
    x = np.r_[0, first + 200 * np.arange(len(laps))]
    half = min(600, dist / 2)
    return float(np.interp(half, x, np.r_[0, np.cumsum(laps)]) / half * 1000)


def parse_result(html: str, past_html: str, rid: str) -> pd.DataFrame:
    """nar.netkeiba の結果ページ＋馬柱ページ（父・クラス・賞金）→ HIST_COLS の表。結果がまだなら空。"""
    tb = re.search(r'id="All_Result_Table".*?</table>', html or '', re.S)
    if not tb:
        return pd.DataFrame(columns=HIST_COLS)
    pg = N.parse_page(past_html, rid) if past_html else pd.DataFrame()
    info = pg.iloc[0] if len(pg) else {}
    sire = {int(r['馬番']): (r['父'], r['母父']) for _, r in pg.iterrows()} if len(pg) else {}
    m = re.search(r'class="RaceData01">(.*?)</div>', html, re.S)
    d1 = N._txt(m.group(1)) if m else ''
    m = re.search(r'(ダ|芝)\s*(\d{3,4})m', d1)
    if not m or m.group(1) != 'ダ':
        return pd.DataFrame(columns=HIST_COLS)
    dist = int(m.group(2))
    m = re.search(r'馬場:\s*(\S)', d1)
    baba = N.BABA_IDX.get(m.group(1)) if m else np.nan
    cor = re.findall(r'<th>\s*<strong>(\d)</strong>コーナー</th>\s*<td>(.*?)</td>', html, re.S)
    cor = [corner_rank(re.sub(r'<[^>]+>', '', v)) for _, v in cor]
    lap = re.findall(r'<tr class="HaronTime">(.*?)</tr>', html, re.S)
    lap = [to_sec(x) for x in re.findall(r'<td>([\d:.]+)</td>', lap[-1])] if lap else []
    pace = front_pace(lap, dist)
    rows = []
    for r in re.findall(r'<tr[^>]*>(.*?)</tr>', tb.group(0), re.S)[1:]:
        g = lambda p, d='': (lambda k: k.group(1).strip() if k else d)(re.search(p, r, re.S))      # noqa: E731,B023
        no = re.findall(r'<td class="Num[^"]*">\s*<div>(\d+)</div>', r)
        rk = g(r'class="Rank">([^<]*)<')
        if len(no) < 2 or not rk.isdigit():
            continue
        b = int(no[1])
        times = re.findall(r'class="RaceTime">([^<]*)<', r)
        rows.append({
            'rid': rid, '馬番': b, '枠番': int(no[0]), '着順': int(rk), '馬ID': g(r'/horse/(\w+)'), '性齢': g(r'Detail_Left">\s*([^<\s]+)'),
            '斤量': pd.to_numeric(g(r'JockeyWeight">([\d.]+)'), errors='coerce'),
            '騎手': g(r'/jockey/(?:result/recent/)?(\w+)'), '騎手名': N._txt(g(r'class="Jockey">(.*?)</td>')),
            '調教師': g(r'/trainer/(?:result/recent/)?(\w+)'), '調教師名': g(r'class="Trainer">.*?title="([^"]*)"'),
            '秒': to_sec(times[0]) if times else np.nan, 'c1': cor[0].get(b) if cor else np.nan, 'c4': cor[-1].get(b) if cor else np.nan,
            '上り': pd.to_numeric(g(r'<td class="Time (?:Bg\w+)?\s*">\s*([\d.]+)\s*</td>'), errors='coerce'),
            '体重': pd.to_numeric(g(r'class="Weight">\s*(\d+)'), errors='coerce'),
            '父': sire.get(b, ('', ''))[0], '母父': sire.get(b, ('', ''))[1], '距離': dist, '馬場': baba,
            'レース名': info.get('name', '') if len(pg) else '', 'cls': info.get('cls', np.nan) if len(pg) else np.nan,
            'prize': info.get('prize', np.nan) if len(pg) else np.nan, 'y2': int(info.get('y2', 0)) if len(pg) else 0,
            'y3': int(info.get('y3', 0)) if len(pg) else 0, 'pace': pace})
    return pd.DataFrame(rows, columns=HIST_COLS)


# ─────────────────────────── 前処理 ───────────────────────────
def class_key(cls, prize, y2, y3) -> int:
    """基準の区分。古馬は格（C3=1〜A1=8・重賞9）、2歳・3歳と格が読めないものは1着賞金の段階。"""
    b = int(np.digitize(100 if prize != prize else prize, [90, 110, 150, 200, 300, 500, 1000]))
    if y2:
        return 200 + b
    if y3:
        return 300 + b
    return int(cls) if cls == cls else 100 + b


def prep(hist: pd.DataFrame) -> pd.DataFrame:
    h = hist.copy()
    h['rid'] = h['rid'].astype(str)
    h['日付'] = pd.to_datetime(h['rid'].str[:4] + h['rid'].str[6:10], format='%Y%m%d')
    h['場'] = h['rid'].str[4:6]
    for c in ('馬ID', '騎手名', '調教師', '父', '母父', 'レース名', '性齢'):
        h[c] = h[c].fillna('').astype(str)
    for c in ('馬番', '枠番', '着順', '斤量', '秒', 'c1', 'c4', '上り', '体重', '距離', '馬場', 'cls', 'prize', 'pace'):
        h[c] = pd.to_numeric(h[c], errors='coerce').astype(float)
    h['騎手'] = h['騎手名'].map(J.clean_name)       # 見習いのころと今で ID が2つある騎手がいるので、名前で数える
    h['sf'] = 1
    h['年齢'] = pd.to_numeric(h['性齢'].str.extract(r'(\d+)')[0], errors='coerce')
    h['性'] = h['性齢'].str[0].map({'牡': 0, '牝': 1, 'セ': 2})
    h = h[h['着順'].notna()].drop_duplicates(['rid', '馬番']).sort_values(['日付', 'rid', '馬番']).reset_index(drop=True)
    g = h.groupby('rid')
    h['頭数'] = g['馬番'].transform('size')
    h['差'] = h['秒'] - g['秒'].transform('min')
    for c in ('c1', 'c4'):
        h[c] = (h[c] - 1) / (h['頭数'] - 1).clip(lower=1)
    h['上順'] = g['上り'].rank(pct=True)
    h['ck'] = [class_key(*t) for t in zip(h['cls'], h['prize'], h['y2'].fillna(0).astype(int), h['y3'].fillna(0).astype(int))]
    h['aff'] = np.nan
    for c in J.EV:
        h[c] = 0.0
    return J._keys(h)


# ─────────────────────────── 見えない不利（表示専用） ───────────────────────────
def hidden_trouble(h: pd.DataFrame) -> pd.DataFrame:
    """記録に残らない負け方をした走。build_race_flags.py（JRA）と同じ条件を南関東に当てたもの。勝率には使わない（docs/hidden_nankan_2026-12-22.md）。
    h は prep() の表。→ rid, 馬ID, 日付, 種類（展開/馬場/位置取り を ・ でつなぐ）, メモ。
      展開    : 1角で前から25%以内・前半がコース（場×距離）の平均より1σ以上速い・着順が後ろ半分
      馬場    : その日の同じ場の他のレースが差し有利なのに、4角で前30%以内・着順が後ろ60%
      位置取り: ふだん1角で前30%以内の馬が、後ろ25%に下がって後ろ半分（8頭以上）
    JRA の「着順ほど負けてない」は南関東では202頭しかおらず年で割れるので入れない（JRA でもダートは効かない）。"""
    h = h.sort_values(['馬ID', '日付', 'rid'], kind='stable').copy()
    n = h['頭数']
    fin = (h['着順'] - 1) / (n - 1).clip(lower=1)
    r = h.assign(fin=fin).groupby('rid').agg(場=('場', 'first'), 距離=('距離', 'first'), 日付=('日付', 'first'), pace=('pace', 'first'))
    g = r.groupby(['場', '距離'])['pace']
    r['fast'] = -(r['pace'] - g.transform('mean')) / g.transform('std')          # プラス＝速い流れ
    v = h.assign(fin=fin).dropna(subset=['c4', 'fin'])
    q = v.groupby('rid')
    x, y = v['c4'] - q['c4'].transform('mean'), v['fin'] - q['fin'].transform('mean')
    r['fa'] = (x * y).groupby(v['rid']).sum() / (x ** 2).groupby(v['rid']).sum().replace(0, np.nan)      # 前残りの強さ
    r['res'] = r['fa'] - r.groupby(['場', '距離'])['fa'].transform('mean')
    ok = r['res'].notna() & r['fast'].notna()
    if ok.sum() >= 100:
        r['res'] -= np.polyval(np.polyfit(r.loc[ok, 'fast'], r.loc[ok, 'res'], 1), r['fast'].fillna(0))
    d = r.groupby(['日付', '場'])['res']
    c = d.transform('count') - 1
    r['day'] = ((d.transform('sum') - r['res']) / c.replace(0, np.nan)).where(c >= 4)
    fast, day = h['rid'].map(r['fast']), h['rid'].map(r['day'])
    hab = h.groupby('馬ID')['c1'].transform(lambda s: s.shift(1).rolling(4, min_periods=2).mean())
    half = h['着順'] / n >= .5
    pace = (h['c1'] <= .25) & (fast >= 1) & half
    ch = h['着順'].astype(int).astype(str) + '着'
    hits = [('展開', pace, '速い流れを先行して' + ch), ('馬場', day.between(-.3, -.1) & (h['c4'] <= .3) & (fin >= .4) & ~pace, '差し有利の馬場で先行して' + ch),
            ('位置取り', (hab <= .3) & (h['c1'] >= .75) & (fin >= .5) & (n >= 8), 'いつもは前なのに後ろの位置から' + ch)]
    o = pd.concat([h.loc[m.fillna(False), ['rid', '馬ID', '日付']].assign(種類=k, メモ=t[m.fillna(False)]) for k, m, t in hits])
    return o.groupby(['rid', '馬ID', '日付'], as_index=False).agg({'種類': '・'.join, 'メモ': ' / '.join})


# ─────────────────────────── レーティング ───────────────────────────
def class_level(h: pd.DataFrame) -> dict:
    """{区分: 勝ち馬の水準（秒/1000m）}。勝ち時計をコース・その日の馬場・区分に分けて取り出す。C2 の勝ち馬が 0。"""
    w = h[(h['着順'] == 1) & h['秒'].notna()].drop_duplicates('rid')
    y = (w['秒'] / (w['距離'] / 1000)).values
    kc, kd = [pd.factorize(pd.MultiIndex.from_frame(w[c]))[0] for c in (['場', '距離'], ['場', '日付'])]
    ku, kv = pd.factorize(w['ck'])
    fc, fd, fk = np.zeros(kc.max() + 1), np.zeros(kd.max() + 1), np.zeros(len(kv))
    cnt = lambda k: np.bincount(k).astype(float)                                            # noqa: E731
    for _ in range(60):
        fc = np.bincount(kc, y - fd[kd] - fk[ku]) / cnt(kc)
        fd = np.bincount(kd, y - fc[kc] - fk[ku]) / (cnt(kd) + 1.0)
        fk = np.bincount(ku, y - fc[kc] - fd[kd]) / (cnt(ku) + 3.0)
    base = fk[list(kv).index(2)]
    return {int(k): float(base - v) for k, v in zip(kv, fk)}


def _start(L, jr, age, dm, dn):
    """初めて南関東を走る馬の仮の力とぶれ。中央の力 jr があれば、転入馬の平均との差の4割を足す。"""
    a = int(min(age, 4))
    if jr == jr:
        return L + dm.get(('J', a), -.8) + WJ * (jr - dn.get(('J', a), -1.0)), S0 * .8
    return L + dm.get(('N', a), -.8), S0


def rate(h: pd.DataFrame, lv: dict, jr: dict):
    """jr: {馬ID: (日の配列, その日のあとの中央ダートの力の配列)}。J.rate と同じ考え方の1面版。"""
    m = (h['差'].clip(0, 6) / (h['距離'] / 1000)).values
    ids, u = pd.factorize(h['馬ID'])
    age = h['年齢'].fillna(4).values
    day = (h['日付'] - J.DAY0).dt.days.values.astype(float)
    ck, rid = h['ck'].values, pd.factorize(h['rid'])[0]
    st = np.r_[0, np.flatnonzero(np.diff(rid)) + 1]
    en = np.r_[st[1:], len(h)]
    R, V, last = (np.full(len(u), np.nan) for _ in range(3))
    dm, dn = {}, {}
    q = [jr.get(x) for x in u]
    pre, prv, perf, inc, jrr = (np.full(len(h), np.nan) for _ in range(5))
    for a, b in zip(st, en):
        ix = np.arange(a, b)
        hh, L = ids[ix], lv.get(ck[a], 0.0)
        r, v = R[hh].copy(), V[hh].copy()
        miss = np.isnan(r)
        for i in range(len(ix)):
            if q[hh[i]] is not None:
                k = np.searchsorted(q[hh[i]][0], day[a]) - 1
                if k >= 0:
                    jrr[ix[i]] = q[hh[i]][1][k]
            if miss[i]:
                r[i], v[i] = _start(L, jrr[ix[i]], age[ix[i]], dm, dn)
        v = np.minimum(v + GN * np.where(np.isnan(last[hh]), 0, day[a] - last[hh]), S0)
        pre[ix], prv[ix] = r, np.where(miss, np.nan, v)
        ok = np.isfinite(m[ix])
        if ok.sum() < 4:
            continue
        w = 1 / (v[ok] + NOISE)
        run = (np.sum(w * (r[ok] + m[ix][ok])) + ANCHOR * L) / (w.sum() + ANCHOR) - m[ix]
        p = np.maximum(run, r - CAP)
        K = v / (v + NOISE)
        R[hh[ok]], V[hh[ok]], last[hh] = (r + K * (p - r))[ok], ((1 - K) * v + QN)[ok], day[a]
        inc[ix], perf[ix] = np.where(ok, K * (p - r), 0.0), np.where(ok, run, np.nan)
        for i in np.flatnonzero(miss & ok):                 # 初戦の馬がふつう何点下から始まるかを少しずつ覚える
            j = jrr[ix[i]]
            c = ('J' if j == j else 'N', int(min(age[ix[i]], 4)))
            bonus = WJ * (j - dn.get(c, -1.0)) if j == j else 0.0
            dm[c] = .98 * dm.get(c, -.8) + .02 * (max(run[i] - L, -3) - bonus)
            if j == j:
                dn[c] = .98 * dn.get(c, -1.0) + .02 * j
    return pre, prv, perf, inc, jrr, {'horse': pd.DataFrame({'R': R, 'V': V, 'last': last}, index=u), 'dm': dm, 'dn': dn, 'level': lv}


def jra_power(jstate: dict) -> dict:
    """JRA の表（jra_ai3_state.pkl）→ {馬ID: (日, その日のあとのダートの力)}。"""
    s = jstate['runs']
    s = s[(s['sf'] == 1) & s['RTp'].notna()].sort_values('日付')
    s = pd.DataFrame({'馬ID': s['馬ID'].astype(str), 'd': (s['日付'] - J.DAY0).dt.days, 'p': s['RT'] + s['inc'].fillna(0)})
    return {k: (g['d'].values, g['p'].values) for k, g in s.groupby('馬ID')}


# ─────────────────────────── 特徴量 ───────────────────────────
_DROP = {'oik', 'z_oik', 'k_oik', 'aff', 'away', 'sf', 'sfchg', 'late1', 'hit1', 'sick1', 'laten', 'SiWet'}
POWER_FEATS = [c for c in J.FEATS if c not in _DROP] + ['JR', 'z_JR']
PAGE_FEATS = None      # モデルの meta.json の feats が正


def page_features(pg: pd.DataFrame) -> pd.DataFrame:
    X = N.features(pg)
    X = X[[c for c in X.columns if c not in N.CAT_COLS]].astype(float)
    X.columns = ['P_' + c for c in X.columns]
    return X


def _finish(d):
    d['z_JR'] = d['JR'] - d.groupby('rid')['JR'].transform('mean')
    return d


def build(hist: pd.DataFrame, jr: dict, h=None, level=None):
    """結果の蓄積から (学習用の表, 本番用の表) を作る。h・level は全場版（src/chihou_power.py）が自分の区分と水準を渡すときだけ。"""
    h = prep(hist) if h is None else h
    hid = hidden_trouble(h[h['場'].isin(PLACES)])
    h['RT'], h['RTv'], h['RTp'], h['inc'], h['JR'], rt = rate(h, class_level(h) if level is None else level, jr)
    h['TF'], h['pz'], h['upx'] = J.time_figure(h), J.pace_figure(h), J.last3f_figure(h)
    h['res'] = (h['RTp'] - h['RT']).clip(-J.RC, J.RC)
    h['lv'] = h['RTp'].clip(-3, 3)
    h['deb'] = h['RTv'].isna()
    h = h.sort_values(['馬ID', '日付', 'rid'], kind='stable').reset_index(drop=True)
    g = h.groupby('馬ID', sort=False)['c1']
    crm = pd.concat([g.shift(k) for k in (1, 2, 3)], axis=1).mean(axis=1)
    h['sty'] = np.select([crm < .15, crm < .45, crm < .75, crm >= .75], [0, 1, 2, 3], default=4)
    h['dv'] = h['c1'] - pd.concat([g.shift(k) for k in range(1, 6)], axis=1).mean(axis=1).fillna(.5)
    h, tabs = J._tables_history(h)
    h['dbt'] = h['deb'].astype(int)
    h['ew'], h['e3'] = J.over_expected(h)
    h, dec = J._decay_history(h)
    d = J.horse_features(h)
    d = J.aftermath(d, d).copy()
    d['oik'] = np.nan
    d = _finish(J.race_features(d.sort_values(['日付', 'rid', '馬番']).reset_index(drop=True)))
    runs = h[J.RUN_COLS + ['dB', 'wet', '調教師', 'e3']].copy()
    names = hist.dropna(subset=['調教師名']).drop_duplicates('調教師', keep='last').set_index('調教師')['調教師名'].astype(str).to_dict()
    state = {'version': VERSION, 'runs': runs, 'rate': rt, 'tabs': tabs, 'dec': dec, 'jr': jr, 'trainers': names,
             'hidden': hid[hid['日付'] >= hid['日付'].max() - pd.Timedelta(days=HIDDEN_KEEP)],
             'data_max': str(h['日付'].max().date())}
    return d, state


def features_from_state(e: pd.DataFrame, state: dict, date) -> pd.DataFrame:
    """本番: 1レース分。e の列: rid 馬ID 馬番 枠番 場 距離 馬場 cls prize y2 y3 斤量 騎手 調教師 父 母父 性 年齢（行順は保つ）。"""
    date = pd.Timestamp(date)
    e = e.reset_index(drop=True).copy()
    e['oik'], e['sf'], e['aff'], e['日付'], e['頭数'], e['_o'] = np.nan, 1, np.nan, date, len(e), np.arange(len(e))
    e = J._keys(e)
    day = float((date - J.DAY0).days)
    rt = state['rate']
    ck = class_key(*e.loc[0, ['cls', 'prize', 'y2', 'y3']]) + 1000 * state.get('groups', {}).get(e.loc[0, '場'], 0)
    L = rt['level'].get(ck, rt['level'].get(ck // 1000 * 1000 + 2, 0.0))
    hs = rt['horse'].reindex(e['馬ID'])
    r, v, la = (hs[c].values.astype(float).copy() for c in ('R', 'V', 'last'))
    deb = np.isnan(r)
    jr = np.full(len(e), np.nan)
    for i, x in enumerate(e['馬ID']):
        q = state['jr'].get(x)
        k = np.searchsorted(q[0], day) - 1 if q is not None else -1
        if k >= 0:
            jr[i] = q[1][k]
        if deb[i]:
            r[i], v[i] = _start(L, jr[i], e['年齢'].fillna(4).iloc[i], rt['dm'], rt['dn'])
    v = np.minimum(v + GN * np.where(np.isnan(la), 0, day - la), S0)
    runs = state['runs']
    mine = runs[runs['馬ID'].isin(e['馬ID'])]
    late = mine[mine['日付'] >= date].sort_values('日付').groupby('馬ID')['RT'].first()     # 過去の日を作り直すとき、その後の結果を入れない
    r = np.where(e['馬ID'].isin(late.index), e['馬ID'].map(late).astype(float), r)
    e['RT'], e['RTv'], e['JR'] = r, np.where(deb, np.nan, v), jr
    past = mine[mine['日付'] < date]
    crm = e['馬ID'].map(past.sort_values(['日付', 'rid']).groupby('馬ID')['c1'].apply(lambda c: c.tail(3).mean()) if len(past) else {}).astype(float)
    e['sty'] = np.select([crm < .15, crm < .45, crm < .75, crm >= .75], [0, 1, 2, 3], default=4)
    e = J._tables_lookup(e, state['tabs'])
    e['dbt'] = deb.astype(int)
    e = J._decay_lookup(e, state['dec'], int(day))
    x = J.horse_features(pd.concat([past.drop(columns=['調教師', 'e3']), e], ignore_index=True))
    x = J.aftermath(x, runs)
    x = x[x['_o'].notna()].sort_values('_o').reset_index(drop=True)
    return _finish(J.race_features(x))


# ─────────────────────────── 本番の予想 ───────────────────────────
def with_form(out: dict, x: pd.DataFrame, runs: pd.DataFrame, date) -> dict:
    """予想の結果に、騎手（jf）と厩舎（sf）の直近60日の調子を付ける（表示専用）。"""
    for key, col in (('jf', '騎手'), ('sf', '調教師')):
        for b, f in zip(x['馬番'], J.jockey_form({'runs': runs}, x[col], date, col=col)):
            out[int(b)][key] = f
    return out


_M = {}


def read_model(path, version):
    try:
        import lightgbm as lgb
        meta = json.load(open(os.path.join(path, 'meta.json'), encoding='utf-8'))
        b = lambda f: lgb.Booster(model_file=os.path.join(path, f))               # noqa: E731
        return (meta, [b(f) for f in meta['files']], b(meta['pos'])) if meta['version'] == version else None
    except Exception:
        return None


def read_state(name, version, label):
    """HF Hub の表。読めないか版が違えば None。"""
    try:
        import pickle
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(repo_id=os.environ['HF_REPO_ID'], filename=name, repo_type='dataset', token=os.environ.get('HF_TOKEN'))
        s = pickle.load(open(p, 'rb'))
        return s if s.get('version') == version else None
    except Exception as e:
        print(f'{label}の表が読めません（{e}）。')
        return None


def load_model():
    if 'm' not in _M:
        _M['m'] = read_model(MODEL_DIR, VERSION)
    return _M['m']


def load_state():
    """HF Hub の nankan_state.pkl（同じ実行の中では1回だけ読む）。読めなければ None。"""
    if 's' not in _M:
        _M['s'] = read_state(STATE_FILE, VERSION, '南関東')
    return _M['s']


def entries(horses: list, pg: pd.DataFrame, rid: str) -> pd.DataFrame:
    """出馬表（src/nankan.parse_shutuba の馬）と馬柱（nankan_ai.parse_page）を馬番で合わせる。"""
    p = pg.set_index('馬番')
    n = len(horses)
    rows = []
    for h in horses:
        r = p.loc[h['馬番']]
        rows.append({'rid': rid, '馬ID': h['馬ID'], '馬番': float(h['馬番']), '枠番': float(h['枠番']), '場': rid[4:6], '距離': float(r['dist']),
                     '馬場': N.BABA_IDX.get(r['baba'], np.nan), 'cls': r['cls'], 'prize': r['prize'], 'y2': int(r['y2']), 'y3': int(r['y3']),
                     '斤量': h['斤量'] if h['斤量'] else np.nan, '騎手': J.clean_name(h.get('騎手', '')), '調教師': h.get('調教師ID', ''), '父': r['父'], '母父': r['母父'],
                     '性': {'牡': 0, '牝': 1, 'セ': 2}.get(h['性齢'][:1], np.nan), '年齢': float(h['年齢'] or 4), 'レース名': r['name']})
    return pd.DataFrame(rows).assign(n=n)


def predict(horses: list, past_html: str, rid: str, state=None, model=None) -> dict:
    """→ {馬番: {'w': 勝率, 't': 3着内率, 'rt': 力, 'tf': 時計指数（近走の平均）, 'pp': 1角の位置の予想, 'jf'/'sf': 騎手・厩舎の調子}}。使えなければ {}。"""
    model, state = model or load_model(), state or load_state()
    if not model or not state or not past_html:
        return {}
    meta, boosters, pos = model
    pg = N.parse_page(past_html, rid)
    ok = set(pg.loc[~pg['取消'], '馬番']) if len(pg) else set()
    hs = [h for h in horses if not h.get('取消') and h['馬番'] in ok and h.get('馬ID')]
    if len(hs) < 2:
        return {}
    pg = pg[pg['馬番'].isin([h['馬番'] for h in hs])].reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        date = f'{rid[:4]}-{rid[6:8]}-{rid[8:10]}'
        x = features_from_state(entries(hs, pg, rid), state, date)
        x = J.add_pos(x, pos.predict(J.pos_design(x)))
        P = page_features(pg)
        P.index = pg['馬番'].astype(int)
        P = P.reindex(x['馬番'].astype(int)).reset_index(drop=True)
        X = pd.concat([x.reset_index(drop=True), P], axis=1)[meta['feats']].astype('float32')
        z = J.raw_score(boosters, X)
    n = len(x)
    w = J.race_softmax(meta['k'] * z, np.array([0]), np.array([n]))
    t = J.place_prob(w, np.full(n, n), meta['place'])
    t = np.maximum(J.to_top3(t, 3), w)
    f = lambda v: None if v != v else round(float(v), 2)                                    # noqa: E731
    out = {int(b): {'w': float(a), 't': float(c), 'rt': f(r), 'tf': f(tf), 'pp': f(pp), 'jr': f(jr)}
           for b, a, c, r, tf, pp, jr in zip(x['馬番'], w, t, x['RT'], x['TFmean'], x['pp'], x['JR'])}
    from src.urare import adjust
    ure = adjust(x, 'nankan')                  # 売れすぎの人気馬の材料（オッズなし・表示専用）
    if ure is not None:
        for b, u in zip(x['馬番'], ure):
            out[int(b)]['ure'] = float(u)
    hid = state.get('hidden')                 # 前走かどうかは馬柱の日付と照らして src/nankan.py が決める
    if hid is not None:
        hid = hid[(hid['日付'] < pd.Timestamp(date)) & hid['馬ID'].isin(x['馬ID'])].sort_values('日付').groupby('馬ID').tail(1).set_index('馬ID')
        for b, i in zip(x['馬番'], x['馬ID']):
            if i in hid.index:
                out[int(b)]['hid'] = (hid.at[i, '日付'].date(), hid.at[i, '種類'], hid.at[i, 'メモ'])
    return with_form(out, x, state['runs'], date)
