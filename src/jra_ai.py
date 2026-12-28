"""JRA の予想AI（2026-12-22〜・平地と障害で別モデル）。◎・勝率・複勝率はこのモジュールが出す。

考え方
  1. 相手関係のレーティング: レースごとに「誰にどれだけ差をつけたか（1000mあたりの着差）」から馬の力を更新する。
     勝ち時計から測ったクラスごとの水準に固定するので、未勝利馬とG1馬を同じ物差しで比べられる（古馬2勝クラスの勝ち馬が0）。
     強い相手に小さく負けた馬は上がり、弱い相手に勝っただけの馬は大きくは上がらない。芝・ダート・障害で別々に持つ。
  2. 時計指数 TF: 同じコースの過去の時計から、その日の馬場の速さと相手の強さを差し引いた時計。
  3. 騎手・厩舎・血統: 「馬の力から見込まれる走り」を差し引いた上乗せ分だけを使う。
  4. 学習は「そのレースの1着・2着・3着の順」を直接当てる（LightGBM・レース内 softmax を3着まで重ねる。重み 1 / .5 / .25）。
  5. v2026-12-22e で足したもの: 相手のその後（前走で戦った馬たちが、その後どれだけ力を上げたか）・1角の位置を当てる専用モデル・
     前走のペースと位置・上がりの質・出遅れや不利の記録・所属と輸送・季節。
単勝オッズ・人気は特徴量にも◎の決め方にも使わない（ユーザー方針）。検証は docs/jra_ai_2026-12-22.md と docs/jra_ai_v2_2026-12-22.md。

学習と本番の値のずれを防ぐため、馬ごとの特徴量（horse_features）とレース内の比較（race_features）は
学習・本番とも同じ関数を通す。本番に要るのは build_state() が作る表（state）だけで、毎週作り直す。
"""
import functools
import re

import numpy as np
import pandas as pd

VERSION = 3                         # 特徴量の並びや意味を変えたら上げる（モデルと表の組が合っているかの確認用）
STATE_FILE = 'jra_ai3_state.pkl'    # HF Hub。馬の過去走・レーティング・騎手などの表（毎週）
MODEL_FILE = 'jra_ai3_model.pkl'    # HF Hub。学習済みモデル
SURF = {'芝': 0, 'ダート': 1, '障害': 2}
BABA = {'良': 0, '稍重': 1, '稍': 1, '重': 2, '不良': 3, '不': 3}
OIK = {'S': 3, 'A': 3, 'B': 2, 'C': 1, 'D': 0}
QN, GN = 0.1, 0.003             # 1走ごと・1日ごとに増える「力の変わりぶん」
S0, NOISE, CAP = 1.6, 0.15, 0.5     # レーティングの分散の上限・1走のばらつき・1回の大敗で下げる上限
RC = 1.5                            # 「見込みより走った/走らなかった」の上限
RUN_COLS = ['rid', '日付', '馬ID', '馬番', '枠番', '頭数', '場', 'sf', '距離', '馬場', 'cls', '着順', '差', '斤量',
            '騎手', '体重', 'c1', 'c4', '上順', 'RT', 'RTp', 'TF', 'J', 'レース名', 'inc', 'pz', 'upx', 'late', 'hit', 'sick']
EV = ['late', 'hit', 'sick']         # JRA公式の記録（jra_events.csv）: 出遅れ・不利・疾病
VEN = {v: i for i, v in enumerate(['札幌', '函館', '福島', '新潟', '東京', '中山', '中京', '京都', '阪神', '小倉'])}
REGION = {'東京': 0, '中山': 0, '福島': 0, '新潟': 0, '京都': 1, '阪神': 1, '中京': 1, '小倉': 1, '札幌': 2, '函館': 2}


# ─────────────────────────── 前処理 ───────────────────────────
def prep_history(df: pd.DataFrame) -> pd.DataFrame:
    """学習データ(zip の CSV・全部文字列)を、このモジュールが使う列だけの表にする。"""
    from src.utils import classify_race_class
    num = lambda c: pd.to_numeric(df[c], errors='coerce') if c in df.columns else np.nan  # noqa: E731
    h = pd.DataFrame({
        'rid': df['レースID'].astype(str).str.replace(r'\.0$', '', regex=True),
        '日付': pd.to_datetime(df['日付'], format='mixed', errors='coerce'),
        '馬ID': df['馬ID'].astype(str).str.replace(r'\.0$', '', regex=True).str.zfill(10),
        '馬番': num('馬番'), '枠番': num('枠番'), '場': df['競馬場'].astype(str),
        'sf': df['芝/ダート'].map(SURF), '距離': num('距離'), '馬場': df['馬場'].map(BABA),
        '着順': num('着順'), '差': num('タイム差'), '秒': num('走破タイム秒'), '斤量': num('斤量'),
        '騎手': df['騎手'].map(clean_name), '調教師': df['調教師'].map(clean_name),
        '父': ped_names(df['父']), '母父': ped_names(df['母父']), '母': ped_names(df['母']) if '母' in df.columns else '',
        '体重': num('当日馬体重'), '上り': num('上り'), 'レース名': df['レース名'].astype(str), 'pace': num('前半ペース値'),
    })
    # 所属（東=美浦 0 / 西=栗東 1）は調教師名の頭の [東]/[西] から。付いていない行は同じ調教師のいちばん多い方
    a = df['調教師'].astype(str).str.extract(r'^\[(.)\]')[0].map({'東': 0.0, '西': 1.0})
    h['aff'] = a.fillna(h['調教師'].map(a.groupby(h['調教師']).mean().round()))
    sa = df['性齢'].astype(str)
    h['性'] = sa.str[0].map({'牡': 0, '牝': 1, 'セ': 2})
    h['年齢'] = pd.to_numeric(sa.str.extract(r'(\d+)')[0], errors='coerce')
    names = h['レース名'].drop_duplicates()
    h['cls'] = h['レース名'].map(dict(zip(names, names.map(classify_race_class)))).astype(float)
    ps = df['通過'].astype(str)
    h['c1'] = pd.to_numeric(ps.str.extract(r'^(\d+)')[0], errors='coerce')
    h['c4'] = pd.to_numeric(ps.str.extract(r'(\d+)$')[0], errors='coerce')
    h = h.dropna(subset=['日付', '着順', 'sf', '距離']).sort_values(['日付', 'rid', '馬番']).reset_index(drop=True)
    g = h.groupby('rid')
    h['頭数'] = g['馬番'].transform('size')
    h['c1'] = (h['c1'] - 1) / (h['頭数'] - 1).clip(lower=1)
    h['c4'] = (h['c4'] - 1) / (h['頭数'] - 1).clip(lower=1)
    h['上順'] = g['上り'].rank(pct=True)
    amn, amx = g['年齢'].transform('min').values, g['年齢'].transform('max').values
    h['ck'] = [class_key(c, a, b, m) for c, a, b, m in zip(h['cls'].values, amn, amx, h['日付'].dt.month.values)]
    return h


def attach_events(h: pd.DataFrame, path: str) -> pd.DataFrame:
    """JRA公式の記録を 出遅れ late・不利 hit・疾病 sick（0/1）にして付ける。ファイルが無ければ全部 0。"""
    import os
    for c in EV:
        h[c] = 0.0
    if not path or not os.path.exists(path):
        return h
    e = pd.read_csv(path, dtype=str).fillna('')
    e['馬番'] = pd.to_numeric(e['馬番'], errors='coerce')
    e = e[e['馬番'] > 0]
    t = (e['フラグ'] + ' ' + e['内容']).groupby([e['レースID'], e['馬番']]).agg(' '.join)
    x = pd.Series(t.reindex(pd.MultiIndex.from_frame(h[['rid', '馬番']])).fillna('').values, index=h.index)
    for c, w in zip(EV, ('出遅れ|発進不良|立上', '不利|被害|受け', '鼻出血|細動|跛行')):
        h[c] = x.str.contains(w) * 1.0
    return h


def ped_names(x: pd.Series) -> pd.Series:
    """血統の名前の表記をそろえる（同じ父が「ドレフォン」と「ドレフォンDrefong(米)」に割れていた・2026-12-22）。"""
    from src.pedigree import key
    x = x.astype(str)
    return x.map({v: key(v) for v in x.unique()})


def clean_name(s) -> str:
    s = re.sub(r'^\[.+?\]\s*', '', str(s))
    return re.sub(r'[☆▲△◇★\s\u3000]', '', s)


# ─────────────────────────── レーティング ───────────────────────────
ANCHOR = 6.0     # クラスの基準の重み（出走馬1頭ぶんがおよそ 1.0〜1.5）


def class_key(cls, age_min, age_max, month):
    """基準の区分。同じクラスでも 2歳 / 3歳限定（前半・後半）/ 古馬 で水準が違う。"""
    a = 2 if age_max <= 2 else ((3 if month <= 6 else 4) if age_max <= 3 else 5)
    return int(a * 10 + (cls if cls == cls else 1))


def class_level(h: pd.DataFrame) -> dict:
    """{芝0/ダ1/障2: {区分: 勝ち馬の水準（秒/1000m・大きいほど強い）}}。

    勝ち時計を「コース」「その日の場の速さ」「区分」に分けて、区分の差だけを取り出す。古馬2勝クラスの勝ち馬が 0。"""
    w = h[h['着順'] == 1].drop_duplicates('rid')
    out = {}
    for s in (0, 1, 2):
        q = w[(w['sf'] == s) & w['秒'].notna()].copy()
        q['y'] = q['秒'] / (q['距離'] / 1000)
        kc, kd = [pd.factorize(pd.MultiIndex.from_frame(q[c]))[0] for c in (['場', '距離'], ['場', '日付'])]
        ku, kv = pd.factorize(q['ck'])
        fc, fd, fk = np.zeros(kc.max() + 1), np.zeros(kd.max() + 1), np.zeros(len(kv))
        y = q['y'].values
        cnt = lambda k: np.bincount(k).astype(float)                                        # noqa: E731
        for _ in range(60):
            fc = np.bincount(kc, y - fd[kd] - fk[ku]) / cnt(kc)
            fd = np.bincount(kd, y - fc[kc] - fk[ku]) / (cnt(kd) + 1.0)
            fk = np.bincount(ku, y - fc[kc] - fd[kd]) / (cnt(ku) + 3.0)
        base = fk[list(kv).index(53)] if 53 in kv else 0.0
        out[s] = {int(k): float(base - v) for k, v in zip(kv, fk)}
    return out


def race_level(lv, s, ck):
    d = lv[s]
    if ck in d:
        return d[ck]
    near = [v for k, v in d.items() if k % 10 == ck % 10]
    return float(np.mean(near)) if near else 0.0


def _prior_level(dm, s, age, other, L):
    """初めて走る馬場での仮の力。初出走なら「同じ年齢の初出走馬は勝ち馬の水準から平均どれだけ下か」。"""
    base = L + dm[s].get(int(age) if age < 4 else 4, -0.8)
    return base if np.isnan(other) else 0.5 * other + 0.5 * base


def rate(h: pd.DataFrame, lv: dict):
    """時系列に1レースずつ更新する。各行に「そのレースの前の力」RT・ぶれ RTv・「そのレースでの走り」RTp・「その1走で動いた力」inc を付ける。"""
    km = (h['距離'] / 1000).values
    m = (h["差"].clip(0, 6) / km).values
    sf = h['sf'].astype(int).values
    ids, hid_u = pd.factorize(h['馬ID'])
    age = h['年齢'].fillna(4).values
    day = (h['日付'] - pd.Timestamp('2022-01-01')).dt.days.values.astype(float)
    ck = h['ck'].values
    rid = pd.factorize(h['rid'])[0]
    st = np.r_[0, np.flatnonzero(np.diff(rid)) + 1]
    en = np.r_[st[1:], len(h)]
    H = len(hid_u)
    R, V, last = np.full((H, 3), np.nan), np.full((H, 3), np.nan), np.full(H, np.nan)
    dm = [{}, {}, {}]
    pre, prv, perf, inc = (np.full(len(h), np.nan) for _ in range(4))
    for a, b in zip(st, en):
        ix = np.arange(a, b)
        hh, s = ids[ix], sf[a]
        L = race_level(lv, s, ck[a])
        r, v, miss, deb = _current(R[hh], V[hh], last[hh], day[a], s, age[ix], dm, L)
        pre[ix] = r
        prv[ix] = np.where(deb, np.nan, v)
        ok = np.isfinite(m[ix])
        if ok.sum() < 4:
            continue
        w = 1 / (v[ok] + NOISE)
        lev = (np.sum(w * (r[ok] + m[ix][ok])) + ANCHOR * L) / (w.sum() + ANCHOR)   # レースの水準（勝ち馬の力の見積もり）
        run = lev - m[ix]
        p = np.maximum(run, r - CAP)
        K = v / (v + NOISE)
        R[hh[ok], s] = (r + K * (p - r))[ok]
        V[hh[ok], s] = ((1 - K) * v + QN)[ok]
        last[hh] = day[a]
        inc[ix] = np.where(ok, K * (p - r), 0.0)
        perf[ix] = np.where(ok, run, np.nan)
        for j in np.flatnonzero(deb & ok):
            k = int(age[ix[j]]) if age[ix[j]] < 4 else 4
            dm[s][k] = 0.98 * dm[s].get(k, -0.8) + 0.02 * (max(run[j] - L, -3) if run[j] == run[j] else 0)
    st_ = pd.DataFrame(np.c_[R, V, last], index=hid_u, columns=['R0', 'R1', 'R2', 'V0', 'V1', 'V2', 'last'])
    return pre, prv, perf, inc, {'horse': st_, 'dm': dm, 'level': lv}


def _current(R, V, last, day, s, age, dm, L):
    """その日時点の力 r とぶれ v。R,V は (頭数, 3)。"""
    r, v = R[:, s].copy(), V[:, s].copy()
    miss = np.isnan(r)
    if s == 2:                                   # 障害: 平地の力は使わない（別モデルで別の項目として見る）
        other = np.full(len(r), np.nan)
    else:
        other = R[:, 1 - s]
    fill = np.array([_prior_level(dm, s, a, o, L) for a, o in zip(age, other)]) if miss.any() else r
    r = np.where(miss, fill, r)
    v = np.where(miss, np.where(np.isnan(other), S0, S0 * 0.8), v)
    gap = np.where(np.isnan(last), 0, day - last)
    v = np.minimum(v + GN * gap, S0)
    return r, v, miss, miss & np.isnan(other)


def time_figure(h: pd.DataFrame) -> np.ndarray:
    """時計指数（秒/1000m・大きいほど速い）。レース後に決まる値で、使うのは次走以降。"""
    sec = h['秒'] / (h['距離'] / 1000)
    top = h['着順'] <= 5
    rr = pd.DataFrame({'rid': h['rid'], '日付': h['日付'], 'v': h['場'], 's': h['sf'], 'k': h['距離'],
                       'sec': sec.where(top), 'lev': h['RT'].where(top)}
                      ).groupby('rid', sort=False).agg({'日付': 'first', 'v': 'first', 's': 'first', 'k': 'first',
                                                        'sec': 'mean', 'lev': 'mean'}).reset_index()
    rr['x'] = rr['sec'] + rr['lev'].fillna(0.0)
    rr = rr.sort_values(['日付', 'rid'])
    rr['par'] = rr.groupby(['v', 's', 'k'])['x'].transform(
        lambda x: x.shift(1).ewm(halflife=60, min_periods=5).mean())
    rr['e'] = (rr['x'] - rr['par']).clip(-3, 3)
    g = rr.groupby(['日付', 'v', 's'])['e']
    n = g.transform('count')
    rr['tv'] = (g.transform('median') * n / (n + 1.5)).fillna(0.0)
    mp = rr.set_index('rid')
    return (h['rid'].map(mp['par']) + h['rid'].map(mp['tv']) - sec).clip(-6, 3).values


def pace_figure(h: pd.DataFrame) -> np.ndarray:
    """前半の速さ（同じコースのそれまでの平均より何σ速いか・大きいほど速い流れ）。レース後に決まる値で、使うのは次走以降。"""
    r = h.drop_duplicates('rid')[['rid', '日付', '場', 'sf', '距離', 'pace']].sort_values(['日付', 'rid'])
    g = r.groupby(['場', 'sf', '距離'])['pace']
    mu, sd = g.transform(lambda x: x.shift(1).expanding(8).mean()), g.transform(lambda x: x.shift(1).expanding(8).std())
    r['pz'] = -((r['pace'] - mu) / sd).clip(-3, 3)
    return h['rid'].map(r.set_index('rid')['pz']).values


def last3f_figure(h: pd.DataFrame) -> np.ndarray:
    """上がりの質: そのレースの平均より何秒速かったか＋メンバーの力。"""
    g = h.groupby('rid')
    return ((g['上り'].transform('mean') - h['上り']).clip(-4, 3) + .6 * g['RT'].transform('mean')).values


def course_par(h: pd.DataFrame) -> dict:
    """(場, 馬場面, 距離) → 基準の時計（秒/1000m・力が 0 の馬に直した値）。当日の馬場の速さを言うために使う（夕刊・表示専用）。"""
    top = h[(h['着順'] <= 5) & h['秒'].notna() & h['RT'].notna()]
    r = pd.DataFrame({'日付': top['日付'], 'rid': top['rid'], 'v': top['場'].astype(str), 's': top['sf'], 'k': top['距離'],
                      'x': top['秒'] / (top['距離'] / 1000) + top['RT']})
    r = r.groupby('rid').agg({'日付': 'first', 'v': 'first', 's': 'first', 'k': 'first', 'x': 'mean'}).sort_values('日付')
    return {(v, int(s), int(k)): float(g.ewm(halflife=60).mean().iloc[-1])
            for (v, s, k), g in r.groupby(['v', 's', 'k'])['x'] if len(g) >= 8}


# ─────────────────────────── 騎手・厩舎・血統・枠の表 ───────────────────────────
#  名前: (キー列, 値の列, なまし, 絞り込み)
TABLES = {
    'J': (['jp', '騎手'], 'res', 100, None), 'Tr': (['jp', '調教師'], 'res', 100, None),
    'JT': (['jp', '騎手', '調教師'], 'res', 60, None),
    'TrDeb': (['jp', '調教師'], 'lv', 15, 'deb'), 'SiDeb': (['父', 'sf'], 'lv', 20, 'deb'),
    'Si': (['父', 'sf', 'dB'], 'res', 150, None), 'BMS': (['母父', 'sf'], 'res', 150, None),
    'SiWet': (['父', 'sf', 'wet'], 'res', 150, None),
    'Draw': (['場', 'sf', '距離', '枠番'], 'res', 60, None),
    'Sty': (['場', 'sf', 'dB', 'sty'], 'res', 80, None),
    # 1角の位置が馬のふだんの位置からどれだけずれるか（負=前に行く）
    'PJ': (['騎手'], 'dv', 30, None), 'PT': (['調教師'], 'dv', 30, None), 'PS': (['父'], 'dv', 30, None),
    'PC': (['場', 'sf', '距離', '枠番'], 'dv', 20, None),
}


# 最近ほど重く見る表（v3・2026-12-22）: 結果 − 力（RT）だけで見た見込み。(キー列, 値の列, 重みが半分になる日数, なまし)
#  上の表 J などは全期間の「走りの質」の平均で、いまの勝ち切る力の差を拾いきれていなかった。
DTABLES = {
    'Jw': (['jp', '騎手'], 'ew', 300, 60), 'J3': (['jp', '騎手'], 'e3', 300, 60), 'Js': (['jp', '騎手'], 'e3', 45, 30),
    'Jr': (['jp', '騎手'], 'res', 300, 60), 'T3': (['jp', '調教師'], 'e3', 300, 60), 'Ts': (['jp', '調教師'], 'e3', 60, 30),
    'Sw': (['父', 'sf'], 'ew', 400, 100), 'Sd': (['父', 'dbt'], 'e3', 400, 60),
}
DAY0 = pd.Timestamp('2022-01-01')
KRT = 2.4                           # 力だけで勝率を出すときの尖り具合（2022後半〜2023で当てはめ）


def over_expected(h: pd.DataFrame):
    """(1着 − 力だけの勝率, 3着内 − 力だけの3着内率)。レース後に決まる値で、使うのは翌日以降。"""
    s = pd.factorize(h['rid'])[0]
    e = np.exp(KRT * h['RT'].fillna(0.0).values)
    p = e / np.bincount(s, e)[s]
    q = p ** .8
    q = np.clip(3 * q / np.bincount(s, q)[s], 0, .93)
    fin = h['着順'].notna()
    return np.where(fin, (h['着順'] == 1) - p, np.nan), np.where(fin, (h['着順'] <= 3) - q, np.nan)


def _decay_history(x):
    """DTABLES の値を各行に「前日まで」で付け、本番用に (重みつきの合計, 重み, 最後の日) を返す。"""
    last = {}
    day = (x['日付'] - DAY0).dt.days.values
    for name, (keys, val, hl, k) in DTABLES.items():
        gid, uniq = pd.factorize(pd.MultiIndex.from_frame(x[keys]))
        v = x[val].values.astype(float)
        a = pd.DataFrame({'g': gid, 'd': day, 's': np.where(np.isnan(v), 0.0, v), 'n': (~np.isnan(v)).astype(float)})
        a = a.groupby(['g', 'd'])[['s', 'n']].sum().reset_index()
        out, A, B, pg, pd_ = np.zeros(len(a)), 0.0, 0.0, -1, 0
        tab = {}
        for i, (g, d, sv, n) in enumerate(zip(a['g'].values, a['d'].values, a['s'].values, a['n'].values)):
            if g != pg:
                if pg >= 0:
                    tab[tuple(uniq[pg])] = (A, B, pd_)
                A = B = 0.0
            else:
                f = .5 ** ((d - pd_) / hl)
                A, B = A * f, B * f
            out[i] = A / (B + k)
            A, B, pg, pd_ = A + sv, B + n, g, int(d)
        if pg >= 0:
            tab[tuple(uniq[pg])] = (A, B, pd_)
        a['o'] = out
        x[name] = pd.DataFrame({'g': gid, 'd': day}).merge(a[['g', 'd', 'o']], on=['g', 'd'], how='left')['o'].values
        last[name] = tab
    return x, last


def _decay_lookup(x, last, day):
    for name, (keys, _v, hl, k) in DTABLES.items():
        o = []
        for t in x[keys].itertuples(index=False, name=None):
            A, B, d = last[name].get(tuple(t), (0.0, 0.0, day))
            f = .5 ** (max(day - d, 0) / hl)
            o.append(A * f / (B * f + k))
        x[name] = o
    return x


def _keys(x):
    x['jp'] = (x['sf'] == 2).astype(int)
    x['dB'] = np.digitize(x['距離'], [1301, 1601, 2001])
    x['wet'] = (x['馬場'].fillna(0) >= 2).astype(int)
    return x


def _tables_history(x):
    """各行に「前日まで」の値を付け、最後の時点の表を返す。"""
    last = {}
    for name, (keys, val, k, cond) in TABLES.items():
        z = x if cond is None else x[x[cond]]
        z = z[z[val].notna()]
        g = z.groupby(keys + ['日付'], observed=True)[val].agg(['sum', 'count']).reset_index().sort_values('日付')
        gg = g.groupby(keys, observed=True)
        mu = -0.5 if val == 'lv' else 0.0
        g['v'] = (gg['sum'].cumsum() + k * mu) / (gg['count'].cumsum() + k)
        a = x[keys + ['日付']].copy()
        a['i'] = np.arange(len(a))
        a = a.sort_values('日付', kind='stable')
        for c in keys:                                     # merge_asof はキーの型が揃っている必要がある
            if a[c].dtype != g[c].dtype:
                g[c] = g[c].astype(a[c].dtype)
        mm = pd.merge_asof(a, g[keys + ['日付', 'v']], on='日付', by=keys, allow_exact_matches=False)
        x[name] = mm.set_index('i')['v'].reindex(range(len(x))).fillna(mu).values
        last[name] = {(k_ if isinstance(k_, tuple) else (k_,)): float(v)
                      for k_, v in g.groupby(keys, observed=True)['v'].last().items()}
    return x, last


def _tables_lookup(x, last):
    for name, (keys, val, _, _c) in TABLES.items():
        mu = -0.5 if val == 'lv' else 0.0
        d = last[name]
        x[name] = [d.get(tuple(t), mu) for t in x[keys].itertuples(index=False, name=None)]
    return x


# ─────────────────────────── 馬ごとの特徴量（学習・本番 共通） ───────────────────────────
def horse_features(x: pd.DataFrame) -> pd.DataFrame:
    """x は馬ごとの過去走＋今回の行（今回の行は結果の列が NaN）。shift で「その走より前」だけを使う。"""
    x = x.sort_values(['馬ID', '日付', 'rid'], kind='stable').reset_index(drop=True)
    g = x.groupby('馬ID', sort=False)
    sh = lambda c, k: g[c].shift(k)                                                         # noqa: E731
    TF = np.stack([sh('TF', k).values for k in range(1, 6)], 1).astype(float)
    RP = np.stack([sh('RTp', k).values for k in range(1, 6)], 1).astype(float)
    SF = np.stack([sh('sf', k).values for k in range(1, 6)], 1).astype(float)
    C5 = np.stack([sh('c1', k).values for k in range(1, 6)], 1).astype(float)
    C1 = C5[:, :3]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        o = {'TF1': TF[:, 0], 'TF2': TF[:, 1], 'TF3': TF[:, 2], 'TFmax': np.nanmax(TF, 1), 'TFmean': np.nanmean(TF, 1),
             'TFmed': np.nanmedian(TF, 1), 'TFsame': np.nanmax(np.where(SF == x['sf'].values[:, None], TF, np.nan), 1),
             'RP1': RP[:, 0], 'RP2': RP[:, 1], 'RPmax': np.nanmax(RP, 1), 'RPmean': np.nanmean(RP, 1),
             'cr1': C1[:, 0], 'crm': np.nanmean(C1, 1), 'c1min': np.nanmin(C5, 1), 'c1mean': np.nanmean(C5, 1)}
    o.update({f'c1_{k}': C5[:, k - 1] for k in range(2, 6)})
    for k, v in o.items():
        x[k] = v
    x['RPtrend'] = x['RP1'] - x['RPmean']
    x['c4_1'], x['ag1'], x['ag2'] = sh('c4', 1), sh('上順', 1), sh('上順', 2)
    x['push'] = x['cr1'] - x['c4_1']
    x['fin1'] = (sh('着順', 1) - 1) / (sh('頭数', 1) - 1).clip(lower=1)
    x['fin2'] = (sh('着順', 2) - 1) / (sh('頭数', 2) - 1).clip(lower=1)
    # 通算（今回より前）
    done = x['着順'].notna().astype(float)
    for c, v in (('_w', (x['着順'] == 1) * 1.0), ('_t', (x['着順'] <= 3) * 1.0), ('_n', done)):
        x[c] = v
        x[c] = g[c].cumsum() - x[c]
    x['cw'], x['cn'] = x['_w'], x['_n']
    x['cwr'], x['ct3'] = (x['_w'] + .3) / (x['_n'] + 4), (x['_t'] + .9) / (x['_n'] + 4)
    x['sn'] = x.groupby(['馬ID', 'sf']).cumcount()

    def past_mean(val, keys):
        v = x[val]
        t = pd.DataFrame({'s': v.fillna(0.0), 'n': v.notna() * 1.0})
        gg = t.groupby([x[k] for k in keys])
        s, n = gg['s'].cumsum() - t['s'], gg['n'].cumsum() - t['n']
        return (s / n.where(n > 0)).values, n.values
    x['res'] = (x['RTp'] - x['RT']).clip(-RC, RC)
    x['dfit'], x['dn'] = past_mean('TF', ['馬ID', 'sf', 'dB'])
    x['vfit'], x['vn'] = past_mean('res', ['馬ID', '場', 'sf'])
    x['wfit'], x['wn'] = past_mean('res', ['馬ID', 'sf', 'wet'])
    # 障害用: 平地でのいちばん良い走り（今回より前）と、障害で3着以内に来た回数
    flat = x['RTp'].where(x['sf'] < 2)
    x['fb'] = flat.groupby(x['馬ID']).cummax().groupby(x['馬ID']).shift(1)
    x['fb'] = x.groupby('馬ID')['fb'].ffill()
    jt = ((x['着順'] <= 3) & (x['sf'] == 2)) * 1.0
    x['jt'] = jt.groupby(x['馬ID']).cumsum() - jt
    x['RTcar'] = g['RTp'].cummax().groupby(x['馬ID']).shift(1)
    x['RTcar'] = x.groupby('馬ID')['RTcar'].ffill()
    x['d_dist'] = x['距離'] - sh('距離', 1)
    x['n365'] = (x['日付'] - sh('日付', 1)).dt.days.clip(upper=365)
    x['Jchg'] = x['J'] - sh('J', 1)
    x['Jnew'] = np.where(sh('騎手', 1).isna(), np.nan, (x['騎手'] != sh('騎手', 1)) * 1.0)
    x['dkin'] = x['斤量'] - sh('斤量', 1)
    x['dcls'] = x['cls'] - sh('cls', 1)
    x['sfchg'] = np.where(sh('sf', 1).isna(), np.nan, (x['sf'] != sh('sf', 1)) * 1.0)
    x = x.copy()                                            # 列を足し続けて細切れになった表をまとめる
    x['wt1'] = sh('体重', 1)
    x['dwt'], x['n365b'] = x['wt1'] - sh('体重', 2), (sh('日付', 1) - sh('日付', 2)).dt.days.clip(upper=365)
    x['stay'] = (x['場'] == sh('場', 1)) * 1.0
    x['month'] = x['日付'].dt.month.astype(float)
    reg = x['場'].map(REGION).astype(float)
    x['away'] = np.where(x['aff'].isna(), np.nan, np.where(reg == 2, 2.0, (x['aff'] != reg) * 1.0))
    for c in EV:
        x[c + '1'] = sh(c, 1)
    v = x['late'].fillna(0.0)
    x['laten'] = v.groupby(x['馬ID']).cumsum() - v
    # 前走のペースと位置（正 = 速い流れを前で受けた／遅い流れを後ろで受けた ＝ きつい競馬）
    for k in (1, 2):
        x[f'pz{k}'] = sh('pz', k)
        x[f'pc{k}'] = x[f'pz{k}'] * (.5 - C5[:, k - 1])
    roll = lambda s, n, f: getattr(s.groupby(x['馬ID']).shift(1).groupby(x['馬ID']).rolling(n, min_periods=1), f)().droplevel(0).reindex(x.index)  # noqa: E731,E501
    x['pcm'] = roll(x['pz'] * (.5 - x['c1']), 4, 'mean')
    x['up1'], x['upm'], x['upmax'] = sh('upx', 1), roll(x['upx'], 4, 'mean'), roll(x['upx'], 5, 'max')
    x['pno'], x['psf'] = sh('馬番', 1) / sh('頭数', 1), sh('sf', 1)
    x['sty'] = np.select([x['crm'] < .15, x['crm'] < .45, x['crm'] < .75, x['crm'] >= .75], [0, 1, 2, 3], default=4)
    return x


def aftermath(x: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """相手のその後: 前走・2走前・3走前で戦った馬たちが、その後（今回の前日まで）に力をどれだけ動かしたか。

    前走の相手がその後走れば、前走は着順ほど悪くなかった（逆もある）と見直せる。x は horse_features の後の表（馬・日付順）。
    runs は全馬の過去走（rid 日付 馬ID sf inc 着順）。各走のあと6走ぶんまで数える。"""
    g = x.groupby('馬ID', sort=False)
    prev = {k: (g['rid'].shift(k), g['sf'].shift(k), g['頭数'].shift(k), g['inc'].shift(k)) for k in (1, 2, 3)}
    want = pd.unique(pd.concat([prev[k][0] for k in (1, 2, 3)]).dropna())
    r = runs[['rid', '日付', '馬ID', 'sf', 'inc', '着順']]
    r = r[r['馬ID'].isin(r.loc[r['rid'].isin(want), '馬ID'])].sort_values(['馬ID', 'sf', '日付', 'rid'], kind='stable')
    h2 = r.groupby(['馬ID', 'sf'], sort=False, observed=True)
    base = r['rid'].isin(want).values
    ev = []
    for k in range(1, 7):
        d, i, f = h2['日付'].shift(-k), h2['inc'].shift(-k), h2['着順'].shift(-k)
        m = base & d.notna().values
        ev.append(pd.DataFrame({'rid': r['rid'].values[m], 'd': d.values[m], 'inc': i.fillna(0.0).values[m], 'n': float(k == 1),
                                'w': (f.values[m] == 1) * float(k == 1), 't': (f.values[m] <= 3) * float(k == 1)}))
    C = ['inc', 'n', 'w', 't']
    e = pd.concat(ev).astype({'rid': object}).groupby(['rid', 'd'])[C].sum().reset_index().sort_values(['rid', 'd'], kind='stable')
    e[C] = e.groupby('rid')[C].cumsum()
    e = e.astype({'rid': object}).sort_values('d', kind='stable')
    o = pd.DataFrame(index=x.index)
    for k in (1, 2, 3):
        q = pd.DataFrame({'rid': prev[k][0].values, 'd': x['日付'].values, 'i': np.arange(len(x))})
        q = q[q['rid'].notna()].astype({'rid': object}).sort_values('d', kind='stable')
        m = pd.merge_asof(q, e, on='d', by='rid', allow_exact_matches=False).set_index('i')[C].reindex(range(len(x))).fillna(0.0)
        a = m['inc'].values
        for j in range(1, k):                               # 自分の途中の走は引く
            a = a - np.where(prev[j][1].values == prev[k][1].values, prev[j][3].fillna(0.0).values, 0.0)
        has = prev[k][0].notna().values
        o[f'aft{k}'] = np.where(has, a / (prev[k][2].values.astype(float) - 1).clip(1), np.nan)
        if k == 1:
            o['aftn'] = np.where(has, m['n'].values, np.nan)
            o['aftw'] = np.where(has, (m['w'].values + .21) / (m['n'].values + 3), np.nan)
            o['aftp'] = np.where(has, (m['t'].values + .63) / (m['n'].values + 3), np.nan)
    o['RP1b'], o['RP2b'] = x['RP1'] + o['aft1'].fillna(0.0), x['RP2'] + o['aft2'].fillna(0.0)
    return pd.concat([x, o], axis=1)


ABS = ['RT', 'RTv', 'TF1', 'TF2', 'TF3', 'TFmax', 'TFmean', 'TFmed', 'TFsame', 'RP1', 'RP2', 'RPmax', 'RPmean', 'RPtrend',
       'cr1', 'crm', 'c4_1', 'ag1', 'ag2', 'push', 'fin1', 'fin2', 'cw', 'cn', 'cwr', 'ct3', 'sn', 'dfit', 'dn', 'vfit', 'vn',
       'wfit', 'wn', 'RTcar', 'd_dist', 'n365', 'Jchg', 'Jnew', 'dkin', 'dcls', 'sfchg', 'wt1', 'J', 'Tr', 'JT', 'TrDeb',
       'SiDeb', 'Si', 'BMS', 'SiWet', 'Draw', 'Sty', '馬番', '枠番', '頭数', '距離', 'sf', '馬場', 'cls', '斤量', '性', '年齢',
       'oik', 'aft1', 'aft2', 'aft3', 'aftn', 'aftw', 'aftp', 'RP1b', 'RP2b', 'pz1', 'pc1', 'pz2', 'pc2', 'pcm', 'up1', 'upm', 'upmax',
       'late1', 'hit1', 'sick1', 'laten', 'aff', 'away', 'month', 'stay', 'dwt', 'n365b'] + list(DTABLES)
REL = ['RT', 'TF1', 'TF2', 'TF3', 'TFmax', 'TFmean', 'TFmed', 'TFsame', 'RP1', 'RP2', 'RPmax', 'RPmean', 'RPtrend', 'RTcar',
       'dfit', 'crm', 'cr1', 'fin1', 'ag1', 'cwr', 'ct3', 'cw', 'J', 'Tr', 'JT', 'TrDeb', 'SiDeb', 'Si', '斤量', '年齢', 'wt1', 'oik',
       'aft1', 'RP1b', 'RP2b', 'aftw', 'aftp', 'pc1', 'pcm', 'up1', 'upm', 'upmax', 'dwt'] + list(DTABLES)


def race_features(d: pd.DataFrame) -> pd.DataFrame:
    """レース内の比較（平均との差・順位）と、展開の材料。"""
    g = d.groupby('rid', sort=False)
    new = {}
    for c in REL:
        new['z_' + c] = d[c] - g[c].transform('mean')
        new['k_' + c] = g[c].rank(pct=True)
    new['RTgap'] = d['RT'] - g['RT'].transform('max')
    front = (d['crm'] < .15) * 1.0
    new['nfront'] = front.groupby(d['rid']).transform('sum')
    new['solo'] = front * (3 - new['nfront']).clip(lower=0)
    new['pin'] = d['馬番'] / d['頭数']
    top = g['RT'].transform('max')
    r = g['RT'].rank(ascending=False, method='first')
    second = d['RT'].where(r == 2).groupby(d['rid']).transform('max')
    new['fld'], new['fsd'] = g['RT'].transform('mean'), g['RT'].transform('std')
    new['RTgap2'] = np.where(d['RT'] == top, d['RT'] - second, d['RT'] - top)
    return pd.concat([d, pd.DataFrame(new, index=d.index)], axis=1)


POS = ['pp', 'ppk', 'ppz', 'ppgap', 'ppfront', 'ppstr']      # 1角の位置の予想（add_pos が付ける）
FEATS = (ABS + ['z_' + c for c in REL] + ['k_' + c for c in REL] + ['RTgap', 'nfront', 'solo', 'pin', 'fld', 'fsd', 'RTgap2'] + POS)


# ─────────────────────────── 1角の位置を当てるモデル ───────────────────────────
#  0 = 先頭・1 = 最後方。学習外で実際の位置との相関 0.56（過去3走の平均をそのまま使うと 0.48）。
PF = ['cr1', 'c1_2', 'c1_3', 'c1_4', 'c1_5', 'c1min', 'c1mean', 'c4_1', 'd_dist', 'psf', 'pno', 'PJ', 'PT', 'PS', 'PC', '馬番', '頭数',
      '距離', 'sf', '年齢', '性', 'n365', 'wt1', 'cls', 'TF1', 'RT', '馬場', '斤量', 'pin', 'ven', 'z_cr1', 'k_cr1', 'z_c1mean', 'k_c1mean',
      'z_c1min', 'k_c1min', 'nf', 'nf1']
PPARAMS = dict(objective='l2', learning_rate=.05, num_leaves=31, min_child_samples=200, feature_fraction=.5, bagging_fraction=.8,
               bagging_freq=1, lambda_l2=10, verbose=-1)


def pos_design(d: pd.DataFrame) -> pd.DataFrame:
    x = {c: d[c] for c in PF if c in d.columns}
    x['ven'] = d['場'].astype(str).map(VEN).astype(float)
    g = d['rid']
    for c in ('c1mean', 'c1min'):
        q = d[c].groupby(g)
        x['z_' + c], x['k_' + c] = d[c] - q.transform('mean'), q.rank(pct=True)
    x['nf'] = (d['c1mean'] < .2).groupby(g).transform('sum').astype(float)
    x['nf1'] = (d['cr1'] < .1).groupby(g).transform('sum').astype(float)
    return pd.DataFrame(x, index=d.index)[PF].astype('float32')


def fit_pos(d: pd.DataFrame, threads=0, rounds=300):
    import lightgbm as lgb
    t = d[(d['sf'] < 2) & d['c1'].notna()]
    return lgb.train(dict(PPARAMS, seed=1, num_threads=threads), lgb.Dataset(pos_design(t), t['c1'].astype(float)), rounds)


def add_pos(d: pd.DataFrame, pp) -> pd.DataFrame:
    """位置の予想 pp から、隊列順・先頭との差・前に行く馬の数と強さを付ける。"""
    d = d.drop(columns=[c for c in POS if c in d.columns])
    p = pd.Series(np.asarray(pp, float), index=d.index)
    g = p.groupby(d['rid'])
    k = g.rank(method='first')
    lo, sec = g.transform('min'), p.where(k == 2).groupby(d['rid']).transform('max')
    w = np.exp(1.5 * d['RT'].fillna(-1.5))
    o = pd.DataFrame({'pp': p, 'ppk': g.rank(), 'ppz': p - lo, 'ppgap': np.where(p == lo, sec - p, lo - p),
                      'ppfront': (p < .25).groupby(d['rid']).transform('sum').astype(float),
                      'ppstr': ((p < .35) * w).groupby(d['rid']).transform('sum') / w.groupby(d['rid']).transform('sum')}, index=d.index)
    return pd.concat([d, o], axis=1)


def pos_history(d: pd.DataFrame, threads=0) -> pd.DataFrame:
    """学習用: 半年ごとに「それより前」だけで位置のモデルを作り直して、全部の行に学習外の予想を付ける。"""
    pp = pd.Series(np.nan, index=d.index)
    cuts = pd.date_range('2022-07-01', d['日付'].max() + pd.DateOffset(months=6), freq='6MS')
    X = pos_design(d)
    for a, b in zip(cuts[:-1], cuts[1:]):
        te = (d['sf'] < 2) & (d['日付'] >= a) & (d['日付'] < b)
        if te.any():
            pp[te] = fit_pos(d[d['日付'] < a], threads, 300 if a > pd.Timestamp('2023-06-01') else 150).predict(X[te])
    return add_pos(d, pp)


#  想定ペース: 予想した位置の並びから、前半が同じコースの平均より何σ速いか（pz）を当てる。
#  2025〜2026 の学習外で実際との相関 芝 0.39・ダート 0.34（前走の先行馬の数から出していた旧方式は 0.33・0.26）。表示専用。
PACE_F = ['p0', 'p1', 'p2', 'p3', 'f', 'f2', 'st', 'n', 'fld', '距離', 'cls', '馬場', 'pjl', 'nf']
PACE_CUT = [(-.5, '超スローペース', '💤'), (-.2, 'スローペース', '🐢'), (.2, '平均ペース', '➖'), (.55, 'ハイペース', '⚡'), (99, '超ハイペース', '🔥')]


def pace_design(d: pd.DataFrame) -> pd.DataFrame:
    """1レース1行。d は add_pos の後の表。"""
    d = d.sort_values(['rid', 'pp'], kind='stable')
    g = d.groupby('rid', sort=False)
    k = g.cumcount()
    r = g.agg(sf=('sf', 'first'), 距離=('距離', 'first'), n=('頭数', 'first'), f=('ppfront', 'first'), st=('ppstr', 'first'),
              fld=('fld', 'first'), cls=('cls', 'first'), 馬場=('馬場', 'first'), kn=('c1mean', 'count'), pjl=('PJ', 'first'))
    for i in range(4):
        r[f'p{i}'] = d[k == i].set_index('rid')['pp'].reindex(r.index)
    r['f2'], r['nf'] = (d['pp'] < .3).groupby(d['rid']).sum(), (d['crm'] < .2).groupby(d['rid']).sum()
    return r


def fit_pace(d: pd.DataFrame, threads=0) -> dict:
    import lightgbm as lgb
    d = d[(d['sf'] < 2) & d['pp'].notna()]
    r = pace_design(d)
    r['y'] = d.drop_duplicates('rid').set_index('rid')['pz'].reindex(r.index)
    r = r[r['y'].notna() & (r['kn'] >= 5)]
    kw = dict(objective='l2', learning_rate=.03, num_leaves=8, min_child_samples=60, feature_fraction=.6, lambda_l2=5, verbose=-1, seed=1,
              num_threads=threads)
    return {s: lgb.train(kw, lgb.Dataset(q[PACE_F].astype('float32'), q['y'].astype(float)), 200) for s, q in r.groupby('sf')}


# ─────────────────────────── 学習用の表 / 本番用の state ───────────────────────────
def build(h: pd.DataFrame, oik: pd.DataFrame = None):
    """全履歴 h から (学習用の表, state) を作る。"""
    h = _keys(h.copy())
    for c in EV:
        if c not in h.columns:
            h[c] = 0.0
    h['RT'], h['RTv'], h['RTp'], h['inc'], rt = rate(h, class_level(h))
    h['TF'], h['pz'], h['upx'] = time_figure(h), pace_figure(h), last3f_figure(h)
    h['res'] = (h['RTp'] - h['RT']).clip(-RC, RC)
    h['lv'] = h['RTp'].clip(-3, 3)
    h['deb'] = h['RTv'].isna()
    # 脚質は表 Sty のキーなので先に（過去3走の1角の位置の平均）
    h = h.sort_values(['馬ID', '日付', 'rid'], kind='stable').reset_index(drop=True)
    g = h.groupby('馬ID', sort=False)['c1']
    crm = pd.concat([g.shift(k) for k in (1, 2, 3)], axis=1).mean(axis=1)
    h['sty'] = np.select([crm < .15, crm < .45, crm < .75, crm >= .75], [0, 1, 2, 3], default=4)
    c5 = pd.concat([g.shift(k) for k in range(1, 6)], axis=1).mean(axis=1)
    h['dv'] = h['c1'] - c5.fillna(.5)
    h, tabs = _tables_history(h)
    h['dbt'] = h['RTv'].isna().astype(int)
    h['ew'], h['e3'] = over_expected(h)
    h, dec = _decay_history(h)
    d = horse_features(h)
    d = aftermath(d, d)
    d = d.copy()
    d['oik'] = np.nan
    if oik is not None:
        o = oik.drop_duplicates(['rid', '馬番']).set_index(['rid', '馬番'])['oik']
        d['oik'] = o.reindex(pd.MultiIndex.from_frame(d[['rid', '馬番']])).values
    d = race_features(d.sort_values(['日付', 'rid', '馬番']).reset_index(drop=True))
    runs = h[RUN_COLS + ['dB', 'wet', '調教師']]
    runs = runs[runs['馬ID'].isin(runs.loc[runs['日付'] >= runs['日付'].max() - pd.Timedelta(days=1200), '馬ID'])].copy()
    for c in runs.columns:                       # 置き場所の節約
        if c in ('騎手', 'レース名', '場'):
            runs[c] = runs[c].astype('category')
        elif runs[c].dtype == 'float64' and c not in ('RT', 'RTp', 'TF', 'J', 'inc', 'pz', 'upx'):
            runs[c] = runs[c].astype('float32')
    sib = h[h['deb'] & (h['sf'] < 2) & ~h['母'].isin(['', '不明', 'nan'])] if '母' in h.columns else h.iloc[:0].assign(母='')
    sib = pd.DataFrame({'母': sib['母'], '馬ID': sib['馬ID'], '日付': sib['日付'], '着順': sib['着順'].astype(int),
                        't0': (sib['着順'] <= 3) * 1.0 - np.minimum(3 / sib['頭数'], 1)}).reset_index(drop=True)
    state = {'version': VERSION, 'runs': runs.reset_index(drop=True), 'rate': rt, 'tabs': tabs, 'dec': dec, 'data_max': str(h['日付'].max().date()),
             'par': course_par(h), 'sib': sib,
             'names': {'騎手': sorted(h['騎手'].unique()), '調教師': sorted(h['調教師'].unique())}}
    return d, state


def features_from_state(entries: pd.DataFrame, state: dict, date) -> pd.DataFrame:
    """本番: 1レース分の出走馬から特徴量を作る。

    entries の列: rid 馬ID 馬番 枠番 場 sf 距離 馬場 cls 斤量 騎手 調教師 父 母父 性 年齢 oik aff（行順は保つ）。"""
    date = pd.Timestamp(date)
    e = _keys(entries.copy())
    e['日付'] = date
    e['頭数'] = len(e)
    e['_o'] = np.arange(len(e))
    hs = state['rate']['horse'].reindex(e['馬ID'])
    s = int(e['sf'].iloc[0])
    ck = class_key(e['cls'].iloc[0], e['年齢'].min(), e['年齢'].max(), date.month)
    L = race_level(state['rate']['level'], s, ck)
    day = float((date - pd.Timestamp('2022-01-01')).days)
    # 過去の日の作り直し（振り返りの補完）で、その日以降の結果が力に入らないようにする
    R3, V3, la = hs[['R0', 'R1', 'R2']].values.astype(float), hs[['V0', 'V1', 'V2']].values.astype(float), hs['last'].values.astype(float)
    late = state['runs'][state['runs']['馬ID'].isin(e['馬ID']) & (state['runs']['日付'] >= date) & (state['runs']['sf'] == s)]
    r, v, _, deb = _current(R3, V3, la, day, s, e['年齢'].fillna(4).values, state['rate']['dm'], L)
    if len(late):
        first = late.sort_values('日付').groupby('馬ID')['RT'].first()
        r = np.where(e['馬ID'].isin(first.index), e['馬ID'].map(first).astype(float), r)
    e['RT'], e['RTv'] = r, np.where(deb, np.nan, v)
    past = state['runs']
    past = past[past['馬ID'].isin(e['馬ID']) & (past['日付'] < date)]
    g = past.sort_values(['日付', 'rid']).groupby('馬ID')['c1']
    crm = e['馬ID'].map(g.apply(lambda c: c.tail(3).mean())) if len(past) else pd.Series(np.nan, index=e.index)
    crm = crm.astype(float)
    e['sty'] = np.select([crm < .15, crm < .45, crm < .75, crm >= .75], [0, 1, 2, 3], default=4)
    e = _tables_lookup(e, state['tabs'])
    e['dbt'] = e['RTv'].isna().astype(int)
    e = _decay_lookup(e, state['dec'], int(day))
    past = past.astype({'騎手': object, 'レース名': object, '場': object})
    x = horse_features(pd.concat([past, e], ignore_index=True))
    x = aftermath(x, state['runs'].astype({'場': object}))
    x = x[x['_o'].notna()].sort_values('_o').reset_index(drop=True)
    return race_features(x)


# ─────────────────────────── モデル ───────────────────────────
def groups(rid):
    r = np.asarray(rid)
    s = np.r_[0, np.flatnonzero(r[1:] != r[:-1]) + 1]
    return s, np.diff(np.r_[s, len(r)])


def race_softmax(z, s, n):
    m = np.repeat(np.maximum.reduceat(z, s), n)
    e = np.exp(z - m)
    return e / np.repeat(np.add.reduceat(e, s), n)


SEEDS = (1, 2, 3)
PARAMS = dict(learning_rate=.02, num_leaves=31, min_child_samples=150, feature_fraction=.25, bagging_fraction=.8,
              bagging_freq=1, lambda_l2=10, verbose=-1)


STAGE = (1.0, .5, .25)               # 1着・2着・3着を当てることの重み


def fit_booster(tr, feats, rounds, va=None, seed=1, threads=0, params=None):
    import lightgbm as lgb
    s, n = groups(tr['rid'])
    pos = tr['着順'].values.astype(float)
    y = (pos == 1) * 1.0

    def obj(z, _):
        e = np.exp(z - np.repeat(np.maximum.reduceat(z, s), n))
        g, h, alive = np.zeros(len(z)), np.zeros(len(z)), np.ones(len(z))
        for k, w in zip((1, 2, 3), STAGE):                # k着の馬を、まだ残っている馬の中から当てる
            ea = e * alive
            p = ea / np.maximum(np.repeat(np.add.reduceat(ea, s), n), 1e-12)
            yk = (pos == k) * 1.0
            c = np.repeat(np.add.reduceat(yk, s), n)       # 同着のときは頭数ぶん
            g += w * (p * c - yk)
            h += w * (c > 0) * p * (1 - p)
            alive = alive * (pos != k)
        return g, np.maximum(h, 1e-4)
    kw = dict(PARAMS, **(params or {}), objective=obj, seed=seed, num_threads=threads)
    D = lgb.Dataset(tr[feats].astype('float32'), y, free_raw_data=False)
    if va is None:
        return lgb.train(kw, D, rounds)
    sv, nv = groups(va['rid'])
    yv = (va['着順'] == 1).values

    def ev(z, _):
        return 'll', -np.log(np.clip(race_softmax(z, sv, nv)[yv], 1e-9, 1)).mean(), False
    return lgb.train(kw, D, rounds, valid_sets=[lgb.Dataset(va[feats].astype('float32'), yv * 1.0, reference=D)],
                     feval=ev, callbacks=[lgb.early_stopping(100, verbose=False)])


def raw_score(models, X):
    return np.mean([m.predict(X, num_iteration=m.best_iteration or None) for m in models], axis=0)


def fit_scale(z, rid, y):
    """勝率の尖り具合。検証期間で決める。"""
    from scipy.optimize import minimize_scalar
    s, n = groups(rid)
    y = np.asarray(y, bool)
    return float(minimize_scalar(lambda k: -np.log(np.clip(race_softmax(k * z, s, n)[y], 1e-9, 1)).mean(),
                                 bounds=(.2, 3), method='bounded').x)


def place_prob(p, n, coef):
    """勝率 p と頭数 n から3着内率。coef は学習外の予測に当てはめたロジスティック回帰。"""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    L = np.log(p / (1 - p))
    n = np.asarray(n, float)
    z = coef[0] + coef[1] * L + coef[2] * np.log(n) + coef[3] * L * L
    q = 1 / (1 + np.exp(-z))
    return np.clip(np.maximum(q, p + (1 - p) * p * .5), 0, .98)


# ─────────────────────────── 障害（条件付きロジット） ───────────────────────────
JF = ['力', '時計', '初障害', '障害2戦目', '平地の力', '初障害×平地の力', '休み明け', '年齢', '牝', '前に行く', '斤量', '障害の3着内率',
      '調教', '騎手', '厩舎']


def to_top3(t, k: float) -> np.ndarray:
    """1レース分の3着内率を、合計が k（ふつう3）になるようにそろえる。掛け算でそろえると強い馬が100%近くまで上がりすぎるので、オッズ比を全馬同じだけ動かす。"""
    L = np.log(np.clip(t, 1e-6, 1 - 1e-6) / (1 - np.clip(t, 1e-6, 1 - 1e-6)))
    if len(L) <= k:
        return np.clip(t, 0, .97)
    a, b = -20.0, 20.0
    for _ in range(50):
        c = (a + b) / 2
        a, b = (c, b) if (1 / (1 + np.exp(-(L + c)))).sum() < k else (a, c)
    return 1 / (1 + np.exp(-(L + c)))


def jump_design(d: pd.DataFrame) -> pd.DataFrame:
    """障害レースの項目（レース内の平均との差）。1年160Rほどしか無いので少ない項目だけにする。"""
    g = d['rid']
    f = pd.DataFrame(index=d.index)
    f['力'] = d['RT']
    f['時計'] = d.groupby(g)['TFsame'].transform(lambda v: v.fillna(v.min())).fillna(0.0)
    f['初障害'] = (d['sn'] == 0) * 1.0
    f['障害2戦目'] = (d['sn'] == 1) * 1.0
    f['平地の力'] = d['fb'].fillna(0.0)
    f['初障害×平地の力'] = f['平地の力'] * f['初障害']
    f['休み明け'] = (d['n365'] >= 90) * 1.0
    f['年齢'] = d['年齢'].clip(3, 10)
    f['牝'] = (d['性'] == 1) * 1.0
    f['前に行く'] = d['crm'].fillna(.5)
    f['斤量'] = d['斤量']
    f['障害の3着内率'] = np.where(d['sn'] > 0, (d['jt'] + .9) / (d['sn'] + 4), .225)
    f['調教'] = d['oik'].fillna(2)
    f['騎手'], f['厩舎'] = d['J'], d['Tr']
    return (f - f.groupby(g).transform('mean'))[JF].astype(float)


def fit_jump(d: pd.DataFrame, l2=10.0) -> np.ndarray:
    from scipy.optimize import minimize
    X = jump_design(d)
    sd = X.std(0).values + 1e-9
    X = X.values / sd
    y = (d['着順'] == 1).values
    s, n = groups(d['rid'])

    def f(b):
        p = race_softmax(X @ b, s, n)
        return -np.log(p[y]).sum() + l2 * (b ** 2).sum(), -(X.T @ (y - p)) + 2 * l2 * b
    return minimize(f, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B').x / sd


# ─────────────────────────── 予想 ───────────────────────────
#  特徴量の束（◎の根拠の文章用）
FAMILY = {
    '力の比較': ['RT', 'RTv', 'RP1', 'RP2', 'RPmax', 'RPmean', 'RTcar', 'RTgap', 'RTgap2', 'fld', 'fsd', 'RP1b', 'RP2b'],
    '相手のその後': ['aft1', 'aft2', 'aft3', 'aftn', 'aftw', 'aftp'], '上がりの質': ['up1', 'upm', 'upmax'], '前走の流れ': ['pz1', 'pc1', 'pz2', 'pc2', 'pcm'],
    '出遅れ・不利': ['late1', 'hit1', 'sick1', 'laten'], '輸送・滞在': ['aff', 'away', 'stay'],
    '時計': ['TF1', 'TF2', 'TF3', 'TFmax', 'TFmean', 'TFmed', 'TFsame'],
    '近走の内容': ['RPtrend', 'fin1', 'fin2', 'ag1', 'ag2', 'push', 'c4_1', 'cw', 'cwr', 'ct3'],
    '騎手': ['J', 'JT', 'Jchg', 'Jnew', 'Jw', 'J3', 'Js', 'Jr'], '厩舎': ['Tr', 'TrDeb', 'T3', 'Ts'],
    '血統': ['Si', 'SiDeb', 'BMS', 'SiWet', 'Sw', 'Sd'],
    '距離の適性': ['dfit', 'dn', 'd_dist', '距離'], 'コース・枠': ['vfit', 'vn', 'Draw', '馬番', '枠番', 'pin', 'sf', 'sfchg', 'sn'],
    '展開': ['cr1', 'crm', 'Sty', 'nfront', 'solo'] + POS, '道悪の適性': ['wfit', 'wn', '馬場'], '斤量': ['斤量', 'dkin'],
    '調教': ['oik'], '間隔': ['n365', 'n365b', 'month'], '年齢・キャリア': ['年齢', '性', 'cn', 'wt1', 'dwt', '頭数'], '相手のクラス': ['cls', 'dcls'],
}
_FAM_OF = {f: k for k, v in FAMILY.items() for f in v}


def explain(models, X: pd.DataFrame, k: float) -> list:
    """各馬の [(束の名前, メンバー平均との差)]。大きい順。"""
    c = np.mean([m.predict(X, pred_contrib=True, num_iteration=m.best_iteration or None) for m in models], axis=0)[:, :-1] * k
    c = c - c.mean(0)
    fam = pd.Series([_FAM_OF.get(f[2:] if f[:2] in ('z_', 'k_') else f, 'その他') for f in X.columns])
    t = pd.DataFrame(c.T).groupby(fam.values).sum().T
    return [sorted(((a, round(float(b), 3)) for a, b in r.items()), key=lambda q: -q[1]) for _, r in t.iterrows()]


SIB_K, SIB_C, COM_C = 4.0, 1.6, 2.1      # 学習外の新馬戦 902R で当てはめ


@functools.lru_cache(maxsize=1)
def debut_comments() -> dict:
    """netkeiba の調教の短評 → その短評の馬がデビュー戦で3着内に来た割合（頭数から見た見込みとの差・なまし付き）。2022〜2026 の新馬 1,505R。"""
    import json
    import os
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'debut_comment.json'), encoding='utf-8') as f:
            return json.load(f)['comment']
    except (OSError, ValueError, KeyError):
        return {}


def siblings(state: dict, dams, ids, date) -> pd.DataFrame:
    """同じ母の兄姉（この日より前に JRA の平地でデビューした馬）のデビュー戦。n 頭数・t3 3着内の数・s 頭数から見た見込みとの差（なまし付き）。"""
    q = state.get('sib')
    out = pd.DataFrame({'n': 0, 't3': 0, 's': 0.0}, index=range(len(dams)))
    if q is None or not len(q):
        return out
    q = q[(q['日付'] < pd.Timestamp(date)) & q['母'].isin([d for d in dams if d not in ('', '不明', 'nan')])]
    for i, (d, h) in enumerate(zip(dams, ids)):
        x = q[(q['母'] == d) & (q['馬ID'] != h)]
        if len(x):
            out.loc[i] = [len(x), int((x['着順'] <= 3).sum()), x['t0'].sum() / (len(x) + SIB_K)]
    return out


def debut_shift(e: pd.DataFrame, x: pd.DataFrame, state: dict, date):
    """全馬が初出走のレースだけ、兄姉のデビュー戦の成績と調教の短評で勝率を動かす（docs/debut_2026-12-22.md）。それ以外のレースは None。
    2戦目以降は本人の走りの方がずっと確かで、兄姉を足しても当たりは良くならなかった。"""
    if int(x['sf'].iloc[0]) > 1 or x['cn'].fillna(0).max() > 0:
        return None
    n = len(e)
    s = siblings(state, e['母'].astype(str).tolist() if '母' in e.columns else [''] * n, e['馬ID'].astype(str).tolist(), date)
    tb = debut_comments()
    c = e['短評'].map(lambda v: tb.get(v, 0.0)).astype(float).values if '短評' in e.columns else np.zeros(n)
    s = s.assign(d_sib=SIB_C * s['s'].astype(float), d_com=COM_C * c)
    return s if (s['d_sib'] != 0).any() or (c != 0).any() else None


def notes(x: pd.DataFrame) -> list:
    """走る前に分かっていた材料を1頭ずつ「力上位|前走負け|…」に。振り返りの「穴馬の激走理由」だけに使う（勝率・◎には使わない）。
    6番人気以下 86,510頭（2024〜2026）で、オッズ以上に来たのは 力上位 と この場○ だけ。芝→ダ・休み明け・叩き2戦目・昇級・格上帰り は3年ともオッズほど来ない。
    docs/ana_2026-12-27.md"""
    n = x['cn'].fillna(0)
    q = {'力上位': (x['k_RT'] >= .75) & (n >= 1), '時計上位': (x['k_TFmax'] >= .75) & (n >= 2), 'この場○': (x['vfit'] > 0) & (x['vn'] >= 2),
         '渋馬場○': (x['wet'] >= 1) & (x['wfit'] > 0) & (x['wn'] >= 1), '前走負け': x['fin1'] >= .4, '前走好走': x['fin1'] <= .2,
         '芝→ダ': (x['sf'] == 1) & (x['psf'] == 0), 'ダ→芝': (x['sf'] == 0) & (x['psf'] == 1), '休み明け': x['n365'] >= 90,
         '叩き2戦目': (x['n365b'] >= 90) & (x['n365'] <= 45), '昇級': x['dcls'] > 0, '格上帰り': x['dcls'] < 0,
         '距離延長': x['d_dist'] >= 200, '距離短縮': x['d_dist'] <= -200, '初出走': n == 0}
    return ['|'.join(k for k, v in q.items() if bool(v.iloc[i])) for i in range(len(x))]


def predict_race(entries: pd.DataFrame, state: dict, model: dict, date, bias: dict = None, rated=None, pos=None) -> pd.DataFrame:
    """1レース分。entries と同じ行順で 勝率 win・3着内率 place・レーティング・根拠を返す。オッズは受け取らない。
    bias（src/track_bias.py: bias_of）を渡すと、平地は馬場の偏りを勝率に反映する。win0 は反映する前の勝率。
    rated: 海外馬がいる G1 だけ渡す国際レーティング（行順・無い馬は NaN・src/overseas.py）。海外馬の勝率だけに使う。
    pos: 1角の位置の予想の表（src/jra_pos.py: load）。隊列（pp）と 🏃（fwd）の表示だけに使い、勝率には使わない。"""
    x = features_from_state(entries, state, date)
    s = np.array([0]); n = np.array([len(x)])
    pace = ure = None
    if int(x['sf'].iloc[0]) == 2:
        D = jump_design(x)
        z = D.values @ model['jump']
        c = D * model['jump']
        why = [sorted(((a, round(float(b), 3)) for a, b in r.items()), key=lambda q: -q[1]) for _, r in c.iterrows()]
        coef = model['place_jump']
    else:
        x = add_pos(x, model['pos'].predict(pos_design(x)))
        pr = pace_design(x)
        if pr['kn'].iloc[0] >= 5:
            v = float(model['pace'][int(x['sf'].iloc[0])].predict(pr[PACE_F].astype('float32'))[0])
            lab, em = next((b, c) for a, b, c in PACE_CUT if v < a)
            pace = {'z': round(v, 2), 'label': lab, 'emoji': em, 'front': int((x['pp'] < .3).sum()), 'n': len(x)}
        X = x[FEATS].astype('float32')
        z = model['k'] * raw_score(model['flat'], X)
        why = explain(model['flat'], X, model['k'])
        coef = model['place_flat']
        from src.urare import adjust
        ure = adjust(x, 'jra')                               # 売れすぎの人気馬の材料（オッズなし・表示専用）
    p0 = p = race_softmax(z, s, n)
    sb = debut_shift(entries.reset_index(drop=True), x, state, date)
    if sb is not None:
        q0 = p0
        p0 = p0 * np.exp(sb['d_sib'].values + sb['d_com'].values)
        p0 = p = p0 / p0.sum()
        for nm, c in (('兄姉', 'd_sib'), ('調教の短評', 'd_com')):
            dv = sb[c].values - float(q0 @ sb[c].values)
            why = [sorted(w + [(nm, round(float(b), 3))], key=lambda q: -q[1]) for w, b in zip(why, dv)]
    if rated is not None and int(x['sf'].iloc[0]) < 2:
        from src import overseas as O
        v4 = np.asarray(rated, float) + np.where(entries['性'].values == 1, O.FILLY, 0)
        dv = O.shift(p0, [O.is_foreign(i) for i in entries['馬ID']], v4, x['cn'].fillna(0).values > 0)
        if dv.any():
            p0 = p0 * np.exp(dv)
            p0 = p = p0 / p0.sum()
            why = [sorted(w + [('国際レーティング', round(float(b), 3))], key=lambda q: -q[1]) if b else w for w, b in zip(why, dv)]
    if bias and int(x['sf'].iloc[0]) < 2:
        from src import track_bias as T
        dv = T.shift(bias, x['crm'], x['馬番'])
        p = p0 * np.exp(dv)
        p = p / p.sum()
        why = [sorted(w + [('馬場の偏り', round(float(b), 3))], key=lambda q: -q[1]) for w, b in zip(why, dv)]
    if int(x['sf'].iloc[0]) < 2:
        # コースの癖の残り（中山の芝だけ・v2026-12-26c・docs/nakayama_shiba_2026-12-26.md）
        from src import track_bias as T
        dv = T.fixed(str(entries['場'].iloc[0]), int(x['sf'].iloc[0]), x['crm'], x['馬番'])
        if dv.any():
            p = p * np.exp(dv)
            p = p / p.sum()
            for w, b in zip(why, dv):
                d = dict(w)
                d['コース・枠'] = round(d.get('コース・枠', 0.0) + float(b), 3)
                w[:] = sorted(d.items(), key=lambda q: -q[1])
    pp = x['pp'].values if 'pp' in x.columns else np.full(len(x), np.nan)
    out = pd.DataFrame({'pp': pp, 'known': x['c1mean'].notna().values, 'win': p, 'win0': p0, 'place': place_prob(p, len(x), coef), 'RT': x['RT'].values, 'RTv': x['RTv'].values,
                         'RTk': x['RT'].rank(ascending=False, method='min').values, 'TFmax': x['TFmax'].values, 'why': why})
    out['兄姉'] = [f'兄姉{int(n)}頭のデビュー戦は3着内{int(t)}頭' if n else '' for n, t in zip(sb['n'], sb['t3'])] if sb is not None else ''
    out['ure'] = np.nan if ure is None else ure
    out['notes'] = notes(x) if int(x['sf'].iloc[0]) < 2 else ''
    out['fwd'] = False
    out.attrs['pos2'] = False
    if pos and int(x['sf'].iloc[0]) < 2 and pd.Timestamp(date) > pd.Timestamp(pos['state']['data_max']):     # 表に結果が入っている日の作り直しでは使わない
        try:
            from src import jra_pos
            out['pp'] = jra_pos.predict(x, pos, date)
            out['fwd'] = jra_pos.to_front(x['crm'], out['pp'])
            out.attrs['pos2'] = True
            if pace:
                pace['front'] = int((out['pp'] < .3).sum())
        except Exception as e:
            import logging
            logging.getLogger('keiba_ebye').warning(f'1角の位置の予想をスキップ（いつもの位置モデルで出す）: {e}', exc_info=True)
    out.attrs['pace'] = pace
    out.attrs['debut'] = bool(int(x['sf'].iloc[0]) < 2 and x['cn'].fillna(0).max() == 0)
    return out


def entries_from_df(df: pd.DataFrame, rid: str, cls, oik: dict, state: dict) -> pd.DataFrame:
    """inference.py の df_test から predict_race に渡す表を作る。オッズの列は渡さない。"""
    def name(col):   # 名前は inference が ID で引いてある。表に無い人は「いつもの腕が分からない人」のまま渡す（似た名前の人にしない）
        return df[col].map(clean_name).tolist()
    sa = df['性齢'].astype(str)
    num = lambda c: pd.to_numeric(df[c], errors='coerce').astype(float).values                # noqa: E731
    return pd.DataFrame({
        'rid': str(rid), '馬ID': df['馬ID'].astype(str).str.zfill(10).values, '馬番': num('馬番'),
        '枠番': pd.Series(num('枠番')).replace(0, np.nan).values, '場': df['競馬場'].astype(str).values,
        'sf': df['芝/ダート'].astype(str).map(SURF).astype(int).values, '距離': num('距離'),
        '馬場': df['馬場'].astype(str).map(BABA).astype(float).values, 'cls': float(cls), '斤量': num('斤量'),
        '騎手': name('騎手'), '調教師': name('調教師'), '父': ped_names(df['父']).values, '母父': ped_names(df['母父']).values,
        '母': ped_names(df['母']).values if '母' in df.columns else '',
        '短評': df['短評'].fillna('').astype(str).values if '短評' in df.columns else '',
        '性': sa.str[0].map({'牡': 0, '牝': 1, 'セ': 2}).astype(float).values,
        '年齢': pd.to_numeric(sa.str.extract(r'(\d+)')[0], errors='coerce').astype(float).values,
        'aff': (df['所属'].astype(str).str[:2].map({'美浦': 0.0, '栗東': 1.0}) if '所属' in df.columns else pd.Series(np.nan, df.index)).values,
        'oik': [OIK.get((oik or {}).get(int(u), ''), np.nan) for u in num('馬番')]})



def power(rt):
    """レーティングを新聞用の数字に。古馬2勝クラスの勝ち馬 = 90、G1の勝ち馬 ≈ 100、未勝利の勝ち馬 ≈ 80。"""
    return None if rt is None or rt != rt else int(round(90 + 12 * float(rt)))


def reason_text(df: pd.DataFrame) -> str:
    """◎（先頭行）が他の馬より評価された理由と不安。AI の計算の内訳（メンバー平均との差）から。"""
    r = df.iloc[0]
    why = r.get('AI根拠')
    if not isinstance(why, list) or not why:
        return ''
    note = {}
    if r.get('力順') == r.get('力順'):
        note['力の比較'] = note['力'] = f"メンバー{int(r['力順'])}位"
    grade = str(r.get('調教評価', '') or '')
    if grade in ('S', 'A', 'B', 'C', 'D'):
        note['調教'] = f'{grade}評価'
    if str(r.get('騎手', '') or '') not in ('', 'nan'):
        note['騎手'] = str(r['騎手'])
    if isinstance(r.get('兄姉'), str) and r.get('兄姉'):
        note['兄姉'] = r['兄姉']
    if str(r.get('短評', '') or '') not in ('', 'nan'):
        note['調教の短評'] = str(r['短評'])
    if str(r.get('父', '') or '') not in ('', 'nan', '不明'):
        note['血統'] = f"父{r['父']}"
    bias = r.get('馬場の偏り')
    if isinstance(bias, dict):
        from src.track_bias import level
        L = level(bias)
        t = '・'.join(x for k, x in ((L['lg'], L['gt']), (L['lf'], L['ft'])) if k)
        if t:
            note['馬場の偏り'] = t
    m = re.search(r'国際レーティング(\d+)', str(r.get('血統メモ', '') or ''))
    if m:
        note['国際レーティング'] = m.group(1)
    tag = lambda k: k + (f'（{note[k]}）' if k in note else '')                               # noqa: E731
    up = [tag(k) for k, v in why if v >= .05][:3]
    dn = [tag(k) for k, v in why[::-1] if v <= -.05][:1]
    if not up:
        return ''
    return '評価された点: ' + ' ＞ '.join(up) + (f'。割り引いた点: {dn[0]}' if dn else '')


def _race_name(s) -> str:
    import re
    return re.sub(r'^第\d+回', '', str(s or ''))


def jockey_form(state: dict, names, date, days: int = 60, col: str = '騎手') -> list:
    """騎手（col='調教師' なら厩舎）ごとの直近 days 日の成績（前日まで・平地）[{n 騎乗数, w 勝ち, t 3着内, x いつもどおりなら何回3着内か}]。朝刊の表示専用。
    いつもどおり = 乗った馬の力の見込み ＋ その騎手・厩舎がその前の1年に見込みより多く（少なく）来ていた分。"""
    date = pd.Timestamp(date)
    q = state['runs']
    q = q[(q['日付'] < date) & (q['日付'] >= date - pd.Timedelta(days=days + 365)) & (q['sf'] < 2)]
    new = q['日付'] >= date - pd.Timedelta(days=days)
    if not new.any() or col not in q.columns:
        return [None] * len(list(names))
    q = q.assign(**{col: q[col].astype(str), 'e3': q['e3'] if 'e3' in q.columns else over_expected(q)[1]})
    q = q[q['着順'].notna()]
    q['t'], q['w'] = q['着順'] <= 3, q['着順'] == 1
    new = q['日付'] >= date - pd.Timedelta(days=days)
    o = q[~new].groupby(col)['e3'].agg(['sum', 'count'])
    usual = o['sum'] / (o['count'] + 60)
    g = q[new].groupby(col).agg(n=('t', 'size'), w=('w', 'sum'), t=('t', 'sum'), e=('e3', 'sum'))
    return [{'n': int(g.n[k]), 'w': int(g.w[k]), 't': int(g.t[k]), 'x': round(float(g.t[k] - g.e[k] + g.n[k] * usual.get(k, 0.0)), 1)} if k in g.index else None
            for k in map(str, names)]


def recent_runs(state: dict, ids, date, n: int = 6) -> list:
    """各馬の直近 n 走 [{d 日付, r レース名, f 着順, p そのレースでの走り（新聞用の数字）}]。古い順。"""
    ids = [str(i).zfill(10) for i in ids]
    q = state['runs']
    q = q[q['馬ID'].isin(ids) & (q['日付'] < pd.Timestamp(date)) & q['着順'].notna()].sort_values('日付')
    by = {k: g.tail(n) for k, g in q.groupby('馬ID')}
    out = []
    for i in ids:
        g = by.get(i)
        out.append([] if g is None else [
            {'d': f'{d:%y/%m}', 'r': _race_name(nm), 'f': int(f), 'p': power(p), 's': int(sf)}
            for d, nm, f, p, sf in zip(g['日付'], g['レース名'], g['着順'], g['RTp'], g['sf'])])
    return out


def rivals(state: dict, ids, date, days: int = 730) -> list:
    """メンバーどうしの直接対決（2年以内）。[{a, b 馬ID（aが勝ち越し側）, w, l, last{d, r, fa, fb, gap}}] 対戦の多い順。"""
    ids = {str(i).zfill(10) for i in ids}
    date = pd.Timestamp(date)
    q = state['runs']
    q = q[q['馬ID'].isin(ids) & (q['日付'] < date) & (q['日付'] >= date - pd.Timedelta(days=days)) & q['着順'].notna()]
    rec = {}
    for (d, _), g in q.sort_values('日付').groupby(['日付', 'rid'], sort=True, observed=True):
        if len(g) < 2:
            continue
        v = g[['馬ID', '着順', '差', 'レース名']].values.tolist()
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                x, y = sorted((v[i], v[j]), key=lambda t: t[0])
                e = rec.setdefault((x[0], y[0]), {'w': 0, 'l': 0})
                e['w'] += x[1] < y[1]
                e['l'] += x[1] > y[1]
                gap = abs(float(x[2]) - float(y[2])) if x[2] == x[2] and y[2] == y[2] else None
                e['last'] = {'d': f'{d:%y/%m/%d}', 'r': _race_name(x[3]), 'fa': int(x[1]), 'fb': int(y[1]), 'gap': gap}
    out = []
    for (a, b), e in rec.items():
        if e['l'] > e['w'] or (e['l'] == e['w'] and e['last']['fa'] > e['last']['fb']):
            la = e['last']
            a, b, e = b, a, {'w': e['l'], 'l': e['w'], 'last': dict(la, fa=la['fb'], fb=la['fa'])}
        out.append(dict(a=a, b=b, **e))
    return sorted(out, key=lambda e: -(e['w'] + e['l']))


_CACHE = {}


def unpack(state_blob: bytes, model_blob: bytes):
    import gzip
    import pickle
    import lightgbm as lgb
    st, mo = pickle.loads(gzip.decompress(state_blob)), pickle.loads(gzip.decompress(model_blob))
    if st.get('version') != VERSION or mo.get('version') != VERSION or mo.get('feats') != FEATS:
        raise ValueError('JRA AI の表・モデル・コードの版が合っていない')
    mo['flat'], mo['pos'] = [lgb.Booster(model_str=m) for m in mo['flat']], lgb.Booster(model_str=mo['pos'])
    mo['pace'] = {k: lgb.Booster(model_str=m) for k, m in mo['pace'].items()}
    return st, mo


def load(local_dir: str = ''):
    """(state, model)。無ければ (None, None)＝呼び出し側は旧AIで予想する。6時間は使い回す。"""
    import logging
    import os
    import time
    if _CACHE.get('v') and time.time() - _CACHE['t'] < 6 * 3600:
        return _CACHE['v']
    local_dir = local_dir or os.environ.get('JRA_AI_DIR', '')
    try:
        if local_dir:
            blobs = [open(os.path.join(local_dir, f), 'rb').read() for f in (STATE_FILE, MODEL_FILE)]
        else:
            from huggingface_hub import hf_hub_download
            blobs = [open(hf_hub_download(os.environ['HF_REPO_ID'], f, repo_type='dataset', token=os.environ['HF_TOKEN']), 'rb').read()
                     for f in (STATE_FILE, MODEL_FILE)]
        _CACHE.update(v=unpack(*blobs), t=time.time())
        return _CACHE['v']
    except Exception as e:
        logging.getLogger('keiba_ebye').warning(f'JRA AI を読めない（旧AIで予想する）: {e}')
        return None, None
