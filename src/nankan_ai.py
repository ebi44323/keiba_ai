"""南関東の AI（2026-12-21）。

学習も本番も「馬柱ページ（race/shutuba_past.html）1枚」から特徴量を作る（両方で同じ関数を通すので入力がずれない）。
人気・単勝オッズ（今回・過去走とも）は入れない（中央の AI と同じ方針）。
モデルは LightGBM の2本（1着・3着内）。勝率はレース内で softmax(logit × A_WIN) にそろえる。
学習は research/nankan_ai_train.py（2022-12〜2026-12 の 13,130R）。検証は docs/nankan_ai_2026-12-21.md。
"""
import os
import re
import json
import math
import datetime
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, 'nankan_ai')
# 高知ファイナルは高知の馬柱だけで学習した別のモデル（research/nankan_ai_train.py final kochi_ai 0.75）
MODEL_DIRS = {'nankan': MODEL_DIR, 'kochi': os.path.join(ROOT, 'kochi_ai')}
NANKAN_CODE = {'42': '浦和', '43': '船橋', '44': '大井', '45': '川崎'}
NANKAN_PL = set(NANKAN_CODE.values())
PLACE_NAME = dict(NANKAN_CODE, **{'54': '高知'})   # 「前走と同じ場」を見るための場コード→場名（南関東の行は変わらない）
JRA_PL = {'札幌', '函館', '福島', '新潟', '東京', '中山', '中京', '京都', '阪神', '小倉'}
BABA_IDX = {'良': 0, '稍': 1, '重': 2, '不': 3}
CLS = {'C3': 1, 'C2': 2, 'C1': 3, 'B3': 4, 'B2': 5, 'B1': 6, 'A2': 7, 'A1': 8}
NPAST = 5


def _txt(x):
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', str(x).replace('&nbsp;', ' '))).strip()


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def cls_code(text: str) -> float:
    """'サラ系一般 C2七' 'カムイユ(A2)' → 2 / 8。重賞・OP は 9、2歳・3歳・新馬は NaN（別の列で表す）。"""
    t = str(text or '')
    if re.search(r'重賞|Jpn|[SG]I|S[1-3]\b|オープン|OP\b|ＯＰ', t):
        return 9.0
    m = re.findall(r'([ABC])\s*([1-3])', t.replace('Ａ', 'A').replace('Ｂ', 'B').replace('Ｃ', 'C'))
    if m:
        return float(min(CLS.get(a + b, 0) for a, b in m) or np.nan)
    return np.nan


def parse_page(html: str, rid: str) -> pd.DataFrame:
    """馬柱ページ → 1頭1行（レースの情報＋今回の馬＋前5走）。"""
    rid = str(rid)
    m = re.search(r'class="RaceName">(.*?)</div>', html, re.S)
    name = _txt(m.group(1)) if m else ''
    m = re.search(r'class="RaceData01">(.*?)</div>', html, re.S)
    d1 = _txt(m.group(1)) if m else ''
    m = re.search(r'class="RaceData02">(.*?)</div>', html, re.S)
    d2 = _txt(m.group(1)) if m else ''
    m = re.search(r'(ダ|芝)\s*(\d{3,4})m', d1)
    track, dist = (m.group(1), int(m.group(2))) if m else ('', np.nan)
    m = re.search(r'馬場:\s*(\S)', d1)
    baba = m.group(1) if m else ''
    m = re.search(r'本賞金:\s*([\d.]+)', d2)
    prize = float(m.group(1)) if m else np.nan
    try:
        date = datetime.date(int(rid[:4]), int(rid[6:8]), int(rid[8:10]))
    except ValueError:
        date = None
    race = dict(rid=rid, date=date, place=rid[4:6], R=int(rid[10:12]), name=name, track=track, dist=dist,
                baba=baba, prize=prize, cls=cls_code(name + ' ' + d2),
                y2=('2歳' in d2 or '２歳' in d2), y3=('3歳' in d2 or '３歳' in d2) and '以上' not in d2,
                new=('新馬' in name or '新馬' in d2))
    rows = []
    for r in re.findall(r'<tr class="HorseList.*?</tr>', html, re.S):
        h = dict(race)
        for c, v in re.findall(r'<td class="([^"]*)"[^>]*>(.*?)</td>', r, re.S):
            if c == 'Waku':
                t = re.sub(r'\D', '', _txt(v))
                h['馬番'] = int(t) if t else None
        if not h.get('馬番'):
            continue
        h['取消'] = bool(re.search(r'Cancel|取消|除外', r))
        dt = {k: _txt(v) for k, v in re.findall(r'<d[td] class="(Horse0\d)[^"]*">(.*?)</d[td]>', r, re.S)}
        h['父'] = dt.get('Horse01', '')
        h['母父'] = dt.get('Horse04', '').strip('()（）')
        hz = dt.get('Horse05', '')
        h['所属'], h['調教師'] = (hz.split('・', 1) + [''])[:2] if '・' in hz else ('', hz)
        h['調教師'] = h['調教師'].strip()
        h['脚質'] = (dt.get('Horse06', '') or ' ')[0].strip()
        m = re.search(r'(\d{3})kg\s*\(([+-]?\d+)\)', dt.get('Horse07', ''))
        h['体重'], h['増減'] = (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)
        jt = re.search(r'<td class="Jockey"[^>]*>(.*?)</td>', r, re.S)
        if jt:
            j = re.sub(r'<!--.*?-->', '', jt.group(1), flags=re.S)
            m = re.search(r'class="Barei">([^<]*)<', j)
            h['性齢'] = m.group(1) if m else ''
            j = re.sub(r'<span class="Barei">[^<]*</span>', '', j)
            t = _txt(j).split(' ')
            h['騎手'] = t[0] if t else ''
            m = re.search(r'(\d{2}(?:\.\d)?)', ' '.join(t[1:]))
            h['斤量'] = float(m.group(1)) if m else np.nan
        pasts = re.findall(r'<td class="Past[^"]*"[^>]*>(.*?)</td>', r, re.S)
        for k, p in enumerate(pasts[:NPAST], 1):
            d = re.search(r'class="Data01">\s*<span>([\d.]+)&nbsp;(\S+?)</span>\s*<span class="Num">([^<]*)</span>', p)
            if not d:
                continue
            pre = f'p{k}_'
            h[pre + '日付'], h[pre + '場'], h[pre + '着'] = d.group(1), d.group(2), d.group(3).strip()
            m = re.search(r'class="Data02">(.*?)</div>', p, re.S)
            h[pre + '名'] = _txt(m.group(1)) if m else ''
            m = re.search(r'class="Data05">\s*(芝|ダ|障)\s*(\d+)', p)
            h[pre + '芝ダ'], h[pre + '距離'] = (m.group(1), int(m.group(2))) if m else ('', np.nan)
            m = re.search(r'class="Data05">[^<]*<strong>([^<]*)</strong>', p)
            h[pre + '馬場'] = (m.group(1).strip() if m else '')[:1]
            m = re.search(r'class="Data03">(.*?)</div>', p, re.S)
            mm = re.match(r'(\d+)頭 (\d+)番 \d+人 (\S+) ([\d.]+)', _txt(m.group(1))) if m else None
            if mm:
                h[pre + '頭数'], h[pre + '馬番'], h[pre + '騎手'], h[pre + '斤量'] = \
                    int(mm.group(1)), int(mm.group(2)), mm.group(3), float(mm.group(4))
            m = re.search(r'class="Data06">(.*?)</div>', p, re.S)
            mm = re.match(r'([\d-]+)\s*\(([\d.]+)\)', _txt(m.group(1))) if m else None
            if mm:
                h[pre + '通過'], h[pre + '上り'] = mm.group(1), float(mm.group(2))
            m = re.search(r'class="Data07">.*?\(([-\d.]+)\)', p, re.S)
            h[pre + '着差'] = _num(m.group(1)) if m else np.nan
            # 海外の走は着差が載らず、負けていても (0.0) と出る（例: ケンタッキーダービー 8着）。上りも無い 2着以下の 0.0 は「不明」にする
            if h[pre + '着差'] == 0 and pre + '上り' not in h and h[pre + '着'].isdigit() and int(h[pre + '着']) >= 2:
                h[pre + '着差'] = np.nan
        rows.append(h)
    return pd.DataFrame(rows)


CAT_COLS = ['place', '性', '所属', '調教師', '騎手', '父', '母父', '脚質', 'p1_地区']


def _area(pl):
    if not isinstance(pl, str) or not pl:
        return ''
    if pl in NANKAN_PL:
        return '南関'
    if pl in JRA_PL:
        return 'JRA'
    return '門別' if pl == '門別' else 'その他'


def features(df: pd.DataFrame) -> pd.DataFrame:
    """parse_page の行 → 特徴量（数値と CAT_COLS）。人気・オッズは使わない。"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', pd.errors.PerformanceWarning)
        return _features(df).copy()


def _features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for k in range(1, NPAST + 1):
        for c in ('日付', '場', '着', '名', '芝ダ', '距離', '馬場', '頭数', '馬番', '騎手', '斤量', '通過', '上り', '着差'):
            if f'p{k}_{c}' not in d:
                d[f'p{k}_{c}'] = np.nan
    X = pd.DataFrame(index=d.index)
    date = pd.to_datetime(d['date'])
    n = d.groupby('rid')['馬番'].transform('size').astype(float)
    X['n'] = n
    X['dist'] = d['dist'].astype(float)
    X['baba'] = d['baba'].map(BABA_IDX).astype(float)
    X['prize'] = np.log1p(d['prize'].astype(float))
    X['cls'] = d['cls'].astype(float)
    X['y2'] = d['y2'].astype(float)
    X['y3'] = d['y3'].astype(float)
    X['new'] = d['new'].astype(float)
    X['R'] = d['R'].astype(float)
    X['month'] = date.dt.month.astype(float)
    X['馬番'] = d['馬番'].astype(float)
    X['馬番率'] = X['馬番'] / n
    X['age'] = pd.to_numeric(d['性齢'].astype(str).str.extract(r'(\d+)')[0], errors='coerce')
    X['斤量'] = d['斤量'].astype(float)
    X['斤量差'] = X['斤量'] - X.groupby(d['rid'])['斤量'].transform('mean')
    X['体重'] = d['体重'].astype(float)
    X['増減'] = d['増減'].astype(float)
    sex = d['性齢'].astype(str).str[:1]
    pos = {}
    for k in range(1, NPAST + 1):
        p = f'p{k}_'
        pd_ = pd.to_datetime(d[p + '日付'], format='%Y.%m.%d', errors='coerce')
        rk = pd.to_numeric(d[p + '着'].astype(str).str.replace(r'\D', '', regex=True), errors='coerce')
        nn = pd.to_numeric(d[p + '頭数'], errors='coerce')
        mg = pd.to_numeric(d[p + '着差'], errors='coerce').clip(-3, 10)
        tsu = d[p + '通過'].astype(str).str.extract(r'^(\d+)')[0].astype(float)
        tsl = d[p + '通過'].astype(str).str.extract(r'(\d+)$')[0].astype(float)
        X[p + '着率'] = (rk - 1) / (nn - 1).clip(lower=1)
        X[p + '着差'] = mg
        X[p + '上り'] = pd.to_numeric(d[p + '上り'], errors='coerce')
        X[p + '前'] = tsu / nn
        X[p + '後'] = tsl / nn
        X[p + '距離差'] = X['dist'] - pd.to_numeric(d[p + '距離'], errors='coerce')
        X[p + '馬場'] = d[p + '馬場'].map(BABA_IDX).astype(float)
        X[p + '格'] = d[p + '名'].map(cls_code)
        prev = date if k == 1 else pos[k - 1]
        X[p + '間隔'] = (prev - pd_).dt.days.astype(float)
        X[p + '同場'] = (d[p + '場'] == d['place'].map(PLACE_NAME)).astype(float).where(pd_.notna())
        X[p + '南関'] = d[p + '場'].isin(NANKAN_PL).astype(float).where(pd_.notna())
        X[p + '着'] = rk
        pos[k] = pd_
    ms = [X[f'p{k}_着差'] for k in range(1, NPAST + 1)]
    M = pd.concat(ms, axis=1)
    X['着差平均'] = M.mean(axis=1)
    X['着差最小'] = M.min(axis=1)
    X['着率平均'] = pd.concat([X[f'p{k}_着率'] for k in range(1, NPAST + 1)], axis=1).mean(axis=1)
    X['上り最小'] = pd.concat([X[f'p{k}_上り'] for k in range(1, NPAST + 1)], axis=1).min(axis=1)
    X['前平均'] = pd.concat([X[f'p{k}_前'] for k in range(1, NPAST + 1)], axis=1).mean(axis=1)
    X['3着内数'] = sum((X[f'p{k}_着'] <= 3).astype(float) for k in range(1, NPAST + 1))
    X['走数'] = sum(pos[k].notna().astype(float) for k in range(1, NPAST + 1))
    X['格差'] = X['cls'] - X['p1_格']
    G = pd.concat([X[f'p{k}_格'] for k in range(1, NPAST + 1)], axis=1)
    X['格最高差'] = G.max(axis=1) - X['cls']      # 正 = 前の5走で今より上のクラスを走っている（降級・格下げ）
    X['格平均差'] = G.mean(axis=1) - X['cls']
    X['斤量前走差'] = X['斤量'] - pd.to_numeric(d['p1_斤量'], errors='coerce')
    j0 = d['騎手'].astype(str).str[:3]
    j1 = d['p1_騎手'].astype(str).str[:3]
    X['乗替'] = (j0 != j1).astype(float).where(d['p1_騎手'].notna())
    for c in ('着差平均', '着率平均', '上り最小', '前平均', 'p1_着差', 'p1_上り'):
        g = X.groupby(d['rid'])[c]
        X[c + '_相対'] = X[c] - g.transform('mean')
        X[c + '_順'] = g.rank(pct=True)
    X['place'] = d['place'].astype(str)
    X['性'] = sex
    X['所属'] = d['所属'].astype(str)
    X['調教師'] = d['調教師'].astype(str)
    X['騎手'] = d['騎手'].astype(str)
    X['父'] = d['父'].astype(str)
    X['母父'] = d['母父'].astype(str)
    X['脚質'] = d['脚質'].astype(str)
    X['p1_地区'] = d['p1_場'].map(_area).fillna('')
    return X


def to_cat(X: pd.DataFrame, cats: dict) -> pd.DataFrame:
    X = X.copy()
    for c in CAT_COLS:
        X[c] = pd.Categorical(X[c].astype(str), categories=cats[c])
    return X


def race_softmax(logit, rid, a):
    s = pd.Series(np.asarray(logit, float) * a)
    g = pd.Series(np.asarray(rid))
    mx = s.groupby(g).transform('max')
    e = np.exp(s - mx)
    return (e / e.groupby(g).transform('sum')).values


_M = {}


def load(model: str = 'nankan'):
    """モデル（無ければ None）。model は 'nankan'（南関東）か 'kochi'（高知ファイナル）。"""
    if model in _M:
        return _M[model]
    try:
        import lightgbm as lgb
        d = MODEL_DIRS[model]
        meta = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))
        mw = lgb.Booster(model_file=os.path.join(d, 'win.txt'))
        m3 = lgb.Booster(model_file=os.path.join(d, 'top3.txt'))
        _M[model] = (meta, mw, m3)
    except Exception:
        _M[model] = None
    return _M[model]


def predict(html: str, rid: str, model: str = 'nankan') -> dict:
    """馬柱ページ → {馬番: (AI勝率, AI複勝率)}。取消の馬は除いてレース内で足して1にそろえる。モデルが無ければ {}。
    meta に power があれば勝率を p^power でならす（高知ファイナルは学習外で勝率が高く出すぎたので 0.75）。"""
    m = load(model)
    if m is None or not html:
        return {}
    meta, mw, m3 = m
    df = parse_page(html, rid)
    if df.empty:
        return {}
    df = df[~df['取消']].reset_index(drop=True)
    if df.empty:
        return {}
    X = to_cat(features(df), meta['cats'])[meta['feats']]
    lw = mw.predict(X, raw_score=True)
    l3 = m3.predict(X, raw_score=True)
    pw = race_softmax(lw, df['rid'], meta['a_win'] * meta.get('power', 1.0))
    p3 = 1 / (1 + np.exp(-l3))
    k = max(min(3, len(df)), 1)
    p3 = np.clip(p3 * k / max(p3.sum(), 1e-9), 0, 0.98)   # 3着内は頭数ぶん（3頭）に合わせる
    p3 = np.maximum(p3, pw)
    return {int(b): (float(w), float(t)) for b, w, t in zip(df['馬番'], pw, p3)}
