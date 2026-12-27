"""ダート GI・JpnI のプレレーティングで交流重賞の AI を直す（v2026-12-28a）。docs/nar_rating_2026-12-28.md

地方競馬全国協会（keiba.go.jp）が GI・JpnI の前に出すレーティング。中央・地方・海外帰りの馬を同じ物差しで並べている。
交流重賞の AI は馬柱の近5走から力を読むので、海外の走（着差が載らない）が続く馬や、今年の重賞の中身を読みきれない。
勝率 × exp(B × (レーティング − レース平均)) にすると、64R（2021〜2026）で logloss 1.871→1.807（良くなる確率 96%・6年中5年）。
レーティングの無い馬は平均と同じ扱い（そのまま）。人気・オッズは使わない。ページが無い・読めないときは何もしない。
（JRA の G1 では、日本馬に足しても良くならなかった。src/overseas.py は海外馬だけに使う）
"""
import html
import logging
import re
import time

import numpy as np

logger = logging.getLogger('keiba_ebye')

B = .08           # 1ポンドあたりの log(勝率)。.10 が一番当たるが、年ごとのぶれが小さい控えめな値にした
FILLY = 4         # 牝馬の斤量差（2kg ≒ 4ポンド）。牡馬との混合戦だけ
URL = 'https://www.keiba.go.jp/dirtgraderace/{y}/rating/prerating/'
WAIT = 10         # 同じサイトを続けて読むときの間隔（robots.txt の Crawl-delay）
AGE = re.compile(r'^(牡|牝|騸|せん?|セン?|ｾﾝ?)\d{1,2}$')


def parse(page: str) -> dict:
    """{馬名: レーティング}。昨年と今年の列がある年は高い方。レーティングの無い馬は None。"""
    td = [re.sub(r'\s+', '', html.unescape(re.sub(r'<[^>]+>', '', c))) for c in re.findall(r'<td[^>]*>(.*?)</td>', page or '', re.S)]
    k = [i for i, c in enumerate(td) if i and AGE.match(c)]
    out = {}
    for a, b in zip(k, k[1:] + [len(td) + 1]):
        v = [int(m.group(1)) for m in (re.match(r'^(\d{2,3})[A-Z]?$', c) for c in td[a + 3:b - 1]) if m]
        out[td[a - 1]] = max(v) if v else None
    return out


def fetch(race_id: str, names) -> dict:
    """このレースの {馬名: レーティング}。GI・JpnI でない・まだ出ていない・読めないときは {}。"""
    from src.config import http_get
    base = URL.format(y=race_id[:4])
    try:
        r = http_get(base, timeout=15, retries=1)
        ls = [x for x in dict.fromkeys(re.findall(r'href="(\d{4}_[\w\-]+\.html)"', r.content.decode('utf-8', 'replace'))) if x[:4] == race_id[6:10]] \
            if r.status_code == 200 else []
        ns = {str(n).strip() for n in names}
        for x in ls:                                                  # JBC の日は3レース分ある
            time.sleep(WAIT)
            p = http_get(base + x, timeout=15, retries=1)
            t = parse(p.content.decode('utf-8', 'replace')) if p.status_code == 200 else {}
            t = {k: v for k, v in t.items() if k in ns}
            if len(t) >= max(4, len(ns) / 2):
                return {k: v for k, v in t.items() if v}
    except Exception as e:
        logger.warning(f'プレレーティングの取得に失敗: {type(e).__name__}: {e}')
    return {}


def adjust(pr: dict, horses: list, rate: dict) -> dict:
    """pr: {馬番: (勝率, 3着内率)}・horses: [{馬番, 馬名, 性齢}] → 直した pr。レーティングのある馬が4頭未満ならそのまま。3着内率の合計は変えない。"""
    hs = [h for h in horses if h['馬番'] in pr]
    fil = [str(h.get('性齢', '')).startswith('牝') for h in hs]
    v = np.array([np.nan if not rate.get(h['馬名']) else rate[h['馬名']] + (FILLY if f and not all(fil) else 0) for h, f in zip(hs, fil)], float)
    if np.isfinite(v).sum() < 4:
        return pr
    c = B * np.where(np.isfinite(v), v - np.nanmean(v), 0)
    w = np.array([pr[h['馬番']][0] for h in hs]) * np.exp(c)
    w /= w.sum()
    t = np.clip([pr[h['馬番']][1] for h in hs], .003, .985)
    z, lo, hi = np.log(t / (1 - t)) + c, -5.0, 5.0
    for _ in range(50):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if (1 / (1 + np.exp(-(z + m)))).sum() < t.sum() else (lo, m)
    t = np.maximum(1 / (1 + np.exp(-(z + lo))), w)
    return {**pr, **{h['馬番']: (float(a), float(b)) for h, a, b in zip(hs, w, t)}}
