"""馬券の組み立て（v2026-12-22e〜・JRA）。◎・勝率は変えない。勝率の並び方（レースの形）から券種と点数を決め、当たる見込みを計算する。

形と券種の対応は 2024〜2026 の学習外の予測と実際の払戻で確かめたもの（docs/tickets_2026-12-22.md）。
- どの形でも、点数を広げるほど当たりは増えるが戻りは減る。だから1〜3点に絞る。
- 横並びと低い◎は、どの券種でも戻りが悪いので見送る。
- 当たる見込みは、勝率から2着・3着の確率を組み立てたもの。2着・3着は勝率の差が縮む（g2・g3 は過去3年の結果に当てはめた）。
オッズは組み立てに使わない。配当の目安だけ、単勝オッズがそろっているときに表示用として計算する。
"""
import itertools

import numpy as np

G2, G3 = .83, .70                    # 2着・3着での勝率の効き方（1 なら勝率どおり、0 なら全馬同じ）
TAKE = {'馬連': .775, 'ワイド': .775, '三連複': .75}


def order_probs(p) -> np.ndarray:
    """P[i, j, k] = i が1着・j が2着・k が3着 の確率。"""
    p = np.clip(np.nan_to_num(np.asarray(p, float)), 1e-9, None)
    p = p / p.sum()
    n = len(p)
    a, b = p ** G2, p ** G3
    A = a[None, :] / (a.sum() - a)[:, None]                       # j | i
    np.fill_diagonal(A, 0)
    rest = b.sum() - b[:, None] - b[None, :]
    B = b[None, None, :] / np.where(rest > 1e-12, rest, np.inf)[:, :, None]
    ix = np.arange(n)
    B[ix, :, ix] = 0
    B[:, ix, ix] = 0
    return p[:, None, None] * A[:, :, None] * B


def combo_prob(P, kind, c) -> float:
    """券種 kind・組 c（行の番号の組）が当たる確率。"""
    if kind == '単勝':
        return float(P[c[0]].sum())
    if kind == '複勝':
        i = c[0]
        return float(P[i].sum() + P[:, i].sum() + P[:, :, i].sum())
    if kind == '馬連':
        i, j = c
        return float(P[i, j].sum() + P[j, i].sum())
    if kind == 'ワイド':
        i, j = c
        return float(sum(P[a, b].sum() + P[a, :, b].sum() + P[:, a, b].sum() for a, b in ((i, j), (j, i))))
    return float(sum(P[t] for t in itertools.permutations(c)))      # 三連複


def any_prob(P, kind, cs) -> float:
    """cs のどれか1つでも当たる確率（ワイドは同時に当たることがあるので足し算しない）。"""
    if kind != 'ワイド':
        return min(1.0, sum(combo_prob(P, kind, c) for c in cs))
    n = P.shape[0]
    hit = np.zeros((n, n, n), bool)
    for i, j in cs:
        for a, b in ((i, j), (j, i)):
            hit[a, b, :] = hit[a, :, b] = hit[:, a, b] = True
    return float(P[hit].sum())


def shape(p, unraced=False) -> str:
    """レースの形。p は勝率の高い順。"""
    q = list(p) + [1e-9] * 4
    p1, p2, p3, p4 = q[:4]
    if unraced:
        return '初出走'
    if p1 < .20:
        return '低い本命'
    if p1 >= .45:
        return '断然'
    if p1 >= .35:
        return '一枚上' if p1 >= 2 * p2 else '優勢'
    if p2 >= 1.5 * p3 and p1 < 1.5 * p2:
        return '二強'
    if p1 >= 1.5 * p2:
        return '頭ひとつ'
    if p3 >= 1.4 * p4 and p1 < 1.6 * p3:
        return '三強'
    return '横並び'


# 形 → (券種, 組（勝率順の番号）, 理由)。組が None なら見送り
PLAN = {
    '断然': ('馬連', [(0, 1), (0, 2)], '◎が飛ぶ場面は考えにくい。複勝では付かないので、相手2頭に流す'),
    '一枚上': ('複勝', [(0,)], '◎は堅いが相手が横一線。相手探しに点数を使わない'),
    '優勢': ('ワイド', [(0, 1)], '◎と〇がそろって3着以内に来る形がいちばん固い'),
    '二強': ('馬連', [(0, 1)], '上位2頭が後ろを離している。2頭で決まる1点'),
    '頭ひとつ': ('複勝', [(0,)], '◎が一歩前、2番手以下は団子。広げず◎だけ'),
    '三強': ('複勝', [(0,)], '上位3頭が抜けているが、並びまでは読めない。組み合わせず◎の3着以内だけ'),   # v2026-12-22f: 三連複3点（AIを替えるたびに 106→85→75）から変更
    '横並び': (None, [(0,)], '勝率が横一線で、どの券種でも点数がかさむ'),
    '低い本命': (None, [(0,)], '◎の勝率が2割に届かない。当てに行くと外れが重なる'),
    '初出走': (None, [(0,)], '初出走の馬がいて力が測れない'),
}


def fair_odds(m, kind, c) -> float:
    """単勝オッズから見た配当の目安（倍）。m は世間の勝率。"""
    q = combo_prob(order_probs(m), kind, c)
    return TAKE[kind] / q if q > 0 else 0.0


def build(p, nos, unraced=False, m=None) -> dict:
    """p: 勝率（高い順）・nos: 馬番（同じ順）・m: 単勝オッズから見た世間の勝率（同じ順・無ければ None）。

    戻り: {shape, go, kind, pts:[[馬番..]..], hit: 当たる見込み(0〜1), why, pay: [下, 上] or None, thin: 当たっても元が取れない組があるか}"""
    p = np.asarray(p, float)
    if len(p) < 5 or not np.isfinite(p).all() or p.sum() <= 0:
        return {}
    s = shape(p / p.sum(), unraced)
    kind, cs, why = PLAN[s]
    P = order_probs(p)
    out = {'shape': s, 'go': kind is not None, 'kind': kind or '見送り', 'why': why, 'pay': None, 'thin': False}
    k = kind or '複勝'
    out['pts'] = [sorted(int(nos[i]) for i in c) for c in cs]
    out['hit'] = any_prob(P, k, cs)
    if kind in TAKE and m is not None and np.isfinite(np.asarray(m, float)).all():
        o = [fair_odds(m, kind, c) for c in cs]
        out['pay'] = [round(min(o), 1), round(max(o), 1)]
        out['thin'] = min(o) < len(cs)
    return out


def pts_text(kind, pts) -> str:
    """[[3,5,7],[3,5,9],[3,7,9]] → 「3 → 5・7・9（3点）」のように短く書く。"""
    if len(pts) == 1:
        return '-'.join(map(str, pts[0]))
    common = set(pts[0]).intersection(*map(set, pts[1:]))
    others = sorted({x for q in pts for x in q} - common)
    n = f'（{len(pts)}点）'
    if len(common) == 1:
        a = next(iter(common))
        return f"{a}軸 相手{'・'.join(map(str, others))}{n}"
    return f"{'・'.join(map(str, others))} ボックス{n}" if not common else ' / '.join('-'.join(map(str, q)) for q in pts)


def text(t) -> str:
    """1行の買い目。"""
    if not t:
        return ''
    if not t['go']:
        return f"見送り。{t['why']}。どうしても買うなら◎{t['pts'][0][0]}の複勝まで（3着以内 {t['hit'] * 100:.0f}%）"
    s = f"{t['kind']} {pts_text(t['kind'], t['pts'])}　当たる見込み{t['hit'] * 100:.0f}%。{t['why']}"
    if t.get('pay'):
        a, b = t['pay']
        s += f"。配当の目安は{a:.1f}倍" + (f"〜{b:.1f}倍" if b > a + .05 else '')
        if t.get('thin'):
            s += '（いちばん人気の組だと元が取れない）'
    return s


def from_df(df, unraced=False) -> dict:
    """inference.py の res_df（勝率順）から。複勝の見込みは、別に当てはめてある複勝率をそのまま使う。"""
    import pandas as pd
    from src.paper import market
    p = pd.to_numeric(df['勝率(AI予測)'], errors='coerce').values
    m = market(df)
    t = build(p, [int(float(x)) for x in df['馬番']], unraced, None if m is None or m.isna().any() else m.values)
    if t and t['kind'] in ('複勝', '見送り') and '複勝率(AI予測)' in df.columns:
        v = pd.to_numeric(df['複勝率(AI予測)'], errors='coerce').iloc[0]
        if v == v:
            t['hit'] = float(v)
    return t


# ── 上振れ狙い／見送り（v2026-12-22i・表示だけ。◎・勝率・期待値には使わない）───────────────
# 学習外 2024〜2026 で、◎の単勝の戻りは「◎が1番人気でないレース」の方が良かった（JRA 平地・ばんえい。南関東では差が無いので使わない）。
# docs/skip_upside_2026-12-22.md
CLOSE = 1.2      # ◎と1番人気のオッズの比がこれ未満なら「僅差」と書き添える（判定は変えない）


def upside(honmei, odds) -> dict:
    """honmei: ◎の馬番・odds: {馬番: 単勝オッズ（取れていない馬は None）} → {go, head, why, text}。オッズが足りなければ {}。"""
    o = {}
    for k, v in (odds or {}).items():
        try:
            if v is not None and float(v) >= 1.0:
                o[int(k)] = float(v)
        except (TypeError, ValueError):
            continue
    if honmei is None or int(honmei) not in o or len(o) < 5 or len(o) < .8 * len(odds):
        return {}
    a = o[int(honmei)]
    lo = min(o.values())
    if a <= lo:
        head, why = '⏸️見送り', f'◎が1番人気（{a:.1f}倍）。AIと世間の答えが同じで、値段に妙味が無い'
        return {'go': False, 'head': head, 'why': why, 'text': f'{head}　{why}'}
    nk = 1 + sum(v < a for v in o.values())
    head, why = '🎯上振れ狙い', f'◎は{nk}番人気の{a:.1f}倍（1番人気は{lo:.1f}倍）。当たる回数は少なめ'
    if a < CLOSE * lo:
        why += '。1番人気と僅差なので、締切前に入れ替わっていないか確認を'
    return {'go': True, 'head': head, 'why': why, 'text': f'{head}　{why}'}
