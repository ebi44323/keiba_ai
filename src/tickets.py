"""馬券の組み立て（JRA）。オッズは買う馬・レースを選ぶだけに使い、◎・勝率は変えない。

- 本線: ◎からのワイド1点。想定の締切オッズで期待値を計り、足りるレース（1割強・1日2〜4R）だけ買う。残りは見送り（v2026-12-27a）。
- 一発: AI の勝率×想定の締切オッズ がいちばん高い馬の単勝。◎とは限らない。期待値2以上なら 🎯狙い撃ち。
  AI の勝率が高めに出ている馬を拾いやすいので、当たる見込みは市場と混ぜた勝率で控えめに出す。
- おまけ: ◎〇を1・2着にした三連単4点（v2026-12-23e）。
build() の券種の表（PLAN）は、伊藤ホンメ（src/paper.py）の馬券と、期待値を計る前の下地に使う。
検証: docs/ev_2026-12-27.md（旧: tickets_2026-12-22・value_2026-12-23・partner_2026-12-23）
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
    '断然': ('馬連', [(0, 1), (0, 2)], '◎が飛ぶ場面は考えにくい。相手2頭に流す'),
    '一枚上': ('馬連', [(0, 1)], '◎は堅い。相手は横一線だが、手を広げず〇だけ'),
    '優勢': ('ワイド', [(0, 1)], '◎と〇がそろって3着以内に来る形がいちばん固い'),
    '二強': ('馬連', [(0, 1)], '上位2頭が後ろを離している。2頭で決まる1点'),
    '頭ひとつ': ('馬連', [(0, 1)], '◎が一歩前、2番手以下は団子。広げるほど損なので1点'),
    '三強': ('馬連', [(0, 1)], '上位3頭が抜けている。そのうち◎〇の1点'),
    '横並び': ('馬連', [(0, 1)], '勝率が横一線。点数がかさむので1点だけ'),
    '低い本命': ('馬連', [(0, 1)], '◎の勝率が2割に届かない荒れ模様。当たりにくいので1点だけ'),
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


# ── 締切のオッズを想定する（v2026-12-27a・docs/ev_2026-12-27.md）──────────────────────
# 朝のオッズはそのまま締切まで残らない。AI の上位馬ほど締切までに買われる（12/19〜27 の 120R で、投稿した本線のワイドは平均で朝の 0.73 倍・直前の 0.83 倍）。
# 締切の支持率 ∝ 今の支持率^.95 × AI の勝率^.29（日を抜いて確かめて、朝のオッズのままより締切に近い）。馬券選びだけに使う。勝率・◎には使わない。
CLOSE_W = (.95, .29)


def closing_share(p, m) -> np.ndarray:
    """p: AI の勝率・m: 今の単勝オッズから見た勝率（NaN は 0 扱い）→ 締切での世間の勝率の想定。"""
    m = np.nan_to_num(np.asarray(m, float))
    q = np.where(m > 0, np.clip(m, 1e-9, 1) ** CLOSE_W[0] * np.clip(np.asarray(p, float), 1e-3, 1) ** CLOSE_W[1], 0)
    return q / q.sum()


# ── 本線: ◎から買うワイド1点。期待値が足りるレースだけ（v2026-12-27a）──────────────────────
# 当たる確率 ∝ ワイドのオッズの逆数^.75 × 想定の締切の支持率から見た確率^.155 × AI から見た確率^.24。
# 想定の締切オッズ = exp(.05) × 今のオッズ^.875 × 今の支持率から見た確率^.37 × 想定の締切の支持率から見た確率^-.455 × AI から見た確率^-.03。
# 期待値 = 当たる確率 × 想定の締切オッズ。平地 9,437R（2024〜2026）に朝のオッズの動きを再現して測ると、
#   全レース 87・期待値 .93 以上だけ（1割強・1日2〜4R）96（直前のオッズなら 94）。見込みと的中は一致（20%）。100 を安定して超える線は無い。
#   馬連は期待値で選んでも 83〜86・◎〇固定 88 で、良くならない。
WIDE_W, WIDE_C, WIDE_MIN, WIDE_EV = (.75, .155, .24), (.05, .875, .37, -.455, -.03), .06, .93


def wide_pick(p, m, nos, odds) -> dict:
    """p: AI の勝率（高い順）・m: 今の単勝オッズから見た勝率（同じ順）・odds: {(馬番, 馬番): (下限, 上限)}。
    → {pts, hit, pay 今のオッズ, close 想定の締切オッズ（下限）, ev, j: 相手の順位(0始まり)}（◎との組で期待値が最大の1点）。無ければ {}。"""
    p, m = np.asarray(p, float), np.asarray(m, float)
    n = len(p)
    if n < 5 or not (np.isfinite(p).all() and np.isfinite(m).all()):
        return {}
    ix = [(i, j) for i in range(n) for j in range(i + 1, n)]
    lo = np.array([(odds.get(tuple(sorted((int(nos[i]), int(nos[j]))))) or (np.nan,))[0] for i, j in ix], float)
    ok = np.isfinite(lo)
    if ok.mean() < .9:
        return {}

    def wide(q):
        T = order_probs(q)
        s = sum(T.transpose(a) for a in itertools.permutations(range(3))).sum(2)
        return np.array([s[i, j] for i, j in ix])
    L = lambda x: np.log(np.clip(x, 1e-7, 1))                                                # noqa: E731
    q = np.where(ok, 1 / np.where(ok, lo, 1), 0)
    now, end, ai = L(wide(m)), L(wide(closing_share(p, m))), L(wide(p))
    z = WIDE_W[0] * L(q / q.sum() * 3) + WIDE_W[1] * end + WIDE_W[2] * ai
    r = np.where(ok, np.exp(z - z[ok].max()), 0)
    r = np.minimum(r / r.sum() * 3, 1)
    c = [k for k in range(n - 1) if ok[k] and r[k] >= WIDE_MIN]          # 先頭の n-1 個が ◎ との組
    if not c:
        return {}
    cl = np.exp(WIDE_C[0] + WIDE_C[1] * np.log(np.where(ok, lo, 1)) + WIDE_C[2] * now + WIDE_C[3] * end + WIDE_C[4] * ai)
    k = max(c, key=lambda x: r[x] * cl[x])
    pair = tuple(sorted((int(nos[0]), int(nos[k + 1]))))
    return {'pts': [list(pair)], 'hit': float(r[k]), 'pay': [float(x) for x in odds[pair]], 'close': float(cl[k]), 'ev': float(r[k] * cl[k]), 'j': k + 1}


# ── おまけの三連単（v2026-12-23e・docs/partner_2026-12-23.md）───────────────────────
# ◎〇を1・2着（どちらの順でも）、3着はほかの馬。当たる確率 ∝ 三連単のオッズの逆数^.973 × AI から見た確率^.072 の期待値が高い4点。
# 係数は 9,095R の最尤（回収は見ないで決めた）。的中 5.2%（見込みも 5.2%）。回収は 99 だが95%の幅が 71〜143 で、係数を少し動かすと 70〜124 に振れる
# （697,990円の1本に頼っている）。本線にはしない。「夢枠」。
TRI_W, TRI_N = (.973, .072), 4


def tri_pick(p, nos, odds) -> dict:
    """p: AI の勝率（高い順）・odds: {(1着, 2着, 3着): オッズ} → {pts, o: 各組のオッズ, hit}。オッズがそろっていなければ {}。"""
    p = np.asarray(p, float)
    n = len(p)
    if n < 5 or not np.isfinite(p).all():
        return {}
    T, O = order_probs(p), np.zeros((n, n, n))
    pos = {int(b): i for i, b in enumerate(nos)}
    for c, v in odds.items():
        if all(x in pos for x in c):
            O[tuple(pos[x] for x in c)] = v
    if (O > 0).sum() < .9 * n * (n - 1) * (n - 2):
        return {}
    ok = O > 0
    r = np.where(ok, np.where(ok, 1 / np.where(ok, O, 1), 1e-9) ** TRI_W[0] * np.clip(T, 1e-9, 1) ** TRI_W[1], 0)
    r = r / r.sum()
    c = sorted(((i, 1 - i, k) for i in (0, 1) for k in range(2, n) if ok[i, 1 - i, k]), key=lambda t: -r[t] * O[t])[:TRI_N]
    if len(c) < TRI_N:
        return {}
    c.sort(key=lambda t: O[t])
    return {'pts': [[int(nos[i]) for i in t] for t in c], 'o': [float(O[t]) for t in c], 'hit': float(sum(r[t] for t in c))}


def tri_note(x) -> str:
    return f"◎〇で1・2着、3着はオッズのわりに来そうな馬。当たるのは{max(2, int(round(1 / x['hit'])))}回に1回くらい"


RANK = '◎〇▲△☆'


def _mark(j) -> str:
    return RANK[j] if j < 5 else f'{j + 1}番手'


def _partner_why(w) -> str:
    """このレースを買う理由。"""
    return f"◎と{_mark(w['j'])}の組が、締切まで売れてもまだ値段に見合う。きょう買える数少ないレース"


def _skip_why(w) -> str:
    """見送る理由。いちばんましな組も書く。"""
    return (f"いちばんましな ワイド {pts_text('ワイド', w['pts'])}（◎{_mark(w['j'])}）でも、"
            f"当たる見込み{w['hit'] * 100:.0f}%に対して締切の想定が{w['close']:.1f}倍。値段が安い")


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
        return f"本線は見送り。{t['why']}" + _tail(t)
    s = f"本線: {t['kind']} {pts_text(t['kind'], t['pts'])}　当たる見込み{t['hit'] * 100:.0f}%。{t['why']}"
    if t.get('pay'):
        a, b = t['pay']
        s += f"。{'いまのオッズ' if t.get('real') else '配当の目安は'}{a:.1f}倍" + (f"〜{b:.1f}倍" if b > a + .05 else '')
        if t.get('close'):
            s += f"（締切の想定は{t['close']:.1f}倍）"
        if t.get('thin'):
            s += '（いちばん人気の組だと元が取れない）'
    return s + _tail(t)


def _tail(t) -> str:
    v, x = t.get('val'), t.get('tri')
    s = f"\n{label(v)}: 単勝 {v['no']}番{v['nm']}（{v['o']:.1f}倍）。{value_note(v)}" if v else ''
    return s + (f"\n🎁おまけの三連単: {' / '.join('→'.join(map(str, q)) + f'（{o:.0f}倍）' for q, o in zip(x['pts'], x['o']))}。{tri_note(x)}" if x else '')


# ── 一発（v2026-12-23c・v2026-12-27a で想定の締切オッズに変更・docs/ev_2026-12-27.md）────────────────
# AI の勝率 × 想定の締切オッズ がいちばん高い馬の単勝。朝のオッズの動きを再現した 2024〜2026 の平地 9,437R:
#   全レース 1頭ずつ 85〜86。うち勝率8%以上で期待値2以上（🎯狙い撃ち・1日2〜3頭）は 98〜101（年 119/97/85・直前 106/109/77）。
#   前のやり方（今のオッズのまま計算・1日5〜6頭）は 92〜93。確定オッズで測った 103 は、朝に買う人の成績ではなかった。
V_MIN, V_CAP = .05, 30.0             # AI の勝率の下限・想定の締切オッズの上限（これより人気の無い馬は勝率の誤差の方が大きい）
STAR_P, STAR_EV = .08, 2.0
WM, WA = .919, .133                  # 当たる見込み = 締切の支持率^WM × AI^WA（学習外3年。想定の支持率でも 見込み11.5〜12.0%・実際12.7〜13.9%）


def value_bet(p, nos, names, odds, skip=None) -> dict:
    """p: AI の勝率・odds: 今の単勝オッズ（取れていない馬は NaN）。並びは同じ順。
    → {no, nm, i 行, o 今のオッズ, close 想定の締切オッズ, p, mk 世間, hit, ev, star, floor}。無ければ {}。
    skip: 選ばない馬（🧢ルメール騎手の人気薄。docs/lemaire_2026-12-26.md）。"""
    p, o = np.asarray(p, float), np.asarray(odds, float)
    ok = np.isfinite(o) & (o >= 1) & np.isfinite(p) & (p > 0)
    if len(p) < 5 or ok.mean() < .8:
        return {}
    m = np.where(ok, 1 / np.where(ok, o, 1), 0)
    m = m / m.sum()
    e = closing_share(p, m)
    cl = np.where(ok, .8 / np.where(ok, e, 1), np.inf)                    # 単勝の払戻率 80%
    c = np.where(ok & (p >= V_MIN) & (cl <= V_CAP) & ~(np.zeros(len(p), bool) if skip is None else np.asarray(skip, bool)))[0]
    if not len(c):
        return {}
    i = int(c[np.argmax(p[c] * cl[c])])
    q = np.where(ok, np.clip(e, 1e-9, 1) ** WM * np.clip(p, 1e-6, 1) ** WA, 0)
    return {'i': i, 'no': int(nos[i]), 'nm': str(names[i]), 'o': float(o[i]), 'close': float(cl[i]), 'p': float(p[i]), 'mk': float(m[i]), 'hit': float(q[i] / q.sum()),
            'ev': float(p[i] * cl[i]), 'star': bool(p[i] >= STAR_P and p[i] * cl[i] >= STAR_EV), 'floor': float(STAR_EV / p[i])}


def label(v) -> str:
    """5倍未満は一発と呼ばない。"""
    return '🎯狙い撃ち' if v['star'] else '💥一発' if v['o'] >= 5 else '👍素直に'


def value_note(v) -> str:
    n = max(2, int(round(1 / v['hit'])))
    s = f"AIの勝率は{v['p'] * 100:.0f}%、世間の見立ては{v['mk'] * 100:.0f}%。当たるのは{n}回に1回くらい。締切の想定は{v['close']:.1f}倍"
    return s + (f"。{v['floor']:.1f}倍以上つくうちは買い" if v['star'] else '')


def from_df(df, unraced=False, debut=False, wide=None, tri=None) -> dict:
    """inference.py の res_df（勝率順）から。val に一発（平地・新馬戦以外・オッズがそろっているとき）。"""
    import pandas as pd
    from src.paper import market
    num = lambda c: pd.to_numeric(df[c], errors='coerce')                                    # noqa: E731
    p = num('勝率(AI予測)').values
    m = market(df)
    nos = [int(float(x)) for x in df['馬番']]
    t = build(p, nos, unraced, None if m is None or m.isna().any() else m.values)
    if not t:
        return t
    jump = '芝/ダート' in df.columns and '障' in str(df['芝/ダート'].iloc[0])
    debut = debut or '新馬フラグ' in df.columns and bool((num('新馬フラグ') == 1).all())
    if m is not None and not jump and not debut and '馬名' in df.columns:
        o = num('単勝オッズ')
        if 'オッズ取得' in df.columns:
            o = o.where(df['オッズ取得'].fillna(False).astype(bool))
        from src.race_flags import lemaire_long
        t['val'] = value_bet(p, nos, list(df['馬名']), o.values, lemaire_long(df['騎手'], o) if '騎手' in df.columns else None)
        w = wide_pick(p, m.values, nos, wide) if wide and not m.isna().any() else {}
        if w:                                                        # 初出走の馬がいても、新馬戦でなければ計算する（学習外 1,452R で確認）
            go = w['ev'] >= WIDE_EV
            t.update(shape=shape(p / p.sum()), go=go, kind='ワイド' if go else '見送り', pts=w['pts'], hit=w['hit'], pay=w['pay'], close=w['close'], ev=w['ev'],
                     thin=False, real=True, j=w['j'], cand=w, why=_partner_why(w) if go else _skip_why(w))
        t['tri'] = tri_pick(p, nos, tri) if tri else {}
    if not t.get('cand') and t['go']:                                # 期待値を計れないレースは買わない（v2026-12-27a）
        t.update(go=False, kind='見送り', pay=None, thin=False, why='障害はワイドの期待値を計る式が無い' if jump else '新馬戦は力が測れない' if debut else 'ワイドのオッズがまだそろっていなくて、期待値を計れない')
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
