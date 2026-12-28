"""
formation_view.py — 隊列予想図（1角の想定隊列・静止画）

v2026-12-21ab: 競馬中継風のアニメーション（毎回 AI勝率から着順を抽選して走らせる）をやめ、
新聞の「展開予想図」と同じ静止画にした。アプリ・JRA の朝刊・地方のページで同じ部品を使う。

★見せ方
  - 左が前（← 進行方向）、上が内ラチ。丸は馬番で、色は枠の色。
  - 横の位置は、JRA は 1角の位置を当てるモデル（src/jra_pos.py・無ければ jra_ai.py）、地方は pace_model の想定隊列（前走の1角の位置から）。縦は馬番から内外を置いただけの目安
    （内外の位置は予想していない。重ならないように段をずらしている）。
  - ◎〇▲△☆ は丸の外側の輪と、左上の小さな印で示す。
  - 前走の位置が取れない馬（新馬・初出走の転入など）は点線の丸で、真ん中付近に置く。
  - 位置の実測のぶれは SD 0.275（14頭立てで±3〜4頭）。図の下にも書く。

★外部通信なし・JS なし（SVG と CSS だけ）。朝刊はダウンロードしてオフラインで見る。

使い方:
    from src.formation_view import formation_rows_from_df, build_formation_html, FORMATION_CSS
    rows = formation_rows_from_df(res_df)
    html = build_formation_html(rows, pace='⚡ 想定ハイペース', track='芝')
    # CSS はページに1回だけ（FORMATION_CSS）。単体で見せるときは include_css=True。

rows: 各馬 dict のリスト
    no（馬番）, nm（馬名）, mk（印）, w（AI勝率）, e（想定位置率 0=前〜1=後）, z（ゾーン）, k（前走の位置が取れたか）, wk（枠番・無ければ計算）
"""

import html as _html
import re

_MARK_COLOR = {'◎': '#c0392b', '○': '#2471a3', '〇': '#2471a3', '▲': '#1e8449',
               '△': '#8e6a1f', '☆': '#7d3c98'}

# 枠の色（JRA・地方共通）: 地の色, 文字の色
WAKU_COLOR = {1: ('#ffffff', '#222'), 2: ('#222222', '#fff'), 3: ('#e0393e', '#fff'),
              4: ('#2f6fd6', '#fff'), 5: ('#f2d230', '#222'), 6: ('#2e9b4b', '#fff'),
              7: ('#f08a24', '#fff'), 8: ('#f29bbd', '#222')}

ZONES = ('逃げ', '先行', '中団', '後方')


def mark_color(mark: str, win: float = 0.0) -> str:
    """印とAI勝率から表示色を決める。"""
    m = (mark or '').strip()
    if m in _MARK_COLOR:
        return _MARK_COLOR[m]
    return '#8a9aa5' if (win or 0) < 0.08 else '#5d6d78'


def waku_of(no: int, n: int) -> int:
    """馬番と頭数から枠番（8枠より多い頭数は外の枠から2頭ずつ入る）。"""
    try:
        no, n = int(no), int(n)
    except (TypeError, ValueError):
        return 0
    if no < 1 or n < 1:
        return 0
    if n <= 8:
        return min(no, 8)
    base, extra = divmod(n, 8)
    cum = 0
    for f in range(1, 9):
        cum += base + (1 if f > 8 - extra else 0)
        if no <= cum:
            return f
    return 8


FORMATION_CSS = """
<style>
.kbfm{margin:8px 0 0;border:1px solid var(--line,#dfe3ea);border-radius:10px;padding:8px 9px 7px;background:var(--card,#fff)}
.kbfm-hd{display:flex;align-items:center;gap:7px;flex-wrap:wrap;font-size:12.5px;font-weight:800;margin-bottom:5px;color:var(--ink,#171a24)}
.kbfm-pace{font-size:11.5px;font-weight:800;padding:1px 8px;border-radius:999px;background:var(--warn-bg,#fbf1dc);color:var(--warn,#b0791b)}
.kbfm-dir{margin-left:auto;font-size:10.5px;color:var(--muted,#616b7b);font-weight:700}
.kbfm svg{display:block;width:100%;height:auto}
.kbfm .t-turf{fill:#3f8a4f}.kbfm .t-dirt{fill:#a9825a}.kbfm .t-none{fill:#7c8a96}
.kbfm .rail{stroke:#f4f4ef;stroke-width:3}
.kbfm .post{stroke:#f4f4ef;stroke-width:1.5}
.kbfm .zl{stroke:rgba(255,255,255,.45);stroke-width:1;stroke-dasharray:3 4}
.kbfm .zt{fill:var(--muted,#616b7b);font-size:11px;font-weight:800}
.kbfm .io{fill:rgba(255,255,255,.75);font-size:9.5px;font-weight:700}
.kbfm .hn{font-size:12px;font-weight:900}
.kbfm .mkt{font-size:11px;font-weight:900}
.kbfm-list{display:flex;flex-direction:column;gap:3px;margin-top:6px}
.kbfm-z{display:flex;align-items:center;gap:4px;flex-wrap:wrap;font-size:11.5px}
.kbfm-z b{flex:0 0 auto;width:30px;color:var(--muted,#616b7b);font-size:11px}
.kbfm-n{display:inline-flex;align-items:center;justify-content:center;min-width:19px;height:17px;border-radius:4px;
 font-size:11px;font-weight:900;padding:0 3px;border:1px solid rgba(128,128,128,.6)}
.kbfm-n.u{border-style:dashed;opacity:.7}
.kbfm-m{font-size:11px;font-weight:900;margin-left:2px}
.kbfm-key{margin-top:5px;font-size:11.5px;line-height:1.5}
.kbfm-key span{display:inline-block;margin-right:9px}
.kbfm-ft{font-size:9.5px;color:var(--muted,#616b7b);margin-top:4px;line-height:1.4}
</style>
"""


def formation_rows_from_df(df, limit: int = 18) -> list:
    """res_df（inference の戻り）から隊列予想図の行を作る。想定位置率が無ければ []。"""
    if df is None or '想定位置率' not in getattr(df, 'columns', []):
        return []
    n = len(df)
    out = []
    for _, r in df.head(limit).iterrows():
        try:
            mid = float(r['想定位置率'])
        except (TypeError, ValueError):
            continue
        if mid != mid:
            continue
        try:
            no = int(float(r.get('馬番', 0) or 0))
        except (TypeError, ValueError):
            no = 0
        try:
            wk = int(float(r.get('枠番', 0) or 0))
        except (TypeError, ValueError):
            wk = 0
        k = r.get('想定位置既知', True)
        out.append({'no': no, 'nm': str(r.get('馬名', '')), 'mk': str(r.get('印', '') or '').strip(),
                    'w': float(r.get('勝率(AI予測)', 0) or 0), 'e': mid,
                    'z': str(r.get('想定ゾーン', '') or ''), 'k': bool(k) if k == k else True,
                    'wk': wk if 1 <= wk <= 8 else waku_of(no, n)})
    return out


def _layout(rows, W, x0, x1, lanes, gap):
    """横の位置（前ほど左）と段（内ほど上）を決める。重なったら外の段へ、それでも無理なら少し後ろへずらす。"""
    n = len(rows)
    es = [r['e'] for r in rows]
    lo, hi = min(es), max(es)
    order = sorted(range(n), key=lambda i: (es[i], rows[i]['no']))
    pct = {i: (k / max(n - 1, 1)) for k, i in enumerate(order)}
    pos = {}
    for i in range(n):
        nm = (es[i] - lo) / (hi - lo) if hi > lo else 0.5
        pos[i] = 0.5 * pct[i] + 0.5 * nm
    xs = {i: x0 + pos[i] * (x1 - x0) for i in range(n)}
    nos = sorted(r['no'] for r in rows)
    rank_no = {no: k for k, no in enumerate(nos)}
    last = [-1e9] * lanes
    lane_of, xfinal = {}, {}
    for i in sorted(range(n), key=lambda i: xs[i]):
        pref = rank_no[rows[i]['no']] / max(n - 1, 1) * (lanes - 1)
        cands = sorted(range(lanes), key=lambda L: (abs(L - pref), L))
        pick = next((L for L in cands if xs[i] - last[L] >= gap), None)
        if pick is None:
            pick = min(cands, key=lambda L: (last[L] + gap - xs[i]) + 0.01 * abs(L - pref))
            x = last[pick] + gap
        else:
            x = xs[i]
        lane_of[i], xfinal[i] = pick, x
        last[pick] = x
    mx = max(xfinal.values())
    if mx > x1:   # 後ろがはみ出したら全体を詰める
        mn = min(xfinal.values())
        for i in xfinal:
            xfinal[i] = mn + (xfinal[i] - mn) * (x1 - mn) / (mx - mn)
    return xfinal, lane_of


def build_formation_html(rows: list, pace: str = '', track: str = '', include_css: bool = False, ai_pos: bool = False,
                         note: str = '') -> str:
    """隊列予想図（SVG＋ゾーン別の並び）の HTML。rows が空なら ''。"""
    rows = [r for r in (rows or []) if r.get('no')]
    if len(rows) < 2:
        return ''
    n = len(rows)
    W = 440
    lanes = 3 if n <= 8 else (4 if n <= 13 else 5)
    LH, R = 30, 12
    top, pad = 14, 8
    H_track = top + lanes * LH + pad
    H = H_track + 20
    x0, x1 = 30, W - 18
    xs, lane = _layout(rows, W, x0, x1, lanes, 2 * R + 3)
    tcls = 't-turf' if '芝' in (track or '') else ('t-dirt' if 'ダ' in (track or '') else 't-none')

    zones = {}
    for i, r in enumerate(rows):
        zones.setdefault(r.get('z') or '', []).append(i)
    svg = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="隊列予想図">',
           f'<rect class="{tcls}" x="0" y="0" width="{W}" height="{H_track}" rx="8"/>',
           f'<line class="rail" x1="6" y1="5" x2="{W - 6}" y2="5"/>']
    for px in range(20, W, 40):
        svg.append(f'<line class="post" x1="{px}" y1="5" x2="{px}" y2="10"/>')
    svg.append(f'<text class="io" x="8" y="21">内</text><text class="io" x="8" y="{H_track - 7}">外</text>')
    # ゾーンの境目（並びの中で隣のゾーンとの中間）と下のラベル
    zx = {z: [xs[i] for i in idx] for z, idx in zones.items() if z in ZONES}
    present = [z for z in ZONES if z in zx]
    for a, b in zip(present, present[1:]):
        bx = (max(zx[a]) + min(zx[b])) / 2
        svg.append(f'<line class="zl" x1="{bx:.1f}" y1="12" x2="{bx:.1f}" y2="{H_track - 3}"/>')
    for z in present:
        cx = (min(zx[z]) + max(zx[z])) / 2
        svg.append(f'<text class="zt" x="{cx:.1f}" y="{H - 5}" text-anchor="middle">{z}</text>')
    # 印の無い馬を先に描き、印の馬を上に重ねる
    for i in sorted(range(n), key=lambda i: (rows[i]['mk'] in _MARK_COLOR, rows[i]['w'])):
        r = rows[i]
        cx, cy = xs[i], top + lane[i] * LH + LH / 2
        bg, fg = WAKU_COLOR.get(r.get('wk') or waku_of(r['no'], n), ('#ccc', '#222'))
        mk = r['mk'] if r['mk'] in _MARK_COLOR else ''
        dash = '' if r.get('k', True) else ' stroke-dasharray="3 2"'
        op = '' if r.get('k', True) else ' opacity="0.75"'
        if mk:
            svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{R + 3}" fill="none" stroke="{_MARK_COLOR[mk]}" stroke-width="3"/>')
        svg.append(f'<g{op}><circle cx="{cx:.1f}" cy="{cy:.1f}" r="{R}" fill="{bg}" stroke="#333" stroke-width="1.2"{dash}/>'
                   f'<text class="hn" x="{cx:.1f}" y="{cy + 4.2:.1f}" text-anchor="middle" fill="{fg}">{r["no"]}</text></g>')
        if mk:
            svg.append(f'<text class="mkt" x="{cx - R - 1:.1f}" y="{cy - R + 2:.1f}" text-anchor="middle" '
                       f'fill="{_MARK_COLOR[mk]}" stroke="#fff" stroke-width="2.5" paint-order="stroke">{mk}</text>')
    svg.append('</svg>')

    def pill(i):
        r = rows[i]
        bg, fg = WAKU_COLOR.get(r.get('wk') or waku_of(r['no'], n), ('#ccc', '#222'))
        mk = r['mk'] if r['mk'] in _MARK_COLOR else ''
        m = f'<span class="kbfm-m" style="color:{_MARK_COLOR[mk]}">{mk}</span>' if mk else ''
        return (f'{m}<span class="kbfm-n{"" if r.get("k", True) else " u"}" '
                f'style="background:{bg};color:{fg}">{r["no"]}</span>')

    lst = []
    for z in present:
        idx = sorted(zones[z], key=lambda i: xs[i])
        lst.append(f'<div class="kbfm-z"><b>{z}</b>{"".join(pill(i) for i in idx)}</div>')
    key = []
    for mk in ('◎', '〇', '○', '▲'):
        for i, r in enumerate(rows):
            if r['mk'] == mk:
                key.append(f'<span><b style="color:{_MARK_COLOR[mk]}">{mk}</b>{r["no"]} '
                           f'{_html.escape(r["nm"][:9])}：{_html.escape(r.get("z") or "")}</span>')
    pace_html = f'<span class="kbfm-pace">{_html.escape(pace)}</span>' if pace else ''
    unknown = any(not r.get('k', True) for r in rows)
    if ai_pos:                 # JRA（v2026-12-22e〜）: 1角の位置を当てるモデルの予想
        foot = '左が前・上が内。横は1角の位置のAI予想で、実際は±3〜4頭ずれる。縦（内外）は馬番から置いただけ。' + (note or '')
    else:
        foot = ('左が前・上が内。横は前走までの1角の位置からの目安で、±3〜4頭はぶれる。縦（内外）は馬番から置いただけ。'
                + ('点線＝前走の位置が取れない馬（真ん中付近に置いた）。' if unknown else '')
                + (note or '') + '予想（勝率・印）には使っていない。')
    return ((FORMATION_CSS if include_css else '')
            + '<div class="kbfm"><div class="kbfm-hd">🏇 隊列予想（1角）' + pace_html
            + '<span class="kbfm-dir">← 進行方向</span></div>' + ''.join(svg)
            + '<div class="kbfm-list">' + ''.join(lst) + '</div>'
            + ('<div class="kbfm-key">' + ''.join(key) + '</div>' if key else '')
            + f'<div class="kbfm-ft">{foot}</div></div>')


def pace_label(pace_text: str) -> str:
    """pace_text から「⚡ 想定ハイペース」の部分だけ取り出す（無ければ ''）。"""
    m = re.search(r'(\S+)\s*想定([^｜\s]+)｜', pace_text or '')
    return f'{m.group(1)} 想定{m.group(2)}' if m else ''
