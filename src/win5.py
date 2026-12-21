"""WIN5 コーナー（朝刊用・表示専用）。2026-12-19

- 対象5レース・締切・先週までのキャリーオーバーは netkeiba の WIN5 ページ（race.netkeiba.com/top/win5.html?date=）から取る。
- 買い目は AI勝率と朝のオッズの勝率を半々に混ぜた確率（幾何平均）で作る: 点数の上限の中で「5レースの的中確率の積」が最大になるよう、1頭ずつ足していく。
  ★おまけコーナー（2026-12-19 v2026-12-19l）。216日のウォークフォワード（256点）で AIだけは的中5回・回収17%、
  オッズだけ 17回・52%、半々 25回・138%（日を引き直して 95%区間 44〜303・100超の確率64%・オッズだけより上の確率92%。
  1日目の当たりが払戻の52%。重み0.4/0.7 だと 50%前後＝0.5 は見てから選んだ）。64点は半々で 59%（オッズだけ 22%）、16点は 9%。
  検証は確定オッズ、朝刊は朝のオッズなので実際はこれより悪い。docs/remeasure_2026-12-21.md
- 過去の WIN5（2022-01〜2026-12・329日）の検証（docs/win5_2026-12-19.md）:
  * キャリーオーバーの日は売上が普段（中央 6.8億）の 3〜9倍に膨らみ、還元率は 78〜81% 止まり（4回）。100 は超えない。
  * 単勝オッズから見た確率の積 Πq が 1e-3.5 以上の堅い組は、買い手が群がって回収 57〜72%。
  * 1e-7〜1e-3.5 の中くらいの組は平均 95%（2022-24 は 72%・2025-26 は 124%・ぶれが大きく勝てるとは言えない）。
"""
import math
import re

WIN5_URL = 'https://race.netkeiba.com/top/win5.html?date={date}'
BUDGETS = (16, 64)               # 点数の上限（1点100円）。256点は1日25,600円でおまけには重いので外した（v2026-12-19m）
AI_WEIGHT = 0.5                   # AI勝率とオッズの勝率の混ぜ方（log の重み）。1.0 で AI だけ
ODDS_MIN_SHARE = 0.6              # オッズが取れた馬がこれ未満のレースは AI だけで組む

# Πq（単勝オッズを正規化した勝率の積・log10）の帯 → 過去の回収（docs/win5_2026-12-19.md）
_BANDS = [(-3.5, '堅い組', '過去の回収 57〜72%（買い手が群がる）'),
          (-7.0, '中くらいの組', '過去の回収 平均95%（年で 72〜124% とぶれる）'),
          (-99, '大穴の組', '過去の回収 15%')]


def _yen(s: str) -> int:
    s = s.replace(',', '').replace('円', '')
    m = re.match(r'(?:(\d+)億)?(?:(\d+)万)?(\d*)$', s)
    if not m:
        return 0
    a, b, c = m.groups()
    return int(a or 0) * 10 ** 8 + int(b or 0) * 10 ** 4 + int(c or 0)


def parse_win5_page(html: str) -> dict:
    """WIN5 ページの HTML → {'rids': [5つ・表示順], 'races': ['中山10R 北総S', ...], 'deadline': '14:40', 'co': 円}。
    対象が無い日は {}。"""
    from bs4 import BeautifulSoup
    rids = list(dict.fromkeys(re.findall(r'race_id=(\d{12})', html)))[:5]
    if len(rids) != 5:
        return {}
    text = BeautifulSoup(html, 'html.parser').get_text(' ', strip=True)
    co = 0
    m = re.search(r'キャリーオーバー ([\d億万,]+円)', text)
    if m:
        co = _yen(m.group(1))
    races = []
    m = re.search(r'対象レース 1レース 2レース 3レース 4レース 5レース レース (.+?) 勝ち馬', text)
    if m:
        races = re.findall(r'(\S+?\d+R \S+)', m.group(1))[:5]
    dl = re.findall(r'締切 (\d{1,2}:\d{2})', text)
    return {'rids': rids, 'races': races if len(races) == 5 else [], 'deadline': min(dl) if dl else '', 'co': co}


def fetch_win5_info(date_str: str) -> dict:
    """date_str = 'YYYYMMDD'。取れなければ {}（朝刊は WIN5 コーナー無しで続ける）。"""
    try:
        from src.config import http_get, get_headers
        r = http_get(WIN5_URL.format(date=date_str), headers=get_headers(), timeout=15, retries=1)
        if r is None or r.status_code != 200:
            return {}
        r.encoding = r.apparent_encoding or 'utf-8'
        return parse_win5_page(r.text)
    except Exception:
        return {}


def _legs(dfs: list) -> list:
    """各レースの [(馬番, 馬名, 混ぜた勝率, オッズ, 印, AI勝率), ...]（混ぜた勝率の高い順）。
    混ぜた勝率 ∝ AI勝率^w × (1/オッズ)^(1-w)（w=AI_WEIGHT）。オッズが足りないレースは AI勝率だけ。"""
    import pandas as pd
    out = []
    for df in dfs:
        p = pd.to_numeric(df.get('勝率(AI予測)'), errors='coerce').fillna(0)
        o = pd.to_numeric(df.get('単勝オッズ'), errors='coerce')
        if 'オッズ取得' in df.columns:
            o = o.where(df['オッズ取得'].astype(bool))
        rows = []
        for idx in df.index:
            rows.append((int(float(df.at[idx, '馬番'])), str(df.at[idx, '馬名']), float(p.loc[idx]),
                         float(o.loc[idx]) if pd.notna(o.loc[idx]) and o.loc[idx] > 1 else None,
                         str(df.at[idx, '印'] if '印' in df.columns else '')))
        s = sum(r[2] for r in rows) or 1.0
        rows = [(a, b, c / s, d, e) for a, b, c, d, e in rows]
        n_odds = sum(1 for r in rows if r[3])
        if rows and n_odds >= ODDS_MIN_SHARE * len(rows) and AI_WEIGHT < 1:
            inv = {r[0]: 1 / r[3] for r in rows if r[3]}
            si = sum(inv.values())
            # オッズの無い馬は、取れた馬で一番低い市場勝率を仮に置く
            floor = min(inv.values()) / si
            w = [math.exp(AI_WEIGHT * math.log(max(c, 1e-6)) + (1 - AI_WEIGHT) * math.log(max(inv.get(a, floor * si) / si, 1e-6)))
                 for a, b, c, d, e in rows]
            sw = sum(w)
            rows = [(a, b, wi / sw, d, e, c) for (a, b, c, d, e), wi in zip(rows, w)]
        else:
            rows = [(a, b, c, d, e, c) for a, b, c, d, e in rows]
        out.append(sorted(rows, key=lambda r: -r[2]))
    return out


def make_plan(legs: list, budget: int) -> dict:
    """点数 ≤ budget で 5レースの的中確率の積（各レースで選んだ馬の勝率の和の積）を最大にする。
    1頭ずつ『確率の伸び(log) / 点数の伸び(log)』が一番大きい足し方を選ぶ。"""
    k = [1] * len(legs)
    cov = [lg[0][2] if lg else 0.0 for lg in legs]
    pts = 1
    while True:
        best, bi = 0.0, -1
        for i, lg in enumerate(legs):
            if k[i] >= len(lg):
                continue
            np_ = pts // k[i] * (k[i] + 1)
            if np_ > budget:
                continue
            gain = math.log(cov[i] + lg[k[i]][2]) - math.log(max(cov[i], 1e-12))
            ratio = gain / math.log((k[i] + 1) / k[i])
            if ratio > best:
                best, bi = ratio, i
        if bi < 0:
            break
        pts = pts // k[bi] * (k[bi] + 1)
        cov[bi] += legs[bi][k[bi]][2]
        k[bi] += 1
    prob = 1.0
    for c in cov:
        prob *= c
    return {'points': pts, 'prob': prob, 'picks': [[r[0] for r in lg[:n]] for lg, n in zip(legs, k)]}


def honmei_band(legs: list) -> tuple:
    """5レースとも1番手（混ぜた勝率）の組の Πq（単勝オッズから見た確率の積）と、その帯の過去の回収。"""
    lq = 0.0
    for lg in legs:
        inv = [1 / r[3] for r in lg if r[3]]
        top = lg[0][3]
        if not top or not inv:
            return None, '', ''
        lq += math.log10((1 / top) / sum(inv))
    for th, name, note in _BANDS:
        if lq >= th:
            return lq, name, note
    return lq, '', ''


def build_win5(info: dict, results_list: list) -> dict:
    """朝刊の results_list（ritem に 'rid' がある）から WIN5 コーナーのデータを作る。対象が揃わなければ None。"""
    if not info or not info.get('rids'):
        return None
    by = {str(r.get('rid')): r for r in results_list if r.get('rid')}
    if not all(x in by for x in info['rids']):
        return None
    items = [by[x] for x in info['rids']]
    legs = _legs([it['df'] for it in items])
    plans = [make_plan(legs, b) for b in BUDGETS]
    lq, band, note = honmei_band(legs)
    # 各レースの判定: 一番広い買い目で何頭使ったか（欲張りの足し方が「強い1番手は1頭・割れていれば広げる」を自動で決める）
    wide = plans[-1]['picks']
    judge = ['🔒1頭' if len(pk) == 1 else ('🌀混戦' if len(pk) >= 4 else f'{len(pk)}頭') for pk in wide]
    names = info.get('races') or [f"{it.get('place', '')}{it.get('num', '')}R {it.get('title', '')}" for it in items]
    return {'races': names, 'deadline': info.get('deadline', ''), 'co': int(info.get('co') or 0),
            'legs': [[{'no': r[0], 'nm': r[1], 'p': round(r[2] * 100, 1), 'o': r[3], 'mk': r[4], 'ai': round(r[5] * 100, 1)}
                      for r in lg[:5]] for lg in legs],
            'plans': plans, 'judge': judge, 'honmei_lq': lq, 'honmei_band': band, 'honmei_note': note,
            'honmei_prob': math.prod(lg[0][2] for lg in legs)}


def _pct(p: float) -> str:
    if p >= 0.01:
        return f'{p * 100:.1f}%'
    return f'{p * 100:.2f}%' if p >= 0.0001 else f'1/{int(round(1 / p)):,}'


def _co_text(co: int) -> str:
    if not co:
        return 'キャリーオーバー なし（WIN5 の還元率は 70%）'
    oku = co / 1e8
    return (f'キャリーオーバー {oku:.2f}億円。ただし過去の CO の日は売上が普段の3〜9倍に膨らみ、'
            f'還元率は 78〜81% 止まり（100は超えない）')


def win5_html(w: dict) -> str:
    """朝刊HTMLに差し込む WIN5 コーナー（自己完結の小さな CSS 付き）。"""
    if not w:
        return ''
    esc = lambda s: (str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;'))
    legs_html = []
    for i, (rn, lg) in enumerate(zip(w['races'], w['legs'])):
        hs = ''.join(
            f'<div class="w5h"><span class="w5mk">{esc(h["mk"])}</span><span class="w5no num">{h["no"]}</span>'
            f'<span class="w5nm">{esc(h["nm"])}</span><span class="w5p num">{h["p"]:.1f}%</span>'
            f'<span class="w5ai num">AI{h.get("ai", h["p"]):.0f}</span>'
            f'<span class="w5o num">{(str(h["o"]) + "倍") if h["o"] else "-"}</span></div>' for h in lg)
        jd = (w.get('judge') or [''] * 5)[i]
        legs_html.append(f'<div class="w5leg"><div class="w5rn">{i + 1}. {esc(rn)} <span class="w5jd">{esc(jd)}</span></div>{hs}</div>')
    plans_html = ''.join(
        f'<div class="w5plan"><b class="num">{p["points"]}点</b><span class="num">（{p["points"] * 100:,}円）</span>'
        f'<span class="w5pp num">的中確率 {_pct(p["prob"])}</span>'
        f'<div class="w5pk num">{" / ".join("·".join(str(x) for x in pk) for pk in p["picks"])}</div></div>'
        for p in w['plans'])
    band = ''
    if w.get('honmei_band'):
        band = (f'<div class="w5note">5レースとも1番手の組（的中確率 {_pct(w["honmei_prob"])}）は'
                f'<b>{esc(w["honmei_band"])}</b>: {esc(w["honmei_note"])}</div>')
    css = ('<style>.w5{background:var(--card);border:1px solid var(--line);border-radius:14px;box-shadow:var(--shadow);'
           'padding:12px 13px;margin-top:12px}.w5 h2{font-size:15px;margin:0 0 6px}.w5sub{font-size:11px;color:var(--muted);'
           'margin-bottom:8px;line-height:1.5}.w5legs{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px}'
           '.w5leg{border:1px solid var(--line);border-radius:10px;padding:6px 8px}.w5rn{font-size:11.5px;font-weight:800;margin-bottom:3px}'
           '.w5h{display:flex;gap:5px;font-size:12px;align-items:center}.w5mk{width:14px;color:var(--accent);font-weight:800}'
           '.w5no{width:18px;text-align:right;font-weight:700}.w5nm{flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}'
           '.w5jd{font-size:10.5px;font-weight:700;color:var(--muted);margin-left:4px}.w5p{font-weight:700}.w5ai{color:var(--muted);font-size:10.5px;width:30px;text-align:right}.w5o{color:var(--muted);font-size:11px;width:44px;text-align:right}'
           '.w5plans{display:flex;flex-direction:column;gap:6px;margin-top:10px}.w5plan{font-size:12.5px;border-left:3px solid var(--accent);'
           'padding-left:8px}.w5pp{margin-left:8px;font-weight:800;color:var(--money)}.w5pk{font-size:12px;color:var(--muted);margin-top:1px}'
           '.w5note{font-size:11px;margin-top:8px;padding:6px 8px;border-radius:8px;background:var(--warn-bg);color:var(--warn);line-height:1.5}'
           '</style>')
    return (css + f'<section class="w5"><h2>🎰 おまけ: WIN5 <span class="w5sub">締切 {esc(w["deadline"])}</span></h2>'
            f'<div class="w5sub">{esc(_co_text(w["co"]))}。<br>買い目は <b>AI勝率と朝のオッズを半々に混ぜた勝率</b>で、点数の上限の中で'
            f'的中確率が一番高くなる組み方（各レースの馬番を・でつなぐ。%は混ぜた勝率、AIの後ろはAI勝率）。'
            f'強い1番手がいるレースは1頭（🔒）、割れているレースは広げる（🌀）を自動で決めています。</div>'
            f'<div class="w5legs">{"".join(legs_html)}</div><div class="w5plans">{plans_html}</div>{band}'
            f'<div class="w5note">⏰ 朝のオッズは締切までにかなり動きます。買うなら締切前に最新のオッズで見直しを。<br>'
            f'過去216日の検証（半々）: 16点は当たり2回（2万・1万）、64点は7回（月1回ほど・回収59%）。'
            f'勝てる買い方ではなく、当たりやすい組み方の目安です。</div></section>')


def win5_txt(w: dict) -> str:
    if not w:
        return ''
    lines = ['━━━━ 🎰 おまけ: WIN5 ━━━━', f'締切 {w["deadline"]} / {_co_text(w["co"])}',
             '（AI勝率と朝のオッズを半々に混ぜた勝率で組んでいます。締切前に最新オッズで見直しを）']
    for i, (rn, lg) in enumerate(zip(w['races'], w['legs'])):
        jd = (w.get('judge') or [''] * 5)[i]
        lines.append(f'{i + 1}. {rn} {jd}: ' + ' '.join(f'{h["mk"]}{h["no"]}({h["p"]:.0f}%)' for h in lg[:4]))
    for p in w['plans']:
        lines.append(f'  {p["points"]}点 的中確率 {_pct(p["prob"])}: ' + ' / '.join('·'.join(map(str, pk)) for pk in p['picks']))
    if w.get('honmei_band'):
        lines.append(f'  5レースとも1番手の組は{w["honmei_band"]}: {w["honmei_note"]}')
    return '\n'.join(lines) + '\n'
