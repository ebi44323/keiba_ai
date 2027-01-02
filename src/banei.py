"""ばんえい（帯広）の夕方投稿（最終3レース）。南関東の夕方投稿と同じ形。
v2026-12-21aa から印・勝率は AI（src/banei_ai.py・banei_ai/）。AI が無いときだけ下の目安勝率に戻る。

2023〜2026 の全 6,968R で確かめた（docs/banei_2026-12-21.md）。

目安勝率 = 単勝オッズの勝率 × 次の1つだけ
  - 💤前走大差負け: 前走で勝ち馬から30秒以上離され、2〜3走前は5秒以内だった馬 ×0.77
    （「調教代わりに使った」と見られる負け。次走は 3着内 −4.4pt・毎年 −3.5〜−5.1・複回58。
      前半で当てはめて後半で試しても、〜2025 で当てはめて 2026 で試しても市場より当たる。厩舎による違いは無い）
ほかの条件は年ごとには同じ向きでも、勝率に掛けると学習していない年で市場より悪くなったので、表示だけのタグにする:
  - ⬇️斤量−10kg（1つ下の組へ）: 3着内 +2.2pt・毎年プラス
  - ⬆️斤量+11〜29kg: −2.3pt / 📉馬体重−15kg以上: −4.3pt（馬体重は発表後だけ）
  - 牡5歳 / 牡8歳以上（せん馬も同じ扱い）: 複回 60台
  - 🏅/👎騎手: 2023〜2026 の毎年、同じ人気帯より上 / 下だった騎手（ばんえいは騎手の差が年をまたいで続く）
取得元は nar.netkeiba.com（出馬表・馬柱・単勝オッズ API）。100% を超える条件は見つかっていない。
"""
import re
import datetime

from src.nankan import _get, _txt, _BASE, _power, fetch_odds, power_txt, race_list

PLACE = '65'
N_LAST = 3
F_BIGLOSS = 0.77
# 2023〜2026 の毎年、同じ単勝オッズ帯の馬より3着内が上だった / 下だった騎手（docs/banei_2026-12-21.md）
JOCKEY_PLUS = ('金田利貴', '菊池一樹', '村上章', '藤本匠')
JOCKEY_MINUS = ('長澤幸太', '鈴木恵介', '島津新', '渡来心路')


def race_ids(date8: str, lst=None) -> list:
    """その日のばんえいの最終3レースと重賞（重賞は8Rなどに組まれる日がある・v2027-01-02a）。"""
    lst = race_list(date8) if lst is None else lst
    ids = sorted(x['rid'] for x in lst if x['rid'][4:6] == PLACE)
    return sorted(set(ids[-N_LAST:]) | {x['rid'] for x in lst if x['rid'][4:6] == PLACE and x.get('grade')})


def parse_shutuba(html: str) -> dict:
    info = {}
    m = re.search(r'class="RaceName">(.*?)</div>', html, re.S)
    info['name'] = _txt(m.group(1)) if m else ''
    m = re.search(r'class="RaceData01">(.*?)</div>', html, re.S)
    d1 = _txt(m.group(1)) if m else ''
    m = re.search(r'(\d{1,2}):(\d{2})発走', d1)
    info['time'] = f'{int(m.group(1)):02d}:{m.group(2)}' if m else ''
    info['course'] = '直200m'
    m = re.search(r'水分量\s*[:：]\s*([\d.]+)', d1)
    info['baba'] = f'水分{m.group(1)}%' if m else ''
    horses = []
    for row in re.findall(r'<tr class="HorseList[^"]*".*?</tr>', html, re.S):
        h = {}
        m = re.search(r'class="Umaban\d*[^"]*">\s*(\d+)', row)
        if not m:
            continue
        h['馬番'] = int(m.group(1))
        m = re.search(r'class="Waku(\d)"', row)
        h['枠番'] = int(m.group(1)) if m else 0
        m = re.search(r'class="HorseName">.*?/horse/(\w+)"[^>]*>([^<]+)<', row, re.S)
        h['馬ID'], h['馬名'] = (m.group(1), m.group(2).strip()) if m else ('', '')
        m = re.search(r'class="Age">\s*([^<\s]+)', row)
        h['性齢'] = m.group(1) if m else ''
        m = re.search(r'(\d+)', h['性齢'])
        h['年齢'] = int(m.group(1)) if m else 0
        h['牝'] = h['性齢'].startswith('牝')
        m = re.search(r'<td class="Txt_C">\s*([\d.]+)\s*</td>', row)
        h['斤量'] = float(m.group(1)) if m else None
        m = re.search(r'class="Jockey">.*?title="([^"]+)"', row, re.S)
        h['騎手'] = m.group(1) if m else ''
        m = re.search(r'class="Trainer">.*?title="([^"]*)"', row, re.S)
        h['厩舎'] = m.group(1).strip() if m else ''
        m = re.search(r'class="Weight">\s*(\d+)\s*<small>\(([+-]?\d+)\)', row)
        h['馬体重'] = int(m.group(1)) if m else None
        h['馬体重増減'] = int(m.group(2)) if m else None
        h['取消'] = bool(re.search(r'Cancel|取消|除外', row))
        h['オッズ'], h['人気'] = None, None
        horses.append(h)
    info['horses'] = horses
    return info


def parse_past(html: str) -> dict:
    """馬柱 → {馬番: [{'着': 着順, '斤量': kg, '差': 勝ち馬との秒差}, ...]}（新しい順）。"""
    out = {}
    for row in re.findall(r'<tr class="HorseList.*?</tr>', html, re.S):
        um = None
        for c, v in re.findall(r'<td class="([^"]*)"[^>]*>(.*?)</td>', row, re.S):
            if c == 'Waku':
                t = re.sub(r'\D', '', _txt(v))
                um = int(t) if t else None
        if not um:
            continue
        runs = []
        for p in re.findall(r'<td class="Past[^"]*"[^>]*>(.*?)</td>', row, re.S)[:5]:
            m = re.search(r'class="Data01">.*?<span class="Num">([^<]*)</span>', p, re.S)
            if not m:
                continue
            t = re.sub(r'\D', '', m.group(1))
            rank = int(t) if t else None
            m = re.search(r'class="Data03">(.*?)</div>', p, re.S)
            k = re.findall(r'(\d{3,4}(?:\.\d)?)\s*$', _txt(m.group(1))) if m else []
            m = re.search(r'class="Data07">.*?\(([+-]?[\d.]+)\)', p, re.S)
            diff = float(m.group(1)) if m else None
            if rank == 1:
                diff = 0.0
            runs.append({'着': rank, '斤量': float(k[0]) if k else None, '差': diff})
        out[um] = runs
    return out


def big_loss(runs: list) -> bool:
    """前走で30秒以上負け、2〜3走前に5秒以内があった。"""
    if not runs or runs[0].get('差') is None or runs[0]['差'] < 30:
        return False
    return any(r.get('差') is not None and r['差'] <= 5 for r in runs[1:3])


def tags_of(h: dict, runs: list) -> list:
    t = []
    if big_loss(runs):
        t.append(f"💤前走{runs[0]['差']:.0f}秒負け")
    if runs and runs[0].get('斤量') and h.get('斤量'):
        dk = h['斤量'] - runs[0]['斤量']
        if dk == -10:
            t.append('⬇️斤量−10kg')
        elif 11 <= dk <= 29:
            t.append(f'⬆️斤量+{dk:.0f}kg')
    if h.get('馬体重増減') is not None and h['馬体重増減'] <= -15:
        t.append(f"📉体重{h['馬体重増減']}kg")
    sx = (h.get('性齢') or '牡')[0]
    if not h.get('牝') and (h.get('年齢') == 5 or h.get('年齢', 0) >= 8):
        t.append(f"{sx}{h['年齢']}歳")
    jk = h.get('騎手', '')
    if any(jk.startswith(x) for x in JOCKEY_PLUS):
        t.append(f'🏅{jk}')
    elif any(jk.startswith(x) for x in JOCKEY_MINUS):
        t.append(f'👎{jk}')
    return t


def score(horses: list, ai: bool = False) -> list:
    hs = [h for h in horses if h.get('オッズ') and h['オッズ'] > 0 and not h.get('取消')]
    if not hs:
        return []
    inv = sum(1 / h['オッズ'] for h in hs)
    rank = {id(h): k + 1 for k, h in enumerate(sorted(hs, key=lambda h: h['オッズ']))}
    ai = ai and any(h.get('AI') for h in hs)
    for h in hs:
        h['市場勝率'] = (1 / h['オッズ']) / inv
        if ai:
            h['_w'] = h['AI'][0] if h.get('AI') else h['市場勝率'] * 0.5
        else:
            h['_w'] = h['市場勝率'] * (F_BIGLOSS if any(t.startswith('💤') for t in h['tags']) else 1.0)
    tot = sum(h['_w'] for h in hs)
    for h in hs:
        h['目安勝率'] = h['_w'] / tot
    hs.sort(key=lambda h: -h['目安勝率'])
    for i, h in enumerate(hs):
        h['印'] = '◎〇▲△△'[i] if i < 5 else ''
        if ai:
            h['AI複勝率'] = max(h['AI'][1], h['目安勝率']) if h.get('AI') else None
            h['期待値'] = h['目安勝率'] * h['オッズ']
            if i < 5 and rank[id(h)] >= 6:
                h['tags'].insert(0, '💣AI上位の人気薄')
            elif i >= 7 and rank[id(h)] <= 3:
                h['tags'].insert(0, '⚠️AIが低い人気馬')
    return hs


def comeback_tags(ranked: list) -> None:
    """🔄巻き返し候補（表示だけ）: 前走6着以下なのに AI 3番手以内。学習外3年 4,047頭で 複回89（見込み82・見込み超100%・3年とも +8）・
    単回90（79）。同じ負け方でも AI 6番手以下は見込みどおり（docs/tags_2026-12-22.md）。"""
    from src.race_flags import comeback
    for h in ranked[:3]:
        if comeback(h.get('前走着')):
            h['tags'].insert(0, '🔄巻き返し候補')


def upside_of(info: dict) -> dict:
    """🎯上振れ狙い／⏸️見送り（表示だけ・src/tickets.py）。検証した v2 の AI のときだけ。発売前の予想オッズでは出さない。"""
    hs = info.get('ranked') or []
    if not info.get('v2') or info.get('odds_status') == 'yoso' or not hs:
        return {}
    from src.tickets import upside
    return upside(hs[0]['馬番'], {h['馬番']: h.get('オッズ') for h in info['horses'] if not h.get('取消')})


def build_race(race_id: str) -> dict:
    html = _get(f'{_BASE}/race/shutuba.html?race_id={race_id}')
    if not html:
        return None
    info = parse_shutuba(html)
    odds, status = fetch_odds(race_id)
    for h in info['horses']:
        v = odds.get(f'{h["馬番"]:02d}') or odds.get(str(h['馬番'])) or odds.get(h['馬ID'])
        if v:
            h['オッズ'], h['人気'] = v
    phtml = _get(f'{_BASE}/race/shutuba_past.html?race_id={race_id}', retries=1)
    past = parse_past(phtml)
    for h in info['horses']:
        h['tags'] = tags_of(h, past.get(h['馬番'], []))
        rr = past.get(h['馬番'], [])
        h['前走着'] = rr[0]['着'] if rr else None
        h['近走'] = [('ばん', r['着'], r['差']) for r in past.get(h['馬番'], [])[:3]]
    try:
        # v2026-12-22g〜 相手関係の力・斤量・近況まで見る v2（src/banei_power.py）。表が読めないときだけ馬柱だけの v1
        pr = _power(info, phtml, race_id, 'banei_power')
        if not pr:
            from src.banei_ai import predict as _ai_predict
            wt = {h['馬番']: (h['馬体重'], h['馬体重増減']) for h in info['horses'] if h.get('馬体重')}
            pr = _ai_predict(phtml, race_id, wt)
    except Exception:
        pr = {}
    for h in info['horses']:
        h['AI'] = pr.get(h['馬番'])
    info.update(odds_status=status, race_id=race_id, place='ばんえい', nankan=False, banei=True,
                grade=False, grade_name='', R=int(race_id[10:12]), ai=bool(pr))
    info['ranked'] = score(info['horses'], ai=info['ai'])
    if info.get('v2'):
        comeback_tags(info['ranked'])
    info['upside'] = upside_of(info)
    return info


def collect(date8: str, now=None, min_lead_min=3, lst=None):
    out, gone = [], []
    for rid in race_ids(date8, lst):
        info = build_race(rid)
        if info is None:
            continue
        if now is not None and info['time']:
            hh, mm = map(int, info['time'].split(':'))
            st = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
            if st - now < datetime.timedelta(minutes=min_lead_min):
                gone.append(f"ばんえい{info['R']}R")
                continue
        out.append(info)
    return out, gone


def format_race(info: dict) -> str:
    hs = info['ranked']
    head = f"**ばんえい{info['R']}R {info['time']}　{info['name']}**"
    if info.get('ai'):
        head += '　🤖AI'
    if info.get('baba'):
        head += f"　{info['baba']}"
    head += f"　{len(hs)}頭"
    if info.get('odds_status') == 'yoso':
        head += '　（予想オッズ）'
    if not hs:
        return head + '\nオッズが取れませんでした'
    lines = [head]
    if info.get('upside'):
        lines.append(f"**{info['upside']['head']}**　{info['upside']['why']}")
    for h in hs:
        mk = h['印'] or '　'
        nk = f"{h['人気']}人" if h.get('人気') else ''
        tg = (f' {power_txt(h)}' if power_txt(h) else '') + (' ' + ' '.join(h['tags']) if h['tags'] else '')
        if not h['印'] and not h['tags']:
            continue
        if info.get('ai'):
            fk = f" 複{h['AI複勝率']*100:.0f}%" if h.get('AI複勝率') else ''
            ev = f" 期待値{h['期待値']:.2f}" if h.get('期待値') is not None else ''
            lines.append(f"{mk} {h['馬番']:>2} {h['馬名']}　{h['オッズ']:.1f}倍({nk})　AI{h['目安勝率']*100:.0f}%{fk}{ev}{tg}")
        else:
            lines.append(f"{mk} {h['馬番']:>2} {h['馬名']}　{h['オッズ']:.1f}倍({nk})　目安{h['目安勝率']*100:.0f}%{tg}")
    from src.nankan import umatan
    um = umatan(hs)
    if um:
        lines.append('馬単: ' + ' / '.join(f"{a}→{b}({p*100:.0f}%)" for p, a, b in um))
    return '\n'.join(lines)


FOOTER_AI = ('🤖ばんえいは AI の勝率（AI%）・3着内率（複%）・期待値。AI は 2023〜の全レースの結果から、相手の強さ・秒差・斤量差で出した「力」と、'
             '水分をならした時計・騎手と厩舎の近況・前5走を見る。人気とオッズは入れていない。'
             '学習外の年（2024〜2026）で ◎の勝率 32%（前の版 26%・1番人気は 35%）。'
             '💣AI上位の人気薄＝AI上位5頭で6番人気以下。⚠️AIが低い人気馬＝1〜3番人気でAI8位以下。🔄巻き返し候補＝前走6着以下なのに AI は3番手以内。タグは表示だけ。'
             '🎯上振れ狙い／⏸️見送り＝◎が1番人気でなければ狙い、1番人気なら見送り（投稿した時点のオッズで判定・印と勝率には使わない）。'
             '市場の方がまだ正確で、勝ち越せるとまでは言えない。')

FOOTER = ('ばんえいの目安勝率 = 単勝オッズの勝率 × 💤前走大差負け0.77 だけ。ほかのタグは表示だけ。'
          'ばんえいは人気薄が売れすぎる（全馬の単勝を買うと72%）ので、穴より人気どうしの組の方がまし。')
