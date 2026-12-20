"""南関東（浦和・船橋・大井・川崎）の夕方投稿（10〜12R）。

JRA の朝刊とは別。AI は使わない（南関東の馬ごとの過去走を持っていないため）。
単勝オッズから出した勝率に、4年分の検証で効いた2つだけを掛けて「目安勝率」にする:
  - JRA所属の馬（栗東・美浦）×1.3  … 前半 1.15 / 後半 1.71（条件付きロジット・2,853R）
  - 7歳以上 ×0.8                    … 前半 0.70 / 後半 0.82
それ以外（場・枠・距離・馬場・騎手・馬体重など）は市場に入っている（docs/nankan_2026-12-19.md）。
100% を超える条件は無いので、あくまで楽しむための目安。

表示だけのタグ（目安勝率には入れない・馬柱ページから前走の場を読む。docs/nankan_transfer_2026-12-20.md）:
  - 🐎門別から転入初戦: 前走が門別。同じオッズ・頭数の馬より3着内 +3pt（前後半とも）・組み合わせの回収 +10pt
  - 🔻JRA転入で凡走: JRA→南関の1〜2戦目で前走4着以下。3着内 −5pt・複回 −20（毎年）・組み合わせ −12pt

取得元は nar.netkeiba.com（レース一覧・出馬表・単勝オッズ API）。
"""
import re
import datetime

from src.config import http_get

NANKAN = {'42': '浦和', '43': '船橋', '44': '大井', '45': '川崎'}
TARGET_R = (10, 11, 12)
F_JRA = 1.3
F_OLD = 0.8

_BASE = 'https://nar.netkeiba.com'
JRA_PLACES = {'札幌', '函館', '福島', '新潟', '東京', '中山', '中京', '京都', '阪神', '小倉'}
NANKAN_PLACES = set(NANKAN.values())


def _get(url, retries=2):
    r = http_get(url, timeout=15, retries=retries)
    if r.status_code != 200:
        return ''
    r.encoding = r.apparent_encoding if not r.encoding or r.encoding.lower() == 'iso-8859-1' else r.encoding
    return r.text


def race_ids(date8: str) -> list:
    """その日の南関東 10〜12R の race_id（12桁: 年4 場2 月日4 R2）。"""
    s = _get(f'{_BASE}/top/race_list_sub.html?kaisai_date={date8}')
    ids = sorted(set(re.findall(r'race_id=(\d{12})', s)))
    return [i for i in ids if i[4:6] in NANKAN and int(i[10:12]) in TARGET_R]


def _txt(x):
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', x)).strip()


def parse_shutuba(html: str) -> dict:
    """出馬表ページ → レース情報と馬の一覧。"""
    info = {}
    m = re.search(r'class="RaceName">(.*?)</div>', html, re.S)
    raw = m.group(1) if m else ''
    info['name'] = _txt(raw)
    m = re.search(r'class="RaceData01">(.*?)</div>', html, re.S)
    d1 = _txt(m.group(1)) if m else ''
    m = re.search(r'(\d{1,2}):(\d{2})発走', d1)
    info['time'] = f'{int(m.group(1)):02d}:{m.group(2)}' if m else ''
    m = re.search(r'(ダ|芝)\s*(\d{3,4})m', d1)
    info['course'] = f'{m.group(1)}{m.group(2)}' if m else ''
    m = re.search(r'馬場:(\S+)', d1)
    info['baba'] = m.group(1) if m and m.group(1) not in ('−', '-') else ''
    m = re.search(r'class="RaceData02">(.*?)</div>', html, re.S)
    info['data2'] = _txt(m.group(1)) if m else ''
    info['grade'] = bool(re.search(r'Icon_GradeType|Jpn|\bS[1-3]\b', raw))

    horses = []
    for row in re.findall(r'<tr class="HorseList[^"]*".*?</tr>', html, re.S):
        h = {}
        m = re.search(r'class="Umaban\d*[^"]*">\s*(\d+)', row)
        if not m:
            continue
        h['馬番'] = int(m.group(1))
        m = re.search(r'class="HorseName">.*?/horse/(\d+)"[^>]*>([^<]+)<', row, re.S)
        h['馬ID'], h['馬名'] = (m.group(1), m.group(2).strip()) if m else ('', '')
        m = re.search(r'class="Age">\s*([^<\s]+)', row)
        h['性齢'] = m.group(1) if m else ''
        m = re.search(r'(\d+)', h['性齢'])
        h['年齢'] = int(m.group(1)) if m else 0
        m = re.search(r'class="Jockey">.*?title="([^"]+)"', row, re.S)
        h['騎手'] = m.group(1) if m else ''
        m = re.search(r'class="Trainer">\s*<span class="Label[A-Za-z]*">([^<]*)<', row)
        h['所属'] = m.group(1).strip() if m else ''
        m = re.search(r'class="Popular Txt_R">\s*([\d.]+)', row)
        h['オッズ'] = float(m.group(1)) if m else None
        m = re.search(r'class="Popular Txt_C[^"]*">\s*<span>(\d+)', row)
        h['人気'] = int(m.group(1)) if m else None
        h['取消'] = bool(re.search(r'Cancel|取消|除外', row))
        horses.append(h)
    info['horses'] = horses
    return info


def parse_past(html: str) -> dict:
    """馬柱ページ（shutuba_past）→ {馬番: [(場, 着順), ...]}（新しい順・最大5走）。"""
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
            m = re.search(r'class="Data01">\s*<span>[\d.]+&nbsp;(\S+?)</span>\s*<span class="Num">([^<]*)</span>', p)
            if not m:
                continue
            t = re.sub(r'\D', '', m.group(2))
            runs.append((m.group(1), int(t) if t else None))
        out[um] = runs
    return out


def transfer_tags(runs: list) -> list:
    """前走の場から転入のタグ（表示専用）。"""
    if not runs:
        return []
    p1 = runs[0][0]
    if p1 == '門別':
        return ['🐎門別から転入初戦']
    pl = [r[0] for r in runs]
    p1_rank = runs[0][1]
    if p1 in NANKAN_PLACES and p1_rank is not None and p1_rank >= 4:
        # 南関で1戦目（2走前がJRA）か2戦目（3走前がJRA）
        if (len(pl) >= 2 and pl[1] in JRA_PLACES) or \
           (len(pl) >= 3 and pl[1] in NANKAN_PLACES and pl[2] in JRA_PLACES):
            return ['🔻JRA転入で凡走']
    return []


def fetch_odds(race_id: str):
    """単勝オッズ API → ({馬番 or 馬ID: (オッズ, 人気)}, 状態)。状態 yoso=予想オッズ。"""
    try:
        r = http_get(f'{_BASE}/api/api_get_nar_odds.html?race_id={race_id}&type=1', timeout=15, retries=1)
        j = r.json()
    except Exception:
        return {}, ''
    ao = j.get('ary_odds') or {}
    src = ao.get('KettoNum', ao) if isinstance(ao, dict) else {}
    out = {}
    for k, v in src.items():
        try:
            out[str(k)] = (float(v['Odds']), int(v['Ninki']))
        except Exception:
            continue
    return out, j.get('odds_status', '')


def score(horses: list) -> list:
    """目安勝率を付けて並べる。オッズの無い馬・取消は外す。"""
    hs = [h for h in horses if h.get('オッズ') and h['オッズ'] > 0 and not h.get('取消')]
    if not hs:
        return []
    inv = sum(1 / h['オッズ'] for h in hs)
    for h in hs:
        h['市場勝率'] = (1 / h['オッズ']) / inv
        h['tags'] = []
        f = 1.0
        if h.get('所属') in ('栗東', '美浦'):
            f *= F_JRA
            h['tags'].append(f'🐴JRA{h["所属"]}')
        if h.get('年齢', 0) >= 7:
            f *= F_OLD
            h['tags'].append('👴7歳以上')
        h['tags'] += h.get('転入', [])
        h['_w'] = h['市場勝率'] * f
    tot = sum(h['_w'] for h in hs)
    for h in hs:
        h['目安勝率'] = h['_w'] / tot
    hs.sort(key=lambda h: -h['目安勝率'])
    for i, h in enumerate(hs):
        h['印'] = '◎〇▲△△'[i] if i < 5 else ''
    return hs


def umatan(hs: list, k=3):
    """馬単の上位k組（Harville）。"""
    out = []
    for a in hs[:5]:
        for b in hs[:6]:
            if a is b:
                continue
            p = a['目安勝率'] * b['目安勝率'] / (1 - a['目安勝率'])
            out.append((p, a['馬番'], b['馬番']))
    out.sort(reverse=True)
    return out[:k]


def build_race(race_id: str) -> dict:
    """1レース分を取ってきて整える。失敗したら None。"""
    html = _get(f'{_BASE}/race/shutuba.html?race_id={race_id}')
    if not html:
        return None
    info = parse_shutuba(html)
    odds, status = fetch_odds(race_id)
    for h in info['horses']:
        v = odds.get(f'{h["馬番"]:02d}') or odds.get(str(h['馬番'])) or odds.get(h['馬ID'])
        if v:
            h['オッズ'], h['人気'] = v
    past = parse_past(_get(f'{_BASE}/race/shutuba_past.html?race_id={race_id}', retries=1))
    for h in info['horses']:
        h['転入'] = transfer_tags(past.get(h['馬番'], []))
    info['odds_status'] = status
    info['race_id'] = race_id
    info['place'] = NANKAN.get(race_id[4:6], '')
    info['R'] = int(race_id[10:12])
    info['ranked'] = score(info['horses'])
    return info


def format_race(info: dict) -> str:
    hs = info['ranked']
    head = f"**{info['place']}{info['R']}R {info['time']}　{info['name']}**　{info['course']}"
    if info.get('baba'):
        head += f"・{info['baba']}"
    head += f"　{len(hs)}頭"
    if info.get('odds_status') == 'yoso':
        head += '　（予想オッズ）'
    if not hs:
        return head + '\nオッズが取れませんでした'
    lines = [head]
    shown = hs[:5] + [h for h in hs[5:] if any('JRA' in t or '門別' in t for t in h['tags'])]
    for h in shown:
        mk = h['印'] or '　'
        nk = f"{h['人気']}人" if h.get('人気') else ''
        tg = ' ' + ' '.join(h['tags']) if h['tags'] else ''
        lines.append(f"{mk} {h['馬番']:>2} {h['馬名']}　{h['オッズ']:.1f}倍({nk})　目安{h['目安勝率']*100:.0f}%{tg}")
    um = umatan(hs)
    if um:
        lines.append('馬単: ' + ' / '.join(f"{a}→{b}({p*100:.0f}%)" for p, a, b in um))
    if info.get('grade'):
        lines.append('※ 重賞は人気どおりでも複勝の払戻が低め（同じ人気帯より −7）')
    return '\n'.join(lines)


FOOTER = ('目安勝率 = 単勝オッズの勝率 × JRA所属1.3 × 7歳以上0.8（南関東4年・2,853Rで当てはめ）。'
          '🐎門別から転入初戦・🔻JRA転入で凡走は表示だけ（組み合わせの相手選びの目安）。'
          'AI は使っていない。南関東も市場は正確で、100%を超える条件は見つかっていない。')


def collect(date8: str, now=None, min_lead_min=3):
    """その日の対象レースを集める → (発走前のレース, 発走済みの race_id)。"""
    out, gone = [], []
    for rid in race_ids(date8):
        info = build_race(rid)
        if info is None:
            continue
        if now is not None and info['time']:
            hh, mm = map(int, info['time'].split(':'))
            st = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
            if st - now < datetime.timedelta(minutes=min_lead_min):
                gone.append(f"{info['place']}{info['R']}R")
                continue
        out.append(info)
    out.sort(key=lambda x: (x['time'], x['place']))
    return out, gone
