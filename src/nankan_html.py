"""地方（南関東の最後の3R・ばんえい最終3R・全場の重賞）の夕方版 HTML（JRA の朝刊とは別のアーティファクト用）。

auto_nankan.py が nankan_out/latest.html と meta.json を書き、ワークフローが nankan-report ブランチへ置く。
クラウドの定期タスクがそれを読んで、地方のアーティファクトを差し替える。
v2026-12-22e: スポーツ紙の表示（src/nankan_sports.py）を足し、「いつもの」と切り替えられるようにした。
v2026-12-21ab: 見た目を JRA の朝刊（src/reports.py）にそろえた（カード・勝率の棒・上位5頭＋折りたたみ・明暗の切り替え・隊列予想図）。
外部通信なし・1ファイルで完結。中身は src/nankan.py / src/banei.py の build_race() の結果だけ。
"""
import html
import json
import datetime

from src.nankan import form_box, power_txt, umatan, sanrentan, kin_txt, FOOTER
from src.formation_view import build_formation_html, FORMATION_CSS, WAKU_COLOR, waku_of
from src.sports_view import PAGES_CSS, SPORTS_CSS
from src.nankan_sports import NANKAN_SPORTS_CSS, script as sports_script

_WD = '月火水木金土日'

_CSS = """
:root{
  --bg:#eceef2; --card:#ffffff; --ink:#171a24; --muted:#616b7b;
  --line:#e3e6ec; --line2:#eef0f4; --accent:#7a1f3d; --accent-soft:#f3e7ec;
  --fire:#c0392b; --fire-bg:#fbe9e7; --calm:#2f6fb0; --calm-bg:#e8f1fb;
  --warn:#b0791b; --warn-bg:#fbf1dc; --money:#1a7a4c; --money-bg:#e6f4ec;
  --bar:#c9d2de; --bar-hi:#7a1f3d;
  --shadow:0 1px 2px rgba(20,25,40,.06),0 4px 14px rgba(20,25,40,.05);
}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){
  --bg:#12141b; --card:#1b1e28; --ink:#e9ecf3; --muted:#99a2b2;
  --line:#2a2e3b; --line2:#232733; --accent:#e79bb2; --accent-soft:#33202a;
  --fire:#ff7a6b; --fire-bg:#3a2320; --calm:#7db4ec; --calm-bg:#1f2a38;
  --warn:#e3b25a; --warn-bg:#332a17; --money:#5cc88c; --money-bg:#182a20;
  --bar:#333a49; --bar-hi:#e79bb2;
  --shadow:0 1px 2px rgba(0,0,0,.3),0 6px 18px rgba(0,0,0,.28);
}}
:root[data-theme="dark"]{
  --bg:#12141b; --card:#1b1e28; --ink:#e9ecf3; --muted:#99a2b2;
  --line:#2a2e3b; --line2:#232733; --accent:#e79bb2; --accent-soft:#33202a;
  --fire:#ff7a6b; --fire-bg:#3a2320; --calm:#7db4ec; --calm-bg:#1f2a38;
  --warn:#e3b25a; --warn-bg:#332a17; --money:#5cc88c; --money-bg:#182a20;
  --bar:#333a49; --bar-hi:#e79bb2;
  --shadow:0 1px 2px rgba(0,0,0,.3),0 6px 18px rgba(0,0,0,.28);
}
*{box-sizing:border-box}
html,body{margin:0}
body{background:var(--bg);color:var(--ink);
  font-family:'Hiragino Kaku Gothic ProN','Hiragino Sans','Noto Sans JP','Meiryo',system-ui,sans-serif;
  font-size:15px;line-height:1.5;-webkit-text-size-adjust:100%;padding-bottom:40px;overflow-x:clip}
.num{font-variant-numeric:tabular-nums;font-feature-settings:"tnum" 1}
.wrap{max-width:680px;margin:0 auto;padding:0 12px}
header.top{position:sticky;top:0;z-index:20;background:var(--bg);padding:10px 0 6px;
  border-bottom:1px solid var(--line);box-shadow:0 6px 12px -12px rgba(20,25,40,.5)}
.brand{display:flex;align-items:baseline;gap:8px;flex-wrap:wrap}
.brand h1{font-size:19px;margin:0;letter-spacing:.01em;font-weight:800}
.brand .date{font-size:12.5px;color:var(--muted);font-weight:600}
.themebtn{margin-left:auto;border:1px solid var(--line);background:var(--card);
  color:var(--muted);border-radius:8px;padding:4px 9px;font-size:13px;cursor:pointer}
.lead{font-size:12px;color:var(--muted);margin:10px 0 0;line-height:1.5}
.summary{background:linear-gradient(180deg,var(--accent-soft),var(--card));border:1px solid var(--line);
  border-radius:14px;box-shadow:var(--shadow);padding:12px 13px;margin-top:12px}
.summary h2{margin:0 0 9px;font-size:13px;display:flex;align-items:center;gap:7px;flex-wrap:wrap}
.summary .s-counts{margin-left:auto;font-size:11px;color:var(--muted);font-weight:700}
.s-list{display:flex;flex-direction:column;gap:7px}
.s-item{display:flex;align-items:center;gap:8px;font:inherit;font-size:14px;color:var(--ink);width:100%;min-height:36px;border:0;background:none;padding:0;text-align:left;cursor:pointer}
.s-mk{font-weight:800;width:18px;text-align:center;color:var(--accent)}
.s-rc{color:var(--muted);font-weight:700;font-size:11px;flex:0 0 auto;width:66px}
.s-nm{font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}
.s-ev{margin-left:auto;font-weight:800;color:var(--money);font-size:12.5px;flex:0 0 auto}
main{margin-top:12px;display:flex;flex-direction:column;gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;box-shadow:var(--shadow);overflow:hidden;scroll-margin-top:110px}
.chead{display:flex;align-items:center;gap:9px;padding:11px 13px 6px;position:relative;flex-wrap:wrap}
.chead:before{content:"";position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--calm)}
.card.g .chead:before{background:#b8860b}
.card.b .chead:before{background:var(--warn)}
.venue{font-weight:800;font-size:16px}
.rno{font-weight:800;font-size:16px;color:var(--accent)}
.meta{display:flex;gap:8px;align-items:center;color:var(--muted);font-size:12.5px;font-weight:600}
.meta .dot{width:3px;height:3px;border-radius:50%;background:var(--muted);opacity:.5}
.badge{margin-left:auto;flex:0 0 auto;font-size:11.5px;font-weight:800;padding:4px 9px;border-radius:999px}
.badge.ai{background:var(--calm-bg);color:var(--calm)}
.badge.mk{background:var(--line2);color:var(--muted)}
.gd{flex:0 0 auto;font-size:10.5px;font-weight:900;color:#fff;border-radius:5px;padding:1px 6px;background:#b8860b}
.yoso{font-size:11px;font-weight:800;color:var(--warn)}
.rtitle{padding:0 13px 8px;font-size:12.5px;color:var(--muted);font-weight:700}
.hlist{border-top:1px solid var(--line2)}
.hrow{display:grid;grid-template-columns:26px 1fr auto;gap:9px;align-items:center;padding:8px 13px;border-top:1px solid var(--line2)}
.hrow:first-child{border-top:none}
.hrow.extra{display:none}
.card.open .hrow.extra{display:grid}
.mk{font-size:16px;font-weight:800;text-align:center;line-height:1}
.mk.h{color:var(--fire)}
.hmid{min-width:0}
.hname{font-weight:700;font-size:14.5px;display:flex;flex-wrap:wrap;align-items:center;gap:2px 5px}
.hname .no{display:inline-flex;align-items:center;justify-content:center;min-width:20px;height:18px;border-radius:4px;
  font-size:11.5px;font-weight:900;padding:0 3px;border:1px solid rgba(128,128,128,.6)}
.tag{flex:0 0 auto;font-size:10px;font-weight:700;padding:1px 5px;border-radius:5px;background:var(--accent-soft);color:var(--accent)}
.tag.p{background:var(--money-bg);color:var(--money)}
.tag.n{background:var(--warn-bg);color:var(--warn)}
.tag.j{background:var(--line2);color:var(--muted)}
.who{font-size:11px;color:var(--muted);margin-top:2px;font-weight:600}
.sub{display:flex;align-items:center;gap:7px;margin-top:3px}
.barwrap{position:relative;height:7px;background:var(--bar);border-radius:4px;flex:1 1 auto;min-width:44px;max-width:150px;overflow:hidden}
.bar{position:absolute;left:0;top:0;bottom:0;background:var(--bar-hi);border-radius:4px}
.wr{font-size:11.5px;color:var(--muted);font-weight:700;flex:0 0 auto}
.hend{text-align:right;flex:0 0 auto}
.odds{font-size:13px;font-weight:700}
.odds small{color:var(--muted);font-weight:600;font-size:10px}
.evchip{display:inline-block;margin-top:3px;font-size:11.5px;font-weight:800;padding:2px 7px;border-radius:6px;background:var(--line2);color:var(--muted)}
.evchip.hot{background:var(--money-bg);color:var(--money)}
.cfoot{display:flex;flex-direction:column;gap:8px;padding:10px 13px 12px;border-top:1px solid var(--line2)}
.cfoot .kbfm{margin:0}
.toggle{align-self:flex-start;border:1px solid var(--line);background:var(--card);color:var(--muted);border-radius:8px;padding:5px 11px;font-size:12.5px;font-weight:600;cursor:pointer}
.reco{background:var(--accent-soft);border-radius:9px;padding:9px 11px;font-size:12.5px;line-height:1.6}
.reco .k{color:var(--muted);font-weight:700;font-size:11.5px;margin-right:4px}
.reco b{color:var(--accent)}
.pair{font-size:12px;line-height:1.5}
.pair .k{font-weight:800;margin-right:4px}
.pair.p .k{color:var(--money)}.pair.n .k{color:var(--warn)}
.gnote{font-size:11.5px;color:var(--muted)}
.upx{border-radius:9px;padding:8px 11px;font-size:12.5px;line-height:1.55;background:var(--line2);color:var(--ink)}
.upx b{display:block;font-size:14px}
.upx.go{background:var(--money-bg)}.upx.go b{color:var(--money)}
.empty{text-align:center;color:var(--muted);padding:34px 12px;font-size:14px}
section.notes{margin-top:16px;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:10px 13px}
section.notes ul{margin:8px 0 0;padding-left:1.2em;font-size:13.5px;line-height:1.7;color:var(--muted)}
section.notes li{margin-bottom:9px}
section.notes li b{color:var(--ink)}
footer{max-width:680px;margin:16px auto 0;padding:0 14px;color:var(--muted);font-size:11px;line-height:1.5}
"""


def _e(x):
    return html.escape(str(x if x is not None else ''))


def _tag_cls(t):
    if any(k in t for k in ('門別', 'ダート血統', '連闘', '斤量−', '🏅', '軽ハンデ', '💣', '遠征', '巻き返し', '見えない不利', '船橋短距離')):
        return 'p'
    if any(k in t for k in ('JRA転入', '7歳', '芝血統', '体重+', '叩き2', '前走逃げ', '💤', '斤量+', '📉', '👎', '前走芝', '地方の1番人気', 'AIが低い', '売れすぎ', '厩舎', '前走勝ち', '牝馬の人気', '5歳', '8歳', '9歳', '10歳', '11歳')):
        return 'n'
    return 'j'


def _no_pill(no, n):
    bg, fg = WAKU_COLOR.get(waku_of(no, n), ('#ccc', '#222'))
    return f'<span class="no" style="background:{bg};color:{fg}">{no}</span>'


def _horse_row(info, h, i, mx, n):
    ai = info.get('ai')
    banei = info.get('banei')
    tags = ''.join(f'<span class="tag {_tag_cls(t)}">{_e(t)}</span>' for t in h.get('tags', []))
    w = h['目安勝率']
    barw = max(4, min(100, w / mx * 100))
    who = [h.get('騎手', ''), h.get('性齢', '')]
    if banei:
        if h.get('斤量'):
            who.append(f"斤量{h['斤量']:.0f}kg")
        if h.get('馬体重'):
            d = h.get('馬体重増減')
            who.append(f"体重{h['馬体重']}" + (f"({d:+d})" if d is not None else ''))
    else:
        who.append(kin_txt(h))
    who.append(power_txt(h))
    who = '・'.join(x for x in who if x)
    place = f'<span class="wr num">複 {h["AI複勝率"] * 100:.0f}%</span>' if ai and h.get('AI複勝率') else ''
    ev = h.get('期待値')
    evh = (f'<span class="evchip num{" hot" if ev >= 1.5 else ""}">EV {ev:.2f}</span>' if ai and ev is not None else '')
    nk = f"<small>倍 {h['人気']}人</small>" if h.get('人気') else '<small>倍</small>'
    mk = h.get('印', '')
    return (f'<div class="hrow{" extra" if i >= 5 else ""}">'
            f'<div class="mk{" h" if mk == "◎" else ""}">{_e(mk) or "<span style=visibility:hidden>•</span>"}</div>'
            f'<div class="hmid"><div class="hname">{_no_pill(h["馬番"], n)} {_e(h["馬名"])} {tags}</div>'
            + (f'<div class="who">{_e(who)}</div>' if who else '')
            + (f'<div class="who">前走: {_e(h["前走メモ"])}</div>' if h.get('前走メモ') else '')
            + f'<div class="sub"><span class="barwrap"><span class="bar" style="width:{barw:.0f}%"></span></span>'
              f'<span class="wr num">{"AI" if ai else "目安"} {w * 100:.1f}%</span>{place}</div></div>'
              f'<div class="hend"><div class="odds num">{h["オッズ"]:.1f}{nk}</div>{evh}</div></div>')


def _race_html(info):
    hs = info.get('ranked') or []
    rid = info.get('race_id', '')
    n = len(info.get('horses') or hs) or len(hs)
    grade = info.get('grade')
    gname = info.get('grade_name') or ''
    cls = 'card' + (' g' if grade else '') + (' b' if info.get('banei') else '')
    badge = ('' if info.get('ai') else '<span class="badge mk">📊 目安</span>')
    meta = [x for x in (info.get('time'), (info.get('course') or '') + (' ' + info['baba'] if info.get('baba') else ''),
                        f'{len(hs)}頭' if hs else '') if x]
    head = (f'<div class="chead"><span class="venue">{_e(info["place"])}</span><span class="rno num">{info["R"]}R</span>'
            + (f'<span class="gd">{_e(gname or "重賞")}</span>' if grade else '')
            + '<span class="meta">' + '<span class="dot"></span>'.join(f'<span class="num">{_e(x)}</span>' for x in meta) + '</span>'
            + ('<span class="yoso">予想オッズ</span>' if info.get('odds_status') == 'yoso' else '')
            + badge + '</div>'
            + (f'<div class="rtitle">{_e(info.get("name", ""))}</div>' if info.get('name') else ''))
    if not hs:
        return f'<article class="{cls}" id="r{_e(rid)}">{head}<div class="cfoot"><div class="gnote">オッズが取れませんでした</div></div></article>'
    mx = max(h['目安勝率'] for h in hs) or 1
    rows = ''.join(_horse_row(info, h, i, mx, n) for i, h in enumerate(hs))
    c3 = ''.join(f'<span><em>{_e(h.get("印", ""))}</em>{h["馬番"]} {_e(h["馬名"])} <small>{h["目安勝率"] * 100:.0f}%</small></span>' for h in hs[:3])
    foot = []
    up = info.get('upside')
    if up:
        foot.append(f'<div class="upx{" go" if up["go"] else ""}"><b>{_e(up["head"])}</b>{_e(up["why"])}</div>')
    if len(hs) > 5:
        foot.append(f'<button class="toggle" type="button" data-n="{len(hs)}">＋ 全{len(hs)}頭を表示</button>')
    fm = info.get('formation') or []
    if fm:
        by = {h['馬番']: h for h in hs}
        rows_fm = [dict(no=f['no'], nm=by.get(f['no'], {}).get('馬名', ''), mk=by.get(f['no'], {}).get('印', ''),
                        w=by.get(f['no'], {}).get('目安勝率', 0), e=f['e'], z=f['z'], k=f['k'],
                        wk=waku_of(f['no'], n)) for f in fm if f['no'] in by]
        foot.append(build_formation_html(rows_fm, pace=info.get('pace', ''), track='ダ',
                                         note='地方の位置は JRA の前走→今走の関係で置いた目安。'))
    src = 'AI勝率' if info.get('ai') else '目安勝率'
    um = umatan(hs)
    bets = []
    if um:
        bets.append(f'<div><span class="k">馬単（{src}から）</span>' +
                    ' / '.join(f'<b>{a}→{b}</b> {p * 100:.0f}%' for p, a, b in um) + '</div>')
    if info.get('kochi'):
        st = sanrentan(hs)
        if st:
            bets.append(f'<div><span class="k">三連単（{src}から見た的中率）</span>' +
                        ' / '.join(f'<b>{a}→{b}→{c}</b> {p * 100:.1f}%' for p, a, b, c in st) + '</div>')
    if bets:
        foot.append('<div class="reco">' + ''.join(bets).replace('<div>', '<div>💰 ', 1) + '</div>')
    keep = [h for h in hs if any('門別' in t for t in h.get('tags', []))]
    drop = [h for h in hs if any(('JRA転入' in t or '7歳' in t or '💤' in t or '📉' in t or '前走芝' in t) for t in h.get('tags', []))]
    if keep:
        foot.append('<div class="pair p"><span class="k">相手に入れたい</span>' + '・'.join(f'{h["馬番"]} {_e(h["馬名"])}' for h in keep) + '</div>')
    if drop:
        foot.append('<div class="pair n"><span class="k">相手から外す候補</span>' + '・'.join(f'{h["馬番"]} {_e(h["馬名"])}' for h in drop) + '</div>')
    if grade and info.get('nankan', True):
        foot.append('<div class="gnote">重賞は人気どおりでも複勝の払戻が低め（同じ人気帯より −7）</div>')
    return (f'<article class="{cls}" id="r{_e(rid)}"><details class="cd" name="kb-rc"><summary class="cs">{head}'
            f'<div class="c3 num">{c3}</div></summary><div class="hlist">{rows}</div>'
            f'<div class="cfoot">{"".join(foot)}</div></details></article>')


def _item(r, h, right):
    return (f'<button type="button" class="s-item" data-k="{_e(r["race_id"])}"><span class="s-mk">{_e(h.get("印", ""))}</span>'
            f'<span class="s-rc">{_e(r["place"])}{r["R"]}R</span><span class="s-nm">{h["馬番"]} {_e(h["馬名"])}</span>'
            f'<span class="s-ev num">{right}</span></button>')


def _summary(races):
    """「いつもの」の一面: 全レースの◎と、期待値の高い印。"""
    ok = [r for r in races if r.get('ranked')]
    if not ok:
        return ''
    nai = sum(1 for r in races if r.get('ai'))
    first = ''.join(_item(r, r['ranked'][0], f'{r["ranked"][0]["目安勝率"] * 100:.0f}%') for r in ok)
    out = (f'<section class="summary std" data-pg="front"><h2>全レースの◎ <span class="s-counts">🤖AI {nai}R ・ 全{len(races)}R</span></h2>'
           f'<div class="s-list">{first}</div></section>')
    picks = sorted(((h['期待値'], r, h) for r in ok if r.get('ai') for h in r['ranked'] if h.get('期待値') is not None and h.get('印')), key=lambda x: -x[0])
    if picks:
        out += ('<section class="summary std" data-pg="front"><h2>🎯 期待値の高い印</h2>'
                f'<div class="s-list">{"".join(_item(r, h, f"EV {ev:.2f}") for ev, r, h in picks[:5])}</div></section>')
    return out


_JS = """<script>
document.querySelectorAll('.toggle').forEach(function(b){b.addEventListener('click',function(){
  var c=b.closest('.card');c.classList.toggle('open');
  b.textContent=c.classList.contains('open')?'− 上位のみ表示':('＋ 全'+b.dataset.n+'頭を表示');});});
document.getElementById('themebtn').addEventListener('click',function(){
  var r=document.documentElement,cur=r.getAttribute('data-theme');
  var dark=cur?cur==='dark':matchMedia('(prefers-color-scheme:dark)').matches;
  r.setAttribute('data-theme',dark?'light':'dark');});
</script>"""


def build_html(races, date8, gone=(), made_at=None):
    d = datetime.datetime.strptime(date8, '%Y%m%d')
    iso = d.strftime('%Y-%m-%d')
    title = f'keiba-ebye 地方 {iso}'
    places = '・'.join(dict.fromkeys(r['place'] for r in races)) or '地方'
    made = f'{made_at:%H:%M} 時点のオッズ。' if made_at else ''
    gone_txt = f'発走済みで載せていないレース: {_e("・".join(gone))}。' if gone else ''
    body = ''.join(_race_html(r) for r in races) or '<div class="empty">載せられるレースがありませんでした。</div>'
    return f"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>{_e(title)}</title>
<meta name="claude:search" content="地方競馬の予想新聞。全場の重賞と、南関東・ばんえいの夕方のレース（日によっては1つの場の全レース）。各レースのカードに印・AI勝率の棒・単勝オッズ・期待値・タグ、1角の隊列予想図、馬単の上位の組。一面・レース・買い目・読み物の4ページで、レースは1つずつ見る。スポーツ紙の表示（番付・縦書きの馬柱）と、いつものカードの表示を切り替えられる。">
<style>{_CSS}</style>{FORMATION_CSS}{PAGES_CSS}{SPORTS_CSS}{NANKAN_SPORTS_CSS}</head><body data-view="sports">
<div class="wrap">
<header class="top">
<div class="brand"><h1>🏇 keiba-ebye 地方</h1><span class="date num">{d.month}/{d.day}（{_WD[d.weekday()]}）{_e(places)}</span>
<div class="seg" role="group" aria-label="表示の切り替え"><button type="button" data-view="sports" aria-pressed="true">スポーツ紙</button><button type="button" data-view="std" aria-pressed="false">いつもの</button></div>
<button class="themebtn" id="themebtn" type="button" aria-label="明るい・暗いの切り替え">◐</button></div>
</header>
<section id="sports" class="spo"></section>
<p class="lead" data-pg="front">勝率・3着内率・期待値は 🤖AI（人気とオッズは AI に入れていない）。AI が使えなかったレースだけ単勝オッズからの目安勝率（📊）。{_e(made)}{gone_txt}</p>
{_summary(races)}
<main class="std" data-pg="race">{body}</main>
<section id="bets" data-pg="bets"></section>
<div data-pg="read"><div id="rtab" role="group" aria-label="読み物"></div><section id="r-ppl"></section><section id="r-tag" class="notes">
<ul>
<li><b>力N位・時計N位</b>: 力は、レースごとに「誰に何秒差で勝った・負けたか」で更新する相手関係の数字（中央からの転入馬は中央での力から始める）。時計は、同じ日・同じコースの速さと相手の強さを差し引いた走破時計。どちらもメンバーの中での順位で、AI の材料に入っている。</li>
<li><b>買い材料</b></li>
<li>🔄巻き返し候補（南関東・ばんえい）: 前走が6着以下の大敗なのに、AI は3番手以内。人気は見ていない。前走の着順で嫌われた馬のうち、力と時計は落ちていない馬。同じ負け方でも AI が4番手以下なら、まとめて買う理由は無かった。</li>
<li>🌀見えない不利（南関東）: 記録には残らない前走の負け方。展開＝速い流れを先行して後ろ半分に負けた。馬場＝その日の他のレースが差し有利だったのに先行して負けた。位置取り＝いつもは前に行く馬が後ろの位置になって負けた。AI が4番手以下の馬だけに付ける（3番手以内では差が無かった）。</li>
<li>💣AI上位の人気薄: AI 上位5頭で6番人気以下。</li>
<li>⏱️連闘・中1週: 前走から10日以内。🚌浦和へ遠征: 浦和の開催に来た船橋・大井・川崎の厩舎の馬。🏁船橋短距離の外枠: ダ1000・1200で外から25%の馬番。🐎門別から転入初戦。どれも毎年、人気以上に走っている。</li>
<li><b>注意</b></li>
<li>⚠️AIが低い人気馬: 1〜3番人気なのに AI の順位が低い。🫧売れすぎの人気馬: 1〜3番人気（◎以外）で、近走・厩舎・時計などをまとめて見るとオッズほどは勝っていない型。投稿した時点のオッズで判定。🐌前走逃げて1〜2着: 楽に行けた分、人気になりすぎる。🏚️人気が先行する厩舎: 毎年、人気ほど走らない南関東の厩舎。🔻JRA転入で凡走: JRA から来て南関1〜2戦目で4着以下。</li>
<li>⚖️体重+6〜11kg・🔁叩き2戦目・🏆前走勝ち（1番人気でない）・🚺牝馬の人気馬・👴7歳以上・🌱芝血統: 人気ほど走らないことが多いが、AI が3番手以内にした馬では差が無かったので、4番手以下の馬だけに付ける。💤前走の大差負けは6番手以下だけ。</li>
<li>🐴JRA所属: 中央の馬。AI の無いレースの目安勝率には ×1.3（南関東の交流重賞は掛けない）、7歳以上は ×0.8、南関東では父の型 ×1.08 / ×0.91 も掛けている。</li>
<li><b>そのほか</b></li>
<li>南関東以外の重賞の 🤖AI: 同じ C2 でも場によって強さが違うので、場を移った馬の走り方から場どうしの差を出し、地方14場の馬を1つの <b>力</b> の物差しに乗せた。学習外 188R で ◎の勝率 46%（1番人気 47%）・3着内 78%（81%）。転入・仕上がりのタグは南関東で確かめたものなので出さない。</li>
<li>交流重賞の 🤖AI: 交流重賞 335R（2019〜2026）だけで学習。前5走の「レースの格（場・クラス）と着差」・中央か地方か・年齢・斤量・前走芝・中央馬のスピード指数の12項目。人気とオッズは入れていない。学習外の6年（255R）で ◎の勝率 35%（1番人気 42%）・◎の複勝回収 87%（1番人気 89%）。回り（右・左）・小回り・輸送の距離・北海道からの遠征・厩舎・騎手・中央での重賞実績も足して試したが、学習外で当たりは良くならなかった（市場はもう値段に入れている）。差が大きいのは中央馬どうしの比べで、ここは市場の方が正確。南関東の交流重賞は、力と時計を見る南関東の AI と半々に混ぜる（73R で ◎の勝率 33→41%・1番人気 38%。レース数は少ない）。</li>
<li>GI・JpnI は、主催者（地方競馬全国協会）が出すプレレーティングで AI の勝率を直す。中央・地方・海外帰りを同じ物差しで並べた数字で、64R（2021〜2026）で当たりが良くなった（◎の3着以内 66→70%）。✈️海外帰り＝前走が海外の馬。AI は海外の走の中身を読めず低めに出る（43頭で実際10勝・AIの見込み6勝）。状態の良し悪しは入っていない。</li>
<li>交流重賞（2019〜2026・335R）: 🌿前走芝＝前走が芝の中央馬。3着内が同じオッズより −15pt（前半 −16・後半 −14）・複勝回収 41%。過去5走にダートが無いと −18pt。🏠地方の1番人気＝地方馬の中で一番売れている馬。−5pt・複勝回収 53%（8年中7年マイナス）。どちらも表示だけ。地方馬をまとめると市場どおり（3着内 −0.7pt）で、「地方馬が穴をあける」は既に売れている。</li>
<li>斤量（馬名の横・かっこは前走からの増減）: 重い・軽い・前走からの増減は、JRA・南関東・地方重賞・交流のどこでも市場に入っていた（同じオッズの馬と比べて ±2pt 以内）。トップハンデも売れすぎていない。🪶軽ハンデの人気馬＝牡に換算して（牝+2kg・古馬と走る3歳+1kg）一番重い馬より4kg以上軽く、単勝5倍以下。ハンデキャッパーは軽く見たのに市場は買っている馬で、JRA のハンデ戦で3着内 +9 / +7pt（前半 / 後半・5年中4年プラス・122頭）、交流重賞で +9pt（24頭）。南関東の自場のハンデ戦では逆向き（25頭）なので交流重賞だけに付ける。表示だけ。</li>
<li>🎯上振れ狙い／⏸️見送り（ばんえい）: ◎が1番人気でなければ 🎯、1番人気なら ⏸️。ページを作った時点のオッズで決めるので、締切前に人気が入れ替わったら逆になる。印・勝率・期待値にはオッズを使っていない。学習外の3年では、◎の単勝は 🎯 のレースの方が毎年良かった。そのかわり当たるのは5回に1回ほどで、長い連敗がある。</li>
<li>ばんえい: 印と勝率は 🤖AI（v2・2026-12-22〜）。2023〜の全レースの結果から、相手の強さ・秒差・斤量差で出した <b>力</b> と、水分をならした時計、騎手と厩舎の近況を見る。人気とオッズは入れていない。学習外の3年で ◎の勝率 32%（前の版 26%・1番人気 35%）。AI が無いときの目安勝率は単勝オッズの勝率 × 💤前走大差負け0.77。⬇️斤量−10kg（+2.2pt）・⬆️斤量+11〜29kg（−2.3pt）・📉体重−15kg以上（−4.3pt）・牡5歳と8歳以上（複勝回収 60台）・🏅/👎騎手は表示だけ。</li>
<li>相手選びで 👴と🔻を外し 🐎を入れると、ワイドで 77%→85% くらい（単勝から見た妥当な値段が50倍以下の組・2022〜2026 の南関東 13,130R）。100% には届かない。</li>
</ul>
</section></div>
</div>
<nav id="tabs" aria-label="ページ"><button type="button" data-p="front">一面</button><button type="button" data-p="race">レース</button><button type="button" data-p="bets">買い目</button><button type="button" data-p="read">読み物</button></nav>
<footer>数値は参考情報で、的中を保証しません。<details><summary>数字と印の決め方</summary>{_e(FOOTER)}</details>keiba-ebye 地方</footer>
{_JS}
{sports_script(races, f'{d.month}月{d.day}日（{_WD[d.weekday()]}）', _tag_cls, date8)}
</body></html>
"""


def build_meta(races, date8, made_at=None):
    return json.dumps({'date': date8, 'races': len(races),
                       'made_at': made_at.strftime('%Y-%m-%d %H:%M') if made_at else ''}, ensure_ascii=False)
