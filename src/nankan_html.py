"""南関東 夕方版の HTML（JRA の朝刊とは別のアーティファクト用）。

auto_nankan.py が nankan_out/latest.html と meta.json を書き、ワークフローが nankan-report ブランチへ置く。
クラウドの定期タスクがそれを読んで、南関東専用のアーティファクトを差し替える。
外部通信なし・1ファイルで完結。中身は src/nankan.py の build_race() の結果だけ（AI は使わない）。
"""
import html
import json
import datetime

from src.nankan import umatan, kin_txt, FOOTER

_WD = '月火水木金土日'

_CSS = """
:root{color-scheme:dark;--bg:#0f1317;--card:#171d23;--line:#27303a;--ink:#eef1f4;--sub:#9aa7b4;--acc:#ff5a4e;--sup:#7fb0de;--good:#6fcf97;--warn:#f2b84b}
*{box-sizing:border-box;min-width:0}
html,body{margin:0;background:var(--bg);color:var(--ink)}
body{font:16px/1.55 "Noto Sans JP","Hiragino Sans","Yu Gothic",system-ui,sans-serif;overflow-x:clip}
.band{padding:clamp(20px,4vw,48px) max(5vw,16px)}
.wrap{max-width:1100px;margin:0 auto}
header.band{background:linear-gradient(180deg,#1b2530,#0f1317);border-bottom:1px solid var(--line)}
h1{font:800 clamp(30px,6vw,48px)/1.05 "Zen Kaku Gothic New","Noto Sans JP",sans-serif;margin:0 0 10px}
.lead{color:var(--sub);margin:0;max-width:62ch}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:16px}
.chips a{color:var(--ink);text-decoration:none;border:1px solid var(--line);border-radius:999px;padding:8px 14px;min-height:44px;display:inline-flex;align-items:center;gap:8px;background:var(--card)}
.chips a b{color:var(--acc)}
.race{background:var(--card);border:1px solid var(--line);border-radius:14px;margin:0 0 20px;overflow:hidden}
.rh{display:flex;flex-wrap:wrap;align-items:baseline;gap:6px 14px;padding:16px 18px;border-bottom:1px solid var(--line)}
.rh h2{font:800 22px/1.2 "Zen Kaku Gothic New","Noto Sans JP",sans-serif;margin:0}
.rh .no{color:var(--acc)}
.rh .meta{color:var(--sub);font-size:14px}
.yoso{color:var(--warn);font-size:13px}
table{width:100%;border-collapse:collapse}
th,td{padding:9px 10px;text-align:left;border-bottom:1px solid var(--line);vertical-align:middle}
th{color:var(--sub);font-weight:500;font-size:13px}
td.mk{font-weight:800;font-size:18px;width:2em;text-align:center}
td.mk.h{color:var(--acc)}
td.um{width:2.4em;text-align:center;font-weight:700}
td.od{white-space:nowrap;text-align:right;width:6.5em}
td.od small{color:var(--sub)}
small.kin{color:var(--sub);font-size:.8em;margin-left:.3em}
.bar{display:flex;align-items:center;gap:8px}
.bar i{display:block;height:8px;border-radius:4px;background:var(--sup)}
.bar span{font-variant-numeric:tabular-nums;width:3em;text-align:right}
tr.top .bar i{background:var(--acc)}
.tg{display:inline-block;font-size:12.5px;padding:1px 8px;border-radius:999px;margin:2px 4px 0 0;border:1px solid var(--line);white-space:nowrap}
.tg.p{border-color:#2f6b4d;color:var(--good)}
.tg.n{border-color:#6b4d2f;color:var(--warn)}
.tg.j{border-color:#2f4f6b;color:var(--sup)}
.foot{padding:12px 18px;display:grid;gap:6px;font-size:14px}
.foot b{color:var(--acc)}
.foot .k{color:var(--sub)}
.note{color:var(--sub);font-size:14px}
.note h3{color:var(--ink);font-size:16px;margin:18px 0 6px}
.note ul{margin:0;padding-left:1.2em}
@media(max-width:600px){th.hide,td.hide{display:none}td{padding:8px 6px}.rh{padding:14px}}
"""


def _e(x):
    return html.escape(str(x if x is not None else ''))


def _tag_cls(t):
    if any(k in t for k in ('門別', 'ダート血統', '連闘', '斤量−', '🏅', '軽ハンデ', '💣', '遠征', '前走大敗でも')):
        return 'p'
    if any(k in t for k in ('JRA転入', '7歳', '芝血統', '体重+', '叩き2', '前走逃げ', '💤', '斤量+', '📉', '👎', '前走芝', '地方の1番人気', 'AIが低い', '厩舎', '前走勝ち', '牝馬の人気', '5歳', '8歳', '9歳', '10歳', '11歳')):
        return 'n'
    return 'j'


def _race_html(info):
    hs = info.get('ranked') or []
    rid = info.get('race_id', '')
    gl = f'【{info["grade_name"]}】' if info.get('grade_name') and info['grade_name'] not in info['name'] else ''
    head = (f'<div class="rh"><h2><span class="no">{_e(info["place"])}{info["R"]}R</span> {_e(gl)}{_e(info["name"])}</h2>'
            f'<span class="meta">{_e(info["time"])}発走・{_e(info["course"])}'
            f'{"・" + _e(info["baba"]) if info.get("baba") else ""}・{len(hs)}頭</span>')
    if info.get('odds_status') == 'yoso':
        head += '<span class="yoso">予想オッズ</span>'
    head += '</div>'
    if not hs:
        return f'<section class="race" id="r{_e(rid)}">{head}<div class="foot">オッズが取れませんでした</div></section>'
    mx = max(h['目安勝率'] for h in hs) or 1
    ai = info.get('ai')
    rows = []
    for h in hs:
        tags = ''.join(f'<span class="tg {_tag_cls(t)}">{_e(t)}</span>' for t in h.get('tags', []))
        w = h['目安勝率'] / mx * 100
        nk = f"{h['人気']}人" if h.get('人気') else ''
        kt = '' if info.get('banei') else kin_txt(h)
        kt = f' <small class="kin">{_e(kt)}</small>' if kt else ''
        rows.append(
            f'<tr class="{"top" if h["印"] == "◎" else ""}"><td class="mk{" h" if h["印"] == "◎" else ""}">{_e(h["印"])}</td>'
            f'<td class="um">{h["馬番"]}</td><td>{_e(h["馬名"])}{kt}<div>{tags}</div></td>'
            f'<td class="od">{h["オッズ"]:.1f}<small>倍 {nk}</small></td>'
            f'<td><div class="bar"><i style="width:{w*0.7:.0f}%"></i><span>{h["目安勝率"]*100:.0f}%</span></div></td>'
            + (f'<td class="od">{(h.get("AI複勝率") or 0)*100:.0f}%</td><td class="od">{h.get("期待値", 0):.2f}</td>' if ai else '')
            + '</tr>')
    table = ('<div style="overflow-x:auto"><table><thead><tr><th>印</th><th>馬</th><th>馬名</th><th>単勝</th>'
             + ('<th>AI勝率</th><th>AI複勝率</th><th>期待値</th>' if ai else '<th>目安勝率</th>')
             + '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>')
    foot = []
    um = umatan(hs)
    if um:
        foot.append(f'<div><span class="k">馬単（{"AI勝率" if ai else "目安勝率"}から）</span> ' +
                    ' / '.join(f'<b>{a}→{b}</b> {p*100:.0f}%' for p, a, b in um) + '</div>')
    keep = [h for h in hs if any('門別' in t for t in h.get('tags', []))]
    drop = [h for h in hs if any(('JRA転入' in t or '7歳' in t or '💤' in t or '📉' in t or '前走芝' in t) for t in h.get('tags', []))]
    if keep:
        foot.append('<div><span class="k">相手に入れたい</span> ' + '・'.join(f'{h["馬番"]} {_e(h["馬名"])}' for h in keep) + '</div>')
    if drop:
        foot.append('<div><span class="k">相手から外す候補</span> ' + '・'.join(f'{h["馬番"]} {_e(h["馬名"])}' for h in drop) + '</div>')
    if info.get('grade') and info.get('nankan', True):
        foot.append('<div class="k">重賞は人気どおりでも複勝の払戻が低め（同じ人気帯より −7）</div>')
    return f'<section class="race" id="r{_e(rid)}">{head}{table}<div class="foot">{"".join(foot)}</div></section>'


def build_html(races, date8, gone=(), made_at=None):
    d = datetime.datetime.strptime(date8, '%Y%m%d')
    iso = d.strftime('%Y-%m-%d')
    title = f'keiba-ebye 地方 {iso}'
    places = '・'.join(dict.fromkeys(r['place'] for r in races)) or '地方'
    chips = ''.join(f'<a href="#r{_e(r["race_id"])}"><b>{_e(r["place"])}{r["R"]}R</b>{_e(r["time"])}</a>' for r in races)
    made = f'{made_at:%H:%M} 時点のオッズ' if made_at else ''
    gone_txt = f'<p class="lead">発走済みで載せていないレース: {_e("・".join(gone))}</p>' if gone else ''
    body = ''.join(_race_html(r) for r in races) or '<p>載せられるレースがありませんでした。</p>'
    return f"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_e(title)}</title>
<meta name="claude:search" content="地方競馬の夕方のレース（南関東の10〜12R・ばんえいの最終3レース）と全場の重賞の一覧。各レースの単勝オッズ、目安勝率の棒、印、転入や年齢のタグ、馬単の上位の組を並べた暗い色のページ。競馬の出馬表・予想表に近いもの。">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@400;500;700&family=Zen+Kaku+Gothic+New:wght@800&display=swap" rel="stylesheet">
<style>{_CSS}</style></head><body>
<header class="band"><div class="wrap">
<h1>地方 {d.month}/{d.day}（{_WD[d.weekday()]}）{_e(places)}</h1>
<p class="lead">南関東の10〜12R とばんえいは 🤖AI の勝率・3着内率・期待値（人気とオッズは AI に入れていない）。ほかの重賞は単勝オッズからの目安勝率。{_e(made)}。</p>
{gone_txt}<nav class="chips">{chips}</nav>
</div></header>
<main class="band"><div class="wrap">
{body}
<div class="note">
<h3>タグの意味</h3>
<ul>
<li>🟫ダート血統 / 🌱芝血統: 父の産駒が JRA でダートを走る割合が70%以上 / 50%未満。<b>目安勝率に ×1.08 / ×0.91 を掛けている</b>。市場は名の通った芝の種牡馬の産駒を買いすぎる（複勝回収 67% 対 74%・2023〜2026 毎年同じ向き）。</li>
<li>⚖️体重+6〜11kg: 3着内が同じ人気帯より −1〜−2pt（毎年）・複勝回収 64%。⏱️連闘・中1週: +1〜+3pt（毎年）・80%。</li>
<li>🔁叩き2戦目: 休み明けを1回使った次。3着内 −1〜−2pt（毎年）・66%。厩舎ごとの「叩いて良くなる」「休み明けが走る」は、前半と後半でつながらなかった。</li>
<li>🐌前走逃げて1〜2着: 複勝回収が同じオッズの馬より −8〜−11（前半・後半とも）。</li>
<li>💪前走大敗でも人気: 南関で前走7着以下なのに今回2〜3番人気。3,949頭で 複勝回収 82%（同じオッズなら 78%）・2022〜2026 毎年プラス・10〜12R は 86%（79%）。前走の着順を嫌いすぎ・好きすぎの裏返し。</li>
<li>🏆前走勝ち（1番人気でない）: 南関で前走1着・今回2〜8番人気。7,521頭で 複勝回収 70%（同じオッズなら 77%）・単勝 68%（78%）・2022〜2026 毎年マイナス・10〜12R でも同じ。前走勝って1番人気の馬は市場どおり。南関東は前走の好走を追いかけすぎる。</li>
<li>🚺牝馬の人気馬: 牡馬もいるレースの3歳以上の牝馬で1〜5番人気。21,345頭で 複勝回収 74%（同じオッズなら 79%）・単勝 72%（78%）・2022〜2026 毎年マイナス・4場とも。冬が一番強い（72%）。牡馬の人気馬は市場どおり。</li>
<li>🏁船橋短距離の外枠: 船橋ダ1000・1200で外から25%の馬番。4,950頭で 3着内 +2.9pt・複勝回収 79%（同じオッズなら 72%）・前後半とも・2022〜2026 毎年プラス。内の1〜2番の人気馬は逆に売れすぎ（76%・82%）。</li>
<li>🚌浦和へ遠征: 浦和の開催に船橋・大井・川崎の厩舎の馬。5,849頭で 複勝回収 85%（同じオッズなら 72%）・3着内 +2.8pt・2022〜2026 毎年プラス・10〜12R も 82%（72%）。浦和の地元の人気馬が売れすぎる裏返し。ほかの場への遠征は割れる。</li>
<li>🏚️人気が先行する厩舎: 前の年までの成績で、馬がオッズほど3着に来ていない南関東の厩舎（下位20%・36人）の1〜6番人気。前の年だけで選んで次の年で測ると 10,464頭で 複勝回収 72%（同じオッズなら 78%）・単勝 68%（78%）・3年すべて・4場すべてマイナス。逆の「走る厩舎」は差が薄い。</li>
<li>💤前走N秒負け: 南関で勝ち馬から4秒以上（または3秒以上で2走前は1秒以内）負けた次。3着内 −1.8pt・複勝回収 50%（同じオッズなら 61%）・2022〜2026 毎年マイナス。人気でも 70%（77%）。「前走は度外視」で売れすぎ。相手から外す材料。</li>
<li>🐎門別から転入初戦: 同じ人気帯より3着内 +3pt（2022〜2026 毎年）。この馬を含むワイドは回収 85%（全体 77%）。</li>
<li>🔻JRA転入で凡走: JRA から来て南関1〜2戦目で4着以下。3着内 −5pt・複勝回収 54%。含むワイドは 64%。</li>
<li>👴7歳以上: 含むワイドは 72%（目安勝率 ×0.8）。🐴JRA所属: 中央の馬（目安勝率 ×1.3。ただし南関東の交流重賞は掛けない。南関東の Jpn 重賞 183R では中央馬が市場より少し勝てていない ×0.88）。</li>
<li>南関東以外の重賞: 目安勝率は単勝オッズの勝率 × JRA所属1.3 × 7歳以上0.8（152R・学習の切れ目を3通り変えても学習外で市場より当たる）。転入・仕上がりのタグは南関東で確かめたものなので出さない。</li>
<li>交流重賞（2019〜2026・335R）: 🔄前走芝＝前走が芝の中央馬。3着内が同じオッズより −15pt（前半 −16・後半 −14）・複勝回収 41%。過去5走にダートが無いと −18pt。🏠地方の1番人気＝地方馬の中で一番売れている馬。−5pt・複勝回収 53%（8年中7年マイナス）。どちらも表示だけ。地方馬をまとめると市場どおり（3着内 −0.7pt）で、「地方馬が穴をあける」は既に売れている。</li>
<li>斤量（馬名の横・かっこは前走からの増減）: 重い・軽い・前走からの増減は、JRA・南関東・地方重賞・交流のどこでも市場に入っていた（同じオッズの馬と比べて ±2pt 以内）。トップハンデも売れすぎていない。🪶軽ハンデの人気馬＝牡に換算して（牝+2kg・古馬と走る3歳+1kg）一番重い馬より4kg以上軽く、単勝5倍以下。ハンデキャッパーは軽く見たのに市場は買っている馬で、JRA のハンデ戦で3着内 +9 / +7pt（前半 / 後半・5年中4年プラス・122頭）、交流重賞で +9pt（24頭）。南関東の自場のハンデ戦では逆向き（25頭）なので交流重賞だけに付ける。表示だけ。</li>
<li>ばんえい: 印と勝率は 🤖AI（ばんえいの 6,296R で学習・前5走の着順・勝ち馬との秒差・タイム・斤量の上げ下げ・体重・騎手・厩舎など。人気とオッズは入れていない。学習外の3年で ◎の勝率 26%・1番人気は 35%）。AI が無いときの目安勝率は単勝オッズの勝率 × 💤前走大差負け0.77。⬇️斤量−10kg（+2.2pt）・⬆️斤量+11〜29kg（−2.3pt）・📉体重−15kg以上（−4.3pt）・牡5歳と8歳以上（複勝回収 60台）・🏅/👎騎手は表示だけ。人気薄が売れすぎるので、穴より人気どうしの組がまし。</li>
<li>相手選びで 👴と🔻を外し 🐎を入れると、ワイドで 77%→85% くらい（単勝から見た妥当な値段が50倍以下の組・2022〜2026 の南関東 13,130R）。100% には届かない。</li>
</ul>
<p>{_e(FOOTER)}</p>
</div>
</div></main>
</body></html>
"""


def build_meta(races, date8, made_at=None):
    return json.dumps({'date': date8, 'races': len(races),
                       'made_at': made_at.strftime('%Y-%m-%d %H:%M') if made_at else ''}, ensure_ascii=False)
