import json
import pandas as pd
import logging
logger = logging.getLogger('keiba_ebye')



def _baba_of(r) -> str:
    """予想に使った馬場（res_df の '馬場'）。2026-12-20 から朝刊の見出しに出す。"""
    try:
        df = r.get('df')
        v = str(df['馬場'].iloc[0]) if df is not None and '馬場' in df.columns and len(df) else ''
        return v if v in ('良', '稍重', '重', '不良') else ''
    except Exception:
        return ''

def _build_gemini_html(r: dict) -> str:
    """GeminiアナリストコメントがあればHTML断片を返す。なければ空文字。（旧txt/後方互換用）"""
    h = r.get('gemini_honmei', {})
    a = r.get('gemini_ana', {})
    model = r.get('gemini_model', '')
    if not h and not a:
        return ""
    hc = h.get('comment', '')
    hb = h.get('bet', '')
    ac = a.get('comment', '')
    ab = a.get('bet', '')
    return f"""
<div class="gemini-block">
  <div class="gemini-title">🤖 AI思考モード（{model}）</div>
  <div class="gemini-row">
    <div class="gemini-honmei">
      <div class="gemini-analyst">💪 能力党「伊藤ホンメ」</div>
      <p>{hc}</p>
      <div class="gemini-bet">💰 買い目: {hb}</div>
    </div>
    <div class="gemini-ana">
      <div class="gemini-analyst">🏇 展開党「単穴あけるズ」</div>
      <p>{ac}</p>
      <div class="gemini-bet">🎰 買い目: {ab}</div>
    </div>
  </div>
</div>"""


# ════════════════════════════════════════════════════════════════════════
#  朝刊HTML（スマホ最適・オフライン自己完結・並べ替え/絞り込み）  2026-08-29
#  __DATA__ に races_data(JSON)、__DATE__ に日付を差し込む。外部通信ゼロ。
# ════════════════════════════════════════════════════════════════════════
_MORNING_TEMPLATE = """<meta charset="utf-8">
<title>keiba-ebye __EDITION_JA__ __DATE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<style>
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
  font-size:15px;line-height:1.5;-webkit-text-size-adjust:100%;padding-bottom:40px;}
.num{font-variant-numeric:tabular-nums;font-feature-settings:"tnum" 1}
.wrap{max-width:680px;margin:0 auto;padding:0 12px}
header.top{position:sticky;top:0;z-index:20;background:var(--bg);padding:10px 0 6px;
  border-bottom:1px solid var(--line);box-shadow:0 6px 12px -12px rgba(20,25,40,.5);}
.brand{display:flex;align-items:baseline;gap:8px;flex-wrap:wrap}
.brand h1{font-size:19px;margin:0;letter-spacing:.01em;font-weight:800}
.brand .date{font-size:12.5px;color:var(--muted);font-weight:600}
.brand .themebtn{margin-left:auto;border:1px solid var(--line);background:var(--card);
  color:var(--muted);border-radius:8px;padding:4px 9px;font-size:13px;cursor:pointer}
.controls{margin-top:8px;display:flex;flex-direction:column;gap:7px}
.ctl-row{display:flex;align-items:center;gap:7px;overflow-x:auto;-webkit-overflow-scrolling:touch;scrollbar-width:none}
.ctl-row::-webkit-scrollbar{display:none}
.ctl-lab{font-size:10.5px;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);font-weight:700;flex:0 0 auto;width:34px}
.chip{flex:0 0 auto;border:1px solid var(--line);background:var(--card);color:var(--ink);
  border-radius:999px;padding:6px 12px;font-size:13px;font-weight:600;cursor:pointer;white-space:nowrap;
  transition:background .12s,border-color .12s,color .12s}
.chip[aria-pressed="true"]{background:var(--accent);border-color:var(--accent);color:#fff}
.chip.fire[aria-pressed="true"]{background:var(--fire);border-color:var(--fire);color:#fff}
.count{color:var(--muted);font-size:12px;font-weight:600;padding-left:4px;flex:0 0 auto}
.summary{background:linear-gradient(180deg,var(--accent-soft),var(--card));border:1px solid var(--line);
  border-radius:14px;box-shadow:var(--shadow);padding:12px 13px;margin-top:12px}
.summary h2{margin:0 0 9px;font-size:13px;letter-spacing:.02em;display:flex;align-items:center;gap:7px;flex-wrap:wrap}
.summary .s-counts{margin-left:auto;font-size:11px;color:var(--muted);font-weight:700}
.s-list{display:flex;flex-direction:column;gap:7px}
.s-item{display:flex;align-items:center;gap:8px;font-size:13px}
.s-item .s-mk{font-weight:800;width:18px;text-align:center;color:var(--accent)}
.s-item .s-rc{color:var(--muted);font-weight:700;font-size:11px;flex:0 0 auto;width:60px}
.s-item .s-nm{font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}
.s-item .s-ev{margin-left:auto;font-weight:800;color:var(--money);font-size:12.5px;flex:0 0 auto}
main{margin-top:12px;display:flex;flex-direction:column;gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;box-shadow:var(--shadow);overflow:hidden}
.card.hidden{display:none}
.chead{display:flex;align-items:center;gap:9px;padding:11px 13px 8px;position:relative}
.chead:before{content:"";position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--calm)}
.card[data-conf="勝負"] .chead:before{background:var(--fire)}
.card[data-conf="回避"] .chead:before{background:var(--warn)}
.venue{white-space:nowrap;font-weight:800;font-size:16px;letter-spacing:.01em}
.rno{font-weight:800;font-size:16px;color:var(--accent)}
.meta{display:flex;gap:8px;align-items:center;color:var(--muted);font-size:12.5px;font-weight:600}
.meta .dot{width:3px;height:3px;border-radius:50%;background:var(--muted);opacity:.5}
.badge{margin-left:auto;flex:0 0 auto;font-size:11.5px;font-weight:800;padding:4px 9px;border-radius:999px;letter-spacing:.02em}
.badge.勝負{background:var(--fire-bg);color:var(--fire)}
.badge.通常{background:var(--calm-bg);color:var(--calm)}
.badge.回避{background:var(--warn-bg);color:var(--warn)}
.rtitle{padding:0 13px 4px;font-size:12px;color:var(--muted);font-weight:600}
.pace{padding:0 13px 9px;color:var(--muted);font-size:12px;line-height:1.45}
.hlist{border-top:1px solid var(--line2)}
.hrow{display:grid;grid-template-columns:26px 1fr auto;gap:9px;align-items:center;padding:8px 13px;border-top:1px solid var(--line2)}
.hrow:first-child{border-top:none}
.hrow.extra{display:none}
.card.open .hrow.extra{display:grid}
.mk{font-size:16px;font-weight:800;text-align:center;line-height:1}
.hmid{min-width:0}
.hname{font-weight:700;font-size:14.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;display:flex;flex-wrap:wrap;align-items:center;gap:2px 5px}
.tag{flex:0 0 auto;font-size:10px;font-weight:700;padding:1px 5px;border-radius:5px;background:var(--accent-soft);color:var(--accent)}
.tag.d{background:var(--warn-bg);color:var(--warn)}
.tag.n{background:var(--line2);color:var(--muted)}
.pmline{font-size:10.5px;color:var(--muted);margin-top:2px;line-height:1.35}
.sub{display:flex;align-items:center;gap:7px;margin-top:3px}
.style{font-size:11px;color:var(--muted);font-weight:600;flex:0 0 auto}
.barwrap{position:relative;height:7px;background:var(--bar);border-radius:4px;flex:1 1 auto;min-width:44px;max-width:150px;overflow:hidden}
.bar{position:absolute;left:0;top:0;bottom:0;background:var(--bar-hi);border-radius:4px}
.wr{font-size:11.5px;color:var(--muted);font-weight:700;flex:0 0 auto}
.hend{text-align:right;flex:0 0 auto}
.odds{font-size:13px;font-weight:700}
.odds small{color:var(--muted);font-weight:600;font-size:10px}
.evchip{display:inline-block;margin-top:3px;font-size:11.5px;font-weight:800;padding:2px 7px;border-radius:6px;background:var(--line2);color:var(--muted)}
.evchip.hot{background:var(--money-bg);color:var(--money)}
.fukline{font-size:10.5px;color:var(--muted);font-weight:600;margin-top:2px}
.dchip{display:inline-block;font-size:10px;font-weight:700;padding:1px 6px;border-radius:5px;background:var(--warn-bg);color:var(--warn)}
.cfoot{display:flex;flex-direction:column;gap:8px;padding:10px 13px 12px;border-top:1px solid var(--line2)}
.toggle{align-self:flex-start;border:1px solid var(--line);background:var(--card);color:var(--muted);border-radius:8px;padding:5px 11px;font-size:12.5px;font-weight:600;cursor:pointer}
.reason{font-size:11.5px;color:var(--muted);line-height:1.45}
.reason b{color:var(--ink);font-weight:700}
.memoblock{background:var(--line2);border-radius:9px;padding:8px 10px;font-size:11.5px;line-height:1.5}
.memoblock .mh{font-weight:800;color:var(--accent)}
.memoblock .mt{color:var(--muted);font-weight:600}
.reco{background:var(--accent-soft);border-radius:9px;padding:9px 11px;font-size:12.5px;line-height:1.5;color:var(--ink)}
.reco b{color:var(--accent)}
.gemini{display:flex;flex-direction:column;gap:6px;background:var(--calm-bg);border-radius:9px;padding:9px 11px}
.gtitle{font-size:11.5px;font-weight:800;color:var(--calm)}
.gcard{font-size:12px;line-height:1.5}
.gcard b{color:var(--ink)}
.gbet{font-size:11px;color:var(--muted);font-weight:700;margin-top:2px}
.empty{text-align:center;color:var(--muted);padding:34px 12px;font-size:14px}
.tg{max-width:680px;margin:14px auto 0;padding:0 14px;font-size:12px;color:var(--ink)}.tg summary{cursor:pointer;font-weight:700;padding:8px 0}.tg h4{margin:8px 0 4px;font-size:12px}.tg p{margin:0 0 5px;line-height:1.5}.tg b{margin-right:4px}
footer{max-width:680px;margin:20px auto 0;padding:0 14px;color:var(--muted);font-size:11px;line-height:1.5}
@media (min-width:760px){ main{display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:start} }
</style>
<style>
.simrow{display:flex;gap:6px;margin:7px 13px 0;flex-wrap:wrap}
.simbet{flex:1 1 30%;min-width:88px;background:var(--money-bg);border-radius:9px;padding:5px 7px;text-align:center}
.simbet .bn{font-size:10.5px;color:var(--muted);font-weight:700}
.simbet .bp{font-size:16px;font-weight:900;color:var(--money);font-variant-numeric:tabular-nums}
.simbet .bt{font-size:9.5px;color:var(--muted)}
.rsnbox{margin:7px 13px 0;display:flex;flex-direction:column;gap:3px}
.rsn{font-size:12px;line-height:1.45;padding:4px 8px;border-radius:7px;background:var(--line2)}
.rsn.good{background:var(--money-bg);color:var(--money)}
.rsn.warn{background:var(--warn-bg);color:var(--warn)}
.gd{flex:0 0 auto;font-size:10.5px;font-weight:900;color:#fff;border-radius:5px;padding:1px 6px}
.simnote{font-size:9.5px;color:var(--muted);margin:4px 13px 0;line-height:1.4}
.gx{margin:8px 13px 0;border:1px solid var(--line);border-radius:10px;padding:6px 9px;background:var(--card)}
.gx summary{font-size:12.5px;font-weight:900;cursor:pointer}
.gxs{margin-top:7px}.gxt{font-size:11.5px;font-weight:800;color:var(--accent);margin-bottom:2px}
.gxl{font-size:12px;line-height:1.5;padding:1px 0}
.gxl.good{color:var(--money)}.gxl.warn{color:var(--warn)}
.gxh{border-left:3px solid var(--line);padding:2px 0 2px 7px;margin:4px 0}
.gxhn{font-size:12.5px;font-weight:800}
.gxn{font-size:9.5px;color:var(--muted);margin-top:6px;line-height:1.4}
.summary{padding:14px}
.fp-k{font-size:13px;font-weight:800;color:var(--accent);margin:16px 0 6px;display:flex;align-items:baseline;gap:8px}
.fp-k:first-child{margin-top:0}
.fp-rc{font-size:13px;color:var(--muted);font-weight:700}
.fp-nm{font-size:30px;font-weight:900;line-height:1.2;margin:2px 0 6px;overflow-wrap:anywhere}
.fp-l{font-size:14px;line-height:1.65}
.fp-ps{display:flex;gap:22px;margin-top:8px}.fp-ps b{font-size:28px;font-weight:900}.fp-ps small{color:var(--muted);margin-left:6px;font-size:12px}
.fp-box{font-size:14px;line-height:1.6}
.fp-vs{display:flex;align-items:center;gap:6px;font-size:12px;margin-top:4px}.fp-vs span{width:30px;color:var(--muted);flex:0 0 auto}.fp-vs i{height:12px;background:var(--accent);border-radius:0 4px 4px 0;max-width:calc(100% - 80px)}.fp-vs.m i{background:var(--muted)}
.fp-n{font-size:12px;color:var(--muted);line-height:1.55;margin:6px 0 0}
.fp-firm{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.fp-firm div{min-width:0;font-size:13px}.fp-firm small,.fp-firm b,.fp-firm span{display:block}
.fp-firm small{color:var(--muted);font-size:11.5px}.fp-firm b{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.fp-firm span{font-size:20px;font-weight:900}
.fp-toc{display:grid;grid-template-columns:repeat(auto-fit,minmax(100px,1fr));gap:10px}
.fp-v{min-width:0}.fp-vn{font-weight:800;font-size:13px;margin-bottom:3px}
.fp-r{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:0 3px;width:100%;align-items:center;text-align:left;border:0;border-left:3px solid transparent;background:none;color:var(--ink);font:inherit;font-size:11.5px;padding:6px 2px 6px 4px;cursor:pointer;border-bottom:1px solid var(--line2)}
.fp-r span{color:var(--muted)}.fp-r b{grid-column:1/-1;letter-spacing:-.03em;font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.fp-r i{font-style:normal;color:var(--muted)}
.fp-r.勝負{border-left-color:var(--fire)}.fp-r.回避{border-left-color:var(--warn)}
.card{scroll-margin-top:118px}
.fukline{display:flex;flex-wrap:wrap;align-items:center;gap:1px 10px}.spk{display:inline-flex;align-items:center;gap:5px;white-space:nowrap}
.spk polyline{fill:none;stroke:var(--accent);stroke-width:2;stroke-linejoin:round;stroke-linecap:round}.spk circle{fill:var(--accent)}
.riv{font-size:12.5px;line-height:1.5}.rivh{font-weight:800;color:var(--accent);margin-bottom:2px}
.rivl{padding:4px 0;border-top:1px solid var(--line2)}.rivl b,.rivl span{display:block}.rivl span{color:var(--muted);font-size:11.5px}
.tkt{display:flex;gap:11px;align-items:stretch;border:1.5px solid var(--accent);border-radius:9px;overflow:hidden;background:var(--card)}
.tk-k{flex:0 0 74px;display:flex;align-items:center;justify-content:center;text-align:center;background:var(--accent);color:var(--card);font-weight:900;font-size:16px;letter-spacing:.04em}
.tk-b{padding:8px 10px 8px 0;min-width:0}.tk-b b{display:block;font-size:16px;font-weight:900;line-height:1.35}.tk-b small{display:block;color:var(--muted);font-size:12.5px;line-height:1.5}
.tkt.no{border-color:var(--muted)}.tkt.no .tk-k{background:var(--muted)}.tkt.no .tk-b b{font-size:13.5px}
.tkt.vb{margin-bottom:7px;border-color:var(--money)}.tkt.vb .tk-k{background:var(--money);font-size:13.5px;line-height:1.35;letter-spacing:0}.tkt.vb.st{border-color:var(--fire)}.tkt.vb.st .tk-k{background:var(--fire)}
.tkt.om{margin-top:7px;border-style:dashed;border-color:var(--muted)}.tkt.om .tk-k{background:var(--muted);font-size:12px;line-height:1.4;letter-spacing:0}.tk-b{flex:1}
.om-l{display:grid;grid-template-columns:repeat(auto-fit,minmax(118px,1fr));gap:0 12px;margin-bottom:2px}.om-l span{display:flex;justify-content:space-between;gap:6px;align-items:baseline;white-space:nowrap}.om-l b{display:inline;font-size:14px}.om-l i{font-style:normal;font-size:12.5px;color:var(--muted)}
.wr2 .wb{border-top:1px dashed var(--muted);padding-top:5px;margin-top:6px}
.wr2{display:grid;gap:8px}.wr2>div{border-radius:9px;padding:9px 11px;font-size:13px;line-height:1.6;background:var(--calm-bg)}.wr2 .w2{background:var(--warn-bg)}
.wr2 small{color:var(--muted);margin-left:8px;font-size:11.5px}.wr2 p{margin:3px 0 0}
.sp{background:var(--card);border:1px solid var(--line);border-radius:14px;box-shadow:var(--shadow);padding:14px;margin-top:12px}
.sp-h small{color:var(--accent);font-weight:800;font-size:13px}.sp-h h2{font-size:26px;margin:2px 0 4px;line-height:1.25;font-weight:900}
.sp h3{font-size:15px;margin:16px 0 4px}.sp .riv,.sp .wr2{margin-top:16px}
.sp-ax,.sp-r{display:grid;grid-template-columns:minmax(0,122px) minmax(0,1fr) 44px;gap:8px;align-items:center;font-size:12px}
.sp-ax div{position:relative;height:18px}.sp-ax i{position:absolute;transform:translateX(-50%);font-style:normal;color:var(--muted);font-size:11px}.sp-ax>span,.sp-r>span:last-child{text-align:right;color:var(--muted)}
.sp-r>span:first-child{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-weight:700}.sp-r em{font-style:normal;display:inline-block;width:15px;color:var(--accent)}
.sp-p{position:relative;height:28px;border-bottom:1px solid var(--line2)}.sp-p u{position:absolute;top:0;bottom:0;width:1px;background:var(--line)}
.sp-d{position:absolute;top:2px;width:24px;height:24px;margin-left:-12px;border:0;background:none;padding:0;cursor:pointer}
.sp-d:before{content:"";position:absolute;left:8px;top:8px;width:8px;height:8px;border-radius:50%;background:var(--muted);opacity:.5}
.sp-p b{position:absolute;top:8px;width:12px;height:12px;margin-left:-6px;border-radius:50%;background:var(--accent);box-shadow:0 0 0 2px var(--card);pointer-events:none}
.sp-tip{font-size:12.5px;min-height:20px;margin-top:6px;color:var(--ink)}
.sp-s{padding:6px 0;border-top:1px solid var(--line2);font-size:13px;line-height:1.55}.sp-s b,.sp-s span{display:block}.sp-s span{color:var(--muted)}
</style>
__FORMATION_ASSETS__
__SPORTS_CSS__
<div class="wrap">
  <header class="top">
    <div class="brand">
      <h1>🐴 keiba-ebye<span class="ed"> __EDITION_JA__</span></h1>
      <span class="date num">__DATE__</span>
      <div class="seg" role="group" aria-label="紙面の切り替え"><button type="button" data-view="sports" aria-pressed="true">スポーツ紙</button><button type="button" data-view="std" aria-pressed="false">いつもの</button></div>
      <button class="themebtn" id="themebtn" type="button" aria-label="明るさの切り替え">◐</button>
    </div>
    <div class="controls std" data-pg="race">
      <div class="ctl-row" id="sortRow">
        <span class="ctl-lab">並替</span>
        <button class="chip" data-sort="venue" aria-pressed="true" type="button">競馬場順</button>
        <button class="chip" data-sort="time" aria-pressed="false" type="button">発走時刻</button>
        <button class="chip" data-sort="conf" aria-pressed="false" type="button">信頼度</button>
        <button class="chip" data-sort="ev" aria-pressed="false" type="button">最高EV</button>
      </div>
      <div class="ctl-row" id="filterRow">
        <span class="ctl-lab">絞込</span>
        <button class="chip" data-filter="all" aria-pressed="true" type="button">すべて</button>
        <button class="chip fire" data-filter="勝負" aria-pressed="false" type="button">🔥 勝負のみ</button>
        <button class="chip" data-filter="ev" aria-pressed="false" type="button">EV1.5+ 含む</button>
        <span class="count num" id="count"></span>
      </div>
    </div>
  </header>
  <section id="sports" class="spo"></section>
  <section id="ev-std" class="ev std" data-pg="front"></section>
  <section id="summary" class="summary std" data-pg="front"></section>
  <section id="st-std" class="std" data-pg="front"></section>
  <section id="memo" data-pg="front" hidden></section>
  <main id="main" class="std" data-pg="race"></main>
  <div class="empty std" id="empty" data-pg="race" style="display:none">該当するレースがありません</div>
  <div data-pg="bets"><section id="bets"></section>
  __WIN5__
  </div>
  <div data-pg="read"><div id="rtab" role="group" aria-label="読み物"></div><section id="special"></section><section id="r-story"></section><section id="r-baba" class="ev"></section><section id="r-ppl"></section></div>
</div>
<nav id="tabs" aria-label="ページ"><button type="button" data-p="front">一面</button><button type="button" data-p="race">レース</button><button type="button" data-p="bets">買い目</button><button type="button" data-p="read">読み物</button></nav>
__TAGS__
<footer>
  数値は参考情報で、的中を保証しません。
  <details><summary>数字と印の決め方</summary>
  勝率・複勝率・◎はAIの計算で、オッズと人気は使っていません。勝率のバーはそのレースの中での長さ。<br>
  折れ線と「直近」「最高」は力の数字（1走ごとの走りを、負かした相手と着差から出したもの）。古馬2勝クラスの勝ち馬が90、G1の勝ち馬が100前後、未勝利の勝ち馬が80前後。芝とダートは別の物差しなので、今日と同じ馬場の走りだけを出しています。<br>
  馬券は勝率の並び方から券種と点数を決めています（単勝オッズは配当の目安にだけ使用）。当たる見込みは計算上の確率で、買えば得をするという意味ではありません。<br>
  伊藤ホンメと単穴あけるズは架空の記者で、コメントと馬券はAIの数字から自動で組み立てています。伊藤ホンメは能力だけ、単穴あけるズは展開だけで選びます。<br>
  👁うちの目＝単勝1〜5倍で、市場の勝率をAIが1.15倍以上に見直した馬（×は何倍か）。朝のオッズで判定しているので締切までに変わります。確定オッズでの4年分の検証は単回92〜95%・複回94%（100%は超えない）。<br>
  ⚠️危険な人気馬の「売れすぎ」＝1〜3番人気（◎以外）で、近走・厩舎・時計などのメンバー内の比較をまとめると、オッズほどは来ない馬。学習外の3年で、勝率は同じオッズの馬16.6%に対し12.7%。朝のオッズで判定しているので締切までに変わります。勝率と◎には使っていません。<br>
  </details>
</footer>
<script>
const R = __DATA__;
const FRONT = __FRONT__;
const SPECIAL = __SPECIAL__;
const STORY = __STORY__;
const EVE = __EVE__, EDITION = "__EDITION__", DATE_S = "__DATE__";
const CONF_ORDER={"勝負":0,"通常":1,"回避":2};
const fmtPct=x=>(x||0).toFixed(1)+"%";
let sort="venue", filter="all";
function topEV(rc){return rc.horses.length?Math.max.apply(null,rc.horses.map(h=>h.ev||0)):0;}
function maxWin(rc){return rc.horses.length?Math.max(1,Math.max.apply(null,rc.horses.map(h=>h.w||0))):1;}
function isDanger(rc,h){
  return !!h.dg;
}
function buildVenueChips(){
  const seen=[]; R.forEach(r=>{if(seen.indexOf(r.v)<0)seen.push(r.v);});
  const row=document.getElementById("filterRow"), cnt=document.getElementById("count");
  seen.forEach(v=>{
    const b=document.createElement("button");
    b.className="chip"; b.type="button"; b.dataset.filter=v;
    b.setAttribute("aria-pressed","false"); b.textContent=v;
    row.insertBefore(b,cnt);
  });
}
function goRace(k){
  filter="all"; document.querySelectorAll("#filterRow .chip").forEach(function(c){c.setAttribute("aria-pressed",c.dataset.filter==="all"?"true":"false");});
  build(); setPage("race",true); const e=document.getElementById("rc-"+k); if(e){ e.querySelector("details").open=true; e.scrollIntoView({block:"start"}); }
}
function buildSummary(){
  const el=document.getElementById("summary"), f=FRONT||{};
  const nFire=R.filter(r=>r.conf==="勝負").length, nAvoid=R.filter(r=>r.conf==="回避").length;
  let h='';
  if(f.hero){const a=f.hero;
    h+='<div class="fp-k">今日の主役</div><div class="fp-hero"><div class="fp-rc">'+a.rc+' '+a.title+(a.t?(' '+a.t):'')+'</div>'
      +'<div class="fp-nm">'+a.nm+'</div><div class="fp-l">'+a.no+'番'+(a.j?(' '+a.j):'')+'。'+a.l.join('。')+(a.l.length?'。':'')+a.b+'</div>'
      +'<div class="fp-ps"><span><b class="num">'+a.p.toFixed(0)+'</b>%<small>勝つ</small></span><span><b class="num">'+a.pl.toFixed(0)+'</b>%<small>3着以内</small></span></div></div>';}
  if(f.split){const s=f.split;
    h+='<div class="fp-k">AIと世間がいちばん割れた馬</div><div class="fp-box"><b>'+s.rc+' '+s.nm+'</b>（'+s.nk+'番人気 '+s.o+'倍）'
      +'<div class="fp-vs"><span>AI</span><i style="width:'+Math.min(100,s.ai*1.8)+'%"></i><b class="num">'+s.ai+'%</b></div>'
      +'<div class="fp-vs m"><span>世間</span><i style="width:'+Math.min(100,s.mk*1.8)+'%"></i><b class="num">'+s.mk+'%</b></div>'
      +'<div class="fp-n">世間の1番人気は'+s.fv+'（'+s.fm+'%）で、AIは'+s.fr+'番手・'+s.fa+'%。今日◎が1番人気でないレースは'+s.all+'Rのうち'+s.n+'R。'
      +'過去3年、割れたときに勝ったのは◎が19%・1番人気が28%で、当たるのは世間のほうが多い。</div></div>';}
  if(f.firm&&f.firm.length) h+='<div class="fp-k">自信の◎</div><div class="fp-firm">'+f.firm.map(function(x){return '<div><small>'+x.rc+'</small><b>'+x.nm+'</b><span class="num">'+x.p+'%</span></div>';}).join('')+'</div>';
  const vs=[]; R.forEach(r=>{if(vs.indexOf(r.v)<0)vs.push(r.v);});
  h+='<div class="fp-k">全レースの◎ <span class="s-counts">🔥勝負 '+nFire+'・⚠️回避 '+nAvoid+'・全'+R.length+'R</span></div><div class="fp-toc">'
    +vs.map(function(v){return '<div class="fp-v"><div class="fp-vn">'+v+'</div>'+R.filter(r=>r.v===v).sort((a,b)=>a.r-b.r).map(function(r){
      const t=r.horses[0]||{}; return '<button type="button" class="fp-r '+r.conf+'" data-k="'+r.k+'"><span class="num">'+r.r+'R '+(t.no||'')+'番</span><i class="num">'+Math.round(t.w||0)+'%</i><b>'+(t.nm||'')+'</b></button>';}).join('')+'</div>';}).join('')+'</div>'
    +'<div class="fp-n">数字は◎の勝率。赤い線は🔥勝負、黄色い線は⚠️回避。押すとそのレースへ飛びます。</div>';
  el.innerHTML=h;
  el.addEventListener("click",function(e){const b=e.target.closest(".fp-r"); if(b) goRace(b.dataset.k);});
}
function spark(s){
  const v=(s||[]).filter(x=>x[0]!=null); if(v.length<2) return '';
  const lo=50,hi=106,W=74,H=20,c=x=>Math.max(lo,Math.min(hi,x)), X=i=>4+i*(W-8)/(v.length-1), Y=x=>H-3-(c(x)-lo)/(hi-lo)*(H-6);
  const best=Math.max.apply(null,v.map(x=>x[0])), last=v[v.length-1][0];
  return '<span class="spk" title="'+v.map(x=>x[1]+' '+x[0]).join(' / ')+'"><svg width="'+W+'" height="'+H+'" viewBox="0 0 '+W+' '+H+'" aria-hidden="true"><polyline points="'
    +v.map((x,i)=>X(i).toFixed(1)+','+Y(x[0]).toFixed(1)).join(' ')+'"/><circle cx="'+X(v.length-1).toFixed(1)+'" cy="'+Y(last).toFixed(1)+'" r="3"/></svg>'
    +'<span class="num">直近'+last+(best>last?('・最高'+best):'・自己最高')+'</span></span>';
}
function rivHtml(a){ if(!a||!a.length) return ''; return '<div class="riv"><div class="rivh">⚔️ 因縁の対決</div>'+a.map(x=>'<div class="rivl"><b>'+x.t+'</b><span>'+x.s+'</span></div>').join('')+'</div>'; }
function tkHtml(rc){
  const t=rc.tk; if(!t||!t.n) return '<div class="reco">💰 <b>買い目</b>：'+(rc.reco||'—')+'</div>';
  const v=t.v, vh=v?'<div class="tkt vb'+(v.s?' st':'')+'"><div class="tk-k">'+v.l.replace(/^(.)/u,'$1<br>')+'</div><div class="tk-b"><b class="num">単勝 '+v.no+'番 '+v.nm+'　'+v.o.toFixed(1)+'倍</b><small class="num">'+v.n+'</small></div></div>':'';
  const x=t.t, xh=x?'<div class="tkt om"><div class="tk-k">🎁おまけ<br>三連単</div><div class="tk-b"><div class="om-l num">'+x.p.map(q=>'<span><b>'+q[0]+'</b><i>'+(q[1]>=1000?Math.round(q[1]).toLocaleString():q[1].toFixed(1))+'倍</i></span>').join('')+'</div><small>'+x.n+'</small></div></div>':'';
  if(!t.go) return vh+'<div class="tkt no"><div class="tk-k">本線<br>見送り</div><div class="tk-b"><b>'+t.w+'</b></div></div>'+xh;
  const o=t.o.length?((t.rl?'・いまのオッズ ':'・配当の目安 ')+t.o[0].toFixed(1)+(t.o[1]>t.o[0]+.05?'〜'+t.o[1].toFixed(1):'')+'倍'+(t.c?'（締切の想定 '+t.c.toFixed(1)+'倍）':'')+(t.x?'（いちばん人気の組だと元が取れない）':'')):'';
  return vh+'<div class="tkt"><div class="tk-k">本線</div><div class="tk-b"><b class="num">'+t.n+' '+t.p+'</b><small class="num">当たる見込み '+t.h+'%'+o+'</small><small>'+t.w+'</small></div></div>'+xh;
}
function wrHtml(w){ if(!w||!w.h) return ''; const one=(c,ic,nm,pa,x)=>'<div class="'+c+'"><b>'+ic+' '+nm+'</b><small>'+pa+'・◎は'+x.k+'</small><p>'+x.c+'</p>'+(x.b?'<p class="wb"><b>馬券</b> <span class="num">'+x.b+'</span><br>'+x.s+'</p>':'')+'</div>';
  return '<div class="wr2">'+one('w1','💪','伊藤ホンメ','能力党',w.h)+one('w2','🏇','単穴あけるズ','展開党',w.a)+'</div>'; }
function buildSpecial(){
  const el=document.getElementById("special"); if(!SPECIAL.length){el.remove();return;}
  el.innerHTML=SPECIAL.map(function(s){
    const all=[]; s.rows.forEach(r=>{r.r.forEach(x=>all.push(x[0])); if(r.now!=null)all.push(r.now);});
    const lo=Math.max(60,Math.min.apply(null,all)-2), hi=Math.max.apply(null,all)+2, X=v=>(Math.max(lo,Math.min(hi,v))-lo)/(hi-lo)*100;
    const tk=[70,80,90,100].filter(v=>v>lo&&v<hi);
    return '<article class="sp"><div class="sp-h"><small>特別号 '+s.rc+(s.t?(' '+s.t):'')+'</small><h2>'+s.title+'</h2></div>'
      +((s.st&&s.st.length)?('<h3>全頭ひとこと物語</h3><div class="hs">'+s.st.map(x=>'<div class="hs-r"><span class="wq kw'+x.wk+'">'+x.no+'</span><div><small>'+(x.mk?'<em>'+x.mk+'</em> ':'')+'<b>'+x.nm+'</b> '+x.a+(x.j?'・'+x.j:'')+'</small><strong>'+x.h+'</strong><p>'+x.s+'</p></div></div>').join('')+'</div><p class="fp-n">JRAの2022年以降の全レースと、各馬の近5走から拾った事実だけで組み立てています。</p>'):'')
      +'<h3>全頭の力くらべ</h3><p class="fp-n">薄い点が近6走のうち今日と同じ馬場での走り、濃い点が今の力の見積もり。90が古馬2勝クラスの勝ち馬、100がG1の勝ち馬の目安（2歳はまだ低めに出ます）。点を押すとどのレースか出ます。</p>'
      +'<div class="sp-t"><div class="sp-ax"><span></span><div>'+tk.map(v=>'<i class="num" style="left:'+X(v)+'%">'+v+'</i>').join('')+'</div><span class="num">勝率</span></div>'
      +s.rows.map(r=>'<div class="sp-r"><span><em>'+(r.mk||'')+'</em>'+r.no+' '+r.nm+'</span><div class="sp-p">'+tk.map(v=>'<u style="left:'+X(v)+'%"></u>').join('')
        +r.r.map(x=>'<button type="button" class="sp-d" style="left:'+X(x[0])+'%" data-t="'+r.nm+'　'+x[1]+'　'+x[0]+'" aria-label="'+x[1]+' '+x[0]+'"></button>').join('')
        +(r.now!=null?'<b style="left:'+X(r.now)+'%" title="今の力 '+r.now+'"></b>':'')+'</div><span class="num">'+r.w.toFixed(1)+'%</span></div>').join('')
      +'<div class="sp-tip" aria-live="polite">点を押すとここにレース名が出ます</div></div>'
      +(s.riv.length?rivHtml(s.riv):'')
      +((s.trend&&s.trend.length)?('<h3>このレースの過去</h3>'+s.trend.map(x=>'<div class="sp-s">'+x+'</div>').join('')):'')
      +(s.sc.length?('<h3>3つの筋書き</h3>'+s.sc.map(x=>'<div class="sp-s"><b>'+x.t+'</b><span>'+x.s+'</span></div>').join('')):'')
      +wrHtml(s.wr)+'</article>';
  }).join('');
  el.addEventListener("click",function(e){const d=e.target.closest(".sp-d"); if(d) d.closest(".sp-t").querySelector(".sp-tip").textContent=d.dataset.t;});
}
function build(){
  const main=document.getElementById("main");
  main.innerHTML="";
  let list=R.slice();
  list=list.filter(function(rc){
    if(filter==="all")return true;
    if(filter==="勝負")return rc.conf==="勝負";
    if(filter==="ev")return topEV(rc)>=1.5;
    return rc.v===filter;
  });
  list.sort(function(a,b){
    if(sort==="venue")return a.v===b.v ? a.r-b.r : String(a.v).localeCompare(String(b.v),"ja");
    if(sort==="time")return String(a.t).localeCompare(String(b.t)) || a.r-b.r;
    if(sort==="conf")return CONF_ORDER[a.conf]-CONF_ORDER[b.conf] || String(a.t).localeCompare(String(b.t));
    if(sort==="ev")return topEV(b)-topEV(a);
    return 0;
  });
  document.getElementById("count").textContent=list.length+" レース";
  document.getElementById("empty").style.display=list.length?"none":"block";
  for(const rc of list){
    const mw=maxWin(rc);
    const card=document.createElement("article");
    card.className="card"; card.dataset.conf=rc.conf; card.id="rc-"+rc.k;
    const rows=rc.horses.map(function(h,i){
      const place=h.p, barW=Math.max(4,Math.min(100,h.w/mw*100));
      const evHot=h.ev>=1.5, danger=isDanger(rc,h);
      const tags=(h.ume?'<span class="tag">👁うちの目 ×'+h.ume.toFixed(2)+'</span>':'')+(h.bomb?'<span class="tag d">💣穴馬</span>':'')+(h.ana?'<span class="tag">🎯D</span>':'')+(h.memo?'<span class="tag">📝メモ</span>':'')
        +(h.pf||[]).map(function(t){return '<span class="tag'+(t[1]=='w'?' d':(t[1]=='n'?' n':''))+'">'+t[0]+'</span>';}).join('');
      return '<div class="hrow '+(i>=5?'extra':'')+'">'
        +'<div class="mk">'+(h.mk||'<span style="visibility:hidden">•</span>')+'</div>'
        +'<div class="hmid"><div class="hname">'+h.nm+' '+tags+'</div>'
        +'<div class="sub"><span class="style">'+(h.st||'')+'・'+h.no+'番</span>'
        +'<span class="barwrap"><span class="bar" style="width:'+barW+'%"></span></span>'
        +'<span class="wr num">'+fmtPct(h.w)+'</span></div>'
        +'<div class="fukline num">複勝率 '+fmtPct(place)+spark(h.sp)+(danger?' <span class="dchip">⚠️危険な人気馬（'+h.dg+'）</span>':'')+'</div>'
        +(h.pm?'<div class="pmline">前走: '+h.pm+'</div>':'')+(h.bl?'<div class="pmline">'+h.bl+'</div>':'')+'<span class="mm" data-nm="'+h.nm+'" data-rc="'+rc.k+'"></span></div>'
        +'<div class="hend"><div class="odds num">'+(h.o||0).toFixed(1)+'<small>倍</small></div>'
        +'<span class="evchip num '+(evHot?'hot':'')+'">EV '+(h.ev||0).toFixed(2)+'</span></div></div>';
    }).join("");
    const memoHtml=(rc.memos||[]).map(function(m){
      return '<div class="memoblock">📝 <span class="mh">'+m.nm+'</span> <span class="mt">'+m.tag+'・'+m.dt+'</span>'+(m.tx?('<br>'+m.tx):'')+'</div>';
    }).join("");
    const g=rc.gemini;
    const gemHtml=g?('<div class="gemini"><div class="gtitle">🤖 AI思考モード '+(g.model?('('+g.model+')'):'')+'</div>'
      +((g.h&&g.h.c)?('<div class="gcard"><b>💪 能力党</b> '+g.h.c+(g.h.b?('<div class="gbet">💰 '+g.h.b+'</div>'):'')+'</div>'):'')
      +((g.a&&g.a.c)?('<div class="gcard"><b>🏇 展開党</b> '+g.a.c+(g.a.b?('<div class="gbet">🎰 '+g.a.b+'</div>'):'')+'</div>'):'')
      +'</div>'):'';
    const extra=rc.horses.length>5;
    const distLine=(rc.track||'')+(rc.dist?rc.dist+'m':'')+(rc.baba?' '+rc.baba:'');
    card.innerHTML=
      '<details class="cd" name="kb-rc"><summary class="cs"><div class="chead"><span class="venue">'+rc.v+'</span><span class="rno num">'+rc.r+'R</span>'
      +(rc.gd?('<span class="gd" style="background:'+rc.gc+'">'+rc.gd+'</span>'):'')
      +'<span class="meta">'+(rc.t?('<span class="num">'+rc.t+'</span><span class="dot"></span>'):'')+'<span>'+distLine+'</span></span>'
      +'<span class="badge '+rc.conf+'">'+(rc.conf==="勝負"?"🔥 勝負":rc.conf==="回避"?"⚠️ 回避":"🟡 通常")+'</span></div>'
      +(rc.title?('<div class="rtitle">'+rc.title+'</div>'):'')
      +'<div class="c3 num">'+rc.horses.slice(0,3).map(function(h){return '<span><em>'+(h.mk||'')+'</em>'+h.no+' '+h.nm+' <small>'+Math.round(h.w)+'%</small></span>';}).join('')
      +(rc.tk&&rc.tk.go?'<span><small>本線 '+rc.tk.n+' '+rc.tk.p+'</small></span>':'')+'</div></summary>'
      +(rc.pace?('<div class="pace">'+rc.pace+'</div>'):'')
      +'<div class="hlist">'+rows+'</div>'
      +'<div class="cfoot">'
      +(extra?('<button class="toggle" type="button">＋ 全'+rc.horses.length+'頭を表示</button>'):'')
      +fmHtml(rc)
      +((rc.reason&&rc.reason!=='—')?('<div class="reason">🧠 <b>◎の根拠</b>：'+rc.reason+'</div>'):'')
      +memoHtml
      +rsnHtml(rc)
      +rivHtml(rc.riv)
      +wrHtml(rc.wr)
      +gxHtml(rc)
      +simHtml(rc)
      +tkHtml(rc)
      +gemHtml
      +'</div></details>';
    card.firstChild.addEventListener("toggle",function(){ if(this.open&&card.getBoundingClientRect().top<0) card.scrollIntoView({block:"start"}); });
    if(extra){
      const btn=card.querySelector(".toggle");
      btn.addEventListener("click",function(){
        card.classList.toggle("open");
        btn.textContent=card.classList.contains("open")?"− 上位のみ表示":("＋ 全"+rc.horses.length+"頭を表示");
      });
    }
    main.appendChild(card);
  }
}
function gxHtml(rc){
  var g=rc.gx; if(!g) return "";
  function sec(t,arr){ if(!arr||!arr.length) return ""; return '<div class="gxs"><div class="gxt">'+t+'</div>'+arr.map(function(x){return '<div class="gxl">'+x+'</div>';}).join("")+'</div>'; }
  var hs=(g.horses||[]).map(function(h){
    return '<div class="gxh"><div class="gxhn">'+h.h+'</div>'+h.l.map(function(x){return '<div class="gxl '+(x.c||'')+'">'+x.t+'</div>';}).join("")+'</div>';
  }).join("");
  return '<details class="gx" open><summary>📖 重賞ガイド</summary>'
    +sec('🏁 展開',g.pace)
    +(hs?('<div class="gxs"><div class="gxt">🐎 AI上位5頭</div>'+hs+'</div>'):'')
    +sec('📜 このレースの過去',g.trend)
    +sec('👀 見どころ',g.look)
    +'<div class="gxn">数字（AI勝率・スピード指数・想定隊列・過去の結果）から組み立てた解説です。予想（◎・勝率）には使っていません。</div>'
    +'</details>';
}
function rsnHtml(rc){
  if(!rc.rsn||!rc.rsn.length) return "";
  return '<div class="rsnbox">'+rc.rsn.map(function(x){
    return '<div class="rsn '+(x.l||'')+'">'+x.e+' '+x.t+'</div>';
  }).join("")+'</div>';
}
function simHtml(rc){
  if(!rc.sim||!rc.sim.length) return "";
  return '<div class="simrow">'+rc.sim.map(function(b){
    return '<div class="simbet"><div class="bn">'+b.n+'</div><div class="bp">'+b.p+'%</div>'
      +'<div class="bt">'+b.pt+'点</div></div>';
  }).join("")+'</div>'
  +'<div class="simnote">◎軸・相手4頭で4000回シミュレーションした的中確率。'
  +'単勝の勝率から全着順を組み立てた推定です。</div>';
}
function fmHtml(rc){
  return rc.fm||"";
}
function wireChips(rowId,set){
  document.getElementById(rowId).addEventListener("click",function(e){
    const b=e.target.closest(".chip"); if(!b)return;
    const chips=document.querySelectorAll("#"+rowId+" .chip");
    for(const c of chips)c.setAttribute("aria-pressed","false");
    b.setAttribute("aria-pressed","true"); set(b.dataset.sort||b.dataset.filter); build();
  });
}
wireChips("sortRow",function(v){sort=v;});
wireChips("filterRow",function(v){filter=v;});
document.getElementById("themebtn").addEventListener("click",function(){
  const r=document.documentElement, cur=r.getAttribute("data-theme");
  const dark=cur?cur==="dark":matchMedia("(prefers-color-scheme:dark)").matches;
  r.setAttribute("data-theme",dark?"light":"dark");
});
buildVenueChips(); buildSummary(); buildSpecial(); build();
__SPORTS_JS__
</script>
__MEMO_HTML__
<script>__MEMO_JS__</script>"""


def _race_confidence_category(conf: str) -> str:
    """confidence_text から 勝負/回避/通常 を判定。"""
    first = (conf or '').split('\n')[0]
    if '勝負' in first or '鉄板' in (conf or ''):
        return '勝負'
    if '回避' in first:
        return '回避'
    return '通常'


def _race_reason(topics: list) -> str:
    """topics の「AIの推し理由」を1行テキストに整形。"""
    for t in (topics or []):
        if 'AIの推し理由' in t:
            return (t.replace('AIの推し理由:', '').replace('AIの推し理由', '')
                     .replace('\n', '　').replace('**', '').strip())
    return ''


def _tag_guide() -> str:
    """朝刊の「タグの見方」（中身は src/race_flags.py: GUIDE）。"""
    try:
        from src.race_flags import GUIDE
    except Exception:
        return ''
    body = ''.join(f'<h4>{ttl}</h4>' + ''.join(f'<p><b>{a}</b>{b}</p>' for a, b in rows) for _, ttl, rows in GUIDE)
    return f'<details class="tg"><summary>📖 タグの見方</summary>{body}<p>タグは取捨選択の目安で、勝率と◎には使っていません。</p></details>'


def _prev_tags(flag_str):
    try:
        from src.race_flags import tags_of
        return tags_of(flag_str)
    except Exception:
        return []


def _win5_section(win5) -> str:
    if not win5:
        return ''
    try:
        from src.win5 import win5_html
        return win5_html(win5)
    except Exception as e:
        logger.warning(f'WIN5 コーナーの描画をスキップ: {e}')
        return ''


def _card_cols(row, nk) -> dict:
    """馬柱（スポーツ紙の表示）用の列。"""
    def n(v):
        try:
            return int(float(v))
        except (TypeError, ValueError):
            return 0
    t = lambda c: str(row.get(c, '') or '').replace('nan', '')                                # noqa: E731
    from src.jra_ai import SURF
    from src.names import full
    s = SURF.get(str(row.get('芝/ダート', '')))
    runs = row.get('力の推移')
    kg = str(row.get('斤量', '') or '').replace('.0', '')
    return {'wk': n(row.get('枠番')), 'j': full(t('騎手')), 'sa': t('性齢'), 'kg': '' if kg == 'nan' else kg, 'tr': full(t('調教師')), 'nk': n(nk) if nk == nk else 0,
            'rk': n(row.get('力順')),
            'l3': [[q['f'], q['r'], {0: '芝', 1: 'ダ', 2: '障'}.get(q.get('s'), ''), q['p'] if q.get('s') == s else None]
                   for q in (runs if isinstance(runs, list) else [])[-3:]]}


def _esc_tree(x):
    """dict/list の中の文字列を HTML エスケープ（JS が innerHTML に入れるため）。"""
    import html as _h
    if isinstance(x, str):
        return _h.escape(x, quote=False)
    if isinstance(x, list):
        return [_esc_tree(v) for v in x]
    if isinstance(x, dict):
        return {k: _esc_tree(v) for k, v in x.items()}
    return x


def _ticket_card(df) -> dict:
    """カード用の馬券の束（src/tickets.py: from_df の結果。無ければ空＝従来の買い目の文を出す）。"""
    t = df.attrs.get('馬券') if hasattr(df, 'attrs') else None
    if not t:
        return {}
    from src.tickets import pts_text
    return {'go': 1 if t['go'] else 0, 's': t['shape'], 'n': t['kind'], 'p': pts_text(t['kind'], t['pts']) if t['go'] else str(t['pts'][0][0]),
            'h': round(t['hit'] * 100), 'w': t['why'], 'o': t.get('pay') or [], 'x': 1 if t.get('thin') else 0, 'rl': 1 if t.get('real') else 0, 'c': round(t['close'], 1) if t.get('close') else 0, 'e': round(t.get('ev') or 0, 3), 'v': _value_card(t.get('val')), 't': _tri_card(t.get('tri'))}


def _tri_card(x):
    """おまけの三連単（src/tickets.py: tri_pick）。"""
    from src.tickets import tri_note
    return {'p': [['→'.join(map(str, q)), round(o, 1)] for q, o in zip(x['pts'], x['o'])], 'n': tri_note(x)} if x else None


def _value_card(v):
    """一発（src/tickets.py: value_bet）。"""
    from src.tickets import label, value_note
    return _esc_tree({'s': 1 if v['star'] else 0, 'l': label(v), 'no': v['no'], 'nm': v['nm'], 'o': round(v['o'], 1), 'n': value_note(v), 'e': round(v['ev'], 2),
                      'c': max(2, int(round(1 / v['hit'])))}) if v else None


def generate_pdf_report(results_list, ev_threshold=1.5, all_memos: dict = None, win5: dict = None,
                        edition: str = 'morning', extra: dict = None):
    """
    朝刊予想をスマホ最適・オフライン自己完結HTML（bytes）で返す。
    - 外部通信ゼロ（インラインCSS/JS）→ ダウンロードすればオフラインで閲覧可
    - 並べ替え（競馬場/発走時刻/信頼度/最高EV）・絞り込み（勝負/EV/競馬場）をJSで実行
    - 各カード: ◎〇▲…をAI勝率バー付き表示・全頭折りたたみ・買い目/根拠/馬券メモ/危険人気馬
    - 「スポーツ紙」と「いつもの」の2つの見た目を切り替えられる（src/sports_view.py）
    - edition='evening' は夕刊。extra は馬場診断・答え合わせ・朝からの変化（src/evening.py: build）
    ※ 複勝率は inference 側でキャリブレーション済み（勝率<複勝率を保証）の値をそのまま使用。
    """
    if all_memos is None:
        all_memos = {}
    try:
        from src.paper import runs_same as _runs_same
        from src.paper import ninki as _ninki
        races_data, special = [], []
        for r in results_list:
            df = r.get('df')
            if df is None or getattr(df, 'empty', True):
                continue
            has_ana = '穴馬マーク' in df.columns
            horses, memos = [], []
            try:
                from src.insights import danger_reasons
                _dgr = danger_reasons(df)
            except Exception:
                _dgr = [''] * len(df)
            try:
                _nk = _ninki(df).tolist()
            except Exception:
                _nk = [None] * len(df)
            for _hi, (_, row) in enumerate(df.iterrows()):
                name = str(row.get('馬名', ''))
                has_memo = name in all_memos
                try:
                    no = int(float(row.get('馬番', 0) or 0))
                except Exception:
                    no = 0
                horses.append({
                    'mk': str(row.get('印', '') or ''),
                    'no': no,
                    'nm': name,
                    'st': str(row.get('脚質カテゴリ', '') or '').replace('nan', ''),
                    'o':  round(float(row.get('単勝オッズ', 0) or 0), 1),
                    'w':  round(float(row.get('勝率(AI予測)', 0) or 0) * 100, 1),
                    'p':  round(float(row.get('複勝率(AI予測)', 0) or 0) * 100, 1),
                    'ev': round(float(row.get('期待値', 0) or 0), 2),
                    'fev': round(float(row.get('複勝期待値', 0) or 0), 2),
                    'ana': 1 if (has_ana and str(row.get('穴馬マーク', '')) == '🎯') else 0,
                    'bomb': 1 if str(row.get('穴馬', '') or '') == '💣' else 0,
                    # 👁うちの目（src/ume.py・表示専用）: 市場の勝率を見直した倍率。印が無い馬は 0
                    'ume': (round(float(row.get('うちの目倍率') or 0), 2)
                            if str(row.get('うちの目', '') or '') == '👁' else 0),
                    'memo': 1 if has_memo else 0,
                    # 前走で何があったか（表示専用・src/race_flags.py）
                    'pf': [list(t) for t in _prev_tags(row.get('前走フラグ', ''))],
                    'pm': str(row.get('前走メモ', '') or ''), 'bl': str(row.get('血統メモ', '') or '').replace('nan', ''),
                    # 成長グラフ: 直近6走の力の数字（src/jra_ai.py: recent_runs）
                    'sp': [[q['p'], f"{q['d']} {q['r']} {q['f']}着"] for q in _runs_same(row)
                           if q.get('p') is not None],
                    # 危険な人気馬の理由（src/insights.py: danger_reasons・2026-12-19 改定）
                    'dg': _dgr[_hi] if _hi < len(_dgr) else '',
                    **_card_cols(row, _nk[_hi]),
                })
                if has_memo:
                    latest = sorted(all_memos[name], key=lambda x: x.get('日付', ''), reverse=True)[0]
                    memos.append({'nm': name, 'tag': latest.get('タグ', ''),
                                  'dt': latest.get('日付', ''), 'tx': latest.get('メモ', '') or ''})
            # 買い目（AIの推し理由以降は除去）
            reco_raw = r.get('reco', '') or ''
            if 'AIの推し理由' in reco_raw:
                reco_raw = reco_raw[:reco_raw.index('AIの推し理由')].strip()
            reco = reco_raw.replace('**', '').replace('\n', ' ').strip()
            # 距離を整数文字列に
            try:
                dist_s = str(int(float(r.get('dist', 0))))
            except Exception:
                dist_s = str(r.get('dist', '') or '')
            gh, ga = r.get('gemini_honmei'), r.get('gemini_ana')
            gem = None
            if gh or ga:
                gem = {'model': r.get('gemini_model', ''),
                       'h': {'c': (gh or {}).get('comment', ''), 'b': (gh or {}).get('bet', '')},
                       'a': {'c': (ga or {}).get('comment', ''), 'b': (ga or {}).get('bet', '')}}
            # ── 隊列予想図（静止画・表示専用）v2026-12-21ab ──────────────
            # 旧: 競馬中継風のアニメーション（毎回 AI勝率から着順を抽選）。新聞の展開予想図に替えた。
            fm = ''
            if '想定位置率' in df.columns:
                try:
                    from src.formation_view import formation_rows_from_df, build_formation_html, pace_label
                    fm = build_formation_html(formation_rows_from_df(df), ai_pos='AIの版' in df.columns and df['AIの版'].iloc[0] == '新' and '障' not in str(df['芝/ダート'].iloc[0]), pace=pace_label(r.get('pace', '') or ''),
                                              track=r.get('track', '') or '')
                except Exception as _fe:
                    logger.warning(f'隊列予想図の生成をスキップ: {_fe}')

            # ── 券種別の的中確率・◎の根拠・注意フラグ（2026-09-26）──────
            sim_bets, reasons, grade = [], [], ['', '']
            try:
                from src.race_sim import simulate_race
                _sm = simulate_race(df, n_sims=4000, seed=42)
                if _sm.get('bets'):
                    sim_bets = [{'n': k, 'p': round(v['prob'] * 100, 1), 'pt': v['points']}
                                for k, v in _sm['bets'].items()]
            except Exception as _se:
                logger.warning(f'券種確率の算出をスキップ: {_se}')
            try:
                from src.insights import race_reasons, race_grade_label
                _tr = str(df['芝/ダート'].iloc[0]) if '芝/ダート' in df.columns else ''
                _di = float(df['距離'].iloc[0]) if '距離' in df.columns else None
                reasons = [{'e': e, 't': t, 'l': l} for e, t, l in
                           race_reasons(df, r.get('pace', '') or '', r.get('place', ''), _tr, _di)]
                grade = list(race_grade_label(r.get('title', '')))
            except Exception as _ie:
                logger.warning(f'根拠の生成をスキップ: {_ie}')

            # ── 重賞ガイド（G1〜G3 のみ・表示専用・src/grade_notes.py）2026-12-19 ──
            gx = None
            try:
                from src.grade_notes import build_grade_notes
                gx = _esc_tree(build_grade_notes(df, r))
            except Exception as _ge:
                logger.warning(f'重賞ガイドの生成をスキップ: {_ge}')

            # ── 読み物（表示専用・src/paper.py）2026-12-22 ──
            riv, wr = [], None
            try:
                from src import paper
                _main = paper.main_race(r)
                riv = _esc_tree(paper.rivals_lines(df, 3 if _main else 2))
                if _main and not gem:
                    wr = _esc_tree(paper.two_writers(df, r))
                sp = paper.special_issue(df, r)
                if sp:
                    sp['trend'] = list((gx or {}).get('trend') or [])
                    _tr = sp.pop('trend')
                    special.append(dict(_esc_tree(sp), trend=_tr))   # trend は gx の時点でエスケープ済み
                    riv = []                    # 対戦表は特別号だけ。記者2人はカードにも出す（v2026-12-23c・カードで見つからないと言われた）
            except Exception as _pe:
                logger.warning(f'読み物の生成をスキップ: {_pe}')

            races_data.append({
                'k': f"{len(races_data)}", 'riv': riv, 'wr': wr,
                'gx': gx,
                'v': r.get('place', ''), 'r': r.get('num', ''),
                't': r.get('time', '') or '', 'title': r.get('title', '') or '',
                'track': r.get('track', '') or '', 'dist': dist_s, 'baba': _baba_of(r),
                'conf': _race_confidence_category(r.get('confidence', '')),
                'pace': (r.get('pace', '') or '').replace('**', ''),
                'reason': _race_reason(r.get('topics', [])),
                'reco': reco, 'tk': _ticket_card(df), 'horses': horses, 'memos': memos, 'gemini': gem,
                'fm': fm, 'sim': sim_bets, 'rsn': reasons,
                'gd': grade[0], 'gc': grade[1],
            })

        date_str = results_list[0].get('date', '') if results_list else ''
        try:
            from src.formation_view import FORMATION_CSS as _FM_ASSETS
        except Exception:
            _FM_ASSETS = ''
        front = {}
        try:
            from src.paper import front_page
            front = _esc_tree(front_page(results_list))
        except Exception as _fe:
            logger.warning(f'一面の生成をスキップ: {_fe}')
        story = {}
        try:
            from src.story import day_stories
            story = _esc_tree(day_stories(results_list, date_str, edition))
        except Exception as _se:
            logger.warning(f'きょうの物語をスキップ: {type(_se).__name__}: {_se}')
        from src.sports_view import PAGES_CSS, SPORTS_CSS, SPORTS_JS
        from src.memo_ui import MEMO_CSS, MEMO_HTML, MEMO_JS
        eve = {k: v for k, v in (extra or {}).items() if k in ('tracks', 'score', 'moves', 'cush')}
        html = (_MORNING_TEMPLATE
                .replace('__SPORTS_CSS__', PAGES_CSS + SPORTS_CSS + MEMO_CSS).replace('__MEMO_HTML__', MEMO_HTML).replace('__MEMO_JS__', MEMO_JS).replace('__SPORTS_JS__', SPORTS_JS)
                .replace('__EVE__', json.dumps(_esc_tree(eve), ensure_ascii=False))
                .replace('__EDITION_JA__', '夕刊' if edition == 'evening' else '朝刊').replace('__EDITION__', edition)
                .replace('__FRONT__', json.dumps(front, ensure_ascii=False))
                .replace('__SPECIAL__', json.dumps(special, ensure_ascii=False)).replace('__STORY__', json.dumps(story, ensure_ascii=False))
                .replace('__FORMATION_ASSETS__', _FM_ASSETS)
                .replace('__WIN5__', _win5_section(win5)).replace('__TAGS__', _tag_guide())
                .replace('__DATA__', json.dumps(races_data, ensure_ascii=False))
                .replace('__DATE__', str(date_str)))
        return html.encode('utf-8')
    except Exception as e:
        logger.warning(f'generate_pdf_report error: {e}')
        return None


def generate_txt_report(results_list, ev_threshold=1.5, all_memos: dict = None):
    """noteに貼りやすい・読みやすいプレーンテキスト形式のレポートを生成"""
    if all_memos is None:
        all_memos = {}
    out = []
    ev_summary = []

    date_str = results_list[0].get("date", "") if results_list else ""
    out.append(f"🏇 keiba-ebye AI予想レポート  {date_str}")
    out.append("keiba-ebye（ebi × AI × Eye）によるAI競馬予想")
    out.append("")

    for r in results_list:
        place = r.get("place", "")
        num   = r.get("num", "")
        track = r.get("track", "")
        dist  = r.get("dist", "")
        conf  = r.get("confidence", "")
        pace  = r.get("pace", "")

        out.append("=" * 44)
        _bb = _baba_of(r)
        out.append(f"■ {place} {num}R  {track}{dist}m" + (f" {_bb}" if _bb else ""))
        if conf: out.append(conf)
        out.append("=" * 44)

        if pace:
            out.append(f"[展開予想] {pace}")
            out.append("")

        # 予想表（固定幅テキスト）
        has_ana = ('穴馬マーク' in r["df"].columns) or ('穴馬' in r["df"].columns)
        if has_ana:
            out.append(f"{'印':<3} {'穴':<2} {'馬番':>3} {'馬名':<12} {'脚質':<5} {'オッズ':>7} {'勝率':>6} {'複勝率':>7} {'EV':>5} {'複EV':>5}")
            out.append("-" * 67)
        else:
            out.append(f"{'印':<3} {'馬番':>3} {'馬名':<12} {'脚質':<5} {'オッズ':>7} {'勝率':>6} {'複勝率':>7} {'EV':>5} {'複EV':>5}")
            out.append("-" * 63)
        for rank, row in r["df"].iterrows():
            try:
                imp  = str(row["印"] or "").ljust(2)
                num_ = int(row["馬番"])
                name = str(row["馬名"])[:10]
                stle = str(row.get("脚質カテゴリ", ""))[:4]
                odds = float(row["単勝オッズ"])
                wp   = row["勝率(AI予測)"] * 100
                fp   = row["複勝率(AI予測)"] * 100
                ev   = float(row.get("期待値", 0) or 0)
                fev  = float(row.get("複勝期待値", 0) or 0)
                ev_str = f"{ev:4.2f}"
                fev_str = f"{fev:4.2f}"
                mark = " ★" if ev >= ev_threshold else ""
                if str(row.get("うちの目", "") or "") == "👁":
                    mark += " 👁"
                if has_ana:
                    ana = (str(row.get("穴馬", "") or "").replace("nan", "")
                           + str(row.get("穴馬マーク", "") or "").replace("nan", ""))
                    out.append(f"{imp:<3} {ana:<2} {num_:>3} {name:<12} {stle:<5} {odds:>6.1f}倍 {wp:>5.1f}% {fp:>6.1f}% {ev_str} {fev_str}{mark}")
                else:
                    out.append(f"{imp:<3} {num_:>3} {name:<12} {stle:<5} {odds:>6.1f}倍 {wp:>5.1f}% {fp:>6.1f}% {ev_str} {fev_str}{mark}")
                if rank < 5 and ev >= ev_threshold:
                    ev_summary.append({"レース": f"{place}{num}R", "印": row["印"],
                                       "馬番": num_, "馬名": row["馬名"],
                                       "EV": ev, "勝率": f"{wp:.1f}%", "オッズ": odds})
            except Exception as _e:
                logger.debug(f'generate_txt_report行処理スキップ: {_e}')
        sep = "-" * (60 if has_ana else 56)
        out.append(sep)
        out.append("★ = 期待値" + str(ev_threshold) + "以上の注目馬" + ("  💣 = 穴馬(6番人気以下×AI上位5頭)  🎯 = モデルD" if has_ana else ""))
        if "うちの目" in r["df"].columns and (r["df"]["うちの目"] == "👁").any():
            out.append("👁 = うちの目（単勝1〜5倍で市場の勝率をAIが1.15倍以上に見直した馬・朝のオッズで判定）")
        out.append("")

        # AIアナリスト（Gemini）コメント
        _gh = r.get('gemini_honmei', {})
        _ga = r.get('gemini_ana', {})
        if _gh or _ga:
            out.append(f"[🤖 AI思考モード ({r.get('gemini_model','')})]")
            if _gh.get('comment'):
                out.append(f"  💪 伊藤ホンメ（能力党）:")
                out.append(f"    {_gh['comment']}")
            if _gh.get('bet'):
                out.append(f"    💰 買い目: {_gh['bet']}")
            out.append("")
            if _ga.get('comment'):
                out.append(f"  🏇 単穴あけるズ（展開党）:")
                out.append(f"    {_ga['comment']}")
            if _ga.get('bet'):
                out.append(f"    🎰 買い目: {_ga['bet']}")
            out.append("")

        # 注目トピック
        if r.get("topics"):
            out.append("[注目トピック]")
            for t in r["topics"]:
                clean_t = t.replace("**", "")
                out.append(f"  {clean_t}")
            out.append("")

        # 推奨買い目
        reco_raw = r.get("reco", "")
        if "AIの推し理由" in reco_raw:
            reco_raw = reco_raw[:reco_raw.index("AIの推し理由")].strip()
        if reco_raw:
            out.append("[推奨買い目]")
            out.append(f"  {reco_raw.strip()}")
            out.append("")

        # 馬券メモ
        memo_lines = []
        for _, row in r["df"].iterrows():
            name = str(row.get("馬名", ""))
            if name in all_memos:
                imp = str(row.get("印", "")).strip()
                latest = sorted(all_memos[name], key=lambda x: x.get("日付", ""), reverse=True)[0]
                tag    = latest.get("タグ", "")
                date_  = latest.get("日付", "")
                memo_t = latest.get("メモ", "")
                memo_lines.append(
                    f"  📝 {name}（{imp or '印なし'}）: {tag} {date_}"
                    + (f" — {memo_t}" if memo_t else "")
                )
        if memo_lines:
            out.append("[馬券メモあり]")
            out.extend(memo_lines)
            out.append("")

    # 横断EV注目馬まとめ
    if ev_summary:
        out.append("")
        out.append("=" * 44)
        out.append(f"💰 本日の注目馬（期待値{ev_threshold}以上・印あり）")
        out.append("=" * 44)
        for row in sorted(ev_summary, key=lambda x: x["EV"], reverse=True):
            out.append(f"  {row['印']} {row['レース']} {row['馬番']}番 {row['馬名']}"
                       f"  EV:{row['EV']:.2f}  オッズ:{row['オッズ']}倍  勝率:{row['勝率']}")
        out.append("")

    out.append("=" * 44)
    out.append("keiba-ebye / 予想はAI参考情報です。馬券は自己責任でお願いします。")
    return "\n".join(out)
