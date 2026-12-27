"""朝刊・夕刊の「スポーツ紙」表示（v2026-12-22d〜・表示専用）。src/reports.py のページに差し込む CSS と JS。

- 「いつもの」表示と切り替えられる（選んだ方をブラウザが覚える）。データは同じ races_data（JS の R）を使い、予想は作らない。
- 下のタブで4ページ（v2026-12-23g・2つの見た目で共通。出す場所は data-pg で決まる）: 一面＝大見出し・（夕刊は答え合わせと朝からの変化）・全レースの印・番付・割れた馬 ／
  レース＝1つずつの馬柱（縦書き・右が1番。馬を押すとその馬の一口メモ） ／ 買い目＝狙い撃ち・本線・穴・危険な人気馬・WIN5 ／ 読み物＝特別号・馬場・騎手と厩舎。
- 馬柱の印は4段: AI（勝率の順）・力（レーティングの順）・近走（直近の走り）・最高（近6走でいちばんの走り）。すべて数字の順位。
- 見出しは数字の条件で選ぶ。実在の新聞の題字や体裁は使わない。画像・外部通信なし。
"""

SPORTS_CSS = """
<style>
.seg{display:flex;margin-left:auto;border:1.5px solid var(--ink);border-radius:8px;overflow:hidden}
.seg button{border:0;background:none;color:var(--ink);font:inherit;font-size:12.5px;font-weight:800;padding:7px 10px;cursor:pointer;min-height:34px}
.seg button[aria-pressed="true"]{background:var(--ink);color:var(--card)}
.brand .themebtn{margin-left:0;min-height:34px;font-size:17px;line-height:1}
body[data-view="sports"] .brand h1{font-size:15px}body[data-view="sports"] .brand .date,body[data-view="sports"] .brand h1 .ed{display:none}
body[data-view="sports"] .std{display:none!important}
body:not([data-view="sports"]) .spo{display:none!important}
body[data-view="sports"]{--bg:#fff;--card:#fff;--ink:#111;--muted:#555;--line:#111;--line2:#d8d8d8;--accent:#d7000f;--accent-soft:#fff3b0;--shadow:none;
  --yel:#ffe100;--red:#e0001b;--blu:#0b3b9e;--onred:#fff;--fade:#f3f3f1}
:root[data-theme="dark"] body[data-view="sports"]{--bg:#141414;--card:#141414;--ink:#f4f2ec;--muted:#b3b0a8;--line:#f4f2ec;--line2:#3a3a3a;--accent:#ff5a4d;--accent-soft:#3a3305;
  --yel:#ffd90a;--red:#e0001b;--blu:#2b62d6;--fade:#212121}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]) body[data-view="sports"]{--bg:#141414;--card:#141414;--ink:#f4f2ec;--muted:#b3b0a8;--line:#f4f2ec;--line2:#3a3a3a;--accent:#ff5a4d;--accent-soft:#3a3305;
  --yel:#ffd90a;--red:#e0001b;--blu:#2b62d6;--fade:#212121}}
body[data-view="sports"] .wrap{max-width:900px}
body[data-view="sports"] header.top{border-bottom:3px solid var(--ink);box-shadow:none}
body[data-view="sports"] .sp{border-radius:0;border:2px solid var(--ink)}
.t1{margin:10px -12px 0;position:relative;overflow:hidden;background:var(--red);color:#fff}
.t1-mast{display:flex;align-items:center;gap:10px;background:#111;color:#fff;padding:6px 14px}
.t1-mast b{font-size:25px;font-weight:900;font-style:italic;letter-spacing:-.02em;color:#ffe100;line-height:1.1}
.t1-mast span{font-size:12px;font-weight:700;line-height:1.35}
.t1-mast i{margin-left:auto;font-style:normal;font-weight:900;font-size:19px;background:var(--red);padding:3px 11px}
.t1-pic{position:relative;height:clamp(390px,104vw,500px);background:#ffe100}
.t1-pic svg.ray{position:absolute;inset:0;width:100%;height:100%}
.t1-v{position:absolute;right:12px;top:16px;bottom:62px;display:flex;flex-direction:column;align-items:center;font-weight:900;line-height:1;color:#fff;
  -webkit-text-stroke:7px #111;paint-order:stroke fill;white-space:nowrap;z-index:2}
.vv i{font-style:normal;display:block;height:1em;width:1em;line-height:1;text-align:center;flex:0 0 auto}.vv i.b{transform:rotate(90deg) scaleY(-1)}.vv i.k{transform:translate(.13em,-.13em)}.vv i.d{transform:translate(.3em,-.3em)}
.t1-k{position:absolute;left:14px;top:16px;z-index:2;width:min(56%,330px);font-size:clamp(27px,7.6vw,46px);font-weight:900;line-height:1.12;color:#ffe100;-webkit-text-stroke:6px #111;paint-order:stroke fill;overflow-wrap:anywhere}
.t1-z{position:absolute;left:10px;bottom:56px;width:min(50%,250px);z-index:1}
.t1-b{position:absolute;left:0;right:0;bottom:0;background:#111;color:#fff;padding:9px 14px;font-size:17px;font-weight:900;z-index:3;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;height:46px;line-height:28px}
.t1-n{display:grid;grid-template-columns:1fr 1fr;background:var(--red)}
.t1-n div{padding:6px 14px 9px;font-size:13.5px;font-weight:800}.t1-n div+div{border-left:2px solid #fff}
.t1-n b{font-size:50px;line-height:1;font-weight:900;letter-spacing:-.04em;margin-right:2px}
.t1-t{background:var(--card);color:var(--ink);padding:12px 14px 2px;font-size:15px;line-height:1.75}
.sh{font-size:23px;font-weight:900;line-height:1.2;margin:28px 0 10px;padding:5px 0 5px;border-top:6px solid var(--ink);border-bottom:1.5px solid var(--ink);display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}
.sh small{font-size:12.5px;font-weight:600;color:var(--muted)}
.s2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:14px;margin-top:16px}
.bx{border:2px solid var(--ink);padding:0 0 10px;min-width:0}.bx h3{margin:0 0 8px;background:var(--ink);color:var(--card);font-size:18px;font-weight:900;padding:5px 11px}
.bx.y{background:var(--yel);color:#111;border-color:#111}.bx.y h3{background:#111;color:#ffe100}.bx.y .bz small{color:#444}.bx.y .bz em{color:#b8000d}.bx.y .bz{border-color:rgba(0,0,0,.25)}.bx.r h3{background:var(--red);color:#fff}.bx.b h3{background:var(--blu);color:#fff}
.bx p{margin:6px 11px 0;font-size:13.5px;line-height:1.6}
.vs2{display:flex;align-items:flex-end;gap:14px;padding:0 11px}.vs2 b{font-size:46px;font-weight:900;line-height:1;letter-spacing:-.04em}.vs2 span{font-size:13px;font-weight:800;display:block}
.bz{display:grid;grid-template-columns:44px minmax(0,1fr) auto;gap:8px;align-items:center;width:100%;border:0;border-bottom:1px solid var(--line2);background:none;color:inherit;font:inherit;text-align:left;padding:7px 11px;cursor:pointer;min-height:44px}
.bz em{font-style:normal;font-weight:900;font-size:14px;color:var(--accent)}.bz b{font-weight:900;font-size:17px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;display:block}
.bz small{font-size:12px;color:var(--muted);display:block}.bz i{font-style:normal;font-weight:900;font-size:22px}.bz:first-of-type b{font-size:22px;white-space:normal;line-height:1.2}
.bz.s b,.bz.s:first-of-type b{font-size:16px}.bz.s i{font-size:17px}
.it{width:100%;border-collapse:collapse;font-size:14px}.it th{background:var(--ink);color:var(--card);font-size:13px;padding:5px 2px}.it td{border:1px solid var(--line2);padding:0;text-align:center}
.it td:first-child{font-weight:900;width:34px}.it button{width:100%;border:0;background:none;color:var(--ink);font:inherit;padding:5px 1px;cursor:pointer;min-height:44px;line-height:1.15}
.it .fire{background:var(--accent-soft)}.it .nk{display:flex;justify-content:center;gap:2px}.it small{font-size:11px;color:var(--muted);display:block;margin-top:2px}.it .off{color:var(--muted)}
.wq{display:inline-flex;width:23px;height:21px;align-items:center;justify-content:center;font-weight:900;font-size:13.5px;border:1px solid #777;font-variant-numeric:tabular-nums}
.kw1{background:#fff;color:#111}.kw2{background:#111;color:#fff}.kw3{background:#e0001b;color:#fff}.kw4{background:#1457c8;color:#fff}.kw5{background:#ffe100;color:#111}.kw6{background:#118442;color:#fff}.kw7{background:#f08300;color:#111}.kw8{background:#f59ab8;color:#111}
.st-w{margin-top:4px}.st-w>h3{font-size:14px;font-weight:900;margin:26px 0 0;padding-bottom:4px;border-bottom:2px solid var(--ink);color:var(--ink)}
.st{padding:14px 0 12px;border-bottom:1px solid var(--line2)}.st h4,.st-t h4{margin:0;font-size:19px;font-weight:900;line-height:1.4;text-wrap:pretty}.st p,.st-t p{margin:5px 0 0;font-size:15px;line-height:1.75;text-wrap:pretty}
.st-l h4{font-size:26px;line-height:1.3}
.st-rc{display:inline-flex;align-items:center;min-height:36px;margin-top:2px;padding:0;border:0;background:none;color:var(--accent);font:inherit;font-size:14px;font-weight:800;cursor:pointer}
.st-t{margin-top:18px;border:2px solid var(--ink);padding:0 12px 10px}.st-t>h3{margin:0 -12px 9px;background:var(--ink);color:var(--card);font-size:18px;font-weight:900;padding:5px 11px}.st-t h4{font-size:21px;line-height:1.35}
.st-t ul{margin:4px 0 0;padding:9px 0 0;border-top:1px solid var(--line2);list-style:none}.st-t li{font-size:14.5px;font-weight:700;line-height:1.5;padding:3px 0}
.st-m{display:block;width:100%;min-height:44px;margin-top:8px;border:1.5px solid var(--ink);background:none;color:var(--ink);font:inherit;font-size:14.5px;font-weight:800;cursor:pointer}
.hs-r{display:grid;grid-template-columns:auto minmax(0,1fr);gap:10px;padding:11px 0;border-top:1px solid var(--line2)}.hs-r small{display:block;font-size:12.5px;color:var(--muted)}.hs-r small b{color:var(--ink);font-size:14.5px}.hs-r em{font-style:normal;font-weight:900;color:var(--accent)}
.hs-r strong{display:block;font-size:17.5px;font-weight:900;line-height:1.4;margin-top:1px}.hs-r p{margin:2px 0 0;font-size:14px;line-height:1.7;text-wrap:pretty}
.rc{margin:20px 0 34px;scroll-margin-top:118px}
.rch{display:flex;align-items:stretch;background:var(--ink);color:var(--card)}
.rch .rn{background:var(--red);color:#fff;font-size:27px;font-weight:900;padding:6px 11px;display:flex;align-items:center;letter-spacing:-.04em}
.rch .ti{padding:7px 11px;min-width:0;flex:1}.rch .ti b{display:block;font-size:18px;font-weight:900;line-height:1.25}.rch .ti span{font-size:12.5px;font-weight:600}
.han{flex:0 0 auto;align-self:center;margin-right:9px;width:46px;height:46px;border-radius:50%;border:3px solid #ff5a4d;color:#ff5a4d;font-weight:900;font-size:15px;display:flex;align-items:center;justify-content:center;transform:rotate(-12deg);line-height:1}
body .han{background:#fff;color:#d7000f;border-color:#d7000f}body .han.回避{color:#0b3b9e;border-color:#0b3b9e}
.hd2{font-size:21px;font-weight:900;line-height:1.3;margin:10px 0 8px}
.bk{overflow-x:auto;direction:rtl;border:2px solid var(--ink);-webkit-overflow-scrolling:touch}
.bkr{display:flex;flex-direction:row;width:max-content;min-width:100%}
.hc,.hl{direction:ltr;width:39px;flex:1 0 39px;border-left:1px solid var(--line2);display:grid;grid-template-rows:26px repeat(4,22px) 136px 22px 66px 36px 30px repeat(3,39px);text-align:center;font-size:12px;padding:0;background:none;color:var(--ink);border-width:0 0 0 1px;font-family:inherit;cursor:pointer}
.hl{position:sticky;right:0;flex:0 0 33px;width:33px;background:var(--fade);z-index:2;font-weight:800;font-size:11.5px;border-left:2px solid var(--ink);cursor:default}
.hc>*,.hl>*{border-bottom:1px solid var(--line2);display:flex;align-items:center;justify-content:center;min-width:0;overflow:hidden}
.hc.on{background:var(--accent-soft)}.hc .wn{font-size:16px;font-weight:900}.hc .m1{font-size:18px;font-weight:900;color:var(--accent)}.hc .m2{font-size:14px;font-weight:700}
.hc .vn{flex-direction:column;font-size:17px;font-weight:900;justify-content:flex-start;padding-top:5px}.hc .vn.l{font-size:14.2px}
.hc .vj{flex-direction:column;font-size:14px;font-weight:600;justify-content:flex-start;padding-top:4px}.hc .vj.l{font-size:11.5px}.hc .vj.x{font-size:9px}
.hc .od{flex-direction:column;line-height:1.15;font-weight:800;font-size:12.5px;font-variant-numeric:tabular-nums}.hc .od small{font-size:10.5px;font-weight:600;color:var(--muted)}
.hc .pw{font-weight:900;font-size:13.5px;font-variant-numeric:tabular-nums}.hc .pw.t{color:#fff;background:var(--red)}
.hc .rn3{flex-direction:column;line-height:1.1}.rn3 b{font-size:17px;font-weight:900}.rn3 b.g1{color:var(--accent)}.rn3 small{font-size:10.5px;color:var(--muted);font-variant-numeric:tabular-nums}
.hk{border:2px solid var(--ink);border-top:0;padding:9px 11px;font-size:13.5px;line-height:1.6;background:var(--fade)}
.hk b.n{font-size:18px;font-weight:900;margin-right:6px}.hk .tag{font-size:11.5px;margin-right:4px;border-radius:0}.hk div{margin-top:2px}
.rx{margin-top:10px;font-size:14px;line-height:1.7}.rx b.c{color:var(--accent)}
.rx details{border-top:1px solid var(--line2);margin-top:8px}.rx summary{font-weight:900;cursor:pointer;padding:11px 0;font-size:14px}
body[data-view="sports"] .fm,body[data-view="sports"] .gx,body[data-view="sports"] .wr2>div,body[data-view="sports"] .tkt{border-radius:0}body[data-view="sports"] .tk-k{color:#fff}body[data-view="sports"] .tkt{margin:7px 0}
.ev{margin-top:12px}.ev .trk{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,165px),1fr));gap:9px}
.tk{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:9px 10px;min-width:0}.tk details{margin-top:6px;font-size:12.5px;color:var(--muted)}.tk summary{cursor:pointer;padding:4px 0}
body[data-view="sports"] .tk{border:2px solid var(--ink);border-radius:0}
.tk h4{margin:0 0 7px;font-size:16px;font-weight:900;display:flex;gap:8px;align-items:baseline;flex-wrap:wrap}.tk h4 small{font-size:12px;color:var(--muted);font-weight:600}
.gg{display:grid;grid-template-columns:14px minmax(0,1fr) 14px;gap:6px;align-items:center;font-size:13px;font-weight:700;margin-top:5px}.gg>span:last-child{text-align:right}
.gg div{position:relative;height:14px;background:var(--line2);border-radius:7px}.gg div:before{content:"";position:absolute;left:50%;top:-2px;bottom:-2px;width:1.5px;background:var(--muted)}
.gg i{position:absolute;top:1px;width:12px;height:12px;margin-left:-6px;border-radius:50%;background:var(--accent)}
.tk p{margin:8px 0 0;font-size:13.5px;line-height:1.55}.tk p.w{color:var(--muted);font-size:12.5px}
.et{width:100%;border-collapse:collapse;font-size:13.5px}.et td{padding:7px 4px;border-bottom:1px solid var(--line2);vertical-align:top}.et td:first-child{white-space:nowrap;font-weight:700}.et td:last-child{text-align:right;white-space:nowrap}
.et .h{color:var(--fire);font-weight:900}body[data-view="sports"] .et .h{color:var(--accent)}
.ed2 summary{cursor:pointer;font-weight:800;padding:9px 0;font-size:14px}
.evh{font-size:15px;font-weight:800;margin:18px 0 8px}body[data-view="sports"] .evh{font-size:23px;font-weight:900;border-top:6px solid var(--ink);border-bottom:1.5px solid var(--ink);padding:5px 0;margin-top:26px}
.evs{display:flex;gap:18px;flex-wrap:wrap;margin-bottom:6px;font-size:13px}.evs b{font-size:26px;font-weight:900;margin-right:3px}
.mv{border-left:4px solid var(--accent);padding:3px 0 3px 10px;margin:9px 0;font-size:14px;line-height:1.55}.mv b{font-weight:800}.mv small{display:block;color:var(--muted);font-size:12.5px}
@media (min-width:640px){.ev .trk{grid-template-columns:repeat(3,minmax(0,1fr))}.t1-pic{height:440px}.t1-v{right:26px}}
</style>
"""

# 朝刊・夕刊だけの部品（v2026-12-23g）: 下のタブ・レースの切り替え・読み物の見出し
PAGES_CSS = """
<style>
body{--red:#7a1f3d;--blu:#2b4a7a;--yel:#ffe100;--fade:var(--line2);padding-bottom:calc(84px + env(safe-area-inset-bottom,0px))}
header.top{position:static;box-shadow:none}
body[data-page="front"] [data-pg]:not([data-pg="front"]),body[data-page="race"] [data-pg]:not([data-pg="race"]),
body[data-page="bets"] [data-pg]:not([data-pg="bets"]),body[data-page="read"] [data-pg]:not([data-pg="read"]){display:none!important}
#tabs{position:fixed;left:0;right:0;bottom:0;z-index:30;display:flex;justify-content:center;background:#111;padding-bottom:env(safe-area-inset-bottom,0px);border-top:1px solid #444}
#tabs[hidden]{display:none}
#tabs button{flex:1 1 0;max-width:170px;min-height:54px;border:0;border-top:4px solid transparent;background:none;color:#c9c9c9;font:inherit;font-size:16px;font-weight:900;cursor:pointer;padding:0 4px 3px}
#tabs button[aria-current="page"]{color:#fff;background:#2a2a2a;border-top-color:#ff3b30}
#tabs button:focus-visible,.rbar button:focus-visible,#rtab button:focus-visible{outline:3px solid #ffe100;outline-offset:-3px}
.rbar{position:sticky;top:0;z-index:12;background:var(--bg);padding-top:8px;margin:0 -12px;padding-left:12px;padding-right:12px;box-shadow:0 8px 8px -8px rgba(0,0,0,.35)}
.rbar>div{display:flex}.rbar button{flex:1 1 0;min-width:0;border:0;background:none;color:var(--ink);font:inherit;font-weight:900;cursor:pointer;padding:0}
.rb-v button{min-height:40px;font-size:17px;border:2px solid var(--ink)}.rb-v button+button{border-left:0}.rb-v button[aria-pressed="true"]{background:var(--ink);color:var(--bg)}
.rb-r button{min-height:44px;font-size:17px;border-bottom:5px solid var(--line2)}.rb-r button.勝負{border-bottom-color:var(--red)}.rb-r button.回避{color:var(--muted);font-weight:600}
.rb-r small{display:block;font-size:12.5px;font-weight:600;line-height:1.2;padding-bottom:3px}.rb-r button[aria-pressed="true"]{background:var(--red);color:#fff;font-weight:900;border-bottom-color:var(--red)}
#sp-races .rc{margin:12px 0 18px}
.rnav{display:flex;gap:8px;margin:0 0 14px}.rnav button{flex:1 1 0;min-height:54px;border:2px solid var(--ink);background:none;color:var(--ink);font:inherit;font-size:16px;font-weight:900;cursor:pointer;line-height:1.25;padding:4px}
.rnav button:disabled{opacity:.25;cursor:default}.rnav .nx{flex-grow:1.5;background:var(--ink);color:var(--bg);font-size:12.5px}.rnav .nx b{display:block;font-size:16px}
#rtab{display:flex;gap:8px;margin:12px 0 4px}#rtab button{flex:1 1 0;min-height:46px;border:2px solid var(--ink);background:none;color:var(--ink);font:inherit;font-weight:900;font-size:clamp(13px,3.9vw,16px);white-space:nowrap;cursor:pointer;padding:0 2px}
#rtab button[aria-pressed="true"]{background:var(--ink);color:var(--bg)}
body:not([data-view="sports"]) .bx{border:1px solid var(--line);border-radius:14px;overflow:hidden;background:var(--card)}body:not([data-view="sports"]) .bx.y{background:var(--yel)}
body .card{scroll-margin-top:8px}
.card summary.cs{list-style:none;cursor:pointer;position:relative;padding-bottom:9px}.card summary.cs::-webkit-details-marker{display:none}
.card summary.cs:focus-visible{outline:3px solid var(--accent);outline-offset:-3px}
.c3{padding:2px 38px 0 13px;font-size:14px;font-weight:700;line-height:1.5}.c3 span{white-space:nowrap;margin-right:10px;display:inline-block}.c3 em{font-style:normal;color:var(--accent);margin-right:2px}
.c3 small{font-size:13px;color:var(--muted);font-weight:600}
.card summary.cs::after{content:"";position:absolute;right:17px;bottom:19px;width:9px;height:9px;border:solid var(--muted);border-width:0 2.5px 2.5px 0;transform:rotate(45deg)}.card details[open]>summary.cs::after{transform:rotate(-135deg);bottom:14px}
footer details summary{cursor:pointer;padding:10px 0;font-weight:700}
</style>
"""

# 地方のページ（src/nankan_sports.py）と共用する部品
SPORTS_BASE = r"""
const VV=s=>Array.from(s||'').map(c=>'<i class="'+(c==='ー'?'b':'ァィゥェォャュョッヮ'.indexOf(c)>=0?'k':'.．・'.indexOf(c)>=0?'d':'')+'">'+c+'</i>').join('');
const WK=n=>'kw'+n, WQ=(no,w)=>'<span class="wq '+WK(w)+'">'+no+'</span>';
const MKS=['◎','〇','▲','△','☆'];
function rankMk(hs,val){ const v=hs.map(val), ok=v.filter(x=>x!=null); if(ok.length<Math.max(5,hs.length*.6)) return hs.map(()=>''); const s=ok.slice().sort((a,b)=>b-a); return v.map(x=>x==null?'':(MKS[s.indexOf(x)]||'')); }
function rays(){ let s=''; for(let i=0;i<24;i+=2){const a=i*15*Math.PI/180,b=(i+1)*15*Math.PI/180; s+='<path d="M35 62L'+(35+200*Math.cos(a)).toFixed(1)+' '+(62+200*Math.sin(a)).toFixed(1)+'L'+(35+200*Math.cos(b)).toFixed(1)+' '+(62+200*Math.sin(b)).toFixed(1)+'Z"/>';} return '<svg class="ray" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><g fill="#e0001b">'+s+'</g></svg>'; }
const CAP=['','#fff','#111','#e0001b','#1457c8','#ffe100','#118442','#f08300','#f59ab8'];
function zekken(h,rc){
  const c=CAP[h.wk]||'#fff', n=String(h.no);
  return '<svg class="t1-z" viewBox="0 0 240 232" role="img" aria-label="'+h.no+'番 '+h.nm+'"><g transform="rotate(-7 120 120)">'
    +'<path d="M26 84h196v134q-98 14-196 0z" fill="#111" opacity=".35"/><path d="M18 74h196v134q-98 14-196 0z" fill="#fff" stroke="#111" stroke-width="5"/>'
    +'<path d="M18 74h34v139q-20-2-34-5z" fill="'+c+'" stroke="#111" stroke-width="3"/>'
    +'<text x="134" y="'+(n.length>1?191:193)+'" text-anchor="middle" font-size="'+(n.length>1?104:112)+'" font-weight="900" fill="#111" textLength="'+(n.length>1?128:74)+'" lengthAdjust="spacingAndGlyphs">'+n+'</text>'
    +'<text x="134" y="101" text-anchor="middle" font-size="16" font-weight="900" fill="#111">'+rc.v+rc.r+'R</text>'
    +'<g transform="translate(16 -10) scale(.92)"><path d="M70 60q4-46 52-46 46 0 52 42l34 8q2 10-14 9l-124-1q-4-5 0-12z" fill="'+c+'" stroke="#111" stroke-width="5" stroke-linejoin="round"/><path d="M82 52q8-26 34-28" fill="none" stroke="#fff" stroke-width="6" stroke-linecap="round" opacity=".55"/></g></g></svg>';
}
"""

# 4ページ（一面・レース・買い目・読み物）の動き。JRA と地方で共用（v2026-12-23h）。各スクリプトの最後に置く。
# 先に要るもの: R・DAY（YYYYMMDD）・VS（場の並び）・SV・raceCard(rc)・memoOf(rc,no)・goRace(k)（いつもの側）・onView(v)・buildSports()
SPORTS_PAGES = r"""
const mins=r=>{ const m=/(\d+):(\d+)/.exec(r.t||''); return m?+m[1]*60+ +m[2]:9999; };
const ofV=v=>R.filter(r=>r.v===v).sort((a,b)=>a.r-b.r), byT=R.slice().sort((a,b)=>mins(a)-mins(b)||VS.indexOf(a.v)-VS.indexOf(b.v));
let CK=null;
// 開催日に開いたら次に発走するレース、それ以外は最初のレース
function firstRace(){ const n=new Date(Date.now()+324e5), d=n.toISOString().slice(0,10).replace(/-/g,''), m=n.getUTCHours()*60+n.getUTCMinutes();
  const up=DAY===d&&byT.find(r=>mins(r)>=m&&mins(r)<9999); return up||ofV(VS[0])[0]; }
function showRace(k){
  const rc=R.find(r=>r.k===k)||firstRace(), el=document.getElementById('sp-races'); if(!el||!rc) return; CK=rc.k; SV=rc.v;
  const L=ofV(SV), i=L.indexOf(rc), nx=byT[byT.indexOf(rc)+1], go=(r,t,c)=>'<button type="button" class="'+(c||'')+'" data-go="'+(r?r.k:'')+'"'+(r?'':' disabled')+'>'+t+'</button>';
  document.getElementById('rbar').innerHTML='<div class="rb-v" role="group" aria-label="競馬場">'+VS.map(v=>'<button type="button" data-v="'+v+'" aria-pressed="'+(v===SV)+'">'+v+'</button>').join('')+'</div>'
    +'<div class="rb-r num" role="group" aria-label="レース">'+L.map(r=>'<button type="button" class="'+(r.conf||'')+'" data-go="'+r.k+'" aria-pressed="'+(r===rc)+'" aria-label="'+r.r+'R">'+(L.length>6?r.r:r.r+'R'+(r.t?'<small>'+r.t+'</small>':''))+'</button>').join('')+'</div>';
  el.innerHTML=raceCard(rc)+'<div class="rnav num">'+go(L[i-1],L[i-1]?'‹ '+L[i-1].r+'R':'‹')+(nx&&nx!==L[i+1]?go(nx,'次の発走<b>'+nx.v+nx.r+'R '+(nx.t||'')+'</b>','nx'):'')+go(L[i+1],L[i+1]?SV+L[i+1].r+'R ›':'›')+'</div>';
}
function goSports(k){ showRace(k); setPage('race',true); }
// 読み物: [置き場の id か要素, 見出し, 中身]。中身があるものだけを見出しに並べ、1つずつ見せる
function rtabs(L){
  const T=L.map(x=>{ let n=x[0]; if(typeof n==='string'){ n=document.getElementById(n); n.innerHTML=x[2]; if(!x[2]) n=null; } return [n,x[1]]; }).filter(x=>x[0]);
  const rt=document.getElementById('rtab'), sel=i=>{ T.forEach((x,j)=>{x[0].hidden=j!==i;}); rt.querySelectorAll('button').forEach((b,j)=>b.setAttribute('aria-pressed',j===i)); };
  rt.innerHTML=T.length?T.map((x,i)=>'<button type="button" data-i="'+i+'">'+x[1]+'</button>').join(''):'<p>きょうの読み物はありません。</p>'; if(T.length) sel(0);
  rt.addEventListener('click',e=>{ const b=e.target.closest('button'); if(b) sel(+b.dataset.i); });
}
function goAny(k){ if(document.body.dataset.view==='sports') goSports(k); else goRace(k); }
// レースを替えたら、貼り付いている見出しのすぐ下から読めるように戻す
function raceTop(){ const y=document.getElementById('sp-races').getBoundingClientRect().top-document.getElementById('rbar').offsetHeight; if(y<0) window.scrollBy(0,y); }
// 下のタブ。ページごとに見ていた位置を覚える
const YP={};
function setPage(p,top){
  const b=document.body; if(b.dataset.page) YP[b.dataset.page]=window.scrollY; b.dataset.page=p;
  document.querySelectorAll('#tabs button').forEach(x=>x.setAttribute('aria-current',x.dataset.p===p?'page':'false'));
  if(p==='front') fitName(); window.scrollTo(0,top?0:(YP[p]||0));
}
function fitName(){ const v=document.getElementById('t1v'); if(!v||!v.offsetParent) return; const H=v.parentNode.clientHeight-62-14-10; v.style.fontSize=Math.min(88,Math.floor(H/(v.children.length*1.0)))+'px'; }
function setView(v,save){
  document.body.dataset.view=v; document.querySelectorAll('.seg button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.view===v?'true':'false'));
  onView(v);
  if(v==='sports') fitName();
  if(save){ try{localStorage.setItem('kb-view',v);}catch(e){} }
}
document.addEventListener('click',e=>{
  const v=e.target.closest('.rb-v button'); if(v){ const n=R.find(r=>r.k===CK).r, L=ofV(v.dataset.v); showRace((L.find(r=>r.r===n)||L[0]).k); raceTop(); return; }
  const g=e.target.closest('.rbar [data-go],.rnav [data-go]'); if(g){ if(g.dataset.go){ showRace(g.dataset.go); raceTop(); } return; }
  const c=e.target.closest('.hc'); if(c){const art=c.closest('.rc'), rc=R.find(r=>r.k===art.dataset.k); art.querySelectorAll('.hc.on').forEach(x=>x.classList.remove('on')); c.classList.add('on'); art.querySelector('.hk').innerHTML=memoOf(rc,+c.dataset.no); return;}
  const b=e.target.closest('[data-k].bz,button.s-item[data-k],.it button'); if(b&&b.dataset.k) goAny(b.dataset.k);
});
buildSports();
document.querySelector('.seg').addEventListener('click',e=>{const b=e.target.closest('button'); if(b){setView(b.dataset.view,true); window.scrollTo(0,0);}});
document.getElementById('tabs').addEventListener('click',e=>{const b=e.target.closest('button'); if(b) setPage(b.dataset.p,document.body.dataset.page===b.dataset.p);});
{ let v='sports'; try{v=localStorage.getItem('kb-view')||v;}catch(e){} setView(v,false); setPage('front',true); }
window.addEventListener('resize',fitName);
"""

SPORTS_JS = SPORTS_BASE + r"""
// きょうの物語（src/story.py）。押すとそのレースへ
const RK=rc=>{const r=R.find(q=>q.v+q.r+'R'===rc); return r?r.k:'';};
function stRc(x){ const k=RK(x.rc); return k===''?'<span class="st-rc num">'+x.rc+'</span>':'<button type="button" class="st-rc num" data-go="'+k+'">'+x.rc+' ›</button>'; }
function storyHtml(){
  const s=STORY; if(!s||!s.lead) return ''; const one=(x,c)=>'<article class="st'+c+'"><h4>'+x.h+'</h4><p>'+x.s+'</p>'+stRc(x)+'</article>';
  return '<div class="st-w">'+one(s.lead,' st-l')+s.sec.map(g=>'<h3>'+g.t+'</h3>'+g.i.map(x=>one(x,'')).join('')).join('')+'<p class="fp-n">JRAの2022年以降の全レースから、事実だけを拾って自動で書いています。地方・海外での成績は含みません。印と勝率には使っていません。</p></div>';
}
function storyTeaser(){
  const s=STORY; if(!s||!s.lead) return ''; const o=[]; s.sec.forEach(g=>{if(g.i.length)o.push(g.i[0]);});
  return '<section class="st-t"><h3>きょうの物語</h3><h4>'+s.lead.h+'</h4><p>'+s.lead.s+'</p>'+stRc(s.lead)+(o.length?'<ul>'+o.slice(0,3).map(x=>'<li>'+x.h+'</li>').join('')+'</ul>':'')+'<button type="button" class="st-m" data-story="1">物語をぜんぶ読む ›</button></section>';
}
document.addEventListener('click',e=>{ const g=e.target.closest('.st-rc[data-go]'); if(g) return goAny(g.dataset.go);
  if(e.target.closest('[data-story]')){ setPage('read',true); const b=Array.from(document.querySelectorAll('#rtab button')).find(x=>x.textContent==='物語'); if(b) b.click(); } });
function evTracks(){
  const e=EVE||{}; let h='';
  if(e.tracks&&e.tracks.length){
    const X=(v,m)=>50+Math.max(-1,Math.min(1,v/m))*46;
    h+='<div class="evh">'+(EDITION==='evening'?'今日の馬場':'今週の馬場')+'</div><div class="trk">'+e.tracks.map(t=>'<div class="tk"><h4>'+t.v+t.s+(t.b?'（'+t.b+'）':'')+'<small>'+(t.n?'今日'+t.n+'R・':'')+'前日まで'+t.m+'R</small></h4>'
      +'<div class="gg"><span>内</span><div><i style="left:'+X(t.g,.9)+'%"></i></div><span>外</span></div><div class="gg"><span>前</span><div><i style="left:'+X(t.f,.45)+'%"></i></div><span>後</span></div>'
      +'<p><b>'+t.gt+'・'+t.ft+'</b>'+(t.tm?'。'+t.tm+(Math.abs(t.tv)>=.3?'（1000mあたり'+(t.tv>0?'+':'')+t.tv.toFixed(1)+'秒）':''):'')+'</p>'
      +(t.w.length?'<details><summary>勝ち馬の位置</summary>'+t.w.map(w=>'<div>'+w.R+'R '+w.no+'番（'+w.n+'頭）'+(w.c?w.c+'番手':'')+'</div>').join('')+'</details>':'')+'</div>').join('')+'</div>'
      +'<p class="fp-n">印の位置は、力どおりなら真ん中。力の見込みより走れた馬が外（内）・後ろ（前）に多いほど寄ります。勝率にも反映しています。</p>';
  }
  if(e.cush&&e.cush.length) h+='<div class="evh">芝のクッション値</div><div class="trk">'+e.cush.map(t=>'<div class="tk"><h4>'+t.v+' <span class="num">'+t.x.toFixed(1)+'</span><small>'+t.t+'</small></h4><p><b>'+t.w+'</b>（'+t.v+'の平均 '+t.a.toFixed(1)+'）</p></div>').join('')+'</div>'
      +'<p class="fp-n">JRA発表の芝の硬さ。大きいほど硬い。足しても当たりは良くならなかったので、勝率と印には使っていません。</p>';
  return h;
}
function evNews(){
  const e=EVE||{}; let h='';
  const s=e.score||{};
  if(s.n) h+='<div class="evh">朝の◎ 答え合わせ</div><div class="evs num"><span><b>'+s.n+'</b>戦</span><span><b>'+s.win+'</b>勝</span><span><b>'+s.in3+'</b>回 3着以内</span><span>単勝回収 <b>'+s.tan+'</b>%</span><span>複勝回収 <b>'+s.fuk+'</b>%</span></div>'
    +'<details class="ed2"><summary>全'+s.n+'レースの内訳</summary><table class="et">'+s.rows.map(q=>'<tr><td>'+q.v+q.R+'R</td><td>◎'+q.no+' '+q.nm+(q.f===1?'':'<br><span style="color:var(--muted)">勝ったのは'+q.wn+' '+q.wm+(q.wk?'（'+q.wk+'番人気'+(q.rk?'・朝のAI '+q.rk+'番手':'')+'）':'')+'</span>')+'</td><td class="num '+(q.f?'h':'')+'">'+(q.f?q.f+'着':'着外')+(q.t?'<br>単'+q.t+'円':q.fk?'<br>複'+q.fk+'円':'')+'</td></tr>').join('')+'</table></details>';
  if(e.moves&&e.moves.length) h+='<div class="evh">朝からの変化</div>'+e.moves.map(m=>'<div class="mv"><b>'+m.rc+'</b> '+(m.chg?'◎が '+m.o+' から <b>'+m.x+'（'+m.xp+'%）</b> に替わりました':'◎は '+m.x+' のまま（'+m.op+'% → '+m.xp+'%）')
    +m.mv.filter(x=>!(!m.chg&&m.x.indexOf(x.no+'番')===0)).map(x=>'<small>'+x.no+'番'+x.nm+' '+x.a+'% → '+x.b+'%</small>').join('')+(m.why?'<small>'+m.why+'</small>':'')+'</div>').join('');
  return h;
}
function kicker(rc){
  const a=rc.horses[0], b=rc.horses[1]||{w:0};
  if(a.nk>=4) return '世間は'+a.nk+'番人気<br>AIは◎';
  if(a.w>=35&&a.w>=2*b.w) return '頭ひとつ<br>抜けた';
  if(a.w<20) return '大混戦<br>AIの答えは';
  if(a.nk===1) return 'AIも世間も<br>この馬';
  return 'AIの答えは<br>この馬';
}
let SV='';
function bashira(rc){
  const hs=rc.horses.slice().sort((a,b)=>a.no-b.no), last=h=>h.sp.length?h.sp[h.sp.length-1][0]:null, best=h=>h.sp.length?Math.max.apply(null,h.sp.map(x=>x[0])):null;
  const m2=rankMk(hs,h=>h.rk?-h.rk:null), m3=rankMk(hs,last), m4=rankMk(hs,best), top=rc.horses[0].no;
  const lab='<div class="hl">'+['番','AI','力','近走','最高','馬名','性齢','騎手','単勝','勝率','前走','2走','3走'].map(x=>'<span>'+x+'</span>').join('')+'</div>';
  return '<div class="bk"><div class="bkr">'+lab+hs.map((h,i)=>{
    const L=(h.l3||[]).slice().reverse();
    return '<button type="button" class="hc'+(h.no===top?' on':'')+'" data-no="'+h.no+'" aria-label="'+h.no+'番 '+h.nm+'"><span class="wn '+WK(h.wk)+'">'+h.no+'</span><span class="m1">'+(h.mk||'')+'</span><span class="m2">'+m2[i]+'</span><span class="m2">'+m3[i]+'</span><span class="m2">'+m4[i]+'</span>'
      +'<span class="vn vv'+(h.nm.length>7?' l':'')+'">'+VV(h.nm)+'</span><span>'+(h.sa||'')+'</span><span class="vj vv'+((h.j||'').length>5?' l x':(h.j||'').length>4?' l':'')+'">'+VV(h.j)+'</span><span class="od">'+(h.nk?h.o.toFixed(1)+'<small>'+h.nk+'人気</small>':'—')+'</span><span class="pw'+(h.no===top?' t':'')+'">'+(h.w<9.95?h.w.toFixed(1):Math.round(h.w))+'%</span>'
      +[0,1,2].map(k=>{const q=L[k]; return '<span class="rn3">'+(q?'<b class="'+(q[0]===1?'g1':'')+'">'+q[0]+'</b><small>'+q[2]+(q[3]!=null?q[3]:'')+'</small>':'')+'</span>';}).join('')+'</button>';}).join('')+'</div></div>';
}
function memoOf(rc,no){
  const h=rc.horses.find(x=>x.no===no), L=(h.l3||[]).slice().reverse();
  const tags=(h.ume?'<span class="tag">👁うちの目</span>':'')+(h.bomb?'<span class="tag d">💣穴馬</span>':'')+(h.pf||[]).map(t=>'<span class="tag'+(t[1]==='w'?' d':t[1]==='n'?' n':'')+'">'+t[0]+'</span>').join('')+(h.dg?'<span class="tag d">⚠️危険な人気馬（'+h.dg+'）</span>':'');
  return WQ(h.no,h.wk)+' <b class="n">'+(h.mk||'')+h.nm+'</b>'+[h.sa,h.kg?h.kg+'kg':'',h.j,h.tr,h.st].filter(Boolean).join('・')
    +'<div class="num">勝率<b>'+h.w.toFixed(1)+'%</b>・3着以内<b>'+h.p.toFixed(0)+'%</b>・期待値'+h.ev.toFixed(2)+(h.rk?'・力はメンバー'+h.rk+'位':'')+'</div>'
    +(L.length?'<div>'+L.map((q,i)=>['前走','2走前','3走前'][i]+' '+q[1]+' '+q[0]+'着').join('、')+'</div>':'<div>'+((h.bl||'').indexOf('🌍')===0?h.bl:'初出走'+(h.bl?'・'+h.bl:''))+'</div>')+(tags?'<div>'+tags+'</div>':'')+(h.pm?'<div style="color:var(--muted)">前走: '+h.pm+'</div>':'')+'<span class="mm" data-nm="'+h.nm+'" data-rc="'+rc.k+'"></span>';
}
function raceHead(rc){
  const a=rc.horses[0], b=rc.horses[1]||{w:0,nm:''}, dg=rc.horses.slice(1).find(h=>h.dg), bm=rc.horses.find(h=>h.bomb);
  if(rc.horses.length<2) return a.nm;
  if(a.w>=35&&a.w>=2*b.w) return '頭ひとつ抜けた◎'+a.nm;
  if(a.w>=35) return '◎'+a.nm+'の優勢';
  if(a.nk>=4) return a.nk+'番人気の'+a.nm+'に◎';
  if(dg&&dg.nk===1) return '1番人気'+dg.nm+'に危険信号';
  if(a.w<20) return '混戦、わずかに'+a.nm;
  if(a.w-b.w<3) return a.nm+'と'+b.nm+(a.w+b.w>=50?'の一騎打ち':'が並ぶ');
  if(bm) return '本線は'+a.nm+'、穴は'+bm.nm;
  return '◎'+a.nm+'が中心';
}
const DAY=(DATE_S.match(/\d+/g)||[]).join('');
const VS=[]; R.forEach(r=>{if(VS.indexOf(r.v)<0)VS.push(r.v);}); VS.sort((a,b)=>a.localeCompare(b,'ja'));
function raceCard(rc){
  return '<article class="rc" id="sr-'+rc.k+'" data-k="'+rc.k+'"><div class="rch"><span class="rn num">'+rc.r+'R</span><span class="ti"><b>'+(rc.title||'')+'</b><span class="num">'+[rc.t?rc.t+'発走':'',rc.track+rc.dist+'m',rc.baba,rc.horses.length+'頭'].filter(Boolean).join('　')+'</span></span>'
    +(rc.conf!=='通常'?'<span class="han '+rc.conf+'">'+rc.conf+'</span>':'')+'</div><div class="hd2">'+raceHead(rc)+'</div>'+bashira(rc)+'<div class="hk" aria-live="polite">'+memoOf(rc,rc.horses[0].no)+'</div>'
    +'<div class="rx">'+((rc.reason&&rc.reason!=='—')?'<div><b class="c">AIの見解</b> '+rc.reason+'</div>':'')+tkHtml(rc)+wrHtml(rc.wr)
    +'<details><summary>展開予想図・因縁・くわしいデータ</summary>'+fmHtml(rc)+rsnHtml(rc)+rivHtml(rc.riv)+gxHtml(rc)+'</details>'
    +'<details><summary>馬柱の見方</summary><p class="fp-n">右が1番。横にすべらせると続きが出ます。馬を押すと下のメモが替わります。印は上から AI＝勝率、力＝レーティング、近走＝直近の走り、最高＝近走でいちばんの走り、の順位。近走の欄は着順と、今日と同じ馬場なら力の数字。</p></details></div></article>';
}
function buildSports(){
  const el=document.getElementById('sports'); if(!el||!R.length) return;
  const f=FRONT||{}, vs=VS;
  const hr=(f.hero&&R.find(r=>r.v+r.r+'R'===f.hero.rc))||R[0], a=hr.horses[0]; let h='', B='', P='';
  h+='<div class="t1"><div class="t1-mast"><b>keiba-ebye</b><span>競馬AI新聞<br><span class="num">'+DATE_S+'</span></span><i>'+(EDITION==='evening'?'夕刊':'朝刊')+'</i></div>'
    +'<div class="t1-pic">'+rays()+zekken(a,hr)+'<div class="t1-k">'+kicker(hr)+'</div><div class="t1-v vv" id="t1v" role="img" aria-label="'+a.nm+'">'+VV(a.nm)+'</div><div class="t1-b">'+hr.v+hr.r+'R '+(hr.title||'')+(hr.t?' '+hr.t+'発走':'')+'</div></div>'
    +'<div class="t1-n num"><div>勝つ<br><b>'+Math.round(a.w)+'</b>%</div><div>3着以内<br><b>'+Math.round(a.p)+'</b>%</div></div>'
    +'<div class="t1-t">'+(f.hero?a.no+'番'+(a.j?'・'+a.j:'')+'。'+f.hero.l.join('。')+(f.hero.l.length?'。':'')+f.hero.b+'。':'')+'</div></div>';
  h+='<div id="ev-sp" class="ev"></div>';
  const bz=(x,l,r,c)=>'<button type="button" class="bz '+(c||'')+'" data-k="'+x.k+'"><em>'+l+'</em><span><b>'+x.nm+'</b><small>'+x.rc+'</small></span><i class="num">'+r+'</i></button>';
  const all=[]; R.forEach(r=>r.horses.forEach((x,i)=>all.push({k:r.k,rc:r.v+r.r+'R '+(r.title||''),nm:(x.mk||'')+x.no+' '+x.nm,h:x,i:i})));
  const top=all.filter(x=>x.i===0).sort((p,q)=>q.h.w-p.h.w).slice(0,5), bm=all.filter(x=>x.h.bomb).sort((p,q)=>q.h.p-p.h.p).slice(0,5), dg=all.filter(x=>x.h.dg&&x.i>0).sort((p,q)=>p.h.nk-q.h.nk||p.h.w-q.h.w).slice(0,5);
  const FT='<div class="s2"><section class="bx r"><h3>本日の番付（◎の勝率）</h3>'+top.map((x,i)=>bz(x,['横綱','大関','関脇','小結','前頭'][i],Math.round(x.h.w)+'%')).join('')+'</section>'+(f.split?(s=>'<section class="bx y"><h3>AIと世間が真っ二つ</h3><p style="font-size:21px;font-weight:900;line-height:1.3">'+s.rc+' '+s.nm+'</p><div class="vs2 num" style="margin-top:9px"><div><span>AI</span><b>'+s.ai+'%</b></div><div><span>世間</span><b>'+s.mk+'%</b></div><div><span>単勝</span><b>'+s.o.toFixed(1)+'</b></div></div>'
    +'<p>世間の1番人気は'+s.fv+'（'+s.fm+'%）、AIは'+s.fr+'番手・'+s.fa+'%。過去3年、割れたときに勝ったのは◎19%・1番人気28%で、当たるのは世間のほうが多い。</p></section>')(f.split):'')+'</div>';
  let Y='';
  if(bm.length) Y+='<section class="bx b"><h3>穴の一発（6番人気以下）</h3>'+bm.map(x=>bz(x,'💣',x.h.o.toFixed(1)+'倍','s')).join('')+'<p>AI上位5頭のうち人気のない馬。3着以内の見込みが高い順。</p></section>';
  if(dg.length) Y+='<section class="bx"><h3>この人気馬、危険</h3>'+dg.map(x=>bz(Object.assign({},x,{rc:x.rc+'（'+x.h.dg+'）'}),x.h.nk+'人気',x.h.o.toFixed(1)+'倍','s')).join('')+'<p>1〜3番人気のうち、AIが6位以下、関東馬の西遠征、売れすぎ（近走・厩舎・時計をまとめて見ると、オッズほどは勝っていない型）のどれか。</p></section>';
  [[f.jk,'乗れてる騎手','その騎手の','騎乗馬'],[f.tk,'乗れてる厩舎','その厩舎の','管理馬']].forEach(q0=>{ if(q0[0]&&q0[0].length) P+='<section class="bx b"><h3>'+q0[1]+'</h3>'+q0[0].map(x=>{const r=R.find(q=>q.v+q.r+'R'===x.rc); return '<button type="button" class="bz s" data-k="'+(r?r.k:'')+'"><em style="font-size:12px;white-space:nowrap">'+x.j+'</em><span><b>'+x.rc+' '+x.m+'</b><small>3着以内 '+x.t+'回／'+x.n+(q0[3]==='騎乗馬'?'鞍':'頭')+'（いつもどおりなら'+Math.round(x.x)+'回）</small></span><i class="num">'+(x.t-x.x>=0?'+':'')+Math.round(x.t-x.x)+'</i></button>';}).join('')+'<p>直近60日。馬の力と'+q0[2]+'いつもの腕から見込まれる回数より、どれだけ多く3着以内に来たか。この近況はAIの勝率にも入っています。馬名は今日いちばん勝率の高い'+q0[3]+'。</p></section>'; });
  const vb=R.filter(r=>r.tk&&r.tk.v).sort((p,q)=>q.tk.v.s-p.tk.v.s||q.tk.v.e-p.tk.v.e), vs1=vb.filter(r=>r.tk.v.s), vl=(vs1.length?vs1:vb).slice(0,6);
  if(vl.length) B+='<section class="bx r"><h3>'+(vs1.length?'🎯きょうの狙い撃ち':'💥きょうの一発')+'</h3>'+vl.map(r=>'<button type="button" class="bz s" data-k="'+r.k+'"><em>単勝</em><span><b class="num">'+r.tk.v.no+' '+r.tk.v.nm+'</b><small>'+r.v+r.r+'R '+(r.title||'')+'・'+r.tk.v.c+'回に1回</small></span><i class="num">'+r.tk.v.o.toFixed(1)+'倍</i></button>').join('')+'<p>◎にこだわらず、AIの勝率のわりにオッズが高い馬。'+(vs1.length?'きょうは'+vs1.length+'頭。':'')+'ほとんどは外れるので少額で。各レースの一発はカードに。</p></section>';
  const tks=R.filter(r=>r.tk&&r.tk.go).sort((p,q)=>q.tk.e-p.tk.e), skip=R.filter(r=>r.tk&&r.tk.n&&!r.tk.go).length;
  if(tks.length||skip) B+='<section class="bx r"><h3>きょうの本線'+(tks.length?'（'+tks.length+'レースだけ）':'は無し')+'</h3>'+tks.slice(0,8).map(r=>'<button type="button" class="bz s" data-k="'+r.k+'"><em>'+r.tk.n+'</em><span><b class="num">'+r.tk.p+'</b><small>'+r.v+r.r+'R '+(r.title||'')+'・'+(r.tk.o.length?r.tk.o[0].toFixed(1)+'倍（締切の想定 '+r.tk.c.toFixed(1)+'倍）':'')+'</small></span><i class="num">'+r.tk.h+'%</i></button>').join('')+'<p>'+(tks.length?'数字は当たる見込み。':'')+'締切まで売れてオッズが下がる分を見込んで、それでも値段に見合うレースだけ。残りの'+skip+'Rは見送り。</p></section>';
  h+='<div class="sh">全レースの印<small>押すとそのレースへ。左から◎〇▲（色は枠）、数字は◎の勝率</small></div><table class="it"><thead><tr><th></th>'+vs.map(v=>'<th>'+v+'</th>').join('')+'</tr></thead><tbody>'
    +Array.from(new Set(R.map(r=>+r.r))).sort((p,q)=>p-q).map(n=>'<tr><td class="num">'+n+'</td>'+vs.map(v=>{const r=R.find(x=>x.v===v&&+x.r===n); return r?'<td class="'+(r.conf==='勝負'?'fire':'')+'"><button type="button" data-k="'+r.k+'"><span class="nk">'+r.horses.slice(0,3).map(x=>WQ(x.no,x.wk)).join('')+'</span><small class="num">'+Math.round(r.horses[0].w)+'%'+(r.conf==='回避'?' 回避':r.conf==='勝負'?' 勝負':'')+'</small></button></td>':'<td class="off">—</td>';}).join('')+'</tr>').join('')+'</tbody></table>';
  h+=storyTeaser()+FT;
  el.innerHTML='<div data-pg="front">'+h+'</div><div data-pg="race"><div class="rbar" id="rbar"></div><div id="sp-races"></div></div>';
  document.getElementById('bets').innerHTML='<div class="s2">'+B+Y+'</div>';
  const sp=document.getElementById('special');
  rtabs([[sp&&sp.innerHTML?sp:null,'特別号'],['r-story','物語',storyHtml()],['r-baba','馬場',evTracks()],['r-ppl','騎手・厩舎',P?'<div class="s2">'+P+'</div>':'']]);
  showRace(firstRace().k);
}
function onView(v){
  const st=document.getElementById('st-std'); if(st&&!st.innerHTML) st.innerHTML=storyTeaser();
  const h=evNews(), p=document.getElementById(v==='sports'?'ev-sp':'ev-std'), q=document.getElementById(v==='sports'?'ev-std':'ev-sp'); if(q) q.innerHTML=''; if(p) p.innerHTML=h;
}
""" + SPORTS_PAGES
