"""地方のページ（src/nankan_html.py）の「スポーツ紙」表示（v2026-12-22e〜・表示専用）。

JRA の朝刊・夕刊（src/sports_view.py）と同じ見た目で、「いつもの」と切り替えられる。予想は作らず、build_race() の結果を並べ替えて見せるだけ。
中身: 一面 → 本日の番付・人気と割れたレース・人気薄の印 → 全レースの印 → 場ごとの馬柱（右が1番・馬を押すと一口メモ）。
馬柱の印は3段: AI（勝率の順）・力（相手関係から出した力の順）・時計（馬場の速さをならした時計の順）。
力と時計が無いレース（v2 の AI を使わないレース）は 3着内（3着以内の見込みの順）・近走（前3走の、勝ち馬との秒差の平均が小さい順）。
"""
import json

from src.nankan import form_box, umatan, sanrentan, kin_txt
from src.formation_view import waku_of
from src.sports_view import SPORTS_BASE

# 地方のページにだけ要る差分（SPORTS_CSS の後に置く）
NANKAN_SPORTS_CSS = """
<style>
.brand .seg+.themebtn{margin-left:0}
body[data-view="sports"] .brand h1{white-space:nowrap}
body[data-view="sports"] details.notes{border:2px solid var(--ink);border-radius:0}
.hc.nk,.hl.nk{grid-template-rows:26px repeat(3,22px) 136px 22px 66px 36px 30px repeat(3,39px)}
.hk .tag{display:inline-block}.rx .kbfm{border-radius:0}
.ups{display:flex;gap:10px;align-items:center;border:1.5px solid var(--ink);margin:0 0 9px;padding:7px 9px;font-size:13px;line-height:1.5}.ups b{flex:0 0 auto;font-weight:900;font-size:15px}.ups.go{border-color:var(--accent)}.ups.go b{color:var(--accent)}
.um{display:flex;gap:11px;align-items:stretch;border:1.5px solid var(--accent);margin:9px 0}
.um>b{flex:0 0 74px;display:flex;align-items:center;justify-content:center;background:var(--accent);color:#fff;font-weight:900;font-size:16px}
.um>div{padding:7px 8px 7px 0;font-size:14px;line-height:1.6;display:flex;flex-wrap:wrap;gap:2px 14px}.um i{font-style:normal;font-weight:900;font-size:16px;margin-right:4px}
</style>
"""


def race_data(info: dict, tag_cls) -> dict:
    """1レースぶんの JSON。馬は勝率の順（ranked のまま）。"""
    hs = info.get('ranked') or []
    n = len(info.get('horses') or hs) or len(hs)
    ban = bool(info.get('banei'))
    out = []
    for h in hs:
        kg = (f"{h['斤量']:.0f}kg" if h.get('斤量') else '') if ban else kin_txt(h)
        d = h.get('馬体重増減')
        out.append({'no': h['馬番'], 'wk': waku_of(h['馬番'], n) or 1, 'nm': h['馬名'], 'mk': h.get('印', ''), 'w': round(h['目安勝率'] * 100, 1),
                    'p': round(h['AI複勝率'] * 100) if h.get('AI複勝率') else None,
                    'ev': round(h['期待値'], 2) if h.get('期待値') is not None else None, 'o': h.get('オッズ') or 0, 'nk': h.get('人気') or 0,
                    'j': h.get('騎手', ''), 'sa': h.get('性齢', ''), 'kg': kg,
                    'bw': (f"{h['馬体重']}kg" + (f'({d:+d})' if d is not None else '')) if h.get('馬体重') else '',
                    'tags': [[t, tag_cls(t)] for t in h.get('tags', [])], 'l3': (h.get('近走') or [])[:3],
                    'pm': h.get('前走メモ') or '', 'rk': h.get('力順'), 'tk': h.get('時計順')})
    bets = []
    if hs:
        um = umatan(hs)
        if um:
            bets.append(['馬単', [[f'{a}→{b}', f'{p * 100:.0f}%'] for p, a, b in um]])
        if info.get('kochi'):
            st = sanrentan(hs)
            if st:
                bets.append(['三連単', [[f'{a}→{b}→{c}', f'{p * 100:.1f}%'] for p, a, b, c in st]])
    return {'k': str(info.get('race_id', '')), 'v': info['place'], 'r': info['R'], 't': info.get('time', ''), 'title': info.get('name', ''),
            'g': (info.get('grade_name') or '重賞') if info.get('grade') else '', 'c': info.get('course') or '', 'b': {'稍': '稍重', '不': '不良'}.get(info.get('baba') or '', info.get('baba') or ''),
            'ai': 1 if info.get('ai') else 0, 'v2': 1 if info.get('v2') else 0, 'yoso': 1 if info.get('odds_status') == 'yoso' else 0, 'pace': info.get('pace') or '', 'up': info.get('upside') or None, 'bets': bets, 'horses': out}


def script(races, date_txt: str, tag_cls) -> str:
    data = json.dumps([race_data(r, tag_cls) for r in races if r.get('ranked')], ensure_ascii=False).replace('</', '<\\/')
    return ('<script>\nconst R=' + data + ';\nconst FB=' + json.dumps(form_box(races), ensure_ascii=False).replace('</', '<\\/') + ';\nconst DATE_S=' + json.dumps(date_txt, ensure_ascii=False) + ';\n' + SPORTS_BASE + _JS + '</script>')


_JS = r"""
const esc=s=>String(s==null?'':s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/"/g,'&quot;');
const W=rc=>rc.ai?'AI勝率':'目安勝率', fav=rc=>rc.horses.find(h=>h.nk===1);
function kicker(rc){
  const a=rc.horses[0], b=rc.horses[1]||{w:0};
  if(!rc.ai) return a.nk===1?'断然の<br>支持':'主役は<br>この馬';
  if(a.nk>=4) return '世間は'+a.nk+'番人気<br>AIは◎';
  if(a.w>=40&&a.w>=2*b.w) return '頭ひとつ<br>抜けた';
  if(a.w<20) return '大混戦<br>AIの答えは';
  if(a.nk===1) return 'AIも世間も<br>この馬';
  return 'AIの答えは<br>この馬';
}
function raceHead(rc){
  const a=rc.horses[0], b=rc.horses[1]||{w:0,nm:''}, f=fav(rc), fi=f?rc.horses.indexOf(f):0;
  if(rc.horses.length<2) return esc(a.nm);
  if(rc.ai&&f&&fi>=4) return '1番人気'+esc(f.nm)+'、AIは'+(fi+1)+'番手';
  if(rc.ai&&a.nk>=4) return a.nk+'番人気の'+esc(a.nm)+'に◎';
  if(a.w>=35&&a.w>=2*b.w) return '頭ひとつ抜けた◎'+esc(a.nm);
  if(a.w>=35) return '◎'+esc(a.nm)+'の優勢';
  if(a.w<20) return '混戦、わずかに'+esc(a.nm);
  if(a.w-b.w<3) return esc(a.nm)+'と'+esc(b.nm)+(a.w+b.w>=50?'の一騎打ち':'が並ぶ');
  return '◎'+esc(a.nm)+'が中心';
}
const mg=h=>{const v=(h.l3||[]).map(q=>q[2]).filter(x=>x!=null).map(x=>Math.max(0,x)); return v.length>=2?-v.reduce((p,q)=>p+q,0)/v.length:null;};
let SV='';
function bashira(rc){
  const hs=rc.horses.slice().sort((a,b)=>a.no-b.no), m2=rankMk(hs,rc.v2?h=>h.rk?-h.rk:null:h=>h.p), m3=rankMk(hs,rc.v2?h=>h.tk?-h.tk:null:mg), top=rc.horses[0].no;
  const lab='<div class="hl nk">'+['番',rc.ai?'AI':'目安',rc.v2?'力':'3着内',rc.v2?'時計':'近走','馬名','性齢','騎手','単勝','勝率','前走','2走','3走'].map(x=>'<span>'+x+'</span>').join('')+'</div>';
  return '<div class="bk"><div class="bkr">'+lab+hs.map((h,i)=>'<button type="button" class="hc nk'+(h.no===top?' on':'')+'" data-no="'+h.no+'" aria-label="'+h.no+'番 '+esc(h.nm)+'"><span class="wn '+WK(h.wk)+'">'+h.no+'</span><span class="m1">'+(h.mk||'')+'</span><span class="m2">'+m2[i]+'</span><span class="m2">'+m3[i]+'</span>'
      +'<span class="vn vv'+(h.nm.length>7?' l':'')+'">'+VV(h.nm)+'</span><span>'+esc(h.sa)+'</span><span class="vj vv'+((h.j||'').length>4?' l':'')+'">'+VV(h.j)+'</span><span class="od">'+(h.nk?h.o.toFixed(1)+'<small>'+h.nk+'人気</small>':'—')+'</span><span class="pw'+(h.no===top?' t':'')+'">'+(h.w<9.95?h.w.toFixed(1):Math.round(h.w))+'%</span>'
      +[0,1,2].map(k=>{const q=(h.l3||[])[k]; return '<span class="rn3">'+(q?'<b class="'+(q[1]===1?'g1':'')+'">'+(q[1]||'—')+'</b><small>'+esc((q[0]||'').slice(0,2))+'</small>':'')+'</span>';}).join('')+'</button>').join('')+'</div></div>';
}
function memoOf(rc,no){
  const h=rc.horses.find(x=>x.no===no), L=h.l3||[];
  return WQ(h.no,h.wk)+' <b class="n">'+(h.mk||'')+esc(h.nm)+'</b>'+[h.sa,h.kg,h.bw,h.j].filter(Boolean).map(esc).join('・')
    +'<div class="num">'+W(rc)+'<b>'+h.w.toFixed(1)+'%</b>'+(h.p!=null?'・3着以内<b>'+h.p+'%</b>':'')+(h.ev!=null?'・期待値'+h.ev.toFixed(2):'')+(h.rk?'・力'+h.rk+'位':'')+(h.tk?'・時計'+h.tk+'位':'')+'</div>'
    +(L.length?'<div>'+L.map((q,i)=>['前走','2走前','3走前'][i]+' '+esc(q[0])+(q[1]?q[1]+'着':'')+(q[2]!=null&&q[1]!==1?'（'+Math.max(0,q[2]).toFixed(1)+'秒差）':'')).join('、')+'</div>':'')
    +(h.tags.length?'<div>'+h.tags.map(t=>'<span class="tag '+t[1]+'">'+esc(t[0])+'</span>').join(' ')+'</div>':'')+(h.pm?'<div style="color:var(--muted)">前走: '+esc(h.pm)+'</div>':'');
}
function buildVenue(){
  const el=document.getElementById('sp-races'); if(!el) return;
  el.innerHTML=R.filter(r=>r.v===SV).map(rc=>{ const fm=document.querySelector('#r'+rc.k+' .kbfm');
    return '<article class="rc" id="sr-'+rc.k+'" data-k="'+rc.k+'"><div class="rch"><span class="rn num">'+rc.r+'R</span><span class="ti"><b>'+(rc.g?'【'+esc(rc.g)+'】':'')+esc(rc.title)+'</b><span class="num">'+[rc.t?rc.t+'発走':'',rc.c,rc.b,rc.horses.length+'頭',rc.yoso?'予想オッズ':''].filter(Boolean).map(esc).join('　')+'</span></span></div>'
    +'<div class="hd2">'+raceHead(rc)+'</div>'+(rc.up?'<div class="ups'+(rc.up.go?' go':'')+'"><b>'+esc(rc.up.head)+'</b><span>'+esc(rc.up.why)+'</span></div>':'')+bashira(rc)+'<div class="hk" aria-live="polite">'+memoOf(rc,rc.horses[0].no)+'</div><div class="rx">'
    +rc.bets.map(b=>'<div class="um"><b>'+b[0]+'</b><div class="num">'+b[1].map(x=>'<span><i>'+x[0]+'</i>'+x[1]+'</span>').join('')+'</div></div>').join('')
    +(fm?'<details><summary>展開予想図</summary>'+fm.outerHTML+'</details>':'')+'</div></article>'; }).join('');
  document.querySelectorAll('.vt button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.v===SV?'true':'false'));
}
function goSports(k){ const rc=R.find(r=>r.k===k); if(!rc) return; if(rc.v!==SV){SV=rc.v; buildVenue();} const e=document.getElementById('sr-'+k); if(e) e.scrollIntoView({behavior:matchMedia('(prefers-reduced-motion:reduce)').matches?'auto':'smooth',block:'start'}); }
function buildSports(){
  const el=document.getElementById('sports'); if(!el) return;
  if(!R.length){ el.innerHTML='<div class="empty">載せられるレースがありませんでした。</div>'; return; }
  const vs=[]; R.forEach(r=>{if(vs.indexOf(r.v)<0)vs.push(r.v);}); SV=vs[0];
  const by=(p,q)=>q.horses[0].w-p.horses[0].w, ai=R.filter(r=>r.ai), hr=R.filter(r=>r.g).sort(by)[0]||ai.slice().sort(by)[0]||R.slice().sort(by)[0], a=hr.horses[0], sec=hr.horses[1];
  let h='<div class="t1"><div class="t1-mast"><b>keiba-ebye</b><span>競馬AI新聞<br><span class="num">'+DATE_S+'</span></span><i>地方版</i></div>'
    +'<div class="t1-pic">'+rays()+zekken(a,hr)+'<div class="t1-k">'+kicker(hr)+'</div><div class="t1-v vv" id="t1v" role="img" aria-label="'+esc(a.nm)+'">'+VV(a.nm)+'</div><div class="t1-b">'+hr.v+hr.r+'R '+esc(hr.title)+(hr.t?' '+hr.t+'発走':'')+'</div></div>'
    +'<div class="t1-n num"><div>'+(hr.ai?'勝つ':'目安の勝率')+'<br><b>'+Math.round(a.w)+'</b>%</div>'+(a.p!=null?'<div>3着以内<br><b>'+a.p+'</b>%</div>':'<div>単勝<br><b>'+a.o.toFixed(1)+'</b>倍</div>')+'</div>'
    +'<div class="t1-t">'+a.no+'番'+(a.j?'・'+esc(a.j):'')+'。'+(a.nk?a.nk+'番人気、単勝'+a.o.toFixed(1)+'倍。':'')+((a.l3||[])[0]&&a.l3[0][1]?'前走は'+esc(a.l3[0][0])+'で'+a.l3[0][1]+'着。':'')+(sec?'相手の筆頭は'+sec.no+'番'+esc(sec.nm)+'（'+Math.round(sec.w)+'%）。':'')+'</div></div>';
  const bz=(r,l,x,right,c,sub)=>'<button type="button" class="bz '+(c||'')+'" data-k="'+r.k+'"><em>'+l+'</em><span><b>'+(x.mk||'')+x.no+' '+esc(x.nm)+'</b><small>'+r.v+r.r+'R '+esc(r.title)+(sub||'')+'</small></span><i class="num">'+right+'</i></button>';
  const src=ai.length?ai:R, top=src.slice().sort(by).slice(0,5);
  h+='<div class="s2"><section class="bx r"><h3>本日の番付（◎の勝率）</h3>'+top.map((r,i)=>bz(r,['横綱','大関','関脇','小結','前頭'][i],r.horses[0],Math.round(r.horses[0].w)+'%')).join('')+'</section>';
  const sp=ai.map(r=>({r:r,f:fav(r)})).filter(x=>x.f&&x.r.horses.indexOf(x.f)>=2).sort((p,q)=>q.r.horses.indexOf(q.f)-p.r.horses.indexOf(p.f)).slice(0,5);
  if(sp.length) h+='<section class="bx y"><h3>1番人気を下げたレース</h3>'+sp.map(x=>bz(x.r,'1人気',x.f,'AI'+(x.r.horses.indexOf(x.f)+1)+'番手','s','・◎は'+x.r.horses[0].no+' '+esc(x.r.horses[0].nm))).join('')+'<p>1番人気をAIが3番手以下にしたレース。学習していない年の成績では、勝つ回数は1番人気のほうが多い。</p></section>';
  const lo=[]; ai.forEach(r=>r.horses.slice(0,5).forEach(x=>{if(x.nk>=6)lo.push([r,x]);})); lo.sort((p,q)=>(q[1].p||0)-(p[1].p||0));
  if(lo.length) h+='<section class="bx b"><h3>人気薄の印（6番人気以下）</h3>'+lo.slice(0,5).map(q=>bz(q[0],'印',q[1],q[1].o.toFixed(1)+'倍','s',q[1].p!=null?'・3着以内'+q[1].p+'%':'')).join('')+'<p>AI上位5頭のうち人気のない馬。3着以内の見込みが高い順。</p></section>';
  [[FB.jk,'乗れてる騎手','鞍'],[FB.tk,'乗れてる厩舎','頭']].forEach(q0=>{ if(q0[0].length) h+='<section class="bx b"><h3>'+q0[1]+'</h3>'+q0[0].map(x=>{const r=R.find(q=>q.v+q.r+'R'===x.rc); return '<button type="button" class="bz s" data-k="'+(r?r.k:'')+'"><em style="font-size:12px;white-space:nowrap">'+esc(x.j)+'</em><span><b>'+esc(x.rc+' '+x.m)+'</b><small>3着以内 '+x.t+'回／'+x.n+q0[2]+'（いつもどおりなら'+Math.round(x.x)+'回）</small></span><i class="num">+'+Math.round(x.t-x.x)+'</i></button>';}).join('')+'<p>直近60日。馬の力といつもの腕から見込まれる回数より、どれだけ多く3着以内に来たか。AIの勝率にも入っています。</p></section>'; });
  h+='</div><div class="sh">全レースの印<small>左から◎〇▲（色は枠）。数字は◎の勝率</small></div><table class="it"><thead><tr><th style="width:auto">レース</th><th>発走</th><th>◎〇▲</th><th>勝率</th></tr></thead><tbody>'
    +R.map(r=>'<tr><td class="num" style="width:auto;white-space:nowrap;padding:0 8px">'+r.v+r.r+'R</td><td class="num">'+r.t+'</td><td><button type="button" data-k="'+r.k+'" aria-label="'+r.v+r.r+'Rへ"><span class="nk">'+r.horses.slice(0,3).map(x=>WQ(x.no,x.wk)).join('')+'</span></button></td><td class="num">'+Math.round(r.horses[0].w)+'%'+(r.ai?'':'<small>目安</small>')+'</td></tr>').join('')+'</tbody></table>';
  h+='<div class="vt" role="group" aria-label="競馬場">'+vs.map(v=>'<button type="button" data-v="'+v+'">'+v+'</button>').join('')+'</div>'
    +'<p class="fp-n" style="font-size:12.5px;color:var(--muted);margin:9px 0 0;line-height:1.6">馬柱は右が1番。横にすべらせると続きが出ます。馬を押すと下のメモが替わります。印は上から 勝率・力（誰にどれだけの差で勝ち負けしたか）・時計（その日の馬場の速さを直した時計）の順位。力と時計が無いレースは 3着以内の見込み・近走（前3走の秒差の平均）です。</p><div id="sp-races"></div>';
  el.innerHTML=h; buildVenue();
  el.addEventListener('click',e=>{
    const t=e.target.closest('.vt button'); if(t){SV=t.dataset.v; buildVenue(); return;}
    const c=e.target.closest('.hc'); if(c){const art=c.closest('.rc'), rc=R.find(r=>r.k===art.dataset.k); art.querySelectorAll('.hc.on').forEach(x=>x.classList.remove('on')); c.classList.add('on'); art.querySelector('.hk').innerHTML=memoOf(rc,+c.dataset.no); return;}
    const b=e.target.closest('[data-k].bz,.it button'); if(b) goSports(b.dataset.k);
  });
}
function fitName(){ const v=document.getElementById('t1v'); if(!v||!v.offsetParent) return; const H=v.parentNode.clientHeight-62-14-10; v.style.fontSize=Math.min(88,Math.floor(H/v.children.length))+'px'; }
function setView(v,save){
  document.body.dataset.view=v; document.querySelectorAll('.seg button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.view===v?'true':'false'));
  if(v==='sports') fitName();
  if(save){ try{localStorage.setItem('kb-view',v);}catch(e){} }
}
buildSports();
document.querySelector('.seg').addEventListener('click',e=>{const b=e.target.closest('button'); if(b){setView(b.dataset.view,true); window.scrollTo(0,0);}});
{ let v='sports'; try{v=localStorage.getItem('kb-view')||v;}catch(e){} setView(v,false); }
window.addEventListener('resize',fitName);
"""
