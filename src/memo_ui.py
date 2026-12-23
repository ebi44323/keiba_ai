"""朝刊アーティファクトの 📝メモ（v2026-12-23b・持ち主だけに見える・書ける）。

- 保存先はアーティファクトのデータベース（capability "db"・場所 memos/・読み書きとも owner だけ）。勝率・◎には使わない。
- 持ち主かどうかは「memos/owner という目印の文書が読めるか」で決める。読めない人・オフラインの HTML（Discord の添付）では何も出さない。
- 1レース1頭につき1文書: {nm 馬名, d 'YYYYMMDD', rc '中山8R', no 馬番, dir 買い/様子見/消し, tags [...], tx 文, at}
- 次に走った結果は、朝刊と一緒に置く results.json（build_race_flags.py: build_memo_results が毎週作る）と馬名で突き合わせる。
  メモそのものはどこにも書き出さない（リポジトリは公開なので）。
"""

MEMO_CSS = """<style>
#memo{margin:12px 0;border:2px solid var(--accent);background:var(--card);padding:11px 13px;font-size:14px;line-height:1.6}
#memo h3{margin:0 0 4px;font-size:16px}#memo p{margin:4px 0;color:var(--muted);font-size:13px}
#memo .ml{display:block;width:100%;text-align:left;border:0;border-top:1px solid var(--line);background:none;color:inherit;font:inherit;padding:9px 0;min-height:44px;cursor:pointer}
#memo .ml small{display:block;color:var(--muted);font-size:13px}
#memo summary{cursor:pointer;padding:10px 0;font-weight:700}
#memo table{width:100%;border-collapse:collapse;font-size:13px;margin:6px 0}#memo td,#memo th{border-top:1px solid var(--line);padding:5px 4px;text-align:right}#memo td:first-child,#memo th:first-child{text-align:left}
.mm{display:block}.mm button{border:1px solid var(--line);background:var(--card);color:var(--ink);font:700 12.5px/1 inherit;font-family:inherit;padding:0 12px;min-height:36px;margin:5px 0 2px;border-radius:8px;cursor:pointer}
.mm .mp{display:block;font-size:12.5px;font-weight:600;white-space:normal;line-height:1.45;border-left:3px solid var(--accent);padding-left:7px;margin-top:4px}
#md{border:0;padding:0;width:min(560px,100%);max-width:100%;max-height:92vh;margin:auto auto 0;background:var(--card);color:var(--ink);border-radius:14px 14px 0 0;overflow:auto}
#md::backdrop{background:rgba(10,12,18,.55)}
#md form{padding:16px 16px calc(18px + env(safe-area-inset-bottom,0px));display:grid;gap:12px}
#md h2{margin:0;font-size:19px;line-height:1.3}#md h2 small{display:block;font-size:13px;color:var(--muted);font-weight:600}
#md fieldset{border:0;margin:0;padding:0;display:flex;flex-wrap:wrap;gap:7px}#md legend{font-size:13px;color:var(--muted);padding:0 0 5px}
#md label.c{position:relative;display:inline-flex}#md label.c input{position:absolute;opacity:0;inset:0;margin:0;cursor:pointer}
#md label.c span{border:1px solid var(--line);border-radius:999px;padding:0 14px;min-height:44px;display:inline-flex;align-items:center;font-size:14.5px;font-weight:700}
#md label.c input:checked+span{background:var(--ink);color:var(--card);border-color:var(--ink)}#md label.c input:focus-visible+span{outline:3px solid var(--accent);outline-offset:2px}
#md textarea{width:100%;font:16px/1.5 inherit;font-family:inherit;padding:9px 11px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--ink)}
#md .bt{display:flex;gap:9px;flex-wrap:wrap}#md .bt button{min-height:46px;padding:0 18px;border-radius:9px;border:1px solid var(--line);background:var(--card);color:var(--ink);font:700 15px inherit;font-family:inherit;cursor:pointer}
#md .bt .go{flex:1;background:var(--ink);color:var(--card)}#md .bt button:disabled{opacity:.5}
#md .er{color:var(--warn);font-size:14px;margin:0}#md .er:empty{display:none}
</style>
"""

MEMO_HTML = """<dialog id="md" aria-labelledby="mdT"><form id="mdF">
<h2 id="mdT"></h2>
<fieldset><legend>次に走るとき</legend><label class="c"><input type="radio" name="dir" value="買い"><span>買い</span></label><label class="c"><input type="radio" name="dir" value="様子見"><span>様子見</span></label><label class="c"><input type="radio" name="dir" value="消し"><span>消し</span></label></fieldset>
<fieldset id="mdG"><legend>見えたこと（いくつでも）</legend></fieldset>
<div><textarea id="mdX" rows="2" maxlength="300" aria-label="ひとこと" placeholder="ひとこと（なくてもよい）"></textarea></div>
<p class="er" id="mdE" role="status"></p>
<div class="bt"><button class="go" id="mdS" type="submit">保存</button><button id="mdD" type="button">消す</button><button id="mdC" type="button">閉じる</button></div>
</form></dialog>"""

MEMO_JS = """
(async function(){
  if(!window.claude||!window.claude.use) return;
  const TAGS=['前が壁','外を回された','出遅れ','不利','展開が向かず','脚を余した','まだ余裕','楽な競馬','力負け','太め'];
  const $=i=>document.getElementById(i), E=s=>String(s==null?'':s).replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';');
  const TODAY=(DATE_S.match(/\\d+/g)||[]).map(x=>x.padStart(2,'0')).join('').slice(0,8), MD=d=>+String(d).slice(4,6)+'/'+ +String(d).slice(6,8);
  const key=nm=>TODAY+'-'+Array.from(nm).map(c=>c.codePointAt(0).toString(16)).join('');
  const LS={g(k){try{return localStorage.getItem(k);}catch(e){return null;}},s(k,v){try{v==null?localStorage.removeItem(k):localStorage.setItem(k,v);}catch(e){}}};
  let db=null, M=new Map(), RES=null, cur=null, busy=false, sure=false, dead=false;
  try{ db=await window.claude.use('db'); const o=db&&await db.doc('memos/owner').get(); if(!o||!o.exists) return; }catch(e){ return; }
  const line=m=>'<b>'+E(m.dir||'')+'</b> '+(m.tags||[]).map(E).join('・')+(m.tx?((m.tags||[]).length?'。':'')+E(m.tx):'');
  const past=nm=>Array.from(M.values()).filter(m=>m.nm===nm&&m.d<TODAY).sort((a,b)=>a.d<b.d?1:-1);
  function fill(el){ const nm=el.dataset.nm, now=M.get(key(nm));
    el.innerHTML=past(nm).map(m=>'<span class="mp">📝'+MD(m.d)+' '+E(m.rc)+' '+line(m)+'</span>').join('')+(now?'<span class="mp">📝今日 '+line(now)+'</span>':'')
      +(dead?'':'<button type="button" data-mb="'+E(nm)+'" data-rc="'+E(el.dataset.rc)+'">📝 '+(now?'メモを直す':'メモする')+'</button>'); }
  const paint=all=>document.querySelectorAll(all?'.mm':'.mm:empty').forEach(fill);
  const next=m=>{ const a=RES&&RES.get(m.nm); return a&&a.find(r=>String(r[0])>m.d); };
  function box(){
    const L=Array.from(M.values()).sort((a,b)=>a.d===b.d?(b.at||0)-(a.at||0):a.d<b.d?1:-1), run=[]; let h='<h3>📝 自分のメモ</h3>';
    if(dead) h+='<p>メモの保存先につながりません。開き直すと直ることがあります。</p>';
    R.forEach(rc=>rc.horses.forEach(x=>{ if(past(x.nm).length) run.push([rc,x]); }));
    if(run.length) h+='<p>今日走るメモの馬 '+run.length+'頭</p>'+run.map(([rc,x])=>'<button type="button" class="ml" data-go="'+E(rc.k)+'"><b>'+E(rc.v+rc.r+'R')+' '+E(x.no)+' '+E(x.nm)+'</b>'+past(x.nm).map(m=>'<small>'+MD(m.d)+' '+E(m.rc)+' '+line(m)+'</small>').join('')+'</button>').join('');
    else h+='<p>'+(L.length?'メモした馬は今日は走りません。':'馬の「📝 メモする」から書けます。次に走る日の朝刊に自動で出ます。見えるのは自分だけです。')+'</p>';
    const done=L.map(m=>[m,next(m)]).filter(x=>x[1]);
    if(done.length){ const row=(t,a)=>{ const n=a.length, s=i=>a.reduce((p,x)=>p+(+x[1][i]||0),0); return n?'<tr><td>'+E(t)+'</td><td>'+n+'</td><td>'+a.filter(x=>x[1][1]>0&&x[1][1]<=3).length+'（'+(s(5)/100).toFixed(1)+'）</td><td>'+Math.round(s(3)/n)+'（'+Math.round(s(6)/n)+'）</td><td>'+Math.round(s(4)/n)+'（'+Math.round(s(7)/n)+'）</td></tr>':''; };
      h+='<details open><summary>メモした馬の次走（自動集計）</summary><table class="num"><tr><th></th><th>頭数</th><th>3着以内</th><th>単回</th><th>複回</th></tr>'+['買い','様子見','消し'].map(t=>row(t,done.filter(x=>x[0].dir===t))).join('')
        +TAGS.map(t=>row(t,done.filter(x=>(x[0].tags||[]).includes(t)))).join('')+'</table><p>かっこ内は、同じオッズの馬なら何頭・何％か。30頭くらいまでは運の幅が大きいです。結果は週1回入ります。</p></details>'; }
    if(L.length) h+='<details><summary>メモ一覧（'+L.length+'件）</summary>'+L.slice(0,300).map(m=>{ const n=next(m); return '<div class="ml"><b>'+E(m.nm)+'</b> '+MD(m.d)+' '+E(m.rc)+'<small>'+line(m)+(n?' → '+MD(n[0])+' '+(n[1]?n[1]+'着':'着外')+'（'+E(n[2])+'倍）':'')+'</small></div>'; }).join('')+'</details>';
    const op=Array.from($('memo').querySelectorAll('details')).map(d=>[d.querySelector('summary').textContent.slice(0,4),d.open]);
    $('memo').innerHTML=h; $('memo').hidden=false;
    $('memo').querySelectorAll('details').forEach(d=>{ const o=op.find(x=>x[0]===d.querySelector('summary').textContent.slice(0,4)); if(o) d.open=o[1]; });
  }
  async function results(){ if(RES||!Array.from(M.values()).some(m=>m.d<TODAY)) return; RES=new Map();
    try{ const r=await fetch('results.json'); if(!r.ok) return; (await r.json()).forEach(x=>{ if(!RES.has(x[8])) RES.set(x[8],[]); RES.get(x[8]).push(x); }); RES.forEach(a=>a.sort((p,q)=>p[0]-q[0])); box(); }catch(e){} }
  const val=()=>({dir:(document.querySelector('#md [name=dir]:checked')||{}).value||'様子見', tags:Array.from(document.querySelectorAll('#mdG input:checked')).map(x=>x.value), tx:$('mdX').value.trim()});
  const lock=b=>{ busy=b; ['mdS','mdD'].forEach(i=>$(i).disabled=b); $('mdS').textContent=b?'保存中…':'保存'; };
  function open(nm,k){ const rc=R.find(r=>r.k===k), h=rc&&rc.horses.find(x=>x.nm===nm); if(!h) return;
    cur={id:key(nm),nm:nm,rc:rc.v+rc.r+'R',no:h.no}; const old=M.get(cur.id); let v=old||{};
    try{ v=JSON.parse(LS.g('kb-m-'+cur.id))||v; }catch(e){}
    $('mdT').innerHTML=E(h.no)+' '+E(nm)+'<small>'+E(MD(TODAY)+' '+cur.rc)+'</small>';
    $('mdG').innerHTML='<legend>見えたこと（いくつでも）</legend>'+TAGS.map(t=>'<label class="c"><input type="checkbox" value="'+t+'"'+((v.tags||[]).includes(t)?' checked':'')+'><span>'+t+'</span></label>').join('');
    document.querySelectorAll('#md [name=dir]').forEach(x=>x.checked=x.value===(v.dir||'様子見')); $('mdX').value=v.tx||'';
    $('mdE').textContent=''; $('mdD').hidden=!old; $('mdD').textContent='消す'; sure=false; lock(false); $('md').showModal(); }
  document.addEventListener('click',e=>{ const b=e.target.closest('[data-mb]'); if(b){ e.stopPropagation(); open(b.dataset.mb,b.dataset.rc); return; }
    const g=e.target.closest('#memo [data-go]'); if(g){ if(document.body.dataset.view==='sports') goSports(g.dataset.go); else { const c=$('rc-'+g.dataset.go); if(c) c.scrollIntoView({block:'start'}); } } },true);
  $('md').addEventListener('input',()=>{ if(cur) LS.s('kb-m-'+cur.id,JSON.stringify(val())); });
  $('mdC').addEventListener('click',()=>{ if(!busy) $('md').close(); });
  $('mdD').addEventListener('click',async()=>{ if(busy) return; if(!sure){ sure=true; $('mdD').textContent='本当に消す'; return; }
    lock(true); try{ await db.doc('memos/'+cur.id).delete(); LS.s('kb-m-'+cur.id,null); $('md').close(); }catch(x){ $('mdE').textContent='消せませんでした。もう一度押してください。'; } lock(false); });
  $('mdF').addEventListener('submit',async e=>{ e.preventDefault(); if(busy||!cur) return; const c=cur, v=val(); if(!v.tags.length&&!v.tx&&v.dir==='様子見'){ $('mdE').textContent='何か1つ選ぶか、ひとこと書いてください。'; return; }
    lock(true); $('mdE').textContent=''; try{ await db.doc('memos/'+c.id).set(Object.assign({nm:c.nm,d:TODAY,rc:c.rc,no:c.no,at:Date.now()},v)); LS.s('kb-m-'+c.id,null); $('md').close(); }
    catch(x){ $('mdE').textContent='保存できませんでした。書いた内容は残っています。もう一度押してください。'; } lock(false); });
  db.collection('memos').onSnapshot(s=>{ M=new Map(s.docs.filter(d=>d.id!=='owner').map(d=>[d.id,d.data()])); paint(true); box(); results(); },()=>{ dead=true; paint(true); box(); });
  ['main','sports'].forEach(i=>{ const n=$(i); if(n) new MutationObserver(()=>paint(false)).observe(n,{childList:true,subtree:true}); });
})();
"""
