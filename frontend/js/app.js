'use strict';
const $=id=>document.getElementById(id);
const icon=name=>'<svg class="i" aria-hidden="true" viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round">'+icons[name]+'</svg>';
document.querySelectorAll('[data-i]').forEach(n=>n.outerHTML=icon(n.dataset.i));
const {rows,cutoff,intercept}=examplesData;
const features=['ProstT5','DPLM-2','CTDD','CKSAAGP','POS'], models=['XGBoost','RABIT','DoC'];
const percent=x=>(100*x).toFixed(2)+'%', cls=x=>x.p>cutoff?'ACP':'Non-ACP';
const escapeText=value=>{const el=document.createElement('span');el.textContent=value;return el.innerHTML};
const nameOf=r=>escapeText(computed?r.id:r.id.replace('DCTPep_','').replace(/^NEG\|SwissProt\|(.+)\|len\d+\|start(\d+)$/,'$1 · $2'));
const fmt=n=>(n>=0?'+':'−')+Math.abs(n).toFixed(4);
const fasta=rs=>rs.map(r=>'>'+r.id+'\n'+r.sequence).join('\n');
const historyRows=[];
let batch=false,table=false,shown=[],active=0,inputs=[rows[0].sequence,''];
function tab(a,b,state){
 $(a).setAttribute('aria-pressed',String(!state));$(b).setAttribute('aria-pressed',String(state));
}
function validate(){
 const raw=$('sequence').value.trim(), chunks=raw.split(/^>/m);
 if(!raw)return {message:batch?'Upload or paste FASTA':'Enter a sequence'};
 if(batch&&!raw.startsWith('>'))return {message:'Start each FASTA record with >'};
 if(!batch&&chunks.length>2)return {message:'Switch to batch for multiple records'};
 if(chunks.length>1 && chunks.shift().trim())return {message:'Check the FASTA header'};
 if(chunks.length>500)return {message:'Limit: 500 records'};
 let seqs=[],records=[];
 for(const entry of chunks){
  let lines=entry.split(/\r?\n/);
  const id=raw.startsWith('>')?lines.shift().trim():'Sequence_'+(records.length+1);
  if(!id||id.length>256||/[\x00-\x1F\x7F]/.test(id))return {message:'Use identifiers of 1–256 printable characters'};
  let seq=lines.join('').replace(/\s/g,'').toUpperCase();
  if(seq.length<5||seq.length>1022)return {message:'Use 5–1,022 residues per sequence'};
  if(/[^ACDEFGHIKLMNPQRSTVWY]/.test(seq))return {message:'Use the 20 standard amino acids'};
  seqs.push(seq);records.push({id,sequence:seq});
 }
 return {seqs,records}
}
function blank(message){
 $('answer').innerHTML='<div class="empty">'+icon('FlaskConical')+'<h3>Local prediction</h3><p>'+message+'</p><button class="mini" id="load">Load '+(batch?'example batch':'an example')+'</button></div>';
 $('load').onclick=()=>load(batch?rows:[rows[0]]);
 $('export').disabled=true;$('explain').hidden=true;shown=[];
}
function edit(){
 $('resultTitle').textContent=batch?'Batch results':'Prediction result';
 const {seqs,message}=validate(),empty=!$('sequence').value.trim();
 $('validation').className=message&&!empty?'invalid':'';
 $('validation').innerHTML=message||icon('CircleCheck')+(batch?'Valid FASTA':'Valid sequence');
 $('length').textContent=seqs?(batch?seqs.length+' sequences':seqs[0].length+' residues'):'';
 $('submit').disabled=!!message||running;
 blank('Enter a sequence or load an example, then run prediction.');
}
function mode(b){
 if(running)return;
 inputs[+batch]=$('sequence').value;batch=b;tab('single','batch',b);$('sequence').value=inputs[+b];
 $('sequence').placeholder=b?'>Peptide_1\nPaste FASTA or drop a file here':'Paste a peptide sequence';
 $('upload').hidden=!b;$('label').textContent=b?'FASTA sequences':'Amino acid sequence';
 $('resultTitle').textContent=b?'Batch results':'Prediction result';
 $('submit').querySelector('span').textContent=b?'Run predictions':'Run prediction';
 edit();
}
let running=false;
function load(rs,live=false){
 if(running)return;
 $('sequence').value=batch?fasta(rs):rs[0].sequence;
 edit();show(rs,live);
}
let computed=false;
function show(rs,live){
 computed=live;
 shown=rs;active=0;$('export').disabled=false;$('explain').hidden=false;
 $('resultTitle').textContent=(live?'':'Example · ')+(batch?'Batch results':'Prediction result');
 const last=historyRows[0];
 if(!last||last.live!==live||last.batch!==batch||fasta(last.rs)!==fasta(shown)){
  historyRows.unshift({rs:shown,at:new Date().toLocaleTimeString(),batch,live});
  if(historyRows.length>30)historyRows.pop();
 }
 render();
}
function lock(on){
 running=on;menu(false);
 for(const id of ['submit','single','batch','examples','clear','upload','sequence','file'])$(id).disabled=on;
 $('submit').querySelector('span').textContent=on?'Predicting…':batch?'Run predictions':'Run prediction';
 $('answer').setAttribute('aria-busy',String(on));
}
async function submit(){
 const {records}=validate();if(!records||running)return;
 if(location.protocol==='file:'){blank('Launch Start_Predictor.bat to run local predictions.');return}
 lock(true);
 $('export').disabled=true;$('explain').hidden=true;shown=[];
 $('answer').innerHTML='<div class="empty" role="status">'+icon('Activity')+'<h3 id="stage">Starting local inference</h3><p>Loading the two encoders in turn can take several minutes. Keep this tab open.</p></div>';
 const stage=$('stage');
 const timer=setInterval(async()=>{
  try{const state=await (await fetch('/api/status')).json();if(state.busy)stage.textContent=state.stage}catch{}
 },1200);
 try{
  const res=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({records})});
  const result=await res.json();
  if(!res.ok)throw new Error(typeof result.detail==='string'?result.detail:'Check FASTA IDs and sequences.');
  if(result.cutoff!==cutoff||result.intercept!==intercept||result.rows.length!==records.length)throw new Error('Model and interface versions differ.');
  show(result.rows,true);
 }catch(err){
  blank(err instanceof TypeError?'Cannot reach the local service. Check the predictor console.':escapeText(err.message));
 }finally{
  clearInterval(timer);lock(false);
 }
}
const ticks=Array.from({length:64},(_,n)=>'<line x1="90" x2="90" y1="25" y2="'+(n%4===0?31:28)+'" stroke="#bbcbd8" stroke-width="1.1" transform="rotate('+n*360/64+' 90 90)"/>').join('');
function gauge(r){
 const positive=r.p>cutoff,pct=percent(r.p).slice(0,-1);
 return '<div class="gauge"><svg viewBox="0 0 180 180" aria-hidden="true"><defs><linearGradient id="teal" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#17c6af"/><stop offset="1" stop-color="#00847c"/></linearGradient></defs><circle cx="90" cy="90" r="77" fill="none" stroke="#e8f0f3" stroke-width="14"/><circle cx="90" cy="90" r="77" stroke-linecap="round" stroke="'+(positive?'url(#teal)':'#7773c9')+'" stroke-width="14" fill="none" pathLength="100" stroke-dasharray="'+(r.p*100)+' 100" transform="rotate(-90 90 90)"/>'+ticks+'</svg><div><b class="big">'+pct+'<small>%</small></b><span>ACP probability</span></div></div>';
}
function render(){
 const r=shown[active],pos=r.p>cutoff;
 if(!batch){
 $('answer').innerHTML='<div class="result">'+gauge(r)+'<div class="metrics"><span class="verdict '+(!pos?'negative':'')+'">'+icon(pos?'CircleCheck':'CircleMinus')+cls(r)+'</span><h3>'+(pos?'Anticancer peptide':'Non-anticancer peptide')+'</h3><p>Decision threshold &nbsp;<strong>'+cutoff.toFixed(5)+'</strong></p><div class="provenance">'+icon('Database')+(computed?'Local · ':'ACP997 · ')+nameOf(r)+'</div></div></div><div class="models"><h4>Base classifier probabilities</h4>'+models.map((m,i)=>'<div class="model"><span>'+m+'</span><div class="track"><div style="background:'+['#4485d8','#8b6bce','#27ac9d'][i]+';width:'+100*r.base[i]+'%"></div></div><b>'+percent(r.base[i])+'</b></div>').join('')+'</div>';
 }else{
 $('answer').innerHTML='<p class="note">'+shown.length+(computed?' local predictions':' saved examples')+' · Select a row to view contributions.</p><div class="list">'+shown.map((row,i)=>'<button class="record '+(i===active?'selected':'')+'" data-row="'+i+'"><span>'+nameOf(row)+'</span><span>'+percent(row.p)+'</span><span class="verdict '+(row.p<=cutoff?'negative':'')+'">'+cls(row)+'</span></button>').join('')+'</div>';
 $('answer').querySelectorAll('[data-row]').forEach(btn=>btn.onclick=()=>{active=Number(btn.dataset.row);render()});
 }
 plot()
}
function plot(){
 const r=shown[active];if(!r)return;
 const extent=Math.ceil(Math.max(...r.net.map(Math.abs))*1.27*2)/2;
 let details='<div class="legend"><span><b style="background:#11a698"></b>Positive</span><span><b style="background:#ef9351"></b>Negative</span></div>';
 if(table)details='<table><thead><tr><th>Feature block</th><th>Net contribution</th><th>Effect on ACP score</th></tr></thead><tbody>'+r.net.map((v,i)=>'<tr><td>'+features[i]+'</td><td>'+fmt(v)+'</td><td>'+(v>0?'Increase':'Decrease')+'</td></tr>').join('')+'</tbody></table>';
 else details+=r.net.map((v,i)=>'<div class="chartrow"><span>'+features[i]+'</span><div class="axis"><div class="bar '+(v<0?'neg':'')+'" style="width:'+50*Math.abs(v)/extent+'%"><span>'+fmt(v)+'</span></div></div></div>').join('')+'<div class="numbers">'+[-1,-.5,0,.5,1].map(v=>'<span>'+v*extent+'</span>').join('')+'</div>';
 $('plot').innerHTML=details+'<p class="note">'+nameOf(r)+' · Net contributions to the final logit &nbsp; / &nbsp; Intercept '+intercept.toFixed(4)+' &nbsp; / &nbsp; Final logit '+(r.net.reduce((a,b)=>a+b,intercept)).toFixed(4)+'</p>';
}
$('single').onclick=()=>mode(false);$('batch').onclick=()=>mode(true);
$('chart').onclick=()=>{table=false;tab('chart','table',table);plot()};
$('table').onclick=()=>{table=true;tab('chart','table',table);plot()};
$('clear').onclick=()=>{$('sequence').value='';edit();$('sequence').focus()};
$('sequence').oninput=edit;$('submit').onclick=submit;
$('sequence').onkeydown=e=>{if(e.ctrlKey&&e.key==='Enter')submit()};
function menu(open){
 $('examples').setAttribute('aria-expanded',String(open));$('menu').hidden=!open;
 if(!open)return;
 const choices=batch?[rows,...rows.map(r=>[r])]:rows.map(r=>[r]);
 $('menu').innerHTML=choices.map(rs=>'<button>'+(rs.length===1?nameOf(rs[0]):'All four examples')+'<small>'+(rs.length===1?rs[0].sequence.length+' aa':'FASTA')+'</small></button>').join('');
 [...$('menu').children].forEach((btn,i)=>btn.onclick=()=>{menu(false);load(choices[i])})
}
$('examples').onclick=()=>menu($('menu').hidden);
document.addEventListener('click',e=>{if(!e.target.closest('.holder'))menu(false)});
document.addEventListener('keydown',e=>{if(e.key==='Escape')menu(false)});
async function upload(file){
 if(!file||running)return;
 if(file.size>1048576)return dialog('File too large','Select a FASTA file smaller than 1 MB.');
 const value=await file.text();if(running)return;mode(true);$('sequence').value=value;edit()
}
$('upload').onclick=()=>$('file').click();
$('file').onchange=()=>{upload($('file').files[0]);$('file').value=''};
$('sequence').ondragover=e=>e.preventDefault();$('sequence').ondrop=e=>{if(e.dataTransfer.files.length){e.preventDefault();upload(e.dataTransfer.files[0])}};
$('export').onclick=()=>{
 const csv=x=>'"'+String(x).replace(/"/g,'""')+'"';
 const safeId=id=>/^[=+@-]/.test(id)?"'"+id:id;
 const rows=[['Source','ID','Sequence','ACP_probability','Threshold','Class',...models,...features.map(x=>x+'_net_logit'),'Intercept'],...shown.map(r=>[computed?'Local inference':'Saved example',safeId(r.id),r.sequence,r.p,cutoff,cls(r),...r.base,...r.net,intercept])];
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.map(row=>row.map(csv).join(',')).join('\r\n')],{type:'text/csv'}));
 a.download=computed?'ACP-HybridXStack_predictions.csv':'ACP-HybridXStack_examples.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1500)
};
function dialog(title,body){$('modalTitle').textContent=title;$('content').innerHTML=body;$('modal').showModal()}
$('dismiss').onclick=()=>$('modal').close();
$('guide').onclick=$('help').onclick=()=>dialog('Using the predictor','<p>Enter a sequence or upload up to 500 FASTA records. Each must have 5–1,022 standard amino acids. DPLM-2 uses the first 512 residues.</p><p>Examples open saved ACP997 results. Run prediction computes new results locally, including for examples. Keep the console open. The two large encoders load in sequence for each run.</p><p>Select a row to see its contributions. Export CSV includes probabilities and logit contributions. Refreshing clears the local history.</p>');
$('info').onclick=()=>dialog('Feature contributions','<p>Each bar sums the three standardized block attributions multiplied by their logistic regression coefficients. Teal increases the ACP logit. Orange decreases it.</p><p>Add all five values to the intercept and apply the sigmoid function to obtain the ACP probability. Contributions describe this model’s decision, not biological mechanisms.</p>');
function route(){
 const pages=['predictor','about','history'],page=pages.includes(location.hash.slice(1))?location.hash.slice(1):'predictor';
 pages.forEach(id=>$(id).hidden=id!==page);
 document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('active',a.hash==='#'+page));
 if(page==='history'){
 $('history').innerHTML='<h1>Prediction history</h1><p>Results from this session. Refreshing clears this list.</p><div class="card">'+(historyRows.length?historyRows.map(({rs,at,batch,live})=>'<button class="record"><span>'+at+'</span><span>'+(live?'Local · ':'Example · ')+(batch?rs.length+' FASTA records':escapeText(rs[0].id))+'</span>'+icon('ArrowUpRight')+'</button>').join(''):'No recent results.')+'</div>';
 [...$('history').querySelectorAll('button')].forEach((b,i)=>b.onclick=()=>{if(running)return;const h=historyRows[i];mode(h.batch);load(h.rs,h.live);location.hash='predictor'})
 }
 window.scrollTo(0,0)
}
$('about').innerHTML='<h1>About ACP-HybridXStack</h1><p>Local predictor for research use</p><section class="card"><h2>From sequence to classification</h2><p>The model combines 700 selected protein language model features from ProstT5 and DPLM-2 with 470 classical descriptors and 1,100 positional features. NWQO balances the training data.</p><p>BA-XStacking combines five blockwise Shapley values from each of XGBoost, RABIT and DoC. Logistic regression converts the 15 standardized values into the final probability. Only probabilities strictly above '+cutoff+' are classified as ACP.</p><h2>Local inference</h2><p>Examples show four saved ACP997 results. Run prediction sends sequences only to the local Python service. Predictions are computational estimates and require experimental confirmation.</p><a class="mini" href="assets/examples.fasta" download>Download example FASTA</a></section>';
window.onhashchange=route;load([rows[0]]);route();
