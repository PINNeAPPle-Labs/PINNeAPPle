"""A same-origin query panel using Studio job polling."""
from fastapi import HTTPException
from fastapi.responses import HTMLResponse, Response


def register_ask(router, queue):
    @router.head("/ask", status_code=204)
    def available():
        return Response(status_code=204)

    @router.get("/ask.css")
    def ask_style():
        return Response(STYLE, media_type="text/css")

    @router.get("/ask", response_class=HTMLResponse)
    def ask_page():
        return PAGE

    @router.get("/ask.js")
    def ask_script():
        return Response(SCRIPT, media_type="text/javascript")

    @router.post("/ask", status_code=202)
    def submit_ask(body: dict):
        query = body.get("query")
        if not isinstance(query, str) or not query.strip() or len(query) > 160:
            raise HTTPException(422, "Expected a query of 1–160 characters")
        params = {"query": query}
        if "csv_text" in body or query.strip().lower() == "sindy csv":
            raw = body.get("csv_text")
            if (query.strip().lower() != "sindy csv" or not isinstance(raw, str)
                    or not raw.strip() or len(raw.encode()) > 65536):
                raise HTTPException(422, "Expected sindy csv with up to 64 KiB of CSV text")
            params["csv_text"] = raw
        try:
            return {"job_id": queue().submit("ask", params, max_seconds=30)}
        except KeyError:
            raise HTTPException(503, "Ask worker unavailable") from None


PAGE = """<!doctype html>
<html lang="pt-BR"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PINNeAPPle Ask</title>
<link rel="stylesheet" href="ask.css"><main><header>PINNeAPPle / ASK</header><h1>O que você quer calcular?</h1>
<form><input id="question" aria-label="Consulta" maxlength="160" required value="pêndulo 1 m a 60 graus">
<button>Calcular</button></form><details><summary>Descobrir equações de um CSV</summary>
<p>Para séries temporais, use t,x ou t,x,y ou t,x,y,z e 100 a 1000 amostras.
Para campos 1D, use t seguido de 33 a 81 posições numéricas no cabeçalho e 50 a 160 tempos.
Use intervalos uniformes, separador vírgula e ponto decimal. Até 64 KiB, UTF-8.
Os últimos 20% dos tempos são reservados para teste.</p>
<p>Exemplos sintéticos <button id="oscillator">Baixar oscilador</button>
<button id="diffusion">Baixar difusão</button></p><p>
A fila do Studio armazena o arquivo e o resultado. Envie apenas dados autorizados.</p>
<input type="file" id="csv" accept=".csv,text/csv" aria-label="Série temporal CSV">
<button id="fit">Ajustar equação</button></details><nav aria-label="Exemplos"></nav><p role="status" id="message"></p>
<article hidden><small id="method"></small><h2></h2><div id="domain"></div>
<label id="seriesBox" hidden>Variável <select id="series"></select></label><p id="label"></p><canvas role="img"></canvas><output id="sample"></output>
<figure id="membrane" hidden><canvas id="map" role="img" aria-label="Deslocamento da membrana"></canvas>
<figcaption>Membrana de 1 m × 1 m · azul −1 / branco 0 / vermelho +1</figcaption>
<output id="probe"></output></figure><figure id="phasePanel" hidden><figcaption id="phaseTitle"></figcaption>
<canvas id="phase" role="img" aria-labelledby="phaseTitle"></canvas>
<button id="rotate">Restaurar vista</button></figure><ol></ol><small id="ref"></small>
<p><button id="download">Salvar JSON</button></p></article>
<footer>Consultas experimentais · Use os exemplos como modelo. Em luz radial, M é o raio gravitacional GM/c².</footer>
</main><script src="ask.js"></script></html>"""

SCRIPT = """
const $ = s => document.querySelector(s);
const examples = ['resolva x^2=4','derive sin(x)','integral x^2','pêndulo 1 m a 60 graus',
                  'luz radial 4M até 14M','colisão de ondas 0.2 0.3','compare ondas',
                  'converta 2,5 MPa para bar','constante G','autovalores [[2,1],[1,2]]',
                  'EDO dx/dt=x*(1-x); x(0)=0.1; t=10',
                  'sistema [[0,1],[-1,0]]; x0=[1,0]; t=6.28',
                  'calor alpha=0.01 t=1','rabi omega=2 delta=0 t=1.570796',
                  'onda 1d c=1 t=0.25','onda 2d c=1 t=0.25','Schrödinger t=0.1','burgers nu=0.1 t=1',
                  'lorenz rho=28 t=60','Rössler c=5.7 t=60','bifurcação logística',
                  'pinn calor alpha=0.01 t=1','difusividade dt=1 [10,9.06,8.21,7.44,6.74]','sindy logística','pinn completa calor alpha=0.01 t=1'];
let current;
for (const text of examples) {
  const b = document.createElement('button'); b.textContent = text;
  b.onclick = () => { $('#question').value = text; $('form').requestSubmit(); };
  $('nav').append(b);
}
function draw() {
  const c=$('canvas'), plot=current?.plot;
  if (!plot || $('article').hidden) return;
  const W=c.clientWidth,H=250,d=devicePixelRatio;
  c.width=W*d; c.height=H*d;
  const ctx=c.getContext('2d'); ctx.scale(d,d);
  const series=plot.second?[plot.y,plot.second]:[plot.y];
  const lo=Math.min(...series.flat()),hi=Math.max(...series.flat()),fmt=n=>Number(n.toPrecision(4)).toString();
  ctx.font='12px system-ui';ctx.fillStyle='#48636b';ctx.strokeStyle='#dfe9e8';
  for(let i=0;i<=4;i++){
    const y=14+i*50;ctx.fillText(fmt(hi-(hi-lo)*i/4),0,y+4);
    ctx.beginPath();ctx.moveTo(72,y);ctx.lineTo(W-12,y);ctx.stroke();
  }
  ctx.fillText(fmt(plot.x[0]),72,237);ctx.textAlign='right';ctx.fillText(fmt(plot.x.at(-1)),W-12,237);
  series.forEach((values,j)=>{
    ctx.beginPath();ctx.strokeStyle=j?'#db6b22':'#08776c';ctx.lineWidth=2.5;
    values.forEach((v,i)=>ctx.lineTo(72+(W-84)*i/(values.length-1),hi===lo?114:14+200*(hi-v)/(hi-lo)));
    ctx.stroke();
  });
}
window.addEventListener('resize',draw);
$('canvas').onpointermove=e=>{
  const p=current?.plot;
  if(!p)return;
  const f=Math.max(0,Math.min(1,(e.offsetX-72)/Math.max(1,e.target.clientWidth-84)));
  const i=Math.round(f*(p.x.length-1));
  const values=[p.x[i],p.y[i]];
  if(p.second)values.push(p.second[i]);
  $('#sample').textContent=values.map(v=>Number(v.toPrecision(7))).join(' · ');
};
function showMap(field) {
  $('#membrane').hidden=!field;
  $('#probe').textContent='';
  if(!field)return;
  const map=$('#map'), n=field.length;
  map.width=n; map.height=n;
  const ctx=map.getContext('2d'), im=ctx.createImageData(n,n);
  field.forEach((row,y)=>row.forEach((v,x)=>{
    const fade=Math.round(255*(1-Math.min(1,Math.abs(v))));
    im.data.set([v>0?255:fade,fade,v<0?255:fade,255],4*((n-1-y)*n+x));
  }));
  ctx.putImageData(im,0,0);
  map.onpointermove=e=>{
    const index=z=>Math.min(n-1,Math.max(0,Math.floor(z*n)));
    const x=index(e.offsetX/map.clientWidth), y=n-1-index(e.offsetY/map.clientHeight);
    $('#probe').textContent='x = '+(x/(n-1)).toFixed(3)+' m · y = '+(y/(n-1)).toFixed(3)+' m · u = '+field[y][x].toPrecision(6);
  };
}
function showPhase(a) {
  const canvas=$('#phase'), orbit=a.trajectory, scan=a.bifurcation;
  $('#phasePanel').hidden=!(orbit||scan);
  $('#rotate').hidden=!orbit;
  canvas.onpointerdown=canvas.onpointermove=canvas.onpointerup=null;
  $('#rotate').onclick=null;
  if(!orbit&&!scan)return;
  const ctx=canvas.getContext('2d');
  canvas.width=840; canvas.height=600;
  if(scan){
    $('#phaseTitle').textContent='Bifurcação · 64 amostras por r';
    ctx.fillStyle='#07695c99';
    scan.forEach((column,i)=>column.forEach(v=>ctx.fillRect(50+760*i/(scan.length-1),545-515*v,2,2)));
    ctx.fillStyle='#294454';ctx.font='22px system-ui';
    for(let k=0;k<=3;k++)ctx.fillText((2.5+k/2).toFixed(1),34+760*k/3,578);
    ctx.fillText('r',421,578);ctx.fillText('1',18,40);ctx.fillText('0',18,550);ctx.fillText('x',15,290);
    return;
  }
  $('#phaseTitle').textContent='Trajetória 3D · arraste para girar · T = '+a.inputs.duration;
  const center=[0,1,2].map(j=>{
    const values=orbit.map(p=>p[j]);
    return (Math.min(...values)+Math.max(...values))/2;
  });
  const pts=orbit.map(p=>p.map((v,j)=>v-center[j]));
  const scale=265/Math.max(1e-12,...pts.map(p=>Math.hypot(...p)));
  let yaw=0.3,pitch=0.42,last=null;
  function render(){
    const c=Math.cos(yaw),s=Math.sin(yaw),u=Math.cos(pitch),v=Math.sin(pitch);
    const project=([x,y,z],k)=>[420+k*(c*x-s*y),300-k*(u*z+v*(s*x+c*y))];
    ctx.clearRect(0,0,840,600);
    ctx.lineWidth=1.6;
    ctx.beginPath();
    pts.forEach(p=>ctx.lineTo(...project(p,scale)));
    ctx.strokeStyle='#08776c';ctx.stroke();
    ctx.font='20px system-ui';
    ['x','y','z'].forEach((l,i)=>{
      const axis=[0,0,0];axis[i]=1;
      const [x,y]=project(axis,40);
      ctx.strokeStyle=ctx.fillStyle=['#ac492a','#295494','#754389'][i];
      ctx.beginPath();ctx.moveTo(75,510);ctx.lineTo(x-345,y+210);ctx.stroke();
      ctx.fillText(l,x-340,y+210);
    });
  }
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);last=[e.clientX,e.clientY];};
  canvas.onpointermove=e=>{
    if(!last)return;
    yaw+=(e.clientX-last[0])*0.012;pitch+=(e.clientY-last[1])*0.012;
    last=[e.clientX,e.clientY];render();
  };
  canvas.onpointerup=canvas.onpointercancel=()=>{last=null;};
  $('#rotate').onclick=()=>{yaw=0.3;pitch=0.42;render();};
  render();
}
function exampleCSV(field) {
  const line = row => row.map(n=>Number(n.toPrecision(12))).join(',');
  if(!field){
    const rows=['t,x,y'];
    for(let i=0;i<=300;i++){
      const t=i/30;
      rows.push(line([t,Math.cos(t),-Math.sin(t)]));
    }
    return rows.join('\\n');
  }
  const xs=Array.from({length:49},(_,i)=>i/48);
  const rows=['t,'+line(xs)];
  for(let i=0;i<=64;i++){
    const t=i/64;
    const values=xs.map(x=>[1,2,3].reduce((sum,k)=>
      sum+Math.sin(k*Math.PI*x)*Math.exp(-0.03*(k*Math.PI)**2*t)/k,0));
    rows.push(line([t,...values]));
  }
  return rows.join('\\n');
}
for(const id of ['oscillator','diffusion']){
  $('#'+id).onclick=()=>{
    const link=document.createElement('a');
    link.href=URL.createObjectURL(new Blob([exampleCSV(id==='diffusion')],{type:'text/csv'}));
    link.download=id+'.csv';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  };
}
function display(a) {
  showPhase(a);
  showMap(a.field);
  current=a; $('#sample').textContent=''; $('article').hidden=false; $('#method').textContent=a.method+' · '+a.query;
  if(a.numerical_status) $('#method').textContent+=' · Checagem numérica '+a.numerical_status;
  $('h2').textContent=(typeof a.result==='number'?Number(a.result.toPrecision(10)):a.result)+' '+(a.units||'');
  $('#domain').textContent=a.domain; $('#ref').textContent=a.reference||'';
  $('ol').replaceChildren();
  for(const step of a.steps){const li=document.createElement('li');li.textContent=step;$('ol').append(li);}
  const selector=$('#series');
  $('#seriesBox').hidden=!a.series;
  selector.replaceChildren();
  for(const key of Object.keys(a.series||{})) selector.append(new Option(key,key));
  selector.onchange=()=>{
    a.plot=a.series[selector.value];
    $('#label').textContent=a.plot.label;
    $('#sample').textContent='';
    $('canvas').setAttribute('aria-label',a.plot.label);
    draw();
  };
  $('#label').textContent=a.plot?.label||''; $('canvas').hidden=!a.plot;
  $('canvas').setAttribute('aria-label',a.plot?.label||''); draw();
}
$('#download').onclick=()=>{
  const link=document.createElement('a');
  link.href=URL.createObjectURL(new Blob([JSON.stringify(current,null,2)],{type:'application/json'}));
  link.download='pinneapple-ask.json';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
$('#fit').onclick=()=>{$('#question').value='sindy csv';$('form').requestSubmit();};
$('form').onsubmit=async e=>{
  e.preventDefault();const msg=$('#message');$('article').hidden=true;msg.textContent='Calculando…';
  const buttons=document.querySelectorAll('button');buttons.forEach(b=>b.disabled=true);
  try {
    const payload={query:$('#question').value};
    if(payload.query.trim().toLowerCase()==='sindy csv'){
      const file=$('#csv').files[0];
      if(!file||file.size>65536)throw Error('Escolha um CSV de até 64 KiB.');
      payload.csv_text=await file.text();
    }
    const r=await fetch('ask',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify(payload)});
    if(!r.ok) throw Error('Não foi possível enviar a consulta. HTTP '+r.status);
    const {job_id}=await r.json();
    for(let i=0;i<120;i++){
      await new Promise(resolve=>setTimeout(resolve,500));
      const response=await fetch('jobs/'+encodeURIComponent(job_id));
      if(!response.ok) throw Error('Falha ao consultar o cálculo.');
      const job=await response.json();
      if(job.status==='done'){display(job.result);msg.textContent='';return;}
      if(job.status==='cancelled')throw Error('Consulta cancelada.');
      if(job.status==='failed'){
        const reason=String(job.error||'');
        if(reason.startsWith('ValueError: CSV:'))throw Error(reason.slice(12));
        if(reason.includes('singular matrix'))throw Error('A matriz é singular e não possui inversa.');
        if(reason.includes('cannot convert'))throw Error('As unidades têm dimensões incompatíveis.');
        if(reason.includes('integration limits'))throw Error('A integração excedeu os limites. Reduza o tempo final.');
        throw Error('Confira os parâmetros e o formato dos exemplos.');
      }
    }
    throw Error('Tempo de espera excedido. Identificador '+job_id);
  }catch(err){msg.textContent=err.message;}
  finally{buttons.forEach(b=>b.disabled=false);}
};
"""

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f5f7f6;color:#132d35;font:16px/1.55 system-ui}
main{max-width:900px;margin:5vh auto;padding:20px}header{color:#12665c;font-weight:700;letter-spacing:.12em}
h1{font-size:clamp(28px,5vw,46px);line-height:1.1;letter-spacing:-.04em}
form,nav{display:flex;gap:8px;flex-wrap:wrap}input,button{font:inherit;border:1px solid #cad8d5;
border-radius:10px;padding:12px;background:white;color:inherit}input{min-width:0;flex:1 1 230px}
button{cursor:pointer}button:hover{border-color:#08756a}form button{background:#08645c;color:white}
nav button{font-size:14px;padding:6px 10px}nav{margin:14px 0}article{padding:22px;background:white;
border-radius:16px;border:1px solid #dbe4e2;overflow-wrap:anywhere}h2{margin:6px 0;font-size:32px}
canvas{width:100%;height:250px}#phasePanel{margin:14px 0}#phase{height:auto;touch-action:none}#map{width:min(100%,420px);height:auto}#membrane{margin:16px 0;text-align:center}small,footer{color:#49636a}footer{margin-top:25px}
"""
