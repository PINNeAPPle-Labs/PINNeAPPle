"""Embedded offline viewer for assembled CAD parts."""

VIEWER = r"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>PINNeAPPle · CAD</title>
<style>
body{margin:0;background:radial-gradient(ellipse at center,#254259,#081521);color:#e2f5ff;font:14px system-ui}
canvas{width:100vw;height:100dvh;display:block;touch-action:none}
aside,footer{position:fixed;left:18px;background:#0b1b2cde;padding:14px;border:1px solid #476171;border-radius:12px}
aside{top:18px;max-height:65vh;overflow:auto}footer{bottom:14px;font-size:12px}
select,button{background:#12384c;color:white;padding:7px;border:1px solid #527080;border-radius:6px;margin:10px 0}
b{color:#65e4cd}label{display:block;margin:4px}input{accent-color:#48cdb4;vertical-align:middle}
</style>
<canvas></canvas><aside><b>PINNeAPPle</b> / CAD<br><select></select> <button>Reset</button>
<div id="layers"></div><br>Section X<br><input type=range min=-1 max=1 value=1 step=.001></aside>
<footer>Drag to orbit · Scroll to zoom · Concept model</footer>
<script type=module>
const $=s=>document.querySelector(s), c=$('canvas'), menu=$('select'), cut=$('input'), gl=c.getContext('webgl2');
if(!gl){$('footer').textContent='WebGL 2 required';throw Error('WebGL 2 required')}
const raw=Uint8Array.from(atob('__DATA__'),x=>x.charCodeAt(0));
const {parts,scenes}=await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'))).json();
const program=gl.createProgram();
function shader(type,src){
 const sh=gl.createShader(type);gl.shaderSource(sh,src);gl.compileShader(sh);
 if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh));
 gl.attachShader(program,sh);
}
shader(gl.VERTEX_SHADER,`#version 300 es
layout(location=0) in vec3 pos;
layout(location=1) in vec3 offset;
uniform vec3 center,right,up,eye;
uniform float scale;
out vec3 p;
void main(){p=(pos+offset-center)*scale;gl_Position=vec4(dot(p,right),dot(p,up),-dot(p,eye)*.8,1.);}`);
shader(gl.FRAGMENT_SHADER,`#version 300 es
precision highp float;
in vec3 p;
uniform float slice;
uniform vec3 color;
out vec4 frag;
void main(){
 vec3 n=normalize(cross(dFdx(p),dFdy(p)));
 if(p.x>slice)discard;
 float light=.42+.47*abs(dot(n,normalize(vec3(.3,-.4,1.))))+.23*abs(n.y);
 frag=vec4(color*light,1.);
}`);
gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
gl.useProgram(program);gl.enable(gl.DEPTH_TEST);
const loc=k=>gl.getUniformLocation(program,k),vec=(k,v)=>gl.uniform3fv(loc(k),v);
let items=[],buffers=[],yaw,pitch,zoom;
function draw(){
 const a=c.width/c.height, z=zoom*Math.min(a,1),x=Math.cos(yaw),y=Math.sin(yaw),s=Math.sin(pitch),t=Math.cos(pitch);
 gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
 vec('right',[-y*z/a,x*z/a,0]);vec('up',[-x*s*z,-y*s*z,t*z]);vec('eye',[x*t,y*t,s]);
 gl.uniform1f(loc('slice'),Number(cut.value));
 for(const [vao,n,m,rgb,toggle] of items)if(toggle.checked){
   gl.bindVertexArray(vao);vec('color',rgb);gl.drawElementsInstanced(gl.TRIANGLES,n,gl.UNSIGNED_INT,0,m);
 }
}
function reset(){yaw=-1;pitch=.58;zoom=1.08;cut.value=1;draw()}
function buffer(target,data,index){
 const b=gl.createBuffer();buffers.push(b);gl.bindBuffer(target,b);gl.bufferData(target,data,gl.STATIC_DRAW);
 if(index!==undefined){gl.enableVertexAttribArray(index);gl.vertexAttribPointer(index,3,gl.FLOAT,false,0,0);gl.vertexAttribDivisor(index,index)}
}
function scene(){
 for(const [vao] of items)gl.deleteVertexArray(vao);
 buffers.forEach(b=>gl.deleteBuffer(b));items=[];buffers=[];$('#layers').replaceChildren();
 const groups=new Map(),lo=[Infinity,Infinity,Infinity],hi=lo.map(v=>-v),labels=new Map();
 for(const [k,...xyz] of scenes[menu.value]){
   if(!groups.has(k))groups.set(k,[]);groups.get(k).push(...xyz);
 }
 for(const [key,offsets] of groups)for(const [label,col,verts,indices,num] of parts[key]){
   const vao=gl.createVertexArray();gl.bindVertexArray(vao);
   buffer(gl.ARRAY_BUFFER,new Float32Array(verts),0);buffer(gl.ARRAY_BUFFER,new Float32Array(offsets),1);
   buffer(gl.ELEMENT_ARRAY_BUFFER,new Uint32Array(indices));
   const mn=[Infinity,Infinity,Infinity],mx=mn.map(v=>-v);
   verts.forEach((v,i)=>{let j=i%3;mn[j]=Math.min(mn[j],v);mx[j]=Math.max(mx[j],v)});
   offsets.forEach((v,i)=>{let j=i%3;lo[j]=Math.min(lo[j],mn[j]+v);hi[j]=Math.max(hi[j],mx[j]+v)});
   if(!labels.has(label)){
     const row=document.createElement('label'),box=document.createElement('input'),span=document.createElement('span');
     box.type='checkbox';box.checked=true;box.onchange=draw;row.append(box,span);$('#layers').append(row);
     labels.set(label,{box,span,count:0});
   }
   const l=labels.get(label);l.count+=num*offsets.length/3;l.span.textContent=label+' · '+l.count;
   items.push([vao,indices.length,offsets.length/3,col.match(/../g).map(x=>parseInt(x,16)/255),l.box]);
 }
 vec('center',lo.map((v,j)=>(v+hi[j])/2));gl.uniform1f(loc('scale'),2/Math.hypot(...hi.map((v,j)=>v-lo[j])));reset();
}
for(const name of Object.keys(scenes))menu.add(new Option(name,name));
menu.onchange=scene;cut.oninput=draw;$('button').onclick=reset;
c.onpointerdown=e=>c.setPointerCapture(e.pointerId);
c.onpointermove=e=>{if(c.hasPointerCapture(e.pointerId)){yaw-=e.movementX*.009;pitch=Math.max(-1.56,Math.min(1.56,pitch+e.movementY*.009));draw()}};
c.onwheel=e=>{zoom=Math.max(.15,Math.min(60,zoom*Math.exp(-e.deltaY*.001)));draw()};
window.onresize=()=>{c.width=innerWidth*devicePixelRatio;c.height=innerHeight*devicePixelRatio;gl.viewport(0,0,c.width,c.height);draw()};
scene();window.onresize();
</script>"""
