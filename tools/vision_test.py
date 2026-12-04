#!/usr/bin/env python3
"""Write the line visibility test page: one of four squares has a soft line, and an adaptive
procedure finds the faintest line the viewer sees in each color and direction (Oklab distance).
Open the page in a browser. --short has fewer colors and trials."""

import argparse
import json

# Oklab colors from the owner's 4096x4096 background (chroma scaled by 0.85 to leave headroom).
COLORS = {
    "line 1 green": [
        0.6743,
        -0.1489,
        0.1169
    ],
    "line 2 red": [
        0.621,
        0.1858,
        0.1025
    ],
    "teal": [
        0.493,
        -0.0589,
        -0.0381
    ],
    "orange": [
        0.8594,
        -0.0066,
        0.146
    ],
    "blue": [
        0.5379,
        -0.0158,
        -0.1059
    ],
    "purple": [
        0.6111,
        0.1169,
        -0.1346
    ]
}
SHORT_COLORS = ["line 1 green", "line 2 red", "orange"]

MODEL_JS = r"""// ---- model (also run by the simulation check) ----
const COLORS = __COLORS__;
if (SHORT) for (const n of Object.keys(COLORS)) if (!SHORT_COLORS.includes(n)) delete COLORS[n];
const DIRS = ['saturation','hue','lightness'];
const CONDS = [];
for (const [name,c] of Object.entries(COLORS)) for (const dir of DIRS) CONDS.push({name,base:c,dir});
CONDS.push({name:'grey',base:[0.65,0,0],dir:'red-green'},{name:'grey',base:[0.65,0,0],dir:'blue-yellow'});
const TRIALS = SHORT ? 10 : 14;
const GRID = Array.from({length:60},(_,i)=>0.0015*Math.pow(0.12/0.0015,i/59)); // Oklab distance
const pCorrect = (d,t)=>0.25+(0.75-0.02)*(1-Math.exp(-Math.pow(d/t,2)));
const newState = ()=>({post:GRID.map(()=>1/GRID.length),n:0});
const estimate = s=>Math.exp(s.post.reduce((a,p,i)=>a+p*Math.log(GRID[i]),0));
function update(s,d,ok){
  s.post=s.post.map((p,i)=>p*(ok?pCorrect(d,GRID[i]):1-pCorrect(d,GRID[i])));
  const z=s.post.reduce((a,b)=>a+b); s.post=s.post.map(p=>p/z); s.n++;
}
function offset(base,dir,d){            // the color at the middle of the line
  const [L,a,b]=base, C=Math.hypot(a,b);
  if(dir==='saturation') return [L,a*(1-d/C),b*(1-d/C)];
  if(dir==='hue'){ const h=Math.atan2(b,a)+2*Math.asin(Math.min(1,d/(2*C))); return [L,C*Math.cos(h),C*Math.sin(h)]; }
  if(dir==='lightness') return [L-d,a,b];
  if(dir==='red-green') return [L,a+d,b];
  return [L,a,b+d];
}
function toSrgb([L,a,b]){
  const l=(L+0.3963377774*a+0.2158037573*b)**3, m=(L-0.1055613458*a-0.0638541728*b)**3, s=(L-0.0894841775*a-1.2914855480*b)**3;
  return [4.0767416621*l-3.3077115913*m+0.2309699292*s, -1.2684380046*l+2.6097574011*m-0.3413193965*s, -0.0041960863*l-0.7034186147*m+1.6996104830*s]
    .map(v=>{v=Math.min(1,Math.max(0,v)); return 255*(v<=0.0031308?12.92*v:1.055*Math.pow(v,1/2.4)-0.055);});
}
"""

UI_JS = r"""const SIZE=300, $=id=>document.getElementById(id);
const KEY='vision-test-2-'+(SHORT?'short':'long');
let states=CONDS.map(newState), order=[], done=0, current=null, log=[];
function plan(){ // every condition once per round, shuffled
  const o=[]; for(let r=0;r<TRIALS;r++){ const ids=CONDS.map((_,i)=>i); for(let i=ids.length-1;i>0;i--){const j=Math.random()*(i+1)|0;[ids[i],ids[j]]=[ids[j],ids[i]];} o.push(...ids);} return o;
}
function paint(canvas,cond,d){
  const ctx=canvas.getContext('2d'), img=ctx.createImageData(SIZE,SIZE);
  const table=[]; for(let i=0;i<=256;i++) table.push(toSrgb(d? offset(cond.base,cond.dir,d*i/256):cond.base));
  const th=Math.random()*Math.PI, nx=Math.cos(th), ny=Math.sin(th), off=(Math.random()-0.5)*60;
  for(let y=0,k=0;y<SIZE;y++) for(let x=0;x<SIZE;x++,k+=4){
    const u=(x-SIZE/2)*nx+(y-SIZE/2)*ny-off, w=Math.exp(-u*u/(2*9*9)), c=table[Math.round(w*256)];
    for(let j=0;j<3;j++) img.data[k+j]=Math.floor(c[j]+Math.random()); // dithered, so faint steps do not band
    img.data[k+3]=255;
  }
  ctx.putImageData(img,0,0);
  return [Math.round(th*180/Math.PI), Math.round(off)];
}
function next(){
  if(done>=order.length) return finish();
  const i=order[done], d=estimate(states[i]), side=Math.random()*4|0;
  let line;
  document.querySelectorAll('canvas').forEach((c,k)=>{const p=paint(c,CONDS[i],k===side?d:0); if(k===side) line=p; c.style.visibility='visible';});
  current={i,d,side,line,shown:performance.now()};
  $('count').textContent=`${done+1} of ${order.length}`;
}
function answer(k){
  if(!current) return;
  const {i,d,side,line,shown}=current, c=CONDS[i];
  log.push([done+1,c.name,c.dir,(1000*d).toFixed(2),side,k,+(k===side),Math.round(performance.now()-shown),...line,new Date().toISOString(),devicePixelRatio].join(','));
  update(states[i],d,k===side); current=null; done++;
  localStorage.setItem(KEY,JSON.stringify({states,order,done,log}));
  document.querySelectorAll('canvas').forEach(c=>c.style.visibility='hidden');
  setTimeout(next,250);
}
function report(){
  return (SHORT?'short':'long')+' test\ncondition | direction | threshold (Oklab x1000) | trials\n'+CONDS.map((c,i)=>`${c.name} | ${c.dir} | ${(1000*estimate(states[i])).toFixed(1)} | ${states[i].n}`).join('\n')+'\n\ntrial,condition,direction,shown_x1000,line_square,clicked_square,correct,ms,angle_deg,offset_px,time,pixel_ratio\n'+log.join('\n');
}
function finish(){
  $('test').hidden=true; $('end').hidden=false; $('out').value=report();
  $('save').href=URL.createObjectURL(new Blob([report()],{type:'text/plain'}));
  $('save').download='line_test_'+new Date().toISOString().replace(/[:.]/g,'-')+'.txt';
}
function start(resume){
  const saved=resume&&JSON.parse(localStorage.getItem(KEY)||'null');
  if(saved) ({states,order,done,log}=saved); else { states=CONDS.map(newState); order=plan(); done=0; log=[]; }
  $('intro').hidden=true; $('end').hidden=true; $('test').hidden=false; next();
}
document.querySelectorAll('canvas').forEach((c,k)=>c.onclick=()=>answer(k));
$('start').onclick=()=>start(false); $('resume').onclick=()=>start(true); $('stop').onclick=finish;
$('copy').onclick=()=>{$('out').select(); navigator.clipboard?.writeText($('out').value).catch(()=>{}); document.execCommand('copy');};
if(!localStorage.getItem(KEY)) $('resume').hidden=true;
"""

HTML = r"""<!doctype html><meta charset="utf-8"><title>line test</title>
<style>body{margin:0;background:#202020;color:#ddd;font:16px sans-serif;text-align:center}
#grid{display:grid;grid-template-columns:repeat(2,300px);gap:24px;justify-content:center;margin:12px}
canvas{width:300px;height:300px;cursor:pointer}button{font-size:16px;margin:6px;padding:6px 14px}textarea{width:560px;height:420px}[hidden]{display:none!important}</style>
<div id="intro"><h2>Which square has a line?</h2>
<p>One of the four squares has a soft straight line. Click that square.<br>
If you see nothing, guess. Many trials are meant to be too faint. Spend about 5 seconds on each; progress is saved.</p>
<p><b>First set your usual brightness:</b> hold Fn+F7 until it is at its lowest, then press Fn+F8 six times.<br>Laptop screen, browser zoom at 100%, no glare.</p>
<button id="start">Start</button><button id="resume">Resume</button></div>
<div id="test" hidden><div id="grid"><canvas width="300" height="300"></canvas><canvas width="300" height="300"></canvas><canvas width="300" height="300"></canvas><canvas width="300" height="300"></canvas></div>
<span id="count"></span> <button id="stop">Stop and show results</button></div>
<div id="end" hidden><h2>Results</h2><p>Save the file, then tell Claude.</p><textarea id="out" readonly></textarea><br><button id="copy">Copy</button> <a id="save" style="color:#8cf">Save as file</a></div>
<script>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="HTML file to write")
    parser.add_argument("--short", action="store_true")
    args = parser.parse_args()
    head = f"const SHORT = {json.dumps(args.short)};\nconst SHORT_COLORS = {json.dumps(SHORT_COLORS)};\n"
    js = head + MODEL_JS.replace("__COLORS__", json.dumps(COLORS)) + UI_JS
    with open(args.output, "w") as f:
        f.write(HTML + js + "</script>\n")


if __name__ == "__main__":
    main()
