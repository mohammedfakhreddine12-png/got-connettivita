"""Cervelli in 3D, da ruotare con il mouse.

La pagina 3D è un piccolo HTML autonomo (con Plotly dentro, quindi senza internet) che l'app
mostra in una cornice. Soglia, regione in evidenza, viste e rotazione automatica funzionano
dentro la cornice, così la telecamera non si azzera mentre cambi le impostazioni, e i due
cervelli si muovono insieme.

Python prepara solo i dati: coordinate delle regioni, frequenza delle connessioni di ogni
gruppo, superficie del cervello. Il disegno lo fa il JavaScript qui sotto.
"""
from __future__ import annotations

import json

import numpy as np
import plotly.offline as po

import analisi as an

# Colori pensati per lo sfondo scuro.
ACCENTO = ("#38bdf8", "#fbbf24")        # titoli e pallini dei due gruppi
TINTA_LINEE = ("#a5defc", "#fde7a1")    # linee: toni chiari, per non confondersi coi pallini


def carica_superficie() -> dict:
    """Superficie corticale fsaverage5 (due emisferi) dal file in dati/."""
    z = np.load(an.DATI / "cervello_fsaverage5.npz")
    out = {}
    for lato, v, f in (("L", "vl", "fl"), ("R", "vr", "fr")):
        V, F = np.round(z[v].astype(float), 1), z[f]
        out[lato] = {"x": V[:, 0].tolist(), "y": V[:, 1].tolist(), "z": V[:, 2].tolist(),
                     "i": F[:, 0].tolist(), "j": F[:, 1].tolist(), "k": F[:, 2].tolist()}
    return out


def pagina(regioni, ordine, gruppi, scelti, cluster, superficie, altezza=560) -> str:
    """Restituisce l'HTML della scena 3D per i due gruppi scelti."""
    reti = an.RETI
    payload = {
        "regions": [{"l": r.label, "n": reti.index(r.net), "x": float(r.x), "y": float(r.y), "z": float(r.z)}
                    for r in regioni.itertuples()],
        "nets": [{"name": an.NOME_RETE[k], "color": an.COLORE_RETE[k]} for k in reti],
        "order": [int(i) for i in ordine],
        "groups": [{"name": an.GRUPPI[g], "n": gruppi[g]["n"], "accent": ACCENTO[s], "tint": TINTA_LINEE[s],
                    "freq": np.round(gruppi[g]["freq"], 2).tolist(),
                    "deg": np.round(gruppi[g]["grado"], 1).tolist()} for s, g in enumerate(scelti)],
        "cluster": [int(i) for i in cluster],
        "mesh": superficie,
        "height": altezza,
    }
    return (MODELLO.replace("/*PLOTLYJS*/", po.get_plotlyjs())
            .replace("/*PAYLOAD*/", json.dumps(payload, separators=(",", ":"))))


MODELLO = r"""<!doctype html>
<html lang="it"><head><meta charset="utf-8">
<style>
:root{--ink:#e6ebf5;--mut:#8b97b3;--line:rgba(255,255,255,.09);--card:#0c1326}
*{box-sizing:border-box}
html,body{margin:0;background:transparent;color:var(--ink);
 font:14px/1.45 -apple-system,BlinkMacSystemFont,"SF Pro Text","Segoe UI",Roboto,Helvetica,Arial,sans-serif}
#bar{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin:0 0 12px}
.grp{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.lab{color:var(--mut);font-size:12px;letter-spacing:.04em;text-transform:uppercase;margin-right:2px}
button,select{font:inherit;color:var(--ink);background:rgba(255,255,255,.05);border:1px solid var(--line);
 border-radius:999px;padding:4px 11px;font-size:13px;cursor:pointer;transition:background .15s,border-color .15s}
select{border-radius:10px;padding:4px 8px;max-width:190px;font-size:13px}
button:hover,select:hover{background:rgba(255,255,255,.1)}
button.on{background:#e6ebf5;color:#0a0f1e;border-color:#e6ebf5}
label.r{display:flex;align-items:center;gap:8px;color:var(--mut)}
label.r b{color:var(--ink);min-width:36px;font-variant-numeric:tabular-nums}
input[type=range]{accent-color:#8fb4ff;width:105px}
input[type=checkbox]{accent-color:#8fb4ff}
#grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:14px}
.pane{position:relative;border:1px solid var(--line);border-radius:16px;overflow:hidden;
 background:radial-gradient(120% 90% at 50% 38%,#131d38 0%,#0a1020 62%,#070b16 100%)}
.ttl{position:absolute;left:16px;top:12px;z-index:5;pointer-events:none;display:flex;flex-direction:column;gap:2px}
.ttl b{display:flex;align-items:center;gap:9px;font-size:15px;font-weight:650;letter-spacing:.005em}
.ttl i{width:10px;height:10px;border-radius:50%;display:inline-block}
.ttl span{color:var(--mut);font-size:12.5px;padding-left:19px}
.plot{height:var(--h)}
#info{margin-top:12px;color:var(--mut);min-height:22px;max-width:96ch}
#info b{color:var(--ink)}
#leg{display:flex;flex-wrap:wrap;gap:6px 18px;margin-top:10px;color:var(--mut);font-size:12.5px}
#leg i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}
.hint{position:absolute;right:14px;bottom:10px;color:var(--mut);font-size:11.5px;pointer-events:none;opacity:.8}
</style></head><body>
<div id="bar">
 <div class="grp">  <button data-v="home" class="on">3/4</button><button data-v="top">Dall'alto</button><button data-v="left">Sinistra</button>
  <button data-v="right">Destra</button><button data-v="front">Davanti</button><button data-v="back">Dietro</button></div>
 <button id="spin">Ruota da solo</button>
 <label class="r">Soglia <input id="thr" type="range" min="40" max="95" step="5" value="75"><b id="thrv">75%</b></label>
 <label class="r">Regione <select id="foc"></select></label>
 <label class="r"><input id="ring" type="checkbox" checked>Cluster</label>
</div>
<div id="grid">
 <div class="pane"><div class="ttl"><b><i id="dA"></i><span id="tA" style="padding:0;color:inherit;font-size:inherit"></span></b><span id="sA"></span></div><div id="pA" class="plot"></div><div class="hint">trascina per ruotare · rotellina per zoom</div></div>
 <div class="pane"><div class="ttl"><b><i id="dB"></i><span id="tB" style="padding:0;color:inherit;font-size:inherit"></span></b><span id="sB"></span></div><div id="pB" class="plot"></div><div class="hint">i due cervelli si muovono insieme</div></div>
</div>
<div id="info"></div>
<div id="leg"></div>
<script>/*PLOTLYJS*/</script>
<script>
const D=/*PAYLOAD*/;
const $=id=>document.getElementById(id);
const R=D.regions,NETS=D.nets,G=D.groups,N=R.length;
document.documentElement.style.setProperty('--h',D.height+'px');
const st={thr:.75,focus:-1,ring:true,spin:false};
const divs=[$('pA'),$('pB')];
const PRE={home:{eye:{x:-1.0,y:.95,z:.6},up:{x:0,y:0,z:1}},
 top:{eye:{x:0,y:.001,z:1.7},up:{x:0,y:1,z:0}},
 left:{eye:{x:-1.6,y:0,z:.15},up:{x:0,y:0,z:1}},
 right:{eye:{x:1.6,y:0,z:.15},up:{x:0,y:0,z:1}},
 front:{eye:{x:0,y:1.6,z:.15},up:{x:0,y:0,z:1}},
 back:{eye:{x:0,y:-1.6,z:.15},up:{x:0,y:0,z:1}}};
const rgba=(h,a)=>{const n=parseInt(h.slice(1),16);return `rgba(${n>>16},${(n>>8)&255},${n&255},${a})`};
const meshT=['L','R'].map(s=>({type:'mesh3d',x:D.mesh[s].x,y:D.mesh[s].y,z:D.mesh[s].z,i:D.mesh[s].i,j:D.mesh[s].j,k:D.mesh[s].k,
 color:'#8fa6d6',opacity:.09,flatshading:false,hoverinfo:'skip',showlegend:false,
 lighting:{ambient:.8,diffuse:.35,specular:.05,roughness:.95}}));

function build(g){
 const f=G[g].freq,thr=st.thr,F=st.focus,b=[[],[],[]];let n=0;const partner=new Set();
 for(let i=0;i<N;i++)for(let j=i+1;j<N;j++){const v=f[i][j];if(v<thr-1e-9)continue;if(F>=0&&i!==F&&j!==F)continue;
  n++;if(F>=0)partner.add(i===F?j:i);b[Math.min(2,Math.floor((v-thr)/(1-thr+1e-6)*3))].push([i,j])}
 const lines=b.map((e,lv)=>{const x=[],y=[],z=[];e.forEach(([i,j])=>{x.push(R[i].x,R[j].x,null);y.push(R[i].y,R[j].y,null);z.push(R[i].z,R[j].z,null)});
  return {type:'scatter3d',mode:'lines',x,y,z,hoverinfo:'skip',showlegend:false,opacity:F>=0?.95:.6,line:{color:G[g].tint,width:1.4+lv*1.5}}});
 const size=R.map((r,i)=>4+G[g].deg[i]*.42);
 const col=R.map((r,i)=>{const dim=F>=0&&i!==F&&!partner.has(i);return rgba(NETS[r.n].color,dim?.18:1)});
 const nodes={type:'scatter3d',mode:'markers',x:R.map(r=>r.x),y:R.map(r=>r.y),z:R.map(r=>r.z),showlegend:false,
  marker:{size,color:col,line:{width:0}},
  text:R.map((r,i)=>`<b>${r.l}</b><br>Rete ${NETS[r.n].name.toLowerCase()}<br>Grado medio: ${G[g].deg[i].toFixed(1)}`),hoverinfo:'text'};
 const ringIdx=new Set(st.ring?D.cluster:[]);if(F>=0)ringIdx.add(F);const ri=[...ringIdx];
 const rings={type:'scatter3d',mode:'markers',x:ri.map(i=>R[i].x),y:ri.map(i=>R[i].y),z:ri.map(i=>R[i].z),hoverinfo:'skip',showlegend:false,
  marker:{symbol:'circle-open',size:ri.map(i=>size[i]+9),color:'#ffffff',line:{width:3,color:'#ffffff'}}};
 return {data:[...meshT,...lines,nodes,rings],n};
}
function layout(cam){return {paper_bgcolor:'rgba(0,0,0,0)',margin:{l:0,r:0,t:0,b:0},showlegend:false,uirevision:'k',dragmode:'orbit',
 hoverlabel:{bgcolor:'#0b1224',bordercolor:'#3b4a6b',font:{color:'#e6ebf5',size:13}},
 scene:{bgcolor:'rgba(0,0,0,0)',aspectmode:'data',camera:cam,
  xaxis:{visible:false},yaxis:{visible:false},zaxis:{visible:false}}}}
const sc=i=>divs[i]._fullLayout&&divs[i]._fullLayout.scene&&divs[i]._fullLayout.scene._scene;
const getCam=i=>{const s=sc(i);return s?s.getCamera():null};
const setCam=(i,c)=>{const s=sc(i);if(s)s.glplot.camera.lookAt([c.eye.x,c.eye.y,c.eye.z],[c.center.x,c.center.y,c.center.z],[c.up.x,c.up.y,c.up.z])};
function render(first){
 const cam=first?{...PRE.home,center:{x:0,y:0,z:0}}:getCam(0);
 G.forEach((g,i)=>{const r=build(i);
  $('s'+'AB'[i]).textContent=`${g.n} soggetti · ${r.n} connessioni sopra soglia`;
  const c=first?cam:getCam(i)||cam;
  (first?Plotly.newPlot:Plotly.react)(divs[i],r.data,layout(c),{displayModeBar:false,responsive:true,scrollZoom:true})})
 info()}
function info(){const F=st.focus,el=$('info');
 if(F<0){el.textContent='Clicca una regione nell’elenco per isolare le sue connessioni; i pallini mostrano il nome al passaggio del mouse.';return}
 const top=i=>{const f=G[i].freq[F];return [...Array(N).keys()].filter(j=>j!==F).sort((a,b)=>f[b]-f[a]).slice(0,3).map(j=>`${R[j].l} (${Math.round(f[j]*100)}%)`).join(', ')};
 el.innerHTML=`<b>${R[F].l}</b>, rete ${NETS[R[F].n].name.toLowerCase()}. Grado medio: ${G[0].deg[F].toFixed(1)} a sinistra, ${G[1].deg[F].toFixed(1)} a destra. Collegamenti più frequenti a sinistra: ${top(0)}. A destra: ${top(1)}. Se non vedi linee, abbassa la soglia.`}
// titoli, legenda, elenco regioni
G.forEach((g,i)=>{$('t'+'AB'[i]).textContent=g.name;$('d'+'AB'[i]).style.background=g.accent});
$('leg').innerHTML=NETS.map(n=>`<span><i style="background:${n.color}"></i>${n.name}</span>`).join('')+'<span>dimensione del pallino = grado medio nel gruppo · cerchio bianco = cluster significativo</span>';
(function(){const s=$('foc');s.innerHTML='<option value="-1">Nessuna</option>';
 NETS.forEach((n,k)=>{const og=document.createElement('optgroup');og.label=n.name;
  D.order.filter(i=>R[i].n===k).forEach(i=>{const o=document.createElement('option');o.value=i;o.textContent=R[i].l;og.appendChild(o)});s.appendChild(og)})})();
$('thr').oninput=e=>{st.thr=e.target.value/100;$('thrv').textContent=e.target.value+'%';render(false)};
$('foc').onchange=e=>{st.focus=+e.target.value;render(false)};
$('ring').onchange=e=>{st.ring=e.target.checked;render(false)};
// viste predefinite
function setView(name){stopSpin();const c={...PRE[name],center:{x:0,y:0,z:0}};
 [0,1].forEach(i=>{setCam(i,c);Plotly.relayout(divs[i],{'scene.camera':c})});
 last=[sig(getCam(0)),sig(getCam(1))];
 document.querySelectorAll('[data-v]').forEach(b=>b.classList.toggle('on',b.dataset.v===name))}
document.querySelectorAll('[data-v]').forEach(b=>b.onclick=()=>setView(b.dataset.v));
// telecamere agganciate: ciò che muovi in uno si muove anche nell'altro
const sig=c=>c?[c.eye.x,c.eye.y,c.eye.z,c.up.x,c.up.y,c.up.z].map(v=>v.toFixed(4)).join(','):'';
let last=['',''];
function sync(){const a=getCam(0),b=getCam(1);
 if(a&&b){const sa=sig(a),sb=sig(b);
  if(sa!==last[0]){setCam(1,a);last=[sa,sig(getCam(1))]}
  else if(sb!==last[1]){setCam(0,b);last=[sig(getCam(0)),sb]}}
 if(st.spin&&a){const t=.0035,c=Math.cos(t),s=Math.sin(t),e=a.eye;
  const n={eye:{x:e.x*c-e.y*s,y:e.x*s+e.y*c,z:e.z},up:a.up,center:a.center};
  setCam(0,n);setCam(1,n);last=[sig(getCam(0)),sig(getCam(1))]}
 requestAnimationFrame(sync)}
function stopSpin(){if(!st.spin)return;st.spin=false;$('spin').classList.remove('on');$('spin').textContent='Ruota da solo';
 [0,1].forEach(i=>{const c=getCam(i);if(c)Plotly.relayout(divs[i],{'scene.camera':c})})}
$('spin').onclick=()=>{if(st.spin){stopSpin();return}st.spin=true;$('spin').classList.add('on');$('spin').textContent='Ferma'};
divs.forEach(d=>d.addEventListener('pointerdown',stopSpin));
render(true);
Promise.resolve().then(()=>setTimeout(()=>{last=[sig(getCam(0)),sig(getCam(1))];requestAnimationFrame(sync)},600));
</script></body></html>
"""
