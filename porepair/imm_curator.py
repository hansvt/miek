"""Self-contained HTML tools on the immuno image (pan / zoom / rotate, native-pixel clicks).

* `imm_curator.html` (WI-E) — manual curation of the immuno detection (safety net): shows the
  optimised image with auto-detected centroids; click a pore to remove it, empty space to add
  one; export `curated_points.json`, fed back via `porepair analyze --imm-points`.
* `imm_annotate.html` (Stage 5) — ground truth for scoring the detection: draw one or more
  patches, click every pore inside each; auto-detections are hidden by default (blind
  annotation, so the ground truth is not anchored on the detector). Export `gt_points.json`,
  used by `porepair score` / `porepair sweep`.
"""
import os
import json
import base64
import cv2
import numpy as np

from .detect import enhance, CHANNELS
from .picker import _png_b64

_CSS = r"""
 body{font-family:system-ui,Segoe UI,Arial;margin:0;background:#111;color:#eee}
 header{padding:8px 14px;background:#1b1b1b;border-bottom:1px solid #333;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
 button{background:#2a2a2a;color:#eee;border:1px solid #444;border-radius:5px;padding:5px 9px;cursor:pointer}
 button:hover{background:#383838} button.on{background:#0a3d62;border-color:#2a7}
 label,.hint{font-size:13px;color:#ccc}
 .viewport{position:absolute;top:52px;left:0;right:0;bottom:0;overflow:hidden;background:#000;cursor:crosshair}
 .wrap{position:absolute;top:0;left:0;transform-origin:0 0}
 .wrap img{display:block}
 .mk{position:absolute;width:16px;height:16px;margin:-8px 0 0 -8px;border:2px solid #2d2;box-shadow:0 0 0 1.5px #000,inset 0 0 0 1px #000;border-radius:50%;box-sizing:border-box;pointer-events:none;transform-origin:center}
 .mk.gt{border-color:#3cf} .mk.auto{border-color:#bbb;border-style:dashed}
 .patch{position:absolute;border:2px dashed #fc3;box-sizing:border-box;pointer-events:none;box-shadow:0 0 0 1px #000}
 .patch.cur{border-color:#f80;border-style:solid}
"""

# Shared viewer: pan (drag), zoom (wheel), rotate, fit; calls page-defined render() and
# onClick(x, y) with native image coordinates.
_VIEWER_JS = r"""
const nat=[0,0]; let z=1,rot=0,tx=0,ty=0;
const el=id=>document.getElementById(id);
function M(){return new DOMMatrix().translateSelf(tx,ty).scaleSelf(z).rotateSelf(rot);}
function apply(){el('wrap').style.transform=`translate(${tx}px,${ty}px) scale(${z}) rotate(${rot}deg)`;render();}
function vp(cx,cy){const r=el('vp').getBoundingClientRect();return new DOMPoint(cx-r.left,cy-r.top);}
function toImg(cx,cy){const n=M().inverse().transformPoint(vp(cx,cy));return [n.x,n.y];}
function zoomAt(f,cx,cy){const p=vp(cx,cy);const n=M().inverse().transformPoint(p);
  z=Math.min(16,Math.max(0.03,z*f));const M0=new DOMMatrix().scaleSelf(z).rotateSelf(rot);
  const w=M0.transformPoint(n);tx=p.x-w.x;ty=p.y-w.y;apply();}
function zc(f){const r=el('vp').getBoundingClientRect();zoomAt(f,r.left+r.width/2,r.top+r.height/2);}
function rotBy(d){const r=el('vp').getBoundingClientRect();const c=vp(r.left+r.width/2,r.top+r.height/2);
  const n=M().inverse().transformPoint(c);rot+=d;const M0=new DOMMatrix().scaleSelf(z).rotateSelf(rot);
  const w=M0.transformPoint(n);tx=c.x-w.x;ty=c.y-w.y;apply();}
function fit(){const r=el('vp').getBoundingClientRect();let W=r.width,H=r.height;if(!(W>20))W=800;if(!(H>20))H=600;
  rot=0;z=Math.max(0.03,Math.min(W/nat[0],H/nat[1])*0.97);tx=(W-nat[0]*z)/2;ty=(H-nat[1]*z)/2;apply();}
function marker(cls,p){const m=document.createElement('div');m.className='mk '+cls;
  m.style.left=p[0]+'px';m.style.top=p[1]+'px';m.style.transform=`scale(${1/z}) rotate(${-rot}deg)`;el('wrap').appendChild(m);}
function clearMarks(){[...el('wrap').querySelectorAll('.mk,.patch')].forEach(m=>m.remove());}
function nearestIn(list,x,y){let bi=-1,bd=1e9;for(let i=0;i<list.length;i++){const dx=list[i][0]-x,dy=list[i][1]-y;
  const d=dx*dx+dy*dy;if(d<bd){bd=d;bi=i;}}return[bi,Math.sqrt(bd)];}
function saveJSON(data,fname){const js=JSON.stringify(data);const t=el('out');t.style.display='block';t.value=js;
  try{const b=new Blob([js],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download=fname;a.click();}catch(e){}
  if(navigator.clipboard)navigator.clipboard.writeText(js).catch(()=>{});}
const im=el('img');
function layout(){el('vp').style.top=document.querySelector('header').offsetHeight+'px';}
function init(){layout();nat[0]=im.naturalWidth;nat[1]=im.naturalHeight;requestAnimationFrame(()=>requestAnimationFrame(fit));}
im.onload=init;im.src=IMGS[0];if(im.complete&&im.naturalWidth)requestAnimationFrame(init);
const vpo=el('vp');let down=null,moved=false;
vpo.addEventListener('wheel',e=>{e.preventDefault();zoomAt(e.deltaY<0?1.15:1/1.15,e.clientX,e.clientY);},{passive:false});
vpo.addEventListener('mousedown',e=>{down={x:e.clientX,y:e.clientY};moved=false;});
window.addEventListener('mousemove',e=>{if(!down)return;if(Math.abs(e.clientX-down.x)+Math.abs(e.clientY-down.y)>4){moved=true;
  tx+=e.clientX-down.x;ty+=e.clientY-down.y;down={x:e.clientX,y:e.clientY};apply();}});
window.addEventListener('mouseup',e=>{const wasClick=down&&!moved;down=null;if(!wasClick)return;
  const [x,y]=toImg(e.clientX,e.clientY);if(x<0||y<0||x>nat[0]||y>nat[1])return;onClick(x,y);render();});
window.addEventListener('resize',()=>{layout();apply();});
"""

_CURATOR = r"""<!doctype html><html lang="nl"><head><meta charset="utf-8">
<title>Immuno curator — poriën bijwerken</title><style>__CSS__</style></head><body>
<header>
 <b>Immuno curator</b>
 <button id="bMode" class="on" onclick="toggleMode()">modus: verwijderen</button>
 <label>(klik porie = verwijderen · lege plek = toevoegen; knop wisselt primaire actie)</label>
 <button onclick="undo()">↶ undo</button>
 <button onclick="resetAll()">reset naar auto</button>
 <button onclick="zc(1.25)">+</button><button onclick="zc(0.8)">−</button><button onclick="fit()">passend</button>
 <button onclick="rotBy(90)">⟳90</button>
 <span id="count" style="color:#9cf"></span>
 <button onclick="exportJSON()">⤓ exporteer</button>
</header>
<div class="viewport" id="vp"><div class="wrap" id="wrap"><img id="img"></div></div>
<textarea id="out" style="position:absolute;bottom:0;left:0;width:60%;height:60px;display:none"></textarea>
<script>
const IMGS=["data:image/png;base64,__IMG__"];
const AUTO=__PTS__;               // [[x,y],...] auto-detected (image px)
let pts=AUTO.map(p=>p.slice()); let removeMode=true; const hist=[];
__VIEWER__
function toggleMode(){removeMode=!removeMode;el('bMode').textContent='modus: '+(removeMode?'verwijderen':'toevoegen');
  el('bMode').classList.toggle('on',removeMode);}
function render(){clearMarks();for(const p of pts)marker('',p);
  el('count').textContent=pts.length+' poriën (auto '+AUTO.length+')';}
function onClick(x,y){const [bi,bd]=nearestIn(pts,x,y);
  const tol=Math.max(6,0.5*Math.sqrt(nat[0]*nat[1]/Math.max(pts.length,1))/2);
  if(removeMode){ if(bi>=0&&bd<tol){hist.push(['add',pts[bi].slice(),bi]);pts.splice(bi,1);} }
  else{ hist.push(['rm',null,pts.length]);pts.push([Math.round(x),Math.round(y)]); }}
function undo(){const h=hist.pop();if(!h)return;if(h[0]==='add')pts.splice(h[2],0,h[1]);else pts.pop();render();}
function resetAll(){pts=AUTO.map(p=>p.slice());hist.length=0;render();}
function exportJSON(){saveJSON({imm_image:"__NAME__",note:"curated immuno pore centroids, native px [x,y]",points:pts},
  'curated_points.json');}
</script></body></html>"""

_ANNOTATOR = r"""<!doctype html><html lang="nl"><head><meta charset="utf-8">
<title>Immuno grondwaarheid — poriën annoteren</title><style>__CSS__</style></head><body>
<header>
 <b>Grondwaarheid annoteren</b>
 <button id="bPatch" onclick="newPatch()">▭ nieuwe patch</button>
 <button onclick="undo()">↶ undo</button>
 <button onclick="delPatch()">patch verwijderen</button>
 <button id="bAuto" onclick="toggleAuto()">auto-detecties: verborgen</button>
 <button id="bImg" onclick="toggleImg()">beeld: __IMG0__</button>
 <button onclick="zc(1.25)">+</button><button onclick="zc(0.8)">−</button><button onclick="fit()">passend</button>
 <button onclick="rotBy(90)">⟳90</button>
 <span id="count" style="color:#9cf"></span>
 <button onclick="exportJSON()">⤓ exporteer gt_points.json</button>
 <span class="hint" id="hint"></span>
</header>
<div class="viewport" id="vp"><div class="wrap" id="wrap"><img id="img"></div></div>
<textarea id="out" style="position:absolute;bottom:0;left:0;width:60%;height:60px;display:none"></textarea>
<script>
const IMGS=__IMGS__; const IMG_NAMES=__IMG_NAMES__; let imgIdx=0;
const AUTO=__PTS__;
let patches=[]; let cur=-1; let corner=null; let drawing=false; let showAuto=false, autoSeen=false; const hist=[];
__VIEWER__
function hint(t){el('hint').textContent=t;}
function inRect(r,x,y){return x>=r[0]&&x<=r[2]&&y>=r[1]&&y<=r[3];}
function newPatch(){drawing=true;corner=null;el('bPatch').classList.add('on');hint('klik de eerste hoek van de patch');}
function delPatch(){if(cur<0)return;hist.push(['patch',patches[cur],cur]);patches.splice(cur,1);cur=patches.length-1;render();}
function toggleAuto(){showAuto=!showAuto;autoSeen=autoSeen||showAuto;el('bAuto').textContent='auto-detecties: '+(showAuto?'zichtbaar':'verborgen');
  el('bAuto').classList.toggle('on',showAuto);render();}
function toggleImg(){if(IMGS.length<2)return;imgIdx=(imgIdx+1)%IMGS.length;im.src=IMGS[imgIdx];
  el('bImg').textContent='beeld: '+IMG_NAMES[imgIdx];}
function render(){clearMarks();const w=el('wrap');
  patches.forEach((p,i)=>{const d=document.createElement('div');d.className='patch'+(i===cur?' cur':'');
    d.style.left=p.rect[0]+'px';d.style.top=p.rect[1]+'px';d.style.width=(p.rect[2]-p.rect[0])+'px';
    d.style.height=(p.rect[3]-p.rect[1])+'px';d.style.borderWidth=(2/z)+'px';w.appendChild(d);
    for(const q of p.points)marker('gt',q);});
  if(corner)marker('auto',corner);
  if(showAuto)for(const q of AUTO)marker('auto',q);
  const n=patches.reduce((s,p)=>s+p.points.length,0);
  el('count').textContent=patches.length+' patch(es) · '+n+' poriën'+(cur>=0?' · huidige patch: '+patches[cur].points.length:'');}
function onClick(x,y){
  if(drawing){ if(!corner){corner=[x,y];hint('klik de tegenoverliggende hoek');return;}
    const r=[Math.round(Math.min(corner[0],x)),Math.round(Math.min(corner[1],y)),Math.round(Math.max(corner[0],x)),Math.round(Math.max(corner[1],y))];
    corner=null;drawing=false;el('bPatch').classList.remove('on');
    if(r[2]-r[0]<10||r[3]-r[1]<10){hint('patch te klein — opnieuw');return;}
    patches.push({rect:r,points:[]});cur=patches.length-1;hist.push(['newpatch',null,cur]);
    hint('klik elke porie in de oranje patch (doorgetrokken rand) (klik op een markering = weghalen)');return;}
  const i=patches.findIndex(p=>inRect(p.rect,x,y));
  if(i<0){hint('klik binnen een patch, of maak een nieuwe patch');return;}
  cur=i;const P=patches[i].points;const [bi,bd]=nearestIn(P,x,y);const tol=Math.max(3,7/z);
  if(bi>=0&&bd<tol){hist.push(['rm',P[bi],i,bi]);P.splice(bi,1);}
  else{P.push([Math.round(x*10)/10,Math.round(y*10)/10]);hist.push(['add',null,i]);}}
function undo(){const h=hist.pop();if(!h)return;
  if(h[0]==='add')patches[h[2]].points.pop();
  else if(h[0]==='rm')patches[h[2]].points.splice(h[3],0,h[1]);
  else if(h[0]==='newpatch'){patches.splice(h[2],1);cur=patches.length-1;}
  else if(h[0]==='patch'){patches.splice(h[2],0,h[1]);cur=h[2];}
  render();}
function exportJSON(){if(!patches.length){hint('nog geen patches');return;}
  saveJSON({imm_image:"__NAME__",note:"ground-truth immuno pore centroids per patch, native px [x,y]",
    auto_detections_shown:autoSeen, patches:patches.map(p=>({rect:p.rect,points:p.points}))},'gt_points.json');}
hint('▭ nieuwe patch → twee hoeken klikken → elke porie in de patch klikken');
</script></body></html>"""


def _file_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _auto_points(out_dir):
    pts_path = os.path.join(out_dir, "imm_pts.npy")
    if not os.path.exists(pts_path):
        return None
    pts = np.load(pts_path)[:, ::-1]          # (y,x) -> [x,y]
    return json.dumps([[int(round(x)), int(round(y))] for x, y in pts])


def build(out_dir, imm_name="immuno"):
    """imm_curator.html — curate the auto-detected immuno pores."""
    opt = os.path.join(out_dir, "imm_optimized.png")
    base = opt if os.path.exists(opt) else os.path.join(out_dir, "imm_enh.png")
    pts_json = _auto_points(out_dir)
    if not (os.path.exists(base) and pts_json):
        return None
    html = (_CURATOR.replace("__CSS__", _CSS).replace("__VIEWER__", _VIEWER_JS)
            .replace("__IMG__", _file_b64(base)).replace("__PTS__", pts_json).replace("__NAME__", imm_name))
    path = os.path.join(out_dir, "imm_curator.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


def build_annotator(out_dir, imm_name=None):
    """imm_annotate.html — blind ground-truth annotation in patches (Stage 5). Backgrounds:
    the plain enhanced red channel (CLAHE on the raw image, independent of the detector) and,
    if present, the detector's optimised image."""
    meta_path = os.path.join(out_dir, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    imgs, names = [], []                       # base64 PNGs + their button labels
    raw = cv2.imread(meta["imm"]) if meta.get("imm") else None
    if raw is not None:
        ch = meta.get("imm_channel", "red")
        imgs.append(_png_b64(enhance(raw[:, :, CHANNELS[ch]])))
        names.append({"red": "rood", "green": "groen", "blue": "blauw"}.get(ch, ch) + " kanaal (CLAHE)")
    opt = os.path.join(out_dir, "imm_optimized.png")
    if os.path.exists(opt):
        imgs.append(_file_b64(opt))
        names.append("geoptimaliseerd (detector)")
    if not imgs:
        return None
    pts_json = _auto_points(out_dir) or "[]"
    name = imm_name or os.path.basename(meta.get("imm", "immuno"))
    html = (_ANNOTATOR.replace("__CSS__", _CSS).replace("__VIEWER__", _VIEWER_JS)
            .replace("__IMGS__", json.dumps(["data:image/png;base64," + b for b in imgs]))
            .replace("__IMG_NAMES__", json.dumps(names)).replace("__IMG0__", names[0])
            .replace("__PTS__", pts_json).replace("__NAME__", name))
    path = os.path.join(out_dir, "imm_annotate.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path
