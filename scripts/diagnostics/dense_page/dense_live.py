import csv,json,collections,sys,os,time
R='results/diagnostics/capacity_fp32/report/'
A=['nll','hl005','hl010','hl020','hl040','hl080','hl160']; N=dict(zip(A,['Conv. EM']+[f'HL {h}' for h in(5,10,20,40,80,160)]))
ROOM=[('L23','8×5'),('N6','6×6'),('N7','7×7'),('R9x5','9×5')]; S=['5000','10000','20000','40000']; K=[0,50,100,250,500,1000,2000,5000,10000,20000]
CROSS=('S_TV_A','interior_purity','state_coverage','clone_utilisation','heldout_similarity'); SAME=('heldout_nll_bits','I_norm')
M=[('S_TV_A','Transition similarity',3),('S_corrected','Duplication-corrected similarity',3),('interior_purity','Interior purity',3),('clones_per_cell','Clones per cell',2),('heldout_nll_bits','Held-out NLL (bits)',4),('I_norm','Normalised information',3),('state_coverage','State coverage',3),('clone_utilisation','Clone utilisation',3),('heldout_similarity','Held-out similarity (final only)',3)]
D={}; seeds={}
for al in('GT2','GT'):
    raw=collections.defaultdict(dict)
    for r in csv.DictReader(open(R+al+'/checkpoints_per_run.csv')):
        room=r['environment'].split('_')[0]
        raw[room,r['transitions'],r['arm'],int(r['seed'])][int(r['iteration'])]=r
    arms=[a for a in A if any(k[2]==a for k in raw)]
    for room,_ in ROOM:
        for n in S:
            for a in arms:
                ok=[s for s in range(10) if len(raw.get((room,n,a,s),{}))==10 and raw[room,n,a,s][20000]['S_corrected']!='']
                seeds[f'{al}|{room}|{n}|{a}']=ok
                for m,_,_ in M:
                    D[f'{al}|{room}|{n}|{a}|{m}']=[[ (float(raw[room,n,a,s][k][m]) if raw[room,n,a,s][k][m] else None) for s in ok] for k in K]
                other='lag1' if a=='nll' else 'full'; X={}
                for s in ok:
                    e=f"results/diagnostics/capacity_fp32/{room}{'_GT2' if al=='GT2' else ''}_n{n}/seed={s}/eval/{a}/cross_decoder={other}/"
                    try: c={x['step']:x for x in json.load(open(e+'canonical.json'))['rows']}
                    except (OSError,ValueError): c={}
                    try: h=json.load(open(e+'heldout_loo.json'))['stats']['heldout_similarity']['mean']
                    except (OSError,ValueError,KeyError): h=None
                    X[s]=(c,h)
                for m in CROSS:
                    D[f'{al}|{room}|{n}|{a}|{m}|x']=[[ (X[s][1] if k==20000 else None) if m=='heldout_similarity' else (X[s][0][k][m] if k in X[s][0] else None) for s in ok] for k in K]
    print(al,arms,{k:len(v) for k,v in seeds.items() if k.startswith(al+'|')},file=sys.stderr)
DZF=['heldout_similarity','heldout_nonself_similarity','heldout_smoothing_soft_similarity','heldout_smoothing_soft_nonself_similarity',
     'heldout_filtering_hard_similarity','heldout_filtering_hard_nonself_similarity','heldout_filtering_soft_similarity','heldout_filtering_soft_nonself_similarity',
     'heldout_soft_similarity','heldout_soft_nonself_similarity']; HZ=['0','1','2','4','8','16','32','64']
DZC=[('S_TV_A','Transition similarity (canonical)',3),('S_corrected','Duplication-corrected similarity (canonical)',3),('nonself_similarity','Transition similarity, no self-loops (canonical)',3),
     ('unmatched_mass','Unmatched transition mass (canonical)',3),('interior_purity','Interior purity (canonical)',3),('purity','Purity (canonical)',3),('interior_recall','Interior recall (canonical)',3),('recall','Recall (canonical)',3),
     ('clone_utilisation','Clone utilisation (canonical)',3),('clones_per_cell','Clones per cell (canonical)',2),('clones_decoded','Clones decoded (canonical)',0),('interior_clones_used','Interior clones used (canonical)',0),
     ('cells_covered','Cells covered (canonical)',0),('duplicated_cells','Duplicated cells (canonical)',0),('heldout_nll_bits','Held-out NLL, bits (canonical)',4),('heldout_unmatched_mass','Held-out unmatched mass · smoothing decoder · hard calibration',3)]
DZF=DZF+[f for f,_,_ in DZC]
DZM=[('dzc:'+f,'Desmoothing · '+t,d) for f,t,d in DZC]+[('dz:heldout_similarity','Held-out TV similarity · smoothing decoder · hard calibration',3),('dz:heldout_nonself_similarity','Held-out TV similarity, no self-loops · smoothing decoder · hard calibration',3),
     ('dz:heldout_smoothing_soft_similarity','Held-out TV similarity · smoothing decoder · soft calibration',3),('dz:heldout_smoothing_soft_nonself_similarity','Held-out TV similarity, no self-loops · smoothing decoder · soft calibration',3),
     ('dz:heldout_filtering_hard_similarity','Held-out TV similarity · filtering decoder · hard calibration',3),('dz:heldout_filtering_hard_nonself_similarity','Held-out TV similarity, no self-loops · filtering decoder · hard calibration',3),
     ('dz:heldout_filtering_soft_similarity','Held-out TV similarity · filtering decoder · soft calibration',3),('dz:heldout_filtering_soft_nonself_similarity','Held-out TV similarity, no self-loops · filtering decoder · soft calibration',3),
     ('dz:heldout_soft_similarity','Held-out TV similarity · soft map only (filtered posteriors), smoothing source weights',3),('dz:heldout_soft_nonself_similarity','Held-out TV similarity, no self-loops · soft map only (filtered posteriors), smoothing source weights',3),
     ('dz:openloop','Open-loop correct-cell probability · causal filter · soft calibration',3),('dz:openloop_hard','Open-loop correct-cell probability · causal filter · hard calibration',3)]
DZ='results/diagnostics/desmooth/results/'; nz=0
for k_,ok in seeds.items():
    al,room,n,a=k_.split('|'); prob=f"{room}{'_GT2' if al=='GT2' else ''}_n{n}"; got={}
    for s_ in ok:
        for k in K:
            try: got[s_,k]=json.load(open(f'{DZ}{prob}/seed={s_}/{a}/step={k}.json')); nz+=1
            except (OSError,ValueError): pass
    for t in('smoothed','unsmoothed'):
        for f in DZF: D[f'{k_}|dz:{t}:{f}']=[[ (got[s_,k][t].get(f) if (s_,k) in got else None) for s_ in ok] for k in K]
        for f,_,_ in DZC: D[f'{k_}|dz:{t}:F:{f}']=[[ (got[s_,k][t].get('canonical_filtering',{}).get(f) if (s_,k) in got else None) for s_ in ok] for k in K]
        for f in('openloop','openloop_hard'):
            for h in HZ: D[f'{k_}|dz:{t}:{f}@{h}']=[[ (got[s_,k][t].get(f,{}).get(h) if (s_,k) in got else None) for s_ in ok] for k in K]
print('desmoothing cache files read',nz,file=sys.stderr)
mean=lambda v:sum(v)/len(v) if v and None not in v else None
if len(sys.argv)>1:
    for m,t,d in M:
        if m not in sys.argv[1].split(','): continue
        print('\n###',t); d=2 if d==3 else d
        for room,rn in ROOM:
            for a in A:
                print(f'| {rn} | {N[a]} |',' | '.join(' / '.join(f"{mean(D[f'GT2|{room}|{n}|{a}|{m}'][K.index(k)]):.{d}f}" for n in S) for k in(100,500,1000,2000,5000,10000,20000)),'|')
    sys.exit()
data=json.dumps(dict(CROSS=CROSS,SAME=SAME,D={k:[[None if x is None else round(x,5) for x in c] for c in v] for k,v in D.items() if any(x is not None for c in v for x in c)},seeds=seeds,K=K,S=S,A=A,N=N,ROOM=ROOM,M=M+DZM,HZ=HZ,CNT=['clones_decoded','interior_clones_used','cells_covered','duplicated_cells']),separators=(',',':'))
open(R+'dense_metrics.html.tmp','w').write('''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Dense metrics</title><style>
:root{--bg:#fcfcfb;--ink:#0b0b0b;--mut:#52514e;--line:#e1e0d9;color-scheme:light dark}
@media(prefers-color-scheme:dark){:root{--bg:#1a1a19;--ink:#fff;--mut:#c3c2b7;--line:#2c2c2a}}
body{margin:0;padding:24px;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,sans-serif}
h1{font-size:20px;margin:0 0 4px}h2{font-size:16px;margin:0 0 8px}p{color:var(--mut);margin:0 0 16px;max-width:80ch}
.bar{display:flex;flex-wrap:wrap;gap:16px;margin:0 0 16px}label{color:var(--mut)}select{font:inherit;margin-left:6px;padding:4px 6px}
#g{display:grid;grid-template-columns:repeat(auto-fit,minmax(620px,1fr));gap:28px}section{overflow-x:auto;min-width:0}
table{border-collapse:separate;border-spacing:1px;font-variant-numeric:tabular-nums;font-size:12px;width:100%}
th{font-weight:500;color:var(--mut);text-align:right;padding:3px 6px;white-space:nowrap}th.l{text-align:left}
td{text-align:right;padding:3px 6px}tr.f th,tr.f td{border-top:2px solid var(--line)}
@media(max-width:700px){body{padding:16px}#g{grid-template-columns:1fr}}</style></head><body>
<h1 id="t"></h1><p id="s"></p><div class="bar"><label>Metric<select id="m"></select></label><label>Capacity<select id="al"><option value="GT2">Doubled clones (GT2)</option><option value="GT">Exact clones (GT)</option></select></label><label>Seeds<select id="sd"></select></label><label>Decoder<select id="dc"><option value="own">Each rule’s own (training-matched)</option><option value="full">Full for every rule</option><option value="lag1">Lag-1 for every rule</option></select></label><label id="tzl">Tensor<select id="tz"><option value="smoothed">Smoothed (as trained)</option><option value="unsmoothed">Unsmoothed (algebraically reconstructed)</option></select></label><label id="hzl">Horizon<select id="hz"></select></label><label id="ddl">Decoder<select id="dd"><option value="s">Smoothing (full forward–backward)</option><option value="F">Causal filtering</option></select></label></div><div id="g"></div>
<script>const X='''+data+''';const $=i=>document.getElementById(i);
X.M.forEach(m=>$('m').add(new Option(m[1],m[0])));X.HZ.forEach(h=>$('hz').add(new Option(h+(h=='1'?' step':' steps'),h)));$('hz').value='8';$('sd').add(new Option('Mean, all finished seeds',''));$('sd').add(new Option('Mean, seeds every rule has','m'));for(let i=0;i<10;i++)$('sd').add(new Option('Seed '+i,i));
const ramp=['#cde2fb','#b7d3f6','#9ec5f4','#86b6ef','#6da7ec','#5598e7','#3987e5','#2a78d6','#256abf','#1c5cab','#184f95','#104281','#0d366b'];
function shade(m0,v){const m=m0.split(':').pop().split('@')[0];let t=X.CNT.includes(m)?v/(window.MX||1):m=='heldout_nll_bits'?(Math.log10(v)+3)/3.4:m=='clones_per_cell'?(v-1)/1.2:(v-.3)/.7;t=Math.max(0,Math.min(1,t));const i=Math.round(t*12);return[ramp[i],i>6?'#fff':'#0b0b0b']}
function draw(){const[m0,name,d]=X.M.find(q=>q[0]==$('m').value),al=$('al').value,sd=$('sd').value,dz=m0.startsWith('dz'),dzc=m0.startsWith('dzc:'),ol=m0.startsWith('dz:openloop'),dc=dz?'own':$('dc').value,dd=$('dd').value;
const m=dzc?'dz:'+$('tz').value+':'+(dd=='F'?'F:':'')+m0.slice(4):dz?'dz:'+$('tz').value+':'+m0.slice(3)+(ol?'@'+$('hz').value:''):m0;$('ddl').style.display=dzc?'':'none';window.MX=Math.max(1,...Object.keys(X.D).filter(k=>k.startsWith(al+'|')&&k.endsWith('|'+m)).flatMap(k=>X.D[k].flat()).filter(v=>v!=null));$('tzl').style.display=dz?'':'none';$('hzl').style.display=ol?'':'none';$('dc').disabled=dz;
$('t').textContent=name+(dzc?' · '+(dd=='F'?'causal filtering':'smoothing')+' decoder':'')+(dz?' · '+($('tz').value=='smoothed'?'smoothed':'unsmoothed')+' tensor'+(ol?' · horizon '+$('hz').value:''):'')+' by transitions and iteration';
$('s').textContent='Updated @@NOW. '+(sd===''?'Each cell is the mean over that rule’s finished seeds (n beside the rule).':sd=='m'?'Each cell is the mean over the seeds every listed rule has finished (n beside the rule).':'Each cell is one run.')+(dz?(dzc?(dd=='F'?' Every rule is decoded with the causal filtering decoder (argmax of the causal filter posterior over each full walk).':' Every rule is decoded with the smoothing decoder (full forward–backward posterior over the training-length batches).'):''):dc=='own'?' Conventional EM is decoded with the full decoder, EMA rules with lag-1 (historical sweep evaluation).':X.SAME.includes(m)?' This metric does not depend on the decoder.':X.CROSS.includes(m)?' Every rule is decoded with the '+(dc=='full'?'full':'lag-1')+' decoder.':' This metric exists only for each rule’s own decoder, so other rows are blank.')+(dz?' Desmoothing evaluation (same evaluation walks and rules for both tensors). Held-out TV is leave-one-walk-in over the 100 evaluation walks: calibrate on one walk, score the other 99. Smoothing decoder: the full forward–backward posterior; filtering decoder: the causal filter posterior. Hard calibration maps each clone to the cell where that posterior’s argmax most often puts it and counts transitions from the argmax states; soft calibration uses the posterior itself, both for the clone-to-cell map and for the transition weights. Open-loop starts from the causal filter only; its hard calibration is the argmax cell of each clone’s filtered posterior mass, its soft calibration the normalised mass, both scoring the same propagated beliefs. Blank cells are checkpoints not evaluated yet.':'')+' Point at a cell for individual seeds. Rooms and sizes are never pooled. Darker means a higher value'+(X.CNT.includes(m.split(':').pop())?' (shading relative to the largest value shown)':'')+(['heldout_nll_bits','clones_per_cell','unmatched_mass','heldout_unmatched_mass','duplicated_cells'].includes(m.split(':').pop())?' (lower is better here)':'')+'.';
$('g').replaceChildren(...X.ROOM.map(([r,rn])=>{const s=document.createElement('section');let h='<h2>'+rn+' room</h2><table><thead><tr><th class=l>Transitions</th><th class=l>Rule</th>'+X.K.map(k=>'<th>'+k.toLocaleString('en')+'</th>').join('')+'</tr></thead><tbody>';
for(const n of X.S){const sets=X.A.map(a=>X.seeds[[al,r,n,a].join('|')]).filter(Boolean),all=sets[0].filter(q=>sets.every(z=>z.includes(q)));let f=1;for(const a of X.A){const od=a=='nll'?'full':'lag1',xk=dc!='own'&&dc!=od&&!X.SAME.includes(m);if(!X.D[[al,r,n,a,m].join('|')])continue;const c=xk?X.D[[al,r,n,a,m,'x'].join('|')]||X.K.map(()=>[]):X.D[[al,r,n,a,m].join('|')];const ok=X.seeds[[al,r,n,a].join('|')],use=sd===''?ok:sd=='m'?all:ok.filter(q=>q==+sd);
h+='<tr'+(f?' class=f':'')+'><th class=l>'+(f?n/1000+'k':'')+'</th><th class=l>'+X.N[a]+' <small>n='+use.length+'</small></th>';f=0;
c.forEach((v,i)=>{const z=use.map(q=>v[ok.indexOf(q)]);if(xk&&!z.length){h+='<td>–</td>';return}if(!z.length||z.some(q=>q==null)){h+='<td>–</td>';return}
const y=z.reduce((p,q)=>p+q,0)/z.length,[b,k]=shade(m,y);h+='<td style="background:'+b+';color:'+k+'" title="'+ok.map((q,j)=>'seed '+q+': '+(v[j]==null?'pending':v[j].toFixed(d))).join('&#10;')+'">'+y.toFixed(d)+'</td>'});h+='</tr>'}}
s.innerHTML=h+'</tbody></table>';return s}))}
for(const i of['m','al','sd','dc','tz','hz','dd'])$(i).onchange=()=>{history.replaceState(null,'','#'+['m','al','sd','dc','tz','hz','dd'].map(k=>k+'='+$(k).value).join('&'));draw()};const H=new URLSearchParams(location.hash.slice(1));for(const[k,v]of H)if($(k))$(k).value=v;draw();setTimeout(()=>location.reload(),3e5)</script></body></html>'''.replace('@@NOW',time.strftime('%d %b %Y, %H:%M')))
os.replace(R+'dense_metrics.html.tmp',R+'dense_metrics.html')
