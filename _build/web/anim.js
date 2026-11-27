/* Yuanbo's Notes — animation widgets (FastRUA stage style: black ground, one teal, greys, red only for loss).
   Usage in Markdown:  ::: {.anim data-anim="patch"}  …fallback text…  :::
   Each widget = a list of scenes drawn on one 960×540 canvas, with scene buttons, play/pause and optional actions. */
(() => {
  const C = { bg:"#000000", panel:"#0B0C0D", panel2:"#1D1F22", line:"#1F2124", line2:"#2A2D31",
    text:"#F2F3F5", text2:"#B4B8BE", text3:"#7F858D", teal:"#17888C", tealhi:"#48B0B4", tealsoft:"#0E5B5F",
    grey:"#50545A", grey2:"#383B40", red:"#E8596B" };
  const SANS = '"IBM Plex Sans","PingFang SC","Noto Sans SC",system-ui,sans-serif';
  const MONO = '"IBM Plex Mono",ui-monospace,Menlo,monospace';
  const W = 960, H = 540;

  // ---------- math helpers ----------
  function rng(seed){ return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function gaussFn(R){ return () => { const u = 1 - R(), v = R(); return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v); }; }
  function inverse(M){ const n=M.length, A=M.map((r,i)=>[...r,...Array.from({length:n},(_,j)=>i===j?1:0)]);
    for(let c=0;c<n;c++){ let p=c; for(let r=c+1;r<n;r++) if(Math.abs(A[r][c])>Math.abs(A[p][c])) p=r; [A[c],A[p]]=[A[p],A[c]];
      const d=A[c][c]; for(let j=0;j<2*n;j++) A[c][j]/=d;
      for(let r=0;r<n;r++) if(r!==c){ const f=A[r][c]; for(let j=0;j<2*n;j++) A[r][j]-=f*A[c][j]; } }
    return A.map(r=>r.slice(n)); }
  const T = M => M[0].map((_,j)=>M.map(r=>r[j]));
  const mm = (A,B) => A.map(r=>B[0].map((_,j)=>r.reduce((s,v,k)=>s+v*B[k][j],0)));
  const mv = (M,x) => M.map(r=>r.reduce((s,w,j)=>s+w*x[j],0));
  function pinv(Wm){ const d=Wm.length, n=Wm[0].length;   // Moore–Penrose for full-rank W
    if(d>=n) return mm(inverse(mm(T(Wm),Wm)),T(Wm));
    return mm(T(Wm),inverse(mm(Wm,T(Wm)))); }

  // ---------- drawing helpers ----------
  function mkCtx(g){
    const text=(s,x,y,o={})=>{ const {size=15,color=C.text,mono=false,align="left",base="alphabetic",weight=400}=o;
      g.fillStyle=color; g.textAlign=align; g.textBaseline=base; g.font=`${weight} ${size}px ${mono?MONO:SANS}`; g.fillText(s,x,y); };
    const hex=h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16));
    const mix=(a,b,t)=>{ const A=hex(a),B=hex(b); return `rgb(${A.map((v,i)=>Math.round(v*(1-t)+B[i]*t)).join(",")})`; };
    const signed=v=> v>=0 ? mix(C.panel2,C.tealhi,Math.min(1,v/1.4)) : mix(C.panel2,"#C9CDD2",Math.min(1,-v/1.4));
    const gray=v=> mix("#050505",C.text,Math.max(0,Math.min(1,v)));
    const grid=(x,y,cell,rows,cols,fn,o={})=>{ const {hl=null,hlColor=C.tealhi,gap=1}=o;
      for(let r=0;r<rows;r++) for(let c=0;c<cols;c++){ g.fillStyle=fn(r,c); g.fillRect(x+c*cell,y+r*cell,cell-gap,cell-gap); }
      g.strokeStyle=C.line2; g.lineWidth=1; g.strokeRect(x-0.5,y-0.5,cols*cell,rows*cell);
      if(hl){ g.strokeStyle=hlColor; g.lineWidth=2; g.strokeRect(x+hl.c*cell-1.5,y+hl.r*cell-1.5,(hl.w||1)*cell+2,(hl.h||1)*cell+2); } };
    const arrow=(x1,y1,x2,y2,color=C.text3)=>{ g.strokeStyle=color; g.fillStyle=color; g.lineWidth=1.5; g.beginPath(); g.moveTo(x1,y1); g.lineTo(x2,y2); g.stroke();
      const a=Math.atan2(y2-y1,x2-x1); g.beginPath(); g.moveTo(x2,y2); g.lineTo(x2-8*Math.cos(a-0.45),y2-8*Math.sin(a-0.45)); g.lineTo(x2-8*Math.cos(a+0.45),y2-8*Math.sin(a+0.45)); g.closePath(); g.fill(); };
    const label=(s,x,y,color=C.text3)=>text(s.toUpperCase?s:s,x,y,{size:12,color,mono:true});
    const hbar=(x,y,w,h,frac,color)=>{ g.fillStyle=C.panel2; g.fillRect(x,y,w,h); g.fillStyle=color; g.fillRect(x,y,Math.max(0,Math.min(1,frac))*w,h); };
    return {g,text,mix,signed,gray,grid,arrow,label,hbar,C};
  }

  // ---------- Stage ----------
  function Stage(root, scenes, state={}){
    root.innerHTML="";
    const fig=document.createElement("figure"); fig.className="anim-fig";
    const stage=document.createElement("div"); stage.className="anim-stage";
    const cv=document.createElement("canvas"); cv.setAttribute("role","img");
    stage.appendChild(cv); fig.appendChild(stage);
    const bar=document.createElement("div"); bar.className="anim-bar";
    const steps=document.createElement("div"); steps.className="anim-steps";
    const acts=document.createElement("div"); acts.className="anim-acts";
    const prev=btn("上一步"), play=btn("暂停"), next=btn("下一步");
    bar.append(steps,acts,prev,play,next); fig.appendChild(bar);
    const cap=document.createElement("figcaption"); fig.appendChild(cap); root.appendChild(fig);
    function btn(s){ const b=document.createElement("button"); b.type="button"; b.textContent=s; return b; }
    const dpr=Math.min(window.devicePixelRatio||1,2); cv.width=W*dpr; cv.height=H*dpr;
    const g=cv.getContext("2d"); g.scale(dpr,dpr); const K=mkCtx(g);
    let i=0, playing=!(window.matchMedia&&matchMedia("(prefers-reduced-motion: reduce)").matches), t0=performance.now(), visible=true;
    scenes.forEach((s,k)=>{ const b=btn(String(k+1)); b.setAttribute("aria-label",s.title); b.onclick=()=>go(k); steps.appendChild(b); });
    function go(k){ i=(k+scenes.length)%scenes.length; t0=performance.now(); const s=scenes[i];
      [...steps.children].forEach((b,j)=>b.setAttribute("aria-pressed",String(j===i)));
      cap.innerHTML=`<b>${s.title}</b>${s.text}`; cv.setAttribute("aria-label",s.title);
      acts.innerHTML=""; (s.actions||[]).forEach(a=>{ const b=btn(typeof a.label==="function"?a.label(state):a.label); b.onclick=()=>{ a.run(state); go(i); }; acts.appendChild(b); });
      draw(); }
    function draw(){ g.fillStyle=C.bg; g.fillRect(0,0,W,H); scenes[i].draw(K,state,(performance.now()-t0)/1000);
      K.text(`${i+1} / ${scenes.length}`,W-20,28,{size:12,color:C.text3,mono:true,align:"right"}); }
    prev.onclick=()=>go(i-1); next.onclick=()=>go(i+1);
    const setPlay=p=>{ playing=p; play.textContent=p?"暂停":"播放"; play.setAttribute("aria-pressed",String(p)); };
    play.onclick=()=>setPlay(!playing); setPlay(playing);
    cv.addEventListener("click",e=>{ const s=scenes[i]; if(!s.onClick) return; const r=cv.getBoundingClientRect();
      if(s.onClick((e.clientX-r.left)*W/r.width,(e.clientY-r.top)*H/r.height,state)){ setPlay(false); draw(); } });
    if("IntersectionObserver" in window) new IntersectionObserver(es=>{ visible=es[0].isIntersecting; }).observe(fig);
    (function loop(){ if(playing&&visible&&scenes[i].animate) draw(); requestAnimationFrame(loop); })();
    if(document.fonts&&document.fonts.ready) document.fonts.ready.then(draw);
    go(0);
  }

  // =====================================================================
  // 1. patch — how a pixel's position inside a patch survives patch embedding
  // =====================================================================
  function patchWidget(root){
    const R=rng(7), G=gaussFn(R), P=4, N=16;
    const Wm=Array.from({length:16},()=>Array.from({length:N},()=>G()*0.6));
    const Wi=inverse(Wm); const PE=Array.from({length:4},()=>Array.from({length:16},()=>G()*0.45));
    const st={dot:{r:1,c:2}, painted:null, caseB:false};
    const path=[[1,2],[1,3],[2,3],[3,3],[3,2],[2,1],[1,1],[1,5],[2,6],[5,6],[6,2],[1,2]];
    const IMG={x:40,y:100,cell:34};
    const pidx=(r,c)=>(r>=4?2:0)+(c>=4?1:0);
    const imgOf=(d)=>{ const m=Array.from({length:8},()=>Array(8).fill(0)); m[d.r][d.c]=1; return m; };
    const patchOf=(pi,src)=>{ const R0=pi>=2?4:0,C0=pi%2?4:0,x=[]; for(let u=0;u<P;u++) for(let v=0;v<P;v++) x.push(src[R0+u][C0+v]); return x; };
    function autoDot(t){ const k=Math.floor(t/0.9)%path.length; st.dot={r:path[k][0],c:path[k][1]}; }
    function image(K,src,lab,showBox=true){ const {x,y,cell}=IMG;
      K.grid(x,y,cell,8,8,(r,c)=>K.gray(src[r][c]));
      K.g.strokeStyle=C.teal; K.g.lineWidth=1.5; K.g.strokeRect(x-1,y-1,8*cell+1,8*cell+1);
      K.g.beginPath(); K.g.moveTo(x+4*cell-0.5,y); K.g.lineTo(x+4*cell-0.5,y+8*cell); K.g.moveTo(x,y+4*cell-0.5); K.g.lineTo(x+8*cell,y+4*cell-0.5); K.g.stroke();
      [0,1,2,3].forEach(k=>K.label(`patch ${k}`,x+(k%2)*4*cell+6,y+(k>=2?4:0)*cell+16,C.teal));
      if(showBox){ const pi=pidx(st.dot.r,st.dot.c),R0=pi>=2?4:0,C0=pi%2?4:0; K.g.strokeStyle=C.tealhi; K.g.lineWidth=2.5; K.g.strokeRect(x+C0*cell-2,y+R0*cell-2,4*cell+3,4*cell+3); }
      K.label(lab,x,y-14); }
    const click=(x,y)=>{ const c=Math.floor((x-IMG.x)/IMG.cell), r=Math.floor((y-IMG.y)/IMG.cell); if(r>=0&&r<8&&c>=0&&c<8){ st.dot={r,c}; st.manual=true; return true; } return false; };
    const tick=t=>{ if(!st.manual) autoDot(t); };
    Stage(root,[
      { title:"切成 patch", text:"8×8 的小图切成 2×2 个 4×4 的 patch。亮点在图上移动，青色框是它所在的 patch。模型要定位它，需要两条信息：在哪个 patch，以及在 patch 里的哪个位置。点图上的格子可以手动放亮点。",
        animate:true, onClick:click,
        draw(K,_,t){ tick(t); image(K,imgOf(st.dot),"8×8 图像 · 2×2 个 patch"); const pi=pidx(st.dot.r,st.dot.c);
          K.label("亮点",380,150); K.text(`图像第 ${st.dot.r} 行、第 ${st.dot.c} 列`,380,184,{size:22});
          K.text(`= patch ${pi} 内的 (u, v) = (${st.dot.r%4}, ${st.dot.c%4})`,380,220,{size:22,color:C.tealhi});
          K.text("① 在哪个 patch",400,300,{size:18,color:C.text2}); K.text("② 在 patch 里的哪个位置",400,334,{size:18,color:C.tealhi});
          K.text("后面几步说明这两条信息分别由谁负责。",380,392,{size:15,color:C.text3}); } },
      { title:"展平成向量", text:"4×4 的 patch 按行展平成 16 维向量 x，patch 内第 (u, v) 个像素落在第 j = 4u + v 位。真实 ViT 里，14×14 的 RGB patch 展平后是 588 维。",
        animate:true, onClick:click,
        draw(K,_,t){ tick(t); image(K,imgOf(st.dot),"图像"); const pi=pidx(st.dot.r,st.dot.c), x=patchOf(pi,imgOf(st.dot)), j=x.indexOf(1);
          K.label(`patch ${pi}`,400,126); K.grid(400,136,40,4,4,(r,c)=>K.gray(x[r*4+c]),{hl:{r:Math.floor(j/4),c:j%4}});
          K.arrow(568,216,612,216); K.label("展平",572,202);
          K.label("x · 16 维",400,352); K.grid(400,362,33,1,16,(r,c)=>K.gray(x[c]),{hl:{r:0,c:j}});
          for(let k=0;k<16;k++) K.text(String(k),400+k*33+16,412,{size:11,mono:true,color:k===j?C.tealhi:C.text3,align:"center"});
          K.text(`j = 4u + v = 4·${Math.floor(j/4)} + ${j%4} = ${j}`,400,452,{size:20,mono:true,color:C.tealhi}); } },
      { title:"乘 W：亮的像素选中 W 的一列", text:"patch 嵌入是线性投影 t = Wx + b。x 只有第 j 位是 1，Wx 正好是 W 的第 j 列。像素换位置，选中的就是另一列，token 整体都变——patch 内的位置被编码成「哪一列被激活」。青色为正，浅灰为负。",
        animate:true,
        draw(K,_,t){ tick(t); const pi=pidx(st.dot.r,st.dot.c), x=patchOf(pi,imgOf(st.dot)), j=x.indexOf(1), tok=mv(Wm,x);
          K.label("x",40,92); K.grid(40,100,20,1,16,(r,c)=>K.gray(x[c]),{hl:{r:0,c:j}});
          K.label("W · 16 × 16",40,164); K.grid(40,174,20,16,16,(r,c)=>K.signed(Wm[r][c]),{hl:{r:0,c:j,h:16}});
          K.arrow(40+j*20+10,124,40+j*20+10,170,C.tealhi); K.text(`第 ${j} 列`,40+j*20+10,174+320+22,{size:13,color:C.tealhi,align:"center"});
          K.arrow(384,334,500,334); K.text("= Wx",410,320,{size:18,mono:true});
          K.label("token t · 16 维",540,164); K.grid(540,174,20,16,1,r=>K.signed(tok[r]));
          K.g.strokeStyle=C.line2; K.g.beginPath(); K.g.moveTo(760,170); K.g.lineTo(760,498); K.g.stroke();
          tok.forEach((v,k)=>{ const w=Math.max(-1,Math.min(1,v/1.4))*150; K.g.fillStyle=v>=0?C.tealhi:"#C9CDD2"; K.g.fillRect(v>=0?760:760+w,175+k*20,Math.abs(w),16); });
          K.text("同一列 = 同一个 token",600,132,{size:15,color:C.tealhi}); } },
      { title:"位置编码只认 patch", text:"加上位置编码：t′ = Wx + b + PE(patch)。PE 只取决于 patch 编号——同一个 patch 里移动像素，PE 不变；跨 patch 才跳变。所以「在 patch 内哪里」完全由 Wx 负责。2D RoPE 也一样，坐标是 patch 的行列号。",
        animate:true, onClick:click,
        draw(K,_,t){ tick(t); image(K,imgOf(st.dot),"图像"); const pi=pidx(st.dot.r,st.dot.c), tok=mv(Wm,patchOf(pi,imgOf(st.dot)));
          const col=(arr,xx,lab,color)=>{ K.text(lab,xx,126,{size:14,color,align:"center"}); K.grid(xx-11,138,22,16,1,r=>K.signed(arr[r])); };
          col(tok,420,"Wx",C.tealhi); K.text("+",470,322,{size:24,align:"center"}); col(PE[pi],520,`PE(${pi})`,C.text2);
          K.text("=",570,322,{size:24,align:"center"}); col(tok.map((v,k)=>v+PE[pi][k]),620,"t′",C.text);
          K.label("PE 表 · 每个 patch 一条",700,126); PE.forEach((pe,k)=>{ K.grid(700+k*58,138,22,16,1,r=>K.signed(pe[r]),{hl:k===pi?{r:0,c:0,h:16}:null,hlColor:C.text}); K.text(`#${k}`,711+k*58,508,{size:12,mono:true,color:k===pi?C.text:C.text3,align:"center"}); }); } },
      { title:"可逆：从 token 把 patch 还原", text:"这里 D = 16 = p²，随机的 W 满秩，所以 x = W⁻¹(t − b) 能原样解出 patch——任意灰度图案都行。真实编码器里 D ≥ 3p²（如 588 → 768），投影同样可以是单射：切 patch 这一步本身不丢信息。",
        actions:[{label:"随机涂一个 patch",run:s=>{ s.painted=Array.from({length:N},()=>Math.round(R()*100)/100); }}],
        draw(K){ const x=st.painted||patchOf(pidx(st.dot.r,st.dot.c),imgOf(st.dot)), tok=mv(Wm,x), rec=mv(Wi,tok), err=Math.max(...x.map((v,k)=>Math.abs(v-rec[k])));
          K.label("原始 patch x",60,146); K.grid(60,158,52,4,4,(r,c)=>K.gray(x[r*4+c]));
          K.arrow(288,262,350,262); K.text("W",312,248,{size:18,mono:true});
          K.label("token t",380,146); K.grid(380,158,20,16,1,r=>K.signed(tok[r]));
          K.arrow(424,262,486,262); K.text("W⁻¹",438,248,{size:18,mono:true});
          K.label("还原 x̂",520,146); K.grid(520,158,52,4,4,(r,c)=>K.gray(rec[r*4+c]));
          K.text(`最大误差 ${err.toExponential(1)}`,760,250,{size:18,mono:true,color:C.tealhi}); K.text("只剩浮点舍入",760,280,{size:14,color:C.text3});
          K.text("D ≥ 3p² 且 W 满秩 ⇒ 投影是单射",60,486,{size:18,color:C.tealhi}); } },
      { title:"合并 2×2：拼接保留子位置，平均会丢", text:"送进 LLM 前常把相邻 2×2 个 token 合成一个。拼接到通道维（pixel-unshuffle）时，哪个子 patch 亮着仍看得出；取平均时，「亮点在 patch 0 的 (1,2)」和「在 patch 1 的 (1,2)」得到完全相同的向量。这一幕不加位置编码。",
        actions:[{label:"切换情况",run:s=>{ s.caseB=!s.caseB; }}],
        draw(K){ const pc=st.caseB?{r:1,c:6}:{r:1,c:2}; const src=imgOf(pc); const save=st.dot; st.dot=pc;
          image(K,src,st.caseB?"情况 B · 亮点在 patch 1 的 (1, 2)":"情况 A · 亮点在 patch 0 的 (1, 2)",false); st.dot=save;
          const toks=s=>[0,1,2,3].map(k=>mv(Wm,patchOf(k,s))), A=toks(src), B=toks(imgOf(st.caseB?{r:1,c:2}:{r:1,c:6}));
          const cat=t=>[].concat(...t), mean=t=>t[0].map((_,k)=>t.reduce((s,v)=>s+v[k],0)/4);
          const bars=(vals,x,y,w,h,lab)=>{ K.label(lab,x,y-8); const mid=y+h/2, bw=w/vals.length; K.g.strokeStyle=C.line2; K.g.beginPath(); K.g.moveTo(x,mid); K.g.lineTo(x+w,mid); K.g.stroke();
            vals.forEach((v,k)=>{ const hh=Math.max(-1,Math.min(1,v/1.4))*h/2; K.g.fillStyle=v>=0?C.tealhi:"#C9CDD2"; K.g.fillRect(x+k*bw+1,hh>=0?mid-hh:mid,Math.max(1,bw-2),Math.abs(hh)); }); };
          bars(cat(A),380,150,540,90,"拼接 · 64 维 · 每段一个子 patch"); for(let k=1;k<4;k++){ K.g.strokeStyle=C.grey; K.g.setLineDash([3,4]); K.g.beginPath(); K.g.moveTo(380+k*135,146); K.g.lineTo(380+k*135,244); K.g.stroke(); K.g.setLineDash([]); }
          bars(mean(A).flatMap(v=>[v,v,v,v]),380,330,540,90,"平均 · 16 维");
          const dC=Math.max(...cat(A).map((v,k)=>Math.abs(v-cat(B)[k]))), dM=Math.max(...mean(A).map((v,k)=>Math.abs(v-mean(B)[k])));
          K.text(`A 与 B 的差：拼接 ${dC.toFixed(2)}　平均 ${dM.toFixed(2)}`,380,470,{size:17,mono:true});
          if(dM<1e-9) K.text("平均后 A 和 B 无法区分",380,504,{size:16,color:C.red}); } },
      { title:"真正丢信息：送进模型前先缩小", text:"把 2×2 个像素平均成 1 个，不同的原图可能变成同一张小图，之后无论 W 多好都还原不了。OSWorld 的降采样实验里分辨率越低越差；屏幕越大、按钮越小，这一步越致命。",
        draw(K){ const a=Array.from({length:8},()=>Array(8).fill(0)), b=Array.from({length:8},()=>Array(8).fill(0)); a[2][2]=a[3][3]=1; b[2][3]=b[3][2]=1;
          const down=s=>Array.from({length:4},(_,r)=>Array.from({length:4},(_,c)=>(s[2*r][2*c]+s[2*r][2*c+1]+s[2*r+1][2*c]+s[2*r+1][2*c+1])/4));
          [[a,"原图 A",60],[b,"原图 B",308]].forEach(([s,l,x0])=>{ K.label(l,x0,138); K.grid(x0,150,26,8,8,(r,c)=>K.gray(s[r][c])); });
          K.arrow(560,254,620,254); K.label("每 2×2 平均",548,236);
          K.text("缩小后 · A 和 B 相同",650,138,{size:14,color:C.red}); K.grid(650,150,52,4,4,(r,c)=>K.gray(down(a)[r][c]*2));
          K.text("两张不同的原图 → 同一张小图：不可逆",60,470,{size:18,color:C.red}); } }
    ], st);
  }

  // =====================================================================
  // 2. bottleneck — projecting into fewer dimensions than the raw values
  // =====================================================================
  function bottleneckWidget(root){
    const R=rng(11), G=gaussFn(R), N=16;
    const base=Array.from({length:24},()=>Array.from({length:N},()=>G()*0.5));
    const st={d:12, x:Array.from({length:N},()=>Math.round(R()*100)/100)};
    const Wd=d=>base.slice(0,d);
    Stage(root,[
      { title:"维度不够：还原不回来", text:"把 16 个像素投到 D 维再求最好的还原 x̂ = W⁺t。D ≥ 16 时误差为 0；D < 16 时一定有误差——线性映射的秩不超过 D，必然有一部分图案被压掉。用按钮改 D。",
        actions:[{label:"D − 2",run:s=>{ s.d=Math.max(2,s.d-2); }},{label:"D + 2",run:s=>{ s.d=Math.min(24,s.d+2); }},{label:"换一个 patch",run:s=>{ s.x=Array.from({length:N},()=>Math.round(R()*100)/100); }}],
        draw(K){ const Wm=Wd(st.d), tok=mv(Wm,st.x), rec=mv(pinv(Wm),tok), err=Math.sqrt(st.x.reduce((s,v,k)=>s+(v-rec[k])**2,0)/N);
          K.label("原始 patch · 16 个数",60,146); K.grid(60,158,52,4,4,(r,c)=>K.gray(st.x[r*4+c]));
          K.arrow(288,262,348,262); K.text(`W · ${st.d}×16`,292,246,{size:14,mono:true});
          K.label(`token · ${st.d} 维`,376,146); K.grid(376,158,14,Math.min(st.d,24),1,r=>K.signed(tok[r]));
          K.arrow(408,262,466,262); K.text("W⁺",424,246,{size:16,mono:true});
          K.label("还原 x̂",500,146); K.grid(500,158,52,4,4,(r,c)=>K.gray(rec[r*4+c]));
          const ok=err<1e-6; K.text(`D = ${st.d}`,760,210,{size:28,mono:true,color:ok?C.tealhi:C.red});
          K.text(`均方根误差 ${err.toFixed(3)}`,760,248,{size:16,mono:true,color:ok?C.tealhi:C.red});
          K.text(ok?"D ≥ 16：可以无损":"D < 16：必然有损",760,280,{size:15,color:ok?C.tealhi:C.red});
          // error curve over D
          const xs=[]; for(let d=2;d<=24;d+=2){ const Wm2=Wd(d), r2=mv(pinv(Wm2),mv(Wm2,st.x)); xs.push([d,Math.sqrt(st.x.reduce((s,v,k)=>s+(v-r2[k])**2,0)/N)]); }
          const ox=60,oy=500,w=840,h=110, mx=Math.max(...xs.map(p=>p[1]),1e-3);
          K.g.strokeStyle=C.line2; K.g.beginPath(); K.g.moveTo(ox,oy); K.g.lineTo(ox+w,oy); K.g.stroke(); K.label("误差随 D 的变化",ox,oy-h-10);
          const X=d=>ox+(d-2)/22*w, Y=e=>oy-e/mx*h;
          K.g.strokeStyle=C.teal; K.g.lineWidth=2; K.g.beginPath(); xs.forEach(([d,e],k)=>k?K.g.lineTo(X(d),Y(e)):K.g.moveTo(X(d),Y(e))); K.g.stroke();
          xs.forEach(([d,e])=>{ K.g.fillStyle=d===st.d?C.text:(e<1e-6?C.tealhi:C.red); K.g.beginPath(); K.g.arc(X(d),Y(e),d===st.d?5:3,0,7); K.g.fill(); K.text(String(d),X(d),oy+16,{size:11,mono:true,color:C.text3,align:"center"}); });
          K.g.strokeStyle=C.grey; K.g.setLineDash([3,4]); K.g.beginPath(); K.g.moveTo(X(16),oy-h); K.g.lineTo(X(16),oy); K.g.stroke(); K.g.setLineDash([]); K.text("D = 16",X(16)+6,oy-h+12,{size:12,mono:true,color:C.text3}); } },
      { title:"不同的 patch 变成同一个 token", text:"D < 16 时，W 有「零空间」：给 patch 加上零空间里的任意图案 n，Wn = 0，token 一模一样。模型从 token 出发，原则上分不清这两个 patch。",
        actions:[{label:"D − 2",run:s=>{ s.d=Math.max(2,s.d-2); }},{label:"D + 2",run:s=>{ s.d=Math.min(24,s.d+2); }}],
        draw(K){ const Wm=Wd(st.d), P=pinv(Wm); const rnd=Array.from({length:N},(_,k)=>Math.sin(k*1.7)*0.6);
          const proj=mv(P,mv(Wm,rnd)); const n=rnd.map((v,k)=>v-proj[k]); const nn=Math.max(...n.map(Math.abs));
          const x1=st.x, x2=x1.map((v,k)=>v+(nn>1e-6?n[k]/nn*0.45:0)); const t1=mv(Wm,x1), t2=mv(Wm,x2);
          const dx=Math.max(...x1.map((v,k)=>Math.abs(v-x2[k]))), dt=Math.max(...t1.map((v,k)=>Math.abs(v-t2[k])));
          [[x1,"patch 1",60],[x2,"patch 2 = patch 1 + n",300]].forEach(([x,l,x0])=>{ K.label(l,x0,146); K.grid(x0,158,44,4,4,(r,c)=>K.gray(x[r*4+c])); });
          K.label(`token 1 · ${st.d} 维`,560,146); K.grid(560,158,14,st.d,1,r=>K.signed(t1[r]));
          K.label("token 2",650,146); K.grid(650,158,14,st.d,1,r=>K.signed(t2[r]));
          K.text(`patch 差 ${dx.toFixed(2)}`,60,420,{size:18,mono:true}); K.text(`token 差 ${dt.toFixed(3)}`,300,420,{size:18,mono:true,color:dt<1e-6&&dx>1e-3?C.red:C.tealhi});
          K.text(st.d<16?"两个不同的 patch → 同一个 token：信息丢了":"D ≥ 16：零空间只有 0，不存在这样的 n",60,470,{size:17,color:st.d<16?C.red:C.tealhi}); } },
      { title:"RAE 的下界：宽度小于 token 维度", text:"RAE（arXiv 2510.11690）§4.1：用 DINOv2-B 编码（每个 token 768 维），让扩散模型拟合单张图。DiT 宽度 d < 768 时质量差、损失降不下去；d ≥ 768 几乎完美复现；只加深度没用。定理 1 的下界：平均损失 ≥ (n − d)/n。",
        animate:true,
        draw(K,_,t){ const n=768, ox=90, oy=440, w=780, h=280, dmax=1024; const X=d=>ox+d/dmax*w, Y=v=>oy-v*h;
          K.g.strokeStyle=C.line2; K.g.lineWidth=1; K.g.beginPath(); K.g.moveTo(ox,oy-h); K.g.lineTo(ox,oy); K.g.lineTo(ox+w,oy); K.g.stroke();
          [0,0.5,1].forEach(v=>K.text(v.toFixed(1),ox-10,Y(v)+4,{size:12,mono:true,color:C.text3,align:"right"}));
          [0,384,768,1024].forEach(d=>K.text(String(d),X(d),oy+18,{size:12,mono:true,color:C.text3,align:"center"}));
          K.label("模型宽度 d",ox+w-90,oy+40); K.label("损失下界 (n − d)/n",ox,oy-h-14);
          K.g.strokeStyle=C.red; K.g.lineWidth=2.5; K.g.beginPath(); K.g.moveTo(X(0),Y(1)); K.g.lineTo(X(n),Y(0)); K.g.stroke();
          K.g.strokeStyle=C.tealhi; K.g.beginPath(); K.g.moveTo(X(n),Y(0)); K.g.lineTo(X(dmax),Y(0)); K.g.stroke();
          const d=((t*120)%dmax), v=Math.max(0,(n-d)/n); K.g.fillStyle=v>0?C.red:C.tealhi; K.g.beginPath(); K.g.arc(X(d),Y(v),6,0,7); K.g.fill();
          K.text(`d = ${Math.round(d)}　下界 ${v.toFixed(2)}`,X(Math.min(d,800))+10,Y(v)-12,{size:14,mono:true,color:v>0?C.red:C.tealhi});
          [[384,"DiT-S 宽 384：满是伪影"],[768,"d = n = 768：几乎完美"]].forEach(([dd,l])=>{ K.g.strokeStyle=C.grey; K.g.setLineDash([3,4]); K.g.beginPath(); K.g.moveTo(X(dd),oy-h); K.g.lineTo(X(dd),oy); K.g.stroke(); K.g.setLineDash([]); K.text(l,X(dd)+6,oy-h+16+(dd===768?22:0),{size:13,color:C.text2}); });
          K.text("场景是扩散生成；VLM 的判别式投影不加噪声，结论要打折扣",ox,510,{size:13,color:C.text3}); } },
      { title:"前沿 VLM 的维度账", text:"每个送进 LLM 的视觉 token 覆盖的原始像素数值（灰）对比 LLM 维度（青 / 红）。红色表示维度少于原始数值，必然有损；维度够只是无损的必要条件。结构数字据论文表格与 Purshow Notes，计算为本笔记所做。",
        draw(K){ const rows=[["Qwen2.5-VL-3B",2352,2048],["Qwen2.5-VL-7B",2352,3584],["Qwen2.5-VL-72B",2352,8192],["Qwen3.8-Flash-Next",3072,2560],["DeepSeek-V4.1-Flash",5292,5120],["Kimi K3",2352,7168],["Inkling（encoder-free）",4800,6144]];
          const ox=250, w=600, mx=8192, top=96, rh=56;
          rows.forEach(([n,raw,d],k)=>{ const y=top+k*rh; K.text(n,ox-14,y+20,{size:14,align:"right"});
            K.hbar(ox,y+4,w,12,raw/mx,C.grey); K.hbar(ox,y+20,w,12,d/mx,d<raw?C.red:C.tealhi);
            K.text(`${raw} → ${d}　×${(d/raw).toFixed(2)}`,ox+Math.max(raw,d)/mx*w+10,y+28,{size:12,mono:true,color:d<raw?C.red:C.text2}); });
          K.label("灰 = 原始像素数值　青 / 红 = 送进 LLM 的维度",ox,top-20); } }
    ], st);
  }

  // =====================================================================
  // 3. vae — compression by design vs ViT expansion
  // =====================================================================
  function vaeWidget(root){
    // synthetic 96×64 "screen": window frame, 1-px rule, small icon, text strokes
    const Wd=96, Hd=64; const img=Array.from({length:Hd},()=>Array(Wd).fill(0.08));
    for(let x=0;x<Wd;x++){ img[6][x]=0.55; img[Hd-1][x]=0.3; } for(let y=6;y<Hd;y++){ img[y][0]=0.3; img[y][Wd-1]=0.3; }
    for(let x=6;x<90;x++) img[20][x]=0.9;                                   // 1-px rule
    [[30,10],[30,14],[32,12],[34,10],[34,14]].forEach(([y,x])=>{ img[y][x]=1; });  // tiny 5-px icon (an X)
    for(let r=0;r<3;r++) for(let x=24;x<24+50-r*9;x++) if((x*7+r)%5<3) img[30+r*6][x]=0.85;  // text strokes
    for(let y=44;y<56;y++) for(let x=60;x<84;x++) img[y][x]=(y===44||y===55||x===60||x===83)?0.95:0.25; // button
    for(let x=66;x<78;x++) if(x%2) img[50][x]=0.9;
    // 8×8 DCT basis
    const B=8, basis=[]; for(let u=0;u<B;u++) for(let v=0;v<B;v++){ const a=u?Math.sqrt(2/B):Math.sqrt(1/B), b=v?Math.sqrt(2/B):Math.sqrt(1/B);
      basis.push({u,v,f:(x,y)=>a*b*Math.cos((2*x+1)*u*Math.PI/16)*Math.cos((2*y+1)*v*Math.PI/16)}); }
    basis.sort((p,q)=>(p.u+p.v)-(q.u+q.v)||p.u-q.u);
    const st={k:3};
    function recon(k){ const out=Array.from({length:Hd},()=>Array(Wd).fill(0));
      for(let by=0;by<Hd;by+=B) for(let bx=0;bx<Wd;bx+=B) for(let i=0;i<k;i++){ const f=basis[i].f; let c=0;
        for(let y=0;y<B;y++) for(let x=0;x<B;x++) c+=img[by+y][bx+x]*f(x,y);
        for(let y=0;y<B;y++) for(let x=0;x<B;x++) out[by+y][bx+x]+=c*f(x,y); }
      return out; }
    function pic(K,m,x0,y0,s,fn){ for(let y=0;y<Hd;y++) for(let x=0;x<Wd;x++){ K.g.fillStyle=fn?fn(m[y][x],y,x):K.gray(m[y][x]); K.g.fillRect(x0+x*s,y0+y*s,s,s); }
      K.g.strokeStyle=C.line2; K.g.strokeRect(x0-0.5,y0-0.5,Wd*s+1,Hd*s+1); }
    Stage(root,[
      { title:"ViT 补丁嵌入变宽，VAE 变窄", text:"同样是「把一块像素变成一个向量」，两者方向相反。ViT 的补丁嵌入把 588 个数投到 1,280 维（Qwen2.5-VL），留足了无损的余地；Wan2.1-VAE 把 4×8×8×3 = 768 个数压到 16 个通道，元素压缩比 48:1（据 Purshow 的 Video VAE 笔记）。",
        animate:true,
        draw(K,_,t){ const p=(Math.sin(t*1.2)+1)/2;
          const col=(x,lab,from,to,color,note)=>{ K.label(lab,x,100); const s=4, cols=24;
            const show=n=>{ for(let k=0;k<n;k++){ K.g.fillStyle=color; K.g.fillRect(x+(k%cols)*s*1.6,0+((k/cols)|0)*s*1.6,s,s); } };
            K.g.save(); K.g.translate(0,124); show(Math.round(from+(to-from)*p)); K.g.restore();
            K.text(`${from} → ${to}`,x,470,{size:24,mono:true,color}); K.text(note,x,500,{size:14,color:C.text2}); };
          col(70,"ViT 补丁嵌入 · Qwen2.5-VL",588,1280,C.tealhi,"变宽：可以无损");
          col(520,"VAE · Wan2.1-VAE",768,16,C.red,"变窄 48:1：设计上就有损");
          K.text("每个小方块 = 一个数",70,90-20,{size:12,color:C.text3}); } },
      { title:"VAE 压掉的是高频细节", text:"示意：每个 8×8 块只保留前 k 个低频 DCT 系数（压缩比 64:k），再还原。LDM 论文把 VAE 这一阶段称为「感知压缩」，会去掉高频细节——对屏幕来说，1 像素的线、5 像素的小图标、细小文字正是高频。右图红色是丢掉的部分。用按钮改 k。",
        actions:[{label:s=>`k = ${s.k}，换一个`,run:s=>{ s.k = s.k>=10?1:(s.k===1?3:s.k===3?6:10); }}],
        draw(K){ const rc=recon(st.k), s=3;
          K.label("原图 · 96×64 的示意屏幕",40,96); pic(K,img,40,108,s);
          K.label(`保留 ${st.k} 个系数 · 压缩 ${(64/st.k).toFixed(1)}:1`,340,96); pic(K,rc,340,108,s);
          K.label("丢掉的部分",640,96); pic(K,img,640,108,s,(v,y,x)=>{ const d=Math.abs(v-rc[y][x]); return K.mix("#050505",C.red,Math.min(1,d*2.2)); });
          K.text("1 像素的线、小图标、细文字最先消失；大块颜色和粗边框保留得最好",40,350,{size:15,color:C.text2});
          K.text("生成需要 VAE 的紧凑潜空间；VLM 做理解用的是补丁嵌入，不经过这一步",40,384,{size:15,color:C.text3}); } }
    ], st);
  }

  // =====================================================================
  // 4. query — fixed number of queries vs one-to-one projection
  // =====================================================================
  function queryWidget(root){
    const sizes=[[224,224],[448,448],[1024,1024],[1920,1080],[3840,2160]];
    const st={s:1};
    // synthetic saliency over a 16×16 patch grid: a big window in the middle, a small target icon in the corner
    const Gd=16, sal=Array.from({length:Gd},(_,r)=>Array.from({length:Gd},(_,c)=>{ const dr=(r-7.5)/5, dc=(c-7.5)/6; return Math.exp(-(dr*dr+dc*dc)); }));
    const target={r:1,c:14};
    const cells=[]; for(let r=0;r<Gd;r++) for(let c=0;c<Gd;c++) cells.push({r,c,s:sal[r][c]+((r*13+c*7)%11)/60});
    const ranked=[...cells].sort((a,b)=>b.s-a.s);
    const Q=8, attend=Array.from({length:Q},(_,q)=>ranked.slice(q*5,q*5+5));
    const covered=new Set(attend.flat().map(p=>p.r*Gd+p.c));
    function screen(K,x0,y0,cell,dimFn){
      for(let r=0;r<Gd;r++) for(let c=0;c<Gd;c++){ const v=0.12+sal[r][c]*0.35; K.g.fillStyle=dimFn?dimFn(r,c,v):K.gray(v); K.g.fillRect(x0+c*cell,y0+r*cell,cell-1,cell-1); }
      K.g.fillStyle=C.text; K.g.fillRect(x0+target.c*cell+cell*0.25,y0+target.r*cell+cell*0.25,cell*0.5,cell*0.5);
      K.g.strokeStyle=C.line2; K.g.strokeRect(x0-0.5,y0-0.5,Gd*cell,Gd*cell); }
    Stage(root,[
      { title:"固定数量 query 的容量账", text:"Q 个 query、每个 d 维，总容量 Q·d 与分辨率无关；原图有 H·W·3 个数，比值 ∝ 1/(HW)。BLIP-2 是 32 × 768 = 24,576，作者明说是有意设计的信息瓶颈。另一行用 256 个 query × 4,096 维作示例。用按钮换分辨率。",
        actions:[{label:s=>`分辨率 ${sizes[s.s][0]}×${sizes[s.s][1]}，换一个`,run:s=>{ s.s=(s.s+1)%sizes.length; }}],
        draw(K){ const [w,h]=sizes[st.s], raw=w*h*3; const rows=[["BLIP-2 · 32 × 768",32*768],["示例 · 256 × 4,096",256*4096]];
          K.label(`原图 ${w}×${h}×3`,80,120); K.text(raw.toLocaleString(),80,156,{size:30,mono:true});
          const L=v=>Math.log10(v), lo=4, hi=7.6, X=v=>80+(L(v)-lo)/(hi-lo)*780;
          K.g.strokeStyle=C.line2; K.g.beginPath(); K.g.moveTo(80,220); K.g.lineTo(860,220); K.g.stroke();
          [1e4,1e5,1e6,1e7].forEach(v=>{ K.text(v.toExponential(0).replace("e+","e"),X(v),240,{size:11,mono:true,color:C.text3,align:"center"}); });
          K.g.fillStyle=C.text; K.g.beginPath(); K.g.arc(X(raw),220,6,0,7); K.g.fill(); K.text("原图",X(raw),206,{size:12,align:"center",color:C.text2});
          rows.forEach(([n,cap],k)=>{ const y=300+k*80, ratio=cap/raw; K.text(n,80,y,{size:15});
            K.hbar(80,y+12,780,14,(L(cap)-lo)/(hi-lo),ratio<1?C.red:C.tealhi);
            K.text(`容量 ${cap.toLocaleString()}　= 原图的 ${(ratio*100).toFixed(ratio<0.01?2:1)}%`,80,y+48,{size:14,mono:true,color:ratio<1?C.red:C.tealhi}); });
          K.text("横轴为对数刻度；分辨率翻倍，容量比降到 1/4",80,510,{size:13,color:C.text3}); } },
      { title:"抽象器：注意力集中在少数区域", text:"Honeybee 的观察：resampler、Q-Former 这类抽象器没有局部性设计，query 的注意力集中在少数显著区域，细节丢掉。示意图里 8 个 query 都盯着中间的大窗口，角落的小图标没有任何 query 看到（红）。",
        animate:true,
        draw(K,_,t){ const x0=60,y0=96,cell=24; screen(K,x0,y0,cell,(r,c,v)=>covered.has(r*Gd+c)?K.gray(v+0.2):K.gray(v*0.45));
          const hit=covered.has(target.r*Gd+target.c); K.g.strokeStyle=hit?C.tealhi:C.red; K.g.lineWidth=2.5; K.g.strokeRect(x0+target.c*cell-2,y0+target.r*cell-2,cell+3,cell+3);
          K.text(hit?"":"没有 query 看到这个图标",x0+target.c*cell-180,y0+target.r*cell-8,{size:13,color:C.red});
          const qx=560; K.label("8 个 query",qx,90);
          attend.forEach((ps,q)=>{ const qy=120+q*46; K.g.fillStyle=C.teal; K.g.fillRect(qx,qy,30,30);
            const a=0.25+0.25*(1+Math.sin(t*2+q))/2; K.g.strokeStyle=`rgba(72,176,180,${a})`; K.g.lineWidth=1;
            ps.forEach(p=>{ K.g.beginPath(); K.g.moveTo(qx,qy+15); K.g.lineTo(x0+p.c*cell+cell/2,y0+p.r*cell+cell/2); K.g.stroke(); }); });
          K.text("容量再大，也要看注意力落在哪",640,500,{size:14,color:C.text2}); } },
      { title:"一一对应 / 局部池化：位置还在", text:"线性投影是一对一变换，每个 patch 都有自己的 token；DeCo 用 2×2 平均池化压缩，数值上同样有损，但「哪个 token 对应哪块区域」保留了下来，小图标仍落在确定的 token 里（青）。DeCo 报告视觉定位提升 7.1%。",
        draw(K){ const x0=60,y0=96,cell=24; screen(K,x0,y0,cell);
          K.label("16×16 个 patch",x0,86);
          K.arrow(470,288,520,288); K.label("2×2 平均",462,272);
          const x1=560, c2=48; for(let r=0;r<8;r++) for(let c=0;c<8;c++){ let v=0; for(let a=0;a<2;a++) for(let b=0;b<2;b++) v+=0.12+sal[2*r+a][2*c+b]*0.35; v/=4;
            if(Math.floor(target.r/2)===r&&Math.floor(target.c/2)===c) v+=0.18; K.g.fillStyle=K.gray(v); K.g.fillRect(x1+c*c2,y0+r*c2,c2-2,c2-2); }
          K.g.strokeStyle=C.tealhi; K.g.lineWidth=2.5; K.g.strokeRect(x1+Math.floor(target.c/2)*c2-2,y0+Math.floor(target.r/2)*c2-2,c2+2,c2+2);
          K.label("8×8 个 token · 网格不变",x1,86);
          K.text("比信息总量更重要的是空间局部性",60,500,{size:15,color:C.tealhi}); } }
    ], st);
  }

  const REG={patch:patchWidget, bottleneck:bottleneckWidget, vae:vaeWidget, query:queryWidget};
  function mountAll(){ document.querySelectorAll(".anim[data-anim]").forEach(el=>{ const f=REG[el.dataset.anim]; if(f&&!el.dataset.mounted){ el.dataset.mounted="1"; try{ f(el); }catch(e){ el.insertAdjacentHTML("beforeend",`<p class="anim-err">动画加载失败：${e.message}</p>`); } } }); }
  if(document.readyState==="loading") document.addEventListener("DOMContentLoaded",mountAll); else mountAll();
})();
