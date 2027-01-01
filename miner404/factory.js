function bounded404(THREE,pts,source) {
  const n=pts.length, m=Math.max(24,n*8);
  const h=[], slope=[], d=[], last=n-1;
  for(let i=0;i<last;i++) {
    const v=pts[i+1].clone().sub(pts[i]), len=v.length();
    if(!(len>0 && Number.isFinite(len))) return source;
    h.push(len);
    slope.push(v.multiplyScalar(1/len));
  }
  const loop=pts[0].equals(pts[last]);
  for(let i=0;i<n;i++) {
    if(!loop && (i===0||i===last)) {d.push(slope[i===0?0:last-1]);continue;}
    const a=i===0?last-1:i-1, b=i===last?0:i;
    const l=h[a]+2*h[b], r=2*h[a]+h[b];
    const f=(u,v)=> u*v>0 ? (l+r)/(l/u+r/v) : 0;
    d.push(new THREE.Vector2(f(slope[a].x,slope[b].x),f(slope[a].y,slope[b].y)));
  }
  const out=[pts[0].clone()];
  for(let i=0;i<last;i++) {
    const k=Math.round((i+1)*m/last)-Math.round(i*m/last);
    for(let j=1;j<k;j++) {
      const t=j/k, s=1-t;
      out.push(pts[i].clone().lerp(pts[i+1],t*t*(3-2*t))
        .addScaledVector(d[i],h[i]*t*s*s).addScaledVector(d[i+1],-h[i]*t*t*s));
    }
    out.push(pts[i+1].clone());
  }
  return out;
}
function latheBound404(THREE,p,o) {
  const n=p.length, before=new THREE.SplineCurve(p).getPoints(Math.max(24,n*8));
  if(o.wall || n>32 || n<3) return before;
  const a=p[0], b=p[n-1], closed=a.equals(b);
  if(o.closed!==false && !closed && (a.x!==0 || b.x!==0)) return before;
  let span=0, offset=0;
  for(let i=0;i<n;i++){
    const v=p[i];
    if(!(v.x>=0 && Number.isFinite(v.x+v.y))) return before;
    span=Math.max(span,Math.abs(v.x-a.x),Math.abs(v.y-a.y));
    offset=Math.max(offset,v.x,Math.abs(v.y));
    if(i>0){
      const w=p[i-1];
      if(v.equals(w)) return before;
    }
  }
  if(!(span>offset*1e-10 && span>1e-20 && offset<1e20)) return before;
  const eps=span*1e-10, area=span*eps;
  const side=(x,y,z)=>(y.x-x.x)*(z.y-x.y)-(y.y-x.y)*(z.x-x.x);
  function clash(q,proper) {
    const m=q.length-1;
    for(let i=0;i<m;i++){
      const x=q[i],y=q[i+1];
      if(!proper){
        if(x.distanceTo(y)<=eps) return true;
        if(i+1<m || closed){
          const z=q[i+1<m?i+2:1];
          if(Math.abs(side(x,y,z))<=area && (x.x-y.x)*(z.x-y.x)+(x.y-y.y)*(z.y-y.y)>0) return true;
        }
      }
      const l=Math.min(x.x,y.x)-eps,r=Math.max(x.x,y.x)+eps;
      const t=Math.min(x.y,y.y)-eps,u=Math.max(x.y,y.y)+eps;
      for(let j=i+2;j<m;j++){
        if(i===0 && j===m-1 && closed) continue;
        const c=q[j],d=q[j+1];
        if(c.x<l&&d.x<l || c.x>r&&d.x>r || c.y<t&&d.y<t || c.y>u&&d.y>u) continue;
        const f=side(x,y,c),g=side(x,y,d),h=side(c,d,x),k=side(c,d,y);
        if(proper){
          if(f*g<0 && h*k<0 && Math.min(Math.abs(f),Math.abs(g),Math.abs(h),Math.abs(k))>area) return true;
        } else if(!(f>area&&g>area || f< -area&&g< -area || h>area&&k>area || h< -area&&k< -area)) return true;
      }
    }
    return false;
  }
  const negative=before.some(v=>v.x< -eps);
  if(!(negative || clash(before,true)) || clash(p,false)) return before;
  const q=bounded404(THREE,p,before);
  if(q.length!==before.length || clash(q,false)) return before;
  for(let i=0;i<q.length;i++){
    const v=q[i];
    if(!(v.x>=0 && Number.isFinite(v.x+v.y)) || (i>0 && i+1<q.length && v.x===0)) return before;
  }
  return q;
}
function ringClosure404(profile, pts, o) {
  const n = profile.length;
  if (o.wall || o.closed === false || n < 4 || !(profile[0][0] > 0) ||
      profile[0][0] !== profile[n - 1][0] || profile[0][1] !== profile[n - 1][1]) return false;
  let area = 0, norm = 0;
  for (let i = 1; i < n; ++i) {
    const a = profile[i - 1], b = profile[i];
    if (!(b[0] > 0) || !Number.isFinite(b[0]) || !Number.isFinite(b[1])) return false;
    const t = (a[0] - profile[0][0]) * (b[1] - profile[0][1]) -
              (a[1] - profile[0][1]) * (b[0] - profile[0][0]);
    norm += Math.abs(t);
    area += t;
  }
  if (!(Math.abs(area) > norm * 1e-7)) return false;
  for (const v of pts) if (!(v.x > 0)) return false;
  return true;
}
function polygon404(THREE,pts,holes){
  const outer=pts.map(q=>new THREE.Vector2(q[0],q[1]));
  const s=new THREE.Shape(outer);
  if(holes&&holes.length){
    const clockwise=v=>{
      let a=0;
      for(let i=0,j=v.length-1;i<v.length;j=i++){
        a+=v[j].x*v[i].y-v[i].x*v[j].y;
      }
      return a<0;
    };
    const cw=clockwise(outer);
    holes.forEach(hp=>{
      if(hp instanceof THREE.Path){s.holes.push(hp);return;}
      const inner=hp.map(q=>new THREE.Vector2(q[0],q[1]));
      if(cw&&clockwise(inner))inner.reverse();
      s.holes.push(new THREE.Path(inner));
    });
  }
  return s;
}
function section404(THREE, axis, stations, shape) {
  const need = ok => { if (!ok) throw new Error('INVALID_SECTION'); };
  const finite = x => Number.isFinite(x) && Math.abs(x) <= 10000;
  const numbers = (v,n) => Array.isArray(v) && v.length===n && Array.from(v).every(finite);
  const a = ['x','y','z'].indexOf(axis);
  const vec = (s,u,v) => a===0 ? new THREE.Vector3(s,u,v) :
                       (a===1 ? new THREE.Vector3(v,s,u) : new THREE.Vector3(u,v,s));
  need(a>=0 && Array.isArray(stations) && stations.length>=2 && stations.length<=65);
  const rows = Array.from(stations,(r,j) => {
    need(numbers(r,5) && Math.min(r[3],r[4])>=1e-5 && (!j || r[0]-stations[j-1][0]>=1e-5));
    return r.slice();
  });
  if (shape===undefined) shape=[[-1,-1],[1,-1],[1,1],[-1,1]];
  if (Number.isInteger(shape)) {
    const n=shape;
    need(n>=3 && n<=96);
    shape=[];
    for(let i=0;i<n;i++) shape.push([Math.cos(2*Math.PI*i/n),Math.sin(2*Math.PI*i/n)]);
  }
  need(Array.isArray(shape) && shape.length>=3 && shape.length<=96);
  const loop=Array.from(shape,p=>{need(numbers(p,2)); return p.slice();});
  const K=loop.length, J=rows.length-1;
  let turn=0;
  for (let i=0;i<K;i++) {
    const p=loop[i], q=loop[(i+1)%K];
    const d=p[0]*q[1]-p[1]*q[0];
    need(d>1e-6);
    turn+=Math.atan2(d,p[0]*q[0]+p[1]*q[1]);
  }
  need(Math.abs(turn-2*Math.PI)<1e-6);
  const grid=rows.map(r=>loop.map(p=>vec(r[0],r[1]+r[3]*p[0],r[2]+r[4]*p[1])));
  const length=rows[J][0]-rows[0][0];
  for(const ring of grid)for(const p of ring) {
    const max=Math.max(Math.abs(p.x),Math.abs(p.y),Math.abs(p.z));
    need(max<=10000 && max<=length*512);
  }
  const edge=i=>need(Number.isInteger(i) && i>=0 && i<K);
  const inside=s=>finite(s) && s>=rows[0][0] && s<=rows[J][0];
  const fraction=q=>finite(q) && q>=0 && q<=1;
  const sub=(x,y)=>x.clone().sub(y);
  const faces=(j,i)=>{
    const k=(i+1)%K;
    return [grid[j][i],grid[j][k],grid[j+1][k],grid[j+1][i]];
  };
  function at(i,s,q) {
    edge(i); need(inside(s) && fraction(q));
    let j=0;
    while(j+1<J && s>=rows[j+1][0]) j++;
    const t=(s-rows[j][0])/(rows[j+1][0]-rows[j][0]);
    const [p,b,c,d]=faces(j,i);
    const x=q>=t?sub(c,b):sub(d,p);
    const v=q>=t?sub(b,p):sub(c,d);
    const point=p.clone().addScaledVector(x,t).addScaledVector(v,q);
    const y=v.cross(x).normalize(); x.normalize();
    const z=x.clone().cross(y).normalize();
    return {point,x,y,z};
  }
  function point(i,s,q,h=0) {
    need(finite(h));
    const t=at(i,s,q);
    return t.point.addScaledVector(t.y,h);
  }
  function frame(i,s,q,h=0) {
    need(finite(h));
    const t=at(i,s,q);
    return new THREE.Matrix4().makeBasis(t.x,t.y,t.z).setPosition(t.point.addScaledVector(t.y,h));
  }
  function seat(parent,i,s,q,h=0) {
    const group=new THREE.Group();
    group.applyMatrix4(frame(i,s,q,h));
    if(parent)parent.add(group);
    return group;
  }
  function builder() {
    const positions=[];
    function add(p,b,c) {
      positions.push(p.x,p.y,p.z,b.x,b.y,b.z,c.x,c.y,c.z);
    }
    function finish() {
      need(positions.length>0 && positions.length<=180000 && positions.every(finite));
      const g=new THREE.BufferGeometry();
      const attr=new THREE.Float32BufferAttribute(positions,3);
      const v=attr.array;
      for(let i=0;i<v.length;i+=9) {
        const x=v[i+3]-v[i],y=v[i+4]-v[i+1],z=v[i+5]-v[i+2];
        const a=v[i+6]-v[i],b=v[i+7]-v[i+1],c=v[i+8]-v[i+2];
        need(x*b!==a*y || y*c!==b*z || z*a!==c*x);
      }
      g.setAttribute('position',attr);
      g.computeVertexNormals();
      return g;
    }
    return {add,finish};
  }
  function body() {
    const f=builder();
    for(let i=0;i<K;i++) {
      for(let j=0;j<J;j++) {
        const [p,b,c,d]=faces(j,i);
        f.add(p,b,c); f.add(p,c,d);
      }
      const k=(i+1)%K;
      f.add(vec(rows[0][0],rows[0][1],rows[0][2]),grid[0][k],grid[0][i]);
      f.add(vec(rows[J][0],rows[J][1],rows[J][2]),grid[J][i],grid[J][k]);
    }
    return f.finish();
  }
  function clip(poly,n,b,side) {
    const out=[];
    for(let k=0;k<poly.length;k++) {
      const p=poly[k],q=poly[(k+1)%poly.length];
      const u=side*(p[n]-b),v=side*(q[n]-b);
      if(u>=0)out.push(p);
      if(u*v<0) {
        const r=[0,0];
        r[n]=b;
        r[1-n]=p[1-n]+(q[1-n]-p[1-n])*u/(u-v);
        out.push(r);
      }
    }
    return out;
  }
  function panel(i,lo,hi,left,right,height,sink=0) {
    edge(i);
    need(inside(lo) && inside(hi) && hi-lo>=1e-5 && fraction(left) && fraction(right) && right-left>=1e-5);
    need(finite(height) && height>=1e-5 && finite(sink) && sink>=0);
    function snap(s) {
      for(let j=0;j<J;j++) {
        const a=rows[j][0],b=rows[j+1][0];
        if(s<a || s>b)continue;
        const t=(s-a)/(b-a);
        if(t<=2e-7)return a;
        if(t>=1-2e-7)return b;
        for(const y of [left,right])if(Math.abs(t-y)<=2e-7)return a+(b-a)*y;
      }
      return s;
    }
    lo=snap(lo); hi=snap(hi);
    need(lo<hi);
    const p=loop[i],q=loop[(i+1)%K];
    const lift=vec(0,q[1]-p[1],p[0]-q[0]).normalize();
    const f=builder();
    const close=(v,b)=>Math.abs(v-b)<1e-10;
    function patch(poly) {
      for(const [n,b,sign] of [[0,lo,1],[0,hi,-1],[1,left,1],[1,right,-1]])poly=clip(poly,n,b,sign);
      if(poly.length<3)return;
      poly=poly.filter((t,k)=>{const v=poly[(k+1)%poly.length];return !close(t[0],v[0])||!close(t[1],v[1]);});
      if(poly.length<3)return;
      const base=poly.map(t=>point(i,Math.max(lo,Math.min(hi,t[0])),Math.max(left,Math.min(right,t[1]))));
      const top=base.map(t=>t.clone().addScaledVector(lift,height));
      const back=base.map(t=>t.clone().addScaledVector(lift,-sink));
      for(let k=1;k<base.length-1;k++) {
        f.add(top[0],top[k],top[k+1]);
        f.add(back[0],back[k+1],back[k]);
      }
      for(let k=0;k<base.length;k++) {
        const l=(k+1)%base.length;
        const a=poly[k],b=poly[l];
        const border=(n,v)=>close(a[n],v)&&close(b[n],v);
        if(border(0,lo)||border(0,hi)||border(1,left)||border(1,right)) {
          f.add(back[k],back[l],top[l]);
          f.add(back[k],top[l],top[k]);
        }
      }
    }
    for(let j=0;j<J;j++) {
      const s=rows[j][0],t=rows[j+1][0];
      if(t<=lo || s>=hi)continue;
      patch([[s,0],[s,1],[t,1]]);
      patch([[s,0],[t,1],[t,0]]);
    }
    return f.finish();
  }
  return {body,point,frame,seat,panel};
}
function factory404(THREE) {
  const F = {};
  const C = (c) => new THREE.Color(c);
  const S = (c) => new THREE.Color(c).convertLinearToSRGB();
  const clamp = (x = 0, a = 0, b = 1) => Math.min(b, Math.max(a, Number.isFinite(+x) ? +x : a));
  const fract = (x = 0) => { const v = +x || 0; return v - Math.floor(v); };
  const h2 = (x = 0, y = 0, s = 0) => fract(Math.sin((+x || 0) * 127.1 + (+y || 0) * 311.7 + (+s || 0) * 74.7) * 43758.5453);
  function vnoise(x = 0, y = 0, s = 0, px = 0, py = 0) {
    x = +x || 0; y = +y || 0; s = +s || 0; px = +px || 0; py = +py || 0;
    const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi;
    const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
    const w = (k, p) => (p > 0 ? ((k % p) + p) % p : k);
    const x0 = w(xi, px), x1 = w(xi + 1, px), y0 = w(yi, py), y1 = w(yi + 1, py);
    const a = h2(x0, y0, s), b = h2(x1, y0, s), c = h2(x0, y1, s), d = h2(x1, y1, s);
    return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
  }
  function fbm(x = 0, y = 0, s = 0, o = 4, px = 0, py = 0) {
    x = +x || 0; y = +y || 0; s = +s || 0; o = Math.max(1, Math.round(+o || 4)); px = +px || 0; py = +py || 0;
    let t = 0, w = 0.5, f = 1;
    for (let i = 0; i < o; i++) { t += w * vnoise(x * f, y * f, s + i, px ? px * f : 0, py ? py * f : 0); f *= 2; w *= 0.5; }
    return t / (1 - Math.pow(0.5, o));
  }
  const per = (v) => Math.max(1, Math.round(v));
  F.hash = h2; F.noise = vnoise; F.fbm = fbm; F.clamp = clamp;
  const KINDS = {
    plain: (u, v, s) => 0.5 + 0.12 * (fbm(u * 8, v * 8, s, 3, 8, 8) - 0.5),
    noise: (u, v, s, q) => { const k = per(6 * q); return fbm(u * k, v * k, s, 5, k, k); },
    wood: (u, v, s, q) => { const ku = per(2), kv = per(18 * q), kx = per(4 * q), kf = per(40), ky = per(3); const g = fbm(u * ku, v * kv, s, 4, ku, kv); return 0.5 + 0.5 * Math.sin(u * Math.PI * 2 * kx + g * 7) * 0.6 + 0.2 * fbm(u * kf, v * ky, s + 9, 2, kf, ky) - 0.1; },
    fabric: (u, v, s, q) => { const kf = per(64 * q); const a = Math.sin(u * Math.PI * 2 * kf), b = Math.sin(v * Math.PI * 2 * kf); return 0.5 + 0.22 * (a > 0 ? b : -b) + 0.1 * (fbm(u * 20, v * 20, s, 3, 20, 20) - 0.5); },
    knit: (u, v, s, q) => { const x = u * per(40 * q), y = v * per(28 * q), k = fract(x) - 0.5, r = fract(y + Math.abs(k) * 0.9); return 0.35 + 0.55 * Math.sin(r * Math.PI) * (1 - Math.abs(k)); },
    leather: (u, v, s, q) => { const k = per(30 * q); const c = fbm(u * k, v * k, s, 3, k, k); return 0.55 + 0.35 * (c - 0.5) - 0.25 * Math.max(0, 0.04 - Math.abs(fbm(u * 9, v * 9, s + 3, 3, 9, 9) - 0.5)) * 10; },
    brushed: (u, v, s, q) => { const kv = per(260 * q); return 0.5 + 0.25 * (fbm(u * 2, v * kv, s, 3, 2, kv) - 0.5); },
    plastic: (u, v, s, q) => { const k = per(60 * q); return 0.5 + 0.06 * (fbm(u * k, v * k, s, 2, k, k) - 0.5); },
    rubber: (u, v, s, q) => { const k = per(180 * q); return 0.5 + 0.18 * (h2(Math.floor(u * k) % k, Math.floor(v * k) % k, s) - 0.5); },
    stone: (u, v, s, q) => { const k = per(5 * q); const a = fbm(u * k, v * k, s, 5, k, k); return clamp(0.3 + a * 0.8 - 0.3 * Math.max(0, 0.03 - Math.abs(fbm(u * 7, v * 7, s + 5, 4, 7, 7) - 0.5)) * 30, 0, 1); },
    concrete: (u, v, s, q) => { const k = per(14 * q); return 0.5 + 0.3 * (fbm(u * k, v * k, s, 5, k, k) - 0.5) - (h2(Math.floor(u * 300) % 300, Math.floor(v * 300) % 300, s) > 0.985 ? 0.4 : 0); },
    paper: (u, v, s, q) => { const k = per(40 * q); return 0.5 + 0.1 * (fbm(u * k, v * k, s, 4, k, k) - 0.5); },
    ceramic: (u, v, s, q) => { const k = per(10 * q); return 0.5 + 0.04 * (fbm(u * k, v * k, s, 3, k, k) - 0.5); },
    stripes: (u, v, s, q) => 0.5 + 0.5 * Math.sign(Math.sin(v * Math.PI * 2 * per(8 * q))),
    checker: (u, v, s, q) => { const k = per(8 * q); return ((Math.floor(u * k) + Math.floor(v * k)) % 2 ? 1 : 0); },
    grid: (u, v, s, q) => { const k = per(10 * q); return (fract(u * k) < 0.08 || fract(v * k) < 0.08 ? 0 : 1); },
    dots: (u, v, s, q) => { const k = per(12 * q); const x = fract(u * k) - 0.5, y = fract(v * k) - 0.5; return x * x + y * y < 0.09 ? 0 : 1; },
    tiles: (u, v, s, q) => { const k = per(6 * q); return (fract(u * k) < 0.04 || fract(v * k) < 0.04 ? 0.1 : 0.55 + 0.15 * (fbm(u * 20, v * 20, s, 3, 20, 20) - 0.5)); },
    quilt: (u, v, s, q) => { const k = per(6 * q); const a = fract((u + v) * k), b = fract((u - v) * k); return Math.min(1, Math.min(a, 1 - a, b, 1 - b) * 9); },
    perforated: (u, v, s, q) => { const k = per(30 * q); const x = fract(u * k) - 0.5, y = fract(v * k) - 0.5; return x * x + y * y < 0.06 ? 0 : 1; },
    scales: (u, v, s, q) => { const k = per(8 * q) * 2; const y = v * k, x = u * k + (Math.floor(y) % 2) * 0.5, dx = fract(x) - 0.5, dy = fract(y); return clamp(1 - Math.sqrt(dx * dx + dy * dy) * 1.4, 0, 1); },
    bark: (u, v, s, q) => { const ku = per(10 * q), kv = per(2 * q), kr = per(14 * q); const g = fbm(u * ku, v * kv, s, 5, ku, kv); return clamp(0.2 + g * 1.0 - (fract(u * kr + g * 2) < 0.12 ? 0.5 : 0), 0, 1); },
    fur: (u, v, s, q) => { const ku = per(120 * q), kv = per(12 * q); return 0.5 + 0.35 * (fbm(u * ku, v * kv, s, 3, ku, kv) - 0.5); },
  };
  const texCache = new Map(), bumpCache = new Map();
  F.tex = function (kind, o) {
    o = o || {};
    const needBump = o.needBump !== false;
    const key = JSON.stringify([kind, o, needBump]);
    if (texCache.has(key)) return texCache.get(key);
    const n = o.size || 128, q = o.scale || 1, s = o.seed || 1, k = o.contrast == null ? 1 : o.contrast;
    const fn = Object.prototype.hasOwnProperty.call(KINDS, kind) ? KINDS[kind] : KINDS.plain;
    const c1 = S(o.color == null ? 0xbbbbbb : o.color), two = o.color2 != null, c2 = two ? S(o.color2) : null;
    const hs = new Float32Array(n * n); let mean = 0;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const v = clamp(fn(x / n, y / n, s, q), 0, 1); hs[y * n + x] = v; mean += v; }
    mean /= n * n;
    const col = new Uint8Array(n * n * 4), bmp = needBump ? new Uint8Array(n * n * 4) : null, amp = 0.12 * k;
    for (let j = 0; j < n * n; j++) {
      const hgt = hs[j], i = j * 4;
      if (two) { const t = clamp(0.5 + (hgt - 0.5) * k, 0, 1); col[i] = 255 * (c2.r + (c1.r - c2.r) * t); col[i + 1] = 255 * (c2.g + (c1.g - c2.g) * t); col[i + 2] = 255 * (c2.b + (c1.b - c2.b) * t); }
      else { const f = 1 + (hgt - mean) * 2 * amp; col[i] = clamp(255 * c1.r * f, 0, 255); col[i + 1] = clamp(255 * c1.g * f, 0, 255); col[i + 2] = clamp(255 * c1.b * f, 0, 255); }
      col[i + 3] = 255;
      if (bmp) { bmp[i] = bmp[i + 1] = bmp[i + 2] = 255 * hgt; bmp[i + 3] = 255; }
    }
    const mk = (d, srgb) => {
      const t = new THREE.DataTexture(d, n, n);
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      const r = o.repeat == null ? [1, 1] : Array.isArray(o.repeat) ? o.repeat : [o.repeat, o.repeat];
      t.repeat.set(r[0], r[1]);
      t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true;
      if (srgb) t.colorSpace = THREE.SRGBColorSpace;
      t.needsUpdate = true; return t;
    };
    let bump = null;
    if (needBump) {
      const bkey = JSON.stringify([kind, n, q, s, o.repeat == null ? 1 : o.repeat]);
      if (!bumpCache.has(bkey)) bumpCache.set(bkey, mk(bmp, false));
      bump = bumpCache.get(bkey);
    }
    const out = { map: mk(col, true), bump };
    texCache.set(key, out);
    return out;
  };
  F.paint = function (size, bg, draw) {
    const n = size || 256, d = new Uint8Array(n * n * 4), b = S(bg == null ? 0xffffff : bg);
    for (let i = 0; i < n * n; i++) { d[i * 4] = b.r * 255; d[i * 4 + 1] = b.g * 255; d[i * 4 + 2] = b.b * 255; d[i * 4 + 3] = 255; }
    const tmp = new THREE.Color();
    const set = (x, y, hex) => { x = Math.floor(x); y = Math.floor(y); if (x < 0 || y < 0 || x >= n || y >= n) return; tmp.set(hex).convertLinearToSRGB(); const i = ((n - 1 - y) * n + x) * 4; d[i] = tmp.r * 255; d[i + 1] = tmp.g * 255; d[i + 2] = tmp.b * 255; };
    const rect = (x0, y0, x1, y1, hex) => { for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) set(x, y, hex); };
    const disc = (cx, cy, r, hex) => { for (let y = cy - r; y <= cy + r; y++) for (let x = cx - r; x <= cx + r; x++) if ((x - cx) ** 2 + (y - cy) ** 2 <= r * r) set(x, y, hex); };
    draw(set, rect, disc, n);
    const t = new THREE.DataTexture(d, n, n); t.colorSpace = THREE.SRGBColorSpace; t.magFilter = THREE.LinearFilter;
    t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.needsUpdate = true; return t;
  };
  const matCache = new Map();
  F.mat = function (color, o) {
    o = o || {};
    const roughV = o.rough != null ? o.rough : (o.roughness != null ? o.roughness : 0.6);
    const metalV = o.metal != null ? o.metal : (o.metalness != null ? o.metalness : 0);
    const key = JSON.stringify([color, o.kind, o.color2, roughV, metalV, o.bump, o.repeat, o.scale, o.seed, o.contrast, o.clearcoat, o.clearcoatRoughness, o.sheen, o.opacity, o.side, o.flatShading, o.vertexColors, o.emissive, o.emissiveIntensity, o.transmission, o.ior, o.thickness, o.size]);
    if (!o.map && matCache.has(key)) return matCache.get(key);
    const p = { color: o.kind && !o.map ? 0xffffff : color, roughness: roughV, metalness: metalV };
    if (o.map) p.map = o.map;
    else if (o.kind) {
      const bumpVal = o.bump == null ? 0.28 : o.bump;
      const t = F.tex(o.kind, { color, color2: o.color2, repeat: o.repeat, scale: o.scale, seed: o.seed, contrast: o.contrast, size: o.size, needBump: bumpVal > 0 });
      p.map = t.map;
      if (bumpVal > 0 && t.bump) { p.bumpMap = t.bump; p.bumpScale = bumpVal; }
    }
    if (o.opacity != null && o.opacity < 1) { p.transparent = true; p.opacity = o.opacity; p.depthWrite = false; }
    if (o.side === 'double' || o.side === THREE.DoubleSide) p.side = THREE.DoubleSide;
    else if (o.side === 'back' || o.side === THREE.BackSide) p.side = THREE.BackSide;
    else if (o.side === 'front' || o.side === THREE.FrontSide) p.side = THREE.FrontSide;
    if (o.flatShading != null) p.flatShading = !!o.flatShading;
    if (o.vertexColors != null) p.vertexColors = !!o.vertexColors;
    if (o.emissive != null) { p.emissive = C(o.emissive); p.emissiveIntensity = o.emissiveIntensity == null ? 0.6 : o.emissiveIntensity; }
    let m;
    if (o.clearcoat != null || o.sheen != null || o.transmission != null) {
      if (o.clearcoat != null) { p.clearcoat = o.clearcoat; p.clearcoatRoughness = o.clearcoatRoughness == null ? 0.15 : o.clearcoatRoughness; }
      if (o.sheen != null) { p.sheen = o.sheen; p.sheenColor = C(color); }
      if (o.transmission != null) { p.transmission = o.transmission; p.ior = o.ior == null ? 1.45 : o.ior; p.thickness = o.thickness == null ? 0.08 : o.thickness; }
      m = new THREE.MeshPhysicalMaterial(p);
    } else m = new THREE.MeshStandardMaterial(p);
    if (!o.map) matCache.set(key, m);
    return m;
  };
  F.rbox = function (w, h, d, r, seg) {
    r = Math.min(r == null ? Math.min(w, h, d) * 0.08 : r, w / 2 - 1e-4, h / 2 - 1e-4, d / 2 - 1e-4);
    seg = seg || 4;
    const g = new THREE.BoxGeometry(w, h, d, 2 * seg + 1, 2 * seg + 1, 2 * seg + 1);
    const p = g.attributes.position, v = new THREE.Vector3(), inner = new THREE.Vector3(w / 2 - r, h / 2 - r, d / 2 - r);
    for (let i = 0; i < p.count; i++) {
      v.fromBufferAttribute(p, i);
      const c = new THREE.Vector3(clamp(v.x, -inner.x, inner.x), clamp(v.y, -inner.y, inner.y), clamp(v.z, -inner.z, inner.z));
      const off = v.clone().sub(c);
      if (off.lengthSq() > 1e-12) v.copy(c.add(off.normalize().multiplyScalar(r)));
      p.setXYZ(i, v.x, v.y, v.z);
    }
    g.computeVertexNormals(); return g;
  };
  F.cushion = function (w, h, d, puff, r) {
    const g = F.rbox(w, h, d, r == null ? Math.min(w, h, d) * 0.3 : r, 6), p = g.attributes.position, v = new THREE.Vector3();
    const k = (puff == null ? 0.15 : puff) * Math.min(w, h, d);
    for (let i = 0; i < p.count; i++) {
      v.fromBufferAttribute(p, i);
      const fx = 1 - (2 * v.x / w) ** 2, fy = 1 - (2 * v.y / h) ** 2, fz = 1 - (2 * v.z / d) ** 2;
      p.setXYZ(i, v.x, v.y * (1 + k / h * 2 * Math.max(0, fx * fz)), v.z * (1 + k / d * 2 * Math.max(0, fx * fy)));
    }
    g.computeVertexNormals(); return g;
  };
  F.shape = function (pts, holes) {
    return polygon404(THREE, pts, holes);
  };
  F.rrectPts = function (w, h, r, n) {
    r = Math.max(0, Math.min(r == null ? Math.min(w, h) * 0.15 : r, w / 2, h / 2));
    if (r === 0) return [[w / 2, h / 2], [-w / 2, h / 2], [-w / 2, -h / 2], [w / 2, -h / 2]];
    n = n || 6; const pts = [];
    const cs = [[w / 2 - r, h / 2 - r, 0], [-w / 2 + r, h / 2 - r, 1], [-w / 2 + r, -h / 2 + r, 2], [w / 2 - r, -h / 2 + r, 3]];
    cs.forEach(([cx, cy, q]) => { for (let i = 0; i <= n; i++) { const a = (q + i / n) * Math.PI / 2; pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]); } });
    return pts;
  };
  F.circlePts = function (r, n, cx, cy) { const p = []; n = n || 32; for (let i = 0; i < n; i++) { const a = -i / n * Math.PI * 2; p.push([(cx || 0) + r * Math.cos(a), (cy || 0) + r * Math.sin(a)]); } return p; };
  F.extrude = function (outline, depth, bevel, holes, curveSeg, bevelSeg) {
    const s = outline instanceof THREE.Shape ? outline : F.shape(outline, holes);
    const b = Math.max(0, Math.min(bevel == null ? Math.min(depth * 0.2, 0.02) : bevel, Math.max(0, (depth - 1e-4) / 2)));
    const bs = bevelSeg == null ? 4 : Math.max(1, Math.min(8, Math.round(+bevelSeg || 4)));
    const core = Math.max(1e-4, depth - 2 * b);
    const g = new THREE.ExtrudeGeometry(s, { depth: core, bevelEnabled: b > 0, bevelThickness: b, bevelSize: b, bevelSegments: bs, curveSegments: curveSeg || 24 });
    g.translate(0, 0, -core / 2); g.computeVertexNormals(); return g;
  };
  F.lathe = function (profile, o) {
    o = o || {};
    let pts = profile.map((q) => new THREE.Vector2(Math.max(0, q[0]), q[1]));
    if (o.smooth !== false && pts.length > 2) pts = latheBound404(THREE, pts, o);
    if (o.wall && pts.length >= 2) {
      const spanY = pts[pts.length - 1].y - pts[0].y;
      const w = spanY > 1e-4 ? Math.min(o.wall, spanY * 0.48) : 0;
      if (w > 0) {
        const floorY = pts[0].y + w, inner = [];
        for (let i = pts.length - 1; i >= 0; i--) { const q = pts[i]; if (q.y > floorY) inner.push(new THREE.Vector2(Math.max(0, q.x - w), q.y)); }
        const k = pts.findIndex((q) => q.y > floorY);
        if (k > 0) {
          const a = pts[k - 1], b = pts[k];
          const rFloor = b.y > a.y ? a.x + (b.x - a.x) * (floorY - a.y) / (b.y - a.y) - w : b.x - w;
          if (rFloor > 0) inner.push(new THREE.Vector2(rFloor, floorY));
        }
        const top = pts[pts.length - 1], rim = [];
        for (let i = 1; i < 6; i++) { const a = i / 6 * Math.PI; rim.push(new THREE.Vector2(Math.max(0, top.x - w / 2 + Math.cos(a) * w / 2), top.y + Math.sin(a) * w / 2)); }
        pts = [new THREE.Vector2(0, pts[0].y), ...pts, ...rim, ...inner, new THREE.Vector2(0, floorY)];
      }
    } else if (o.closed !== false && pts.length >= 2 && !ringClosure404(profile, pts, o)) {
      if (pts[0].x > 0) pts.unshift(new THREE.Vector2(0, pts[0].y));
      const l = pts[pts.length - 1]; if (l.x > 0) pts.push(new THREE.Vector2(0, l.y));
    }
    const g = new THREE.LatheGeometry(pts, o.seg || 64); g.computeVertexNormals(); return g;
  };
  F.tube = function (points, r, o) {
    o = o || {};
    let cleanPts = (points || []).map((q) => [+(q[0]) || 0, +(q[1]) || 0, +(q[2]) || 0]);
    if (cleanPts.length < 2) cleanPts = [[0, 0, 0], [0, 1e-4, 0]];
    else if (!cleanPts.some((p) => p[0] !== cleanPts[0][0] || p[1] !== cleanPts[0][1] || p[2] !== cleanPts[0][2])) {
      cleanPts = [cleanPts[0], [cleanPts[0][0], cleanPts[0][1] + 1e-4, cleanPts[0][2]]];
    }
    const curve = new THREE.CatmullRomCurve3(cleanPts.map((q) => new THREE.Vector3(q[0], q[1], q[2])), !!o.closed, 'catmullrom', o.tension == null ? 0.5 : o.tension);
    const seg = o.seg || Math.max(32, cleanPts.length * 12), rs = o.rseg || 16;
    const g = new THREE.TubeGeometry(curve, seg, typeof r === 'number' ? r : 1, rs, !!o.closed);
    if (typeof r === 'function') {
      const p = g.attributes.position, v = new THREE.Vector3(), c = new THREE.Vector3();
      for (let i = 0; i <= seg; i++) {
        const t = i / seg; curve.getPointAt(t, c);
        for (let j = 0; j <= rs; j++) { const k = i * (rs + 1) + j; v.fromBufferAttribute(p, k).sub(c).multiplyScalar(r(t)).add(c); p.setXYZ(k, v.x, v.y, v.z); }
      }
      g.computeVertexNormals();
    }
    return g;
  };
  F.rod = function (a, b, r, mat, r2, rseg) {
    const A = new THREE.Vector3(...a), B = new THREE.Vector3(...b), d = A.distanceTo(B), len = Math.max(1e-5, d);
    const m = new THREE.Mesh(new THREE.CylinderGeometry(r2 == null ? r : r2, r, len, rseg || 16), mat);
    m.position.copy(A).add(B).multiplyScalar(0.5);
    if (d > 1e-6) m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), B.clone().sub(A).normalize());
    return m;
  };
  F.deform = function (g, fn) {
    const p = g.attributes.position, v = new THREE.Vector3();
    for (let i = 0; i < p.count; i++) { v.fromBufferAttribute(p, i); fn(v, i); p.setXYZ(i, v.x, v.y, v.z); }
    g.computeVertexNormals(); return g;
  };
  F.blob = function (sx, sy, sz, amp, seed, seg) {
    const g = new THREE.SphereGeometry(1, seg || 48, Math.round((seg || 48) * 0.75));
    return F.deform(g, (v) => { const n = 1 + (amp || 0) * (fbm(v.x * 2 + 5, v.y * 2 + v.z * 1.3, seed || 1, 3) - 0.5); v.set(v.x * sx * n, v.y * sy * n, v.z * sz * n); });
  };
  F.loft = function (sections, n, opts) {
    n = n || 48; const rows = sections.length, pos = [], uv = [], idx = [];
    const ringPoint = (pts, i) => {
      const v = ((i % n) + n) % n * pts.length / n, k = Math.floor(v), f = v - k;
      const a = pts[k], b = pts[(k + 1) % pts.length];
      return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
    };
    sections.forEach((s, j) => {
      const pts = F.rrectPts(s.w, s.d, s.r == null ? Math.min(s.w, s.d) * 0.25 : s.r, 8);
      for (let i = 0; i <= n; i++) { const q = ringPoint(pts, i); pos.push(q[0] + (s.x || 0), s.y, -q[1] + (s.z || 0)); uv.push(i / n, rows > 1 ? j / (rows - 1) : 0); }
    });
    for (let j = 0; j < rows - 1; j++) for (let i = 0; i < n; i++) { const a = j * (n + 1) + i, b = a + n + 1; idx.push(a, a + 1, b, b, a + 1, b + 1); }
    if (!(opts && opts.open) && rows >= 2) {
      const cap = (rowIdx, up) => {
        const s = sections[rowIdx];
        if (!(s.w > 1e-6 && s.d > 1e-6)) return;
        const pts = F.rrectPts(s.w, s.d, s.r == null ? Math.min(s.w, s.d) * 0.25 : s.r, 8);
        const cIdx = pos.length / 3;
        pos.push(s.x || 0, s.y, s.z || 0); uv.push(0.5, 0.5);
        const start = pos.length / 3;
        for (let i = 0; i <= n; i++) { const q = ringPoint(pts, i); pos.push(q[0] + (s.x || 0), s.y, -q[1] + (s.z || 0)); uv.push(0.5 + q[0] / s.w, 0.5 - q[1] / s.d); }
        for (let i = 0; i < n; i++) {
          if (up) idx.push(cIdx, start + i, start + i + 1);
          else idx.push(cIdx, start + i + 1, start + i);
        }
      };
      cap(0, false);
      cap(rows - 1, true);
    }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx); g.computeVertexNormals(); return g;
  };
  F.add = function (parent, g, m, p, r, s) {
    const mesh = g.isObject3D ? g : new THREE.Mesh(g, m);
    if (p && p.length >= 3) mesh.position.set(p[0] || 0, p[1] || 0, p[2] || 0);
    if (r && r.length >= 3) mesh.rotation.set(r[0] || 0, r[1] || 0, r[2] || 0);
    if (s != null) typeof s === 'number' ? mesh.scale.setScalar(s) : (s.length >= 3 && mesh.scale.set(s[0], s[1], s[2]));
    parent.add(mesh); return mesh;
  };
  F.repeat = function (parent, g, m, n, place) {
    const im = new THREE.InstancedMesh(g, m, n), d = new THREE.Object3D();
    for (let i = 0; i < n; i++) { d.position.set(0, 0, 0); d.rotation.set(0, 0, 0); d.scale.set(1, 1, 1); place(i, d); d.updateMatrix(); im.setMatrixAt(i, d.matrix); }
    im.instanceMatrix.needsUpdate = true; parent.add(im); return im;
  };
  F.ring = function (parent, g, m, n, rad, y, a0) {
    return F.repeat(parent, g, m, n, (i, d) => { const a = (a0 || 0) + i / n * Math.PI * 2; d.position.set(Math.sin(a) * rad, y || 0, Math.cos(a) * rad); d.rotation.y = a; });
  };
  F.group = function (parent, p, r) { const g = new THREE.Group(); if (p && p.length >= 3) g.position.set(p[0] || 0, p[1] || 0, p[2] || 0); if (r && r.length >= 3) g.rotation.set(r[0] || 0, r[1] || 0, r[2] || 0); if (parent) parent.add(g); return g; };
  F.seam = function (parent, points, width, color) { return F.add(parent, F.tube(points, width || 0.004, { rseg: 6 }), F.mat(color == null ? 0x2a2a2a : color, { rough: 0.8 })); };
  function __autoUv404(THREE, g) {
    if (!g || !g.attributes || !g.attributes.position || g.attributes.uv) return g;
    const p = g.attributes.position, n = p.count;
    if (n < 3) return g;
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity;
    for (let i = 0; i < n; i++) {
      const x = p.getX(i), y = p.getY(i), z = p.getZ(i);
      if (x < x0) x0 = x; if (x > x1) x1 = x;
      if (y < y0) y0 = y; if (y > y1) y1 = y;
      if (z < z0) z0 = z; if (z > z1) z1 = z;
    }
    const inv = 1 / Math.max(x1 - x0, y1 - y0, z1 - z0, 1e-4);
    const uv = new Float32Array(n * 2);
    for (let i = 0; i + 2 < n; i += 3) {
      const ax = p.getX(i), ay = p.getY(i), az = p.getZ(i);
      const ux = p.getX(i + 1) - ax, uy = p.getY(i + 1) - ay, uz = p.getZ(i + 1) - az;
      const vx = p.getX(i + 2) - ax, vy = p.getY(i + 2) - ay, vz = p.getZ(i + 2) - az;
      const nx = Math.abs(uy * vz - uz * vy), ny = Math.abs(uz * vx - ux * vz), nz = Math.abs(ux * vy - uy * vx);
      const mode = nx >= ny && nx >= nz ? 0 : (ny >= nz ? 1 : 2);
      for (let k = 0; k < 3; k++) {
        const j = i + k, x = p.getX(j), y = p.getY(j), z = p.getZ(j);
        uv[2 * j] = (mode === 0 ? z - z0 : x - x0) * inv;
        uv[2 * j + 1] = (mode === 2 ? y - y0 : (mode === 0 ? y - y0 : z - z0)) * inv;
      }
    }
    g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    return g;
  }
  F.section = function (axis, rows, loop) {
    const h = section404(THREE, axis, rows, loop);
    return {
      body: () => __autoUv404(THREE, h.body()),
      point: h.point,
      frame: h.frame,
      seat: h.seat,
      panel: (i, lo, hi, l, r, hgt, snk) => __autoUv404(THREE, h.panel(i, lo, hi, l, r, hgt, snk)),
    };
  };
  return F;
}
