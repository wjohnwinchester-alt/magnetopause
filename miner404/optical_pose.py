from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from itertools import product
from statistics import mean
import math
import re
import numpy as np
from PIL import Image,ImageOps


VIEWS=((30,0),(-30,0),(0,15),(0,-30),(90,0),(180,0),(-90,0),(0,-90))

FOCAL=.5/math.tan(math.radians(49.1/2))

def rx(x):
    c=math.cos(math.radians(x));s=math.sin(math.radians(x))
    return np.array([[1.,0,0],[0,c,-s],[0,s,c]])

def ry(x):
    c=math.cos(math.radians(x));s=math.sin(math.radians(x))
    return np.array([[c,0,s],[0,1.,0],[-s,0,c]])

def camera(angle):
    return rx(-angle[1])@ry(-angle[0])

def project(p,f=FOCAL):
    d=f/(2.-p[2])
    return .5+p[0]*d,.5-p[1]*d

def raster(raw,n=224):
    with Image.open(BytesIO(raw)) as im:
        im=ImageOps.exif_transpose(im)
        im=im.convert('RGBA')
        im.thumbnail((n,n),Image.Resampling.LANCZOS)
        return np.array(im,dtype=np.float32)

def dil(m,k=1):
    if not k:return m
    a=np.pad(m,k)
    for _ in range(k):
        b=a|np.roll(a,1,1)|np.roll(a,-1,1)
        a=b|np.roll(b,1,0)|np.roll(b,-1,0)
    return a[k:-k,k:-k]

def close(m,k=1):
    return ~dil(~dil(m,k),k)

def box(m):
    xx=np.where(m.any(0))[0];yy=np.where(m.any(1))[0]
    if not len(xx):return None
    return (int(xx[0]),int(yy[0]),int(xx[-1])+1,int(yy[-1])+1)

def norm(m,n=64,b=None,pad=2):
    b=b if b is not None else box(m)
    if b is None:return np.zeros((n,n),bool)
    x,y,u,v=b
    crop=m[y:v,x:u]
    scale=(n-2*pad)/max(crop.shape)
    h,w=[max(1,round(x*scale))for x in crop.shape]
    a=Image.fromarray(crop.astype(np.uint8)).resize((w,h),Image.Resampling.NEAREST)
    row,col=(n-h)//2,(n-w)//2
    ret=np.zeros((n,n),bool)
    ret[row:row+h,col:col+w]=np.asarray(a)>0
    return ret

def overlap(a,b):
    return int(np.count_nonzero(a&b))/max(1,int(np.count_nonzero(a|b)))

def bg_model(a):
    h,w,_=a.shape
    y,x=np.mgrid[:h,:w].astype(np.float32)
    edge=np.minimum(np.minimum(x,w-1-x),np.minimum(y,h-1-y))<max(2,min(h,w)//24)
    x=2*x/w-1;y=2*y/h-1
    d=np.stack([1+x*0,x,y,x*y,x*x,y*y],-1).astype(np.float64)
    mat=d[edge]
    col=a[edge]
    good=np.ones(len(mat),bool)
    for _ in range(3):
        fit=np.linalg.lstsq(mat[good],col[good],rcond=1e-6)[0]
        delta=np.max(np.abs(mat@fit-col),1)
        med=np.median(delta)
        good=delta<=max(7.,med*2.8)
    bg=(d@fit).astype(np.float32)
    bg=np.clip(bg,np.percentile(col,10,axis=0)-10,np.percentile(col,90,axis=0)+10)
    return bg,float(med)

def exterior(allowed):

    pad=np.pad(allowed,1)
    boundary=pad.copy()
    boundary[2:-2,2:-2]=False
    width=pad.shape[1]
    def asbits(m):return int.from_bytes(np.packbits(m,bitorder='little').tobytes(),'little')
    mask=asbits(pad);f=asbits(boundary)
    for _ in range(3*sum(pad.shape)):
        g=mask&(f|(f<<1)|(f>>1)|(f<<width)|(f>>width))
        if f==g:break
        f=g
    return np.unpackbits(np.frombuffer(f.to_bytes((pad.size+7)//8,'little'),dtype=np.uint8),bitorder='little')[:pad.size].reshape(pad.shape)[1:-1,1:-1].astype(bool)

def cleaned(m,core):
    h,w=m.shape
    todo=np.pad(close(m),1).astype(np.uint8)
    flat=todo.ravel()
    high=np.pad(core,1).ravel()
    stride=w+2
    moves=(-1,1,stride,-stride,stride+1,stride-1,-stride-1,1-stride)
    groups=[]
    for j in np.flatnonzero(flat).tolist():
        if not flat[j]:continue
        flat[j]=0
        group=[j]
        for k in group:
            for step in moves:
                i=k+step
                if flat[i]:
                    group.append(i);flat[i]=0
        if len(group)>6:
            cnt=int(high[group].sum())
            groups.append((cnt,len(group),group))
    out=np.zeros_like(flat)
    if groups:
        major=max(groups)
        for score,size,region in groups:
            if score>=max(1,major[0]*.006) and size>=max(7,major[1]*.006):
                out[region]=1
    return out.reshape(h+2,w+2)[1:-1,1:-1].astype(bool)

@dataclass
class Reference:
    raw_rgb:np.ndarray
    mask:np.ndarray
    reliable:bool
    stability:float
    reason:str
    def normalized(self,n):
        return norm(self.mask,n)

def target(raw,n=224):
    a=raster(raw,n)
    rgb=a[:,:,:3]
    alpha=a[:,:,3]
    reason=''
    if min(alpha.shape)<32:
        return Reference(rgb,alpha>127,False,0.,'small')
    if (alpha<16).mean()>.03:
        mask=alpha>110
        med=0.
        stability=1.
    else:
        bg,med=bg_model(rgb)
        diff=rgb-bg
        lum=(.24*diff[:,:,0]+.66*diff[:,:,1]+.10*diff[:,:,2])
        spread=np.ptp(diff,axis=2)
        energy=np.maximum(np.abs(lum),spread*1.9)
        ref=float(np.percentile(energy,95))
        threshold=np.clip(ref*.33,24,60)
        core=(energy>=threshold*1.18)
        dx=np.max(abs(rgb[:,2:]-rgb[:,:-2]),2)
        dy=np.max(abs(rgb[2:]-rgb[:-2]),2)
        edge=np.maximum(np.pad(dx,[(0,0),(1,1)]),np.pad(dy,[(1,1),(0,0)]))
        margin=exterior((edge<17)&(lum>-100)&(lum<35)&(spread<49))

        margin |= dil(margin,1)&(edge<35)&(lum<10)&(spread<48)
        energy[margin]=0
        core&=~margin
        near=dil(edge>18,2)
        def segment(t):
            maybe=(energy>=t)|((energy>=max(12,t*.46))&near)
            return cleaned(maybe,core)
        mask=segment(threshold)
        lo=segment(threshold*.78)
        hi=segment(threshold*1.23)
        stability=min(overlap(norm(mask),norm(lo)),overlap(norm(mask),norm(hi)))
    edge=np.r_[mask[0],mask[-1],mask[:,0],mask[:,-1]]
    if med>12:reason='nonuniform'
    elif not .015<float(mask.mean())<.89:reason='coverage'
    elif edge.mean()>.075:reason='clipped'
    elif stability<.72:reason='unstable'
    return Reference(rgb,mask,not reason,stability,reason)

def render_mask(raw,n=224):
    a=raster(raw,n)
    return ((np.min(a[:,:,:3],2)<246)&(a[:,:,3]>64)),a[:,:,:3]

def lattice(n):
    ix=np.indices((n,n,n),dtype=np.float32).reshape(3,-1)
    return ((ix+.5)/n-.5)

def carve(inputs,n=60,tolerance=1):
    scene=lattice(n)
    live=np.arange(n**3)
    for angle,mask in inputs:
        assert mask.ndim==2 and mask.shape[0]==mask.shape[1]
        visible=dil(mask,tolerance)
        u,v=project(camera(angle)@scene[:,live])
        i=(u*len(visible)).astype(int);j=(v*len(visible)).astype(int)
        ok=(i>=0)&(j>=0)&(i<len(visible))&(j<len(visible))
        live=live[ok]
        live=live[visible[j[ok],i[ok]]]
    a=np.zeros(n**3,bool)
    a[live]=True
    return a.reshape(n,n,n)

def surface(mask):
    a=np.pad(mask,1)
    shell=mask.copy()
    for k in (0,1,2):
        for shift in (-1,1):
            shell&=np.roll(a,shift,k)[1:-1,1:-1,1:-1]
    ix=np.array(np.nonzero(mask&~shell),np.float64)
    return (ix+.5)/len(mask)-.5

BASE=(0,0,100,100)

def layout_signal(colors,valid):
    w=valid.astype(np.float64).sum()
    if w<4:return np.zeros_like(colors)
    y=colors@np.array([.2126,.7152,.0722])
    l=float(y[valid].mean())
    sd=max(27.,float(y[valid].std()))
    a=np.stack(((y-l)/sd,(colors[...,0]-colors[...,1])/40.,
                (colors[...,2]-colors[...,1])/40.),-1)
    a[~valid]=0
    return np.clip(a,-2.5,2.5)

def appearance(views,n=60,side=224):
    samples=[render_mask(v,side) for v in views]
    cloud=surface(carve(((a,m)for a,(m,c) in zip(VIEWS,samples,strict=True)),n))
    if cloud.shape[1]<40:return cloud,None
    weights=[];colors=[]
    for a,(mask,rgb) in zip(VIEWS,samples):
        cp=camera(a)@cloud
        u,v=project(cp)
        ix=np.floor(u*side).astype(int).clip(0,side-1)
        iy=np.floor(v*side).astype(int).clip(0,side-1)
        tile=side//3
        block=np.floor(v*tile).astype(int).clip(0,tile-1)*tile+np.floor(u*tile).astype(int).clip(0,tile-1)
        z=np.full(tile*tile,-2.)
        np.maximum.at(z,block,cp[2])
        dep=z[block]-cp[2]
        w=(np.maximum(0.,1.-dep*n*.45)**2)*mask[iy,ix]
        colors.append(rgb[iy,ix])
        weights.append(w)
    mass=np.sum(weights,0)
    rgb=sum(w[:,None]*c for w,c in zip(weights,colors))/np.maximum(mass[:,None],1e-5)
    valid=mass>.04
    rgb[~valid]=np.median(rgb[valid],0)if valid.any()else 128.
    return cloud,rgb

def target_spatial(ref,n=40):
    x,y,u,v=box(ref.mask)
    dy,dx=v-y,u-x
    l=(n-4)/max(dx,dy)
    w,h=max(1,round(dx*l)),max(1,round(dy*l))
    data=np.zeros((dy,dx,4),np.uint8)
    data[:,:,:3]=ref.raw_rgb[y:v,x:u]
    data[:,:,3]=ref.mask[y:v,x:u]*255
    a=Image.fromarray(data).resize((w,h),Image.Resampling.BOX)
    im=Image.new('RGBA',(n,n))
    im.paste(a,((n-w)//2,(n-h)//2))
    out=np.asarray(im)
    mask=out[:,:,3]>100
    return mask,layout_signal(out[:,:,:3].astype(np.float64),mask)

def pool(a,r=4):
    n=a.shape[0]//r
    return a.reshape(n,r,n,r,-1).sum((1,3))

class ImageAgreement:
    def __init__(self,ref,n=40):
        self.n=n
        self.mask,self.signal=target_spatial(ref,n)
        self.mass=pool(self.mask.astype(np.float64))
        self.block=pool(self.signal)/np.maximum(.01,self.mass)
        self.tx=np.arange(n*n).reshape(n,n)
    def components(self,cloud,rgb):
        n=self.n
        u,v=project(cloud)
        x0,x1=u.min(),u.max()
        y0,y1=v.min(),v.max()
        span=max(x1-x0,y1-y0)
        scale=(n-5)/max(1e-8,span)
        x=(n*.5+(u-(x0+x1)*.5)*scale).astype(int)
        y=(n*.5+(v-(y0+y1)*.5)*scale).astype(int)
        pixel=y*n+x
        m=1+cloud.shape[1]
        order=(np.rint((cloud[2]+2)*1500).astype(np.int64)*m+np.arange(m-1))
        front=np.full(n*n,-1,np.int64)
        np.maximum.at(front,pixel,order)
        pick=(front%m).reshape(n,n)
        valid=(front>=0).reshape(n,n)
        mask=close(valid,1)
        iou=overlap(mask,self.mask)
        vals=np.zeros((n,n,3),np.float64)
        vals[valid]=rgb[pick[valid]]
        c=layout_signal(vals,valid)
        area=pool(valid.astype(np.float64))
        block=pool(c)/np.maximum(.01,area)
        weight=np.minimum(self.mass,area)
        num=float(((block-self.block)**2*weight).sum())
        den=float(((block**2+self.block**2)*weight).sum()+.6*weight.sum())
        match=1.-min(1.6,num/max(.1,den))
        return iou,match,float(mask.sum()/(scale*scale))

_PREFIX=re.compile(r'export\s+default\s+function\s+generate\s*\(\s*THREE\s*\)\s*\{')

def known_tilt(src):
    block=src.rsplit('export default function generate(THREE) {',1)[-1]
    if '  root.add(yawGroup);' not in block:return 0
    m=re.findall(r'  root\.rotation\.x = (-?\d+) \* Math\.PI / 180;',block)
    if len(m)==1 and abs(int(m[0]))<=48:return int(m[0])
    return 0

def pose_transform(old,q):
    if tuple(q)==BASE:return np.eye(3)
    y,p,h,z=q
    if (h,z)!=(100,100):raise ValueError('rigid')
    return rx(p+old)@ry(y)@rx(-old)

def refit(cloud,q,old):
    u=pose_transform(old,q)@cloud
    if tuple(q)==BASE:return u
    lo=u.min(1);hi=u.max(1)
    return (u-((lo+hi)*.5)[:,None]) * (.985/max(1.e-6,(hi-lo).max()))

_TAIL="""
export default function generate(THREE) {
  const formY = __innerFormY(THREE);
  const basisY = new THREE.Group();
  basisY.add(formY);
  basisY.matrixAutoUpdate = false;
  basisY.matrix.set(XX,XY,XZ,0, YX,YY,YZ,0, ZX,ZY,ZZ,0, 0,0,0,1);
  basisY.updateMatrixWorld(true);
  BAKELINE
  const envelopeY = new THREE.Box3().setFromObject(basisY);
  const sizeY = envelopeY.getSize(new THREE.Vector3());
  const extentY = Math.max(sizeY.x, sizeY.y, sizeY.z);
  if (!(extentY > 0 && Number.isFinite(extentY))) throw new Error('NONFINITE_EXTENT');
  const centerY = envelopeY.getCenter(new THREE.Vector3());
  const fitY = 0.999 / extentY;
  const finalY = new THREE.Group();
  finalY.add(basisY);
  finalY.scale.setScalar(fitY);
  finalY.position.set(-centerY.x * fitY, -centerY.y * fitY, -centerY.z * fitY);
  finalY.updateMatrixWorld(true);
  return finalY;
}
"""

def emit(source,matrix):
    if not isinstance(source,str)or len(source.encode())>1000000:raise ValueError('source')
    m=np.asarray(matrix,dtype=np.float64)
    if m.shape!=(3,3) or not np.isfinite(m).all():raise ValueError('matrix')
    if np.max(np.abs(m-np.eye(3)))<1.e-8:return source
    if np.linalg.det(m)<.55:raise ValueError('orientation')
    strength=np.linalg.svd(m,compute_uv=False)
    if min(strength)<.7 or max(strength)>1.42:raise ValueError('deformation')
    if '__innerFormY' in source or len(_PREFIX.findall(source))!=1:raise ValueError('entry')
    body=_PREFIX.sub('function __innerFormY(THREE) {',source)
    begin='  __bake404(THREE, basisY);' if source.count('function __bake404(THREE, root)')==1 else ''
    tail=_TAIL.replace('  BAKELINE',begin)
    for name,v in zip('XX XY XZ YX YY YZ ZX ZY ZZ'.split(),m.ravel(),strict=True):
        tail=tail.replace(name,format(float(v),'.10f').rstrip('0').rstrip('.') if abs(v)>1.e-9 else '0')
    return body+tail

def visibility(points,n=48):
    u,v=project(points)
    w0,w1=u.min(),u.max()
    h0,h1=v.min(),v.max()
    scale=(n-5)/max(.03,max(w1-w0,h1-h0))
    x=(.5*n+(u-.5*(w0+w1))*scale).astype(np.int32)
    y=(.5*n+(v-.5*(h0+h1))*scale).astype(np.int32)
    px=y*n+x
    z=np.full(n*n,-2.)
    np.maximum.at(z,px,points[2])
    relief=max(.002,float(np.ptp(points[2])))
    radius=np.clip(.075*relief,.023,.061)
    seen=np.maximum(0.,1.-(z[px]-points[2])/radius)
    return seen,y,x

def landmark_weights(predicted,ref,n=48):
    mask,feat=target_spatial(ref,n)
    seen,y,x=visibility(predicted,n)
    grad=np.zeros(mask.shape,float)
    for j in (0,1):
        for l in (1,-1):
            shift=np.roll(feat,l,j)
            valid=mask&np.roll(mask,l,j)
            grad+=np.minimum(1.5,np.abs(feat-shift).sum(2))*valid

    mass=(.25+mask[y,x]*(.75+grad[y,x]*.45))*seen
    return mass/max(.1,float(mass.sum()))

def feature_visibility(points,landmarks):
    v,_,_=visibility(points)
    return float(np.dot(v,landmarks))

def search(pts,rgb,ref,old=0,landmark=True,extra=False):
    if rgb is None or not ref.reliable:return BASE,0.,0.,0
    target_view=ImageAgreement(ref)
    mats=(np.eye(3),)+tuple(camera(a)for a in VIEWS[:4])
    central={}
    def initial(q):
        if q not in central:
            pts0=refit(pts,q,old)
            iou,r,area=target_view.components(pts0,rgb)
            central[q]=(.72*iou+.28*r-.00020*abs(q[0])-.00021*abs(q[1]),iou,r)
        return round(central[q][0],6),-sum(map(abs,q[:2])),q
    def distinct(qs,key,k,tol):
        order=sorted({q for q in qs if abs(q[0])<=38 and -32<=q[1]<=38 and -16<=q[1]+old<=42 and not (old>=15 and 1<=q[1]+old<=15)}|{BASE},key=key,reverse=True)
        out=[]
        for p in order:
            if all(abs(p[0]-q[0])+abs(p[1]-q[1])>tol for q in out):out.append(p)
            if len(out)==k:break
        return out
    def surround(qs,s):
        return [(y+a,p+b,100,100)for y,p,h,d in qs for a,b in product((-s,0,s),repeat=2)]
    first=distinct(product(range(-36,37,12),range(-24,37,12),(100,),(100,)),initial,4,12)
    for step in (6,3,1):
        first=distinct(surround(first,step),initial,3,step+2)
    anchor=first[0]
    markers=landmark_weights(refit(pts,anchor,old),ref)
    scores={}
    def measure(q):
        if q in scores:return scores[q]
        p=refit(pts,q,old)
        field=np.stack([m@p for m in mats])
        x=np.array([target_view.components(v,rgb) for v in field])
        g,c,area=x.T
        size=np.log(np.clip(area/.145,.10,1.))
        keep=np.array([feature_visibility(v,markers)for v in field])
        local=.72*g+.28*c
        frame=local+(keep*.31 if landmark else 0.)+.060*size
        score=.36*frame[0]+.42*frame[1:].mean()+.22*frame[1:].min()
        score-=.00043*abs(q[0])+.00023*abs(q[1])
        scores[q]=tuple(round(float(v),7)for v in (score,local[0],local[1:].mean(),local[1:].min(),
                       keep[1:].mean(),keep[1:].min(),g[1:].mean(),c[1:].mean(),area[1:].mean()))
        return scores[q]
    def merit(q):return measure(q)[0],-sum(map(abs,q[:2])),q
    b=measure(BASE)
    grid=first+[q for q in central if q[0]%12==0 and q[1]%12==0]
    grid.extend([(0,q[1],100,100)for q in first])
    best=distinct(grid,merit,4,10)
    for step in (6,3,1):
        best=distinct(surround(best+[BASE],step),merit,3,step+2)
    adopted=BASE
    for q in sorted(scores,key=merit,reverse=True):
        sc=measure(q)
        if sc[0]-b[0]<.011:break
        if sc[1]<b[1]-.016 or sc[2]<b[2]-.01 or sc[3]<b[3]-.034:continue
        if sc[6]<b[6]-.014 or sc[7]<b[7]-.04:continue
        if landmark and (sc[4]<b[4]-.02 or sc[5]<b[5]-.07):continue
        if min(b[8],.125)*.86>sc[8]:continue
        adopted=q
        break
    result=adopted,b[0],measure(adopted)[0],len(scores)+len(central)
    if extra:return result,dict(identity=b,solution=measure(adopted),anchor=anchor,anchor_obs=central[anchor],ranked=best)
    return result

def descriptor(m,rgb):
    assert m.any()
    x,y,u,v=box(m)
    ycc=rgb@np.array([.2126,.7152,.0722],dtype='f')
    crop=ycc[m]
    d=np.abs(ycc[:,1:]-ycc[:,:-1])
    f=np.abs(ycc[1:]-ycc[:-1])
    eroded=~dil(~m)
    grad=np.r_[d[eroded[:,1:]&eroded[:,:-1]],f[eroded[1:]&eroded[:-1]]]
    if len(grad)<3:grad=np.zeros(1)
    percentiles=np.percentile(rgb[m],np.arange(5,100,10),axis=0)
    gray=np.percentile(crop,[10,90])
    pix=np.zeros((v-y,u-x,4),dtype=np.uint8)
    pix[:,:,:3]=np.clip(rgb[y:v,x:u],0,255)
    pix[:,:,3]=m[y:v,x:u]*255
    frame=Image.new('RGBA',(max(pix.shape[:2]),)*2)
    frame.paste(Image.fromarray(pix),((frame.width-pix.shape[1])//2,(frame.height-pix.shape[0])//2))
    frame=frame.resize((16,16),Image.Resampling.BOX)
    arr=np.array(frame,dtype=np.float32)/255
    return dict(outline=norm(m,n=100),ratio=math.log((u-x)/(v-y)),size=float(m.mean()),mean=float(crop.mean()),
                spread=float(gray[1]-gray[0]),edge=float(grad.mean()),sharp=float((grad>32).mean()),
                colors=percentiles,block=arr)

def features(ref,data):
    mask,rgb=render_mask(data,224)
    c=descriptor(mask,rgb)
    a,b=c['block'],ref['block']
    weight=np.minimum(a[:,:,3],b[:,:,3])
    err=np.mean(abs(a[:,:,:3]-b[:,:,:3]),axis=-1)
    local=float((weight*err).sum()/max(1.,weight.sum()))
    return dict(outline=overlap(c['outline'],ref['outline']),aspect=-abs(c['ratio']-ref['ratio']),
        coverage=c['size'],range=c['spread'],edges=c['edge'],detail=c['sharp'],
        brightness=-abs(c['mean']-ref['mean']),tonematch=-abs(c['spread']-ref['spread']),
        palette=-float(np.abs(c['colors']-ref['colors']).mean()),layout=-local)

@dataclass(frozen=True)
class Request:
    js_hash:str
    cameras:tuple
    pixels:int
    bg:str='ffffff'
    lighting:str='neutral'
    distance:float=2.0
    fov:float=49.1

@dataclass(frozen=True)
class Evidence:
    request:Request
    images:tuple

@dataclass(frozen=True)
class Result:
    source:str
    pose:tuple
    appearance:bool
    calls:int
    status:str
    trace:tuple

def source_key(source):
    if not isinstance(source,str) or not 0<len(source.encode())<=1000000:raise ValueError('size')
    return sha256(source.encode()).hexdigest()

def make_request(source,cameras,pixels=1024):
    if len(cameras)!=4 or pixels not in (512,1024):raise ValueError('views')
    return Request(source_key(source),tuple((int(t)%360,int(p))for t,p in cameras),pixels)

def split_sheet(blob,request):
    n=request.pixels
    with Image.open(BytesIO(blob))as im:
        if im.format!='PNG'or im.size!=(2*n,2*n):raise ValueError('grid')
        images=[]
        for j in range(4):
            x,y=(j%2)*n,(j//2)*n
            b=BytesIO()
            im.crop((x,y,x+n,y+n)).save(b,format='PNG')
            images.append(b.getvalue())
    return Evidence(request,tuple(images))

def sdk_preview(renderer,options_type):
    def capture(source,request):
        if source_key(source)!=request.js_hash:raise ValueError('wrong source')
        t,p=zip(*request.cameras)
        options=options_type(thetas=t,phis=p,img_size=request.pixels,gap=0,bg_color=request.bg,
                             cam_radius=request.distance,cam_fov_deg=request.fov,lighting=request.lighting)
        return split_sheet(renderer.render(source,options),request)
    return capture

def check_observation(record,request):
    if not isinstance(record,Evidence) or record.request!=request or len(record.images)!=4:
        raise ValueError('stale evidence')
    for b in record.images:
        if not isinstance(b,bytes)or not 0<len(b)<=8388608:raise ValueError('no image')
        with Image.open(BytesIO(b))as im:
            if im.format!='PNG' or im.size!=(request.pixels,)*2:raise ValueError('frame')
            im.verify()
        mask,_=render_mask(b,96)
        if not 1<=mask.sum()<mask.size*.99:raise ValueError('empty')
    return record.images

def color_measure(goal,images):
    rows=[features(goal,png)for png in images]
    return tuple(round(mean(z[k]for z in rows),7)for k in ('brightness','tonematch','palette','layout'))

def supported_color(before,after):
    if len(before)!=4 or len(after)!=4:return False
    return all(t-u>1. for u,t in zip(before[:3],after[:3])) and after[3]>=before[3]-.010

def refine(photo,source,preview,*,material=True,orient=True,max_grids=4,front=None,verify_sides=False):
    trace=[]
    calls=0
    def original(reason):
        return Result(source,BASE,False,calls,reason,tuple(trace))
    if type(max_grids)is not int or max_grids<0:raise ValueError('allowance')
    if not (material or orient):return original('off')
    reserve=int(front is None)+int(material)+2*int(orient)+int(verify_sides)
    if max_grids<reserve:return original('reserve')
    def ask(js,cameras):
        nonlocal calls
        req=make_request(js,cameras)
        if calls>=max_grids:raise ValueError('allowance')
        calls+=1
        images=preview(js,req)
        return check_observation(images,req)
    try:
        reference=target(photo)
        if not reference.reliable:return original('reference_'+reference.reason)
        request=make_request(source,VIEWS[:4])
        views=ask(source,VIEWS[:4])if front is None else check_observation(front,request)
        chosen=source
        colored=False
        if material:
            trial=contact(source,'local')
            trial_views=ask(trial,VIEWS[:4])
            info=descriptor(reference.mask,reference.raw_rgb)
            old=color_measure(info,views)
            new=color_measure(info,trial_views)
            trace.append(('surface',old,new))
            if supported_color(old,new):
                chosen=trial
                colored=True
        q=BASE
        if orient:
            sides=ask(source,VIEWS[4:])
            points,colors=appearance(tuple(views)+tuple(sides))
            if colors is not None:
                old=known_tilt(source)
                q,v0,v1,work=search(points,colors,reference,old,True)
                trace.append(('rotation',q,v0,v1,work))
                if tuple(q)!=BASE:
                    chosen=emit(chosen,pose_transform(old,q))
                    ask(chosen,VIEWS[:4])
        if chosen==source:return original('no_gain')
        if verify_sides:ask(chosen,VIEWS[4:])
        trace.append(('output',source_key(chosen)))
        return Result(chosen,q,colored,calls,'verified',tuple(trace))
    except Exception as exc:

        return original('rejected_'+type(exc).__name__)

def construct(photo,build,preview,**options):
    original=build(photo)
    return refine(photo,original,preview,**options)


import sys as _sys
from witness_client import RenderOptions, RenderRejected

ROUGHNESS_HOOK = """
    const seenMat = new Set();
    const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
    asset.traverse((o) => {
      const mats = Array.isArray(o.material) ? o.material : (o.material ? [o.material] : []);
      for (const m of mats) {
        if (!m || seenMat.has(m)) continue;
        seenMat.add(m);
        if (typeof m.metalness === 'number' && m.metalness >= 0.25 &&
            typeof m.roughness === 'number' && m.roughness >= 0.25 && m.roughness <= 0.88) {
          m.roughness = clamp(0.14 + 0.68 * (m.roughness - 0.14), 0.08, 0.92);
        }
      }
    });"""


def apply_roughness_pass(src: str) -> str:
    anchor = "  __bake404(THREE, asset);"
    if src.count(anchor) != 1 or ROUGHNESS_HOOK.strip() in src:
        raise ValueError("no anchor")
    return src.replace(anchor, anchor + "\n  {\n" + ROUGHNESS_HOOK.strip("\n") + "\n  }")


def search_archw(pts, rgb, ref, old: int = 0, support: str = "unknown"):
    if rgb is None or not ref.reliable:
        return BASE, 0.0, 0.0, 0
    target_view = ImageAgreement(ref)
    mats = (np.eye(3),) + tuple(camera(a) for a in VIEWS[:4])
    if support == "upright":
        def ok_q(q):
            pt = q[1] + old
            return abs(q[0]) <= 18 and 0 <= pt <= 14
    elif support == "grounded":
        def ok_q(q):
            return abs(q[0]) <= 20 and q[1] == 0
    else:
        p_cap = 14 if old == 0 else (old + 24)
        def ok_q(q):
            pt = q[1] + old
            return abs(q[0]) <= 22 and -8 <= pt <= p_cap and -24 <= q[1] <= 32 and not (old >= 15 and 1 <= pt <= 14)

    central = {}

    def initial(q):
        if q not in central:
            pts0 = refit(pts, q, old)
            iou, r, area = target_view.components(pts0, rgb)
            central[q] = (0.72 * iou + 0.28 * r - 0.00020 * abs(q[0]) - 0.00021 * abs(q[1]), iou, r)
        return round(central[q][0], 6), -sum(map(abs, q[:2])), q

    def distinct(qs, key, k, tol):
        order = sorted({q for q in qs if ok_q(q)} | {BASE}, key=key, reverse=True)
        out = []
        for p in order:
            if all(abs(p[0] - q[0]) + abs(p[1] - q[1]) > tol for q in out):
                out.append(p)
            if len(out) == k:
                break
        return out

    def surround(qs, s):
        if support == "grounded":
            return [(y + a, 0, 100, 100) for y, p, h, d in qs for a in (-s, 0, s)]
        return [(y + a, p + b, 100, 100) for y, p, h, d in qs for a, b in product((-s, 0, s), repeat=2)]

    p_grid = range(-old, 15 - old, 6) if support == "upright" else ((0,) if support == "grounded" else range(-24, 37, 12))
    first = distinct(product(range(-24, 25, 12), p_grid, (100,), (100,)), initial, 4, 12)
    for step in (6, 3, 1):
        first = distinct(surround(first, step), initial, 3, step + 2)
    anchor = first[0]
    markers = landmark_weights(refit(pts, anchor, old), ref)
    scores = {}

    def measure(q):
        if q in scores:
            return scores[q]
        p = refit(pts, q, old)
        field = np.stack([m @ p for m in mats])
        x = np.array([target_view.components(v, rgb) for v in field])
        g, c, area = x.T
        size = np.log(np.clip(area / 0.145, 0.10, 1.0))
        keep = np.array([feature_visibility(v, markers) for v in field])
        local = 0.72 * g + 0.28 * c
        frame = local + keep * 0.31 + 0.060 * size
        score = 0.36 * frame[0] + 0.42 * frame[1:].mean() + 0.22 * frame[1:].min()
        score -= 0.00043 * abs(q[0]) + 0.00023 * abs(q[1])
        scores[q] = tuple(
            round(float(v), 7)
            for v in (
                score,
                local[0],
                local[1:].mean(),
                local[1:].min(),
                keep[1:].mean(),
                keep[1:].min(),
                g[1:].mean(),
                c[1:].mean(),
                area[1:].mean(),
            )
        )
        return scores[q]

    def merit(q):
        return measure(q)[0], -sum(map(abs, q[:2])), q

    b = measure(BASE)
    grid = first + [q for q in central if q[0] % 12 == 0 and (support == "grounded" or (support == "upright" and (q[1] + old) % 6 == 0) or q[1] % 12 == 0) and ok_q(q)]
    grid.extend([(0, q[1], 100, 100) for q in first if ok_q((0, q[1], 100, 100))])
    best = distinct(grid, merit, 4, 10)
    for step in (6, 3, 1):
        best = distinct(surround(best + [BASE], step), merit, 3, step + 2)
    adopted = BASE
    for q in sorted(scores, key=merit, reverse=True):
        if not ok_q(q):
            continue
        sc = measure(q)
        if sc[0] - b[0] < 0.011:
            break
        if sc[1] < b[1] - 0.016 or sc[2] < b[2] - 0.01 or sc[3] < b[3] - 0.034:
            continue
        if sc[6] < b[6] - 0.014 or sc[7] < b[7] - 0.04:
            continue
        if sc[4] < b[4] - 0.02 or sc[5] < b[5] - 0.07:
            continue
        if min(b[8], 0.125) * 0.86 > sc[8]:
            continue
        adopted = q
        break
    return adopted, b[0], measure(adopted)[0], len(scores) + len(central)


def _rendered_four_check(ref, before_views, after_views) -> tuple[bool, tuple, tuple]:
    t_mask, t_sig = target_spatial(ref, 40)
    t_mass = pool(t_mask.astype(np.float64))
    t_blk = pool(t_sig) / np.maximum(0.01, t_mass)

    def eval_views(pics):
        scores = []
        areas = []
        for raw in pics:
            m160, _ = render_mask(raw, 160)
            areas.append(float(m160.mean()))
            m40, rgb40 = render_mask(raw, 40)
            iou = overlap(norm(m160, 40), t_mask)
            sig = layout_signal(rgb40.astype(np.float64), m40)
            ar = pool(m40.astype(np.float64))
            blk = pool(sig) / np.maximum(0.01, ar)
            w = np.minimum(t_mass, ar)
            num = float(((blk - t_blk) ** 2 * w).sum())
            den = float(((blk ** 2 + t_blk ** 2) * w).sum() + 0.6 * w.sum())
            app = 1.0 - min(1.6, num / max(0.1, den))
            scores.append(round(0.68 * iou + 0.32 * app, 6))
        min_a = 0.0 if any(a < 0.007 for a in areas) else min(areas)
        return tuple(scores), min_a

    a_sc, a_min = eval_views(before_views)
    b_sc, b_min = eval_views(after_views)
    ok = b_min >= 0.66 * min(0.08, a_min) and sum(b_sc) >= sum(a_sc) - 0.095
    return bool(ok), a_sc, b_sc


def refine_archw(
    photo: bytes,
    source: str,
    preview,
    *,
    support_mode: str = "unknown",
    max_grids: int = 3,
    front=None,
) -> Result:
    trace = []
    calls = 0

    def original(reason: str) -> Result:
        return Result(source, BASE, False, calls, reason, tuple(trace))

    reserve = int(front is None) + 2
    if max_grids < reserve:
        return original("reserve")

    def ask(js: str, cameras: tuple) -> tuple:
        nonlocal calls
        req = make_request(js, cameras)
        if calls >= max_grids:
            raise ValueError("allowance")
        calls += 1
        return check_observation(preview(js, req), req)

    try:
        reference = target(photo)
        if not reference.reliable:
            return original("reference_" + reference.reason)
        req_f = make_request(source, VIEWS[:4])
        views = ask(source, VIEWS[:4]) if front is None else check_observation(front, req_f)
        sides = ask(source, VIEWS[4:])
        points, colors = appearance(tuple(views) + tuple(sides))
        if colors is None:
            return original("sparse_cloud")
        old = known_tilt(source)
        q, v0, v1, work = search_archw(points, colors, reference, old=old, support=support_mode)
        trace.append(("archw_pose", q, support_mode, old, v0, v1, work))
        if tuple(q) == BASE:
            return original("no_gain")
        chosen = emit(source, pose_transform(old, q))
        if chosen == source:
            return original("no_gain")
        after_views = ask(chosen, VIEWS[:4])
        ok, a_sc, b_sc = _rendered_four_check(reference, views, after_views)
        trace.append(("verify4", ok, a_sc, b_sc))
        if not ok:
            return original("vetoed_real_render")
        return Result(chosen, q, False, calls, "verified", tuple(trace))
    except Exception as exc:
        return original("rejected_" + type(exc).__name__)


def roughness_and_pose_policy(
    image: bytes,
    source: str,
    preview,
    *,
    solver: str = "archw",
    support_mode: str = "unknown",
) -> Result:
    def keep(why: str, n: int = 0) -> Result:
        return Result(source, BASE, False, n, why, ())

    try:
        seed = apply_roughness_pass(source)
    except ValueError:
        return keep("constructor")

    if solver == "y7":
        result = refine(image, seed, preview, material=False, orient=True, max_grids=3)
    else:
        result = refine_archw(image, seed, preview, support_mode=support_mode, max_grids=3)

    if result.status == "verified" and result.calls == 3 and result.source != seed:
        return Result(result.source, result.pose, True, 3, "verified", result.trace)
    if result.status in ("no_gain", "vetoed_real_render") and result.calls in (2, 3) and result.source == seed:
        return Result(seed, BASE, True, result.calls, "verified", result.trace)
    return keep("fallback_" + result.status, result.calls)


@dataclass(frozen=True)
class PoseDecision:
    program: str
    status: str
    attempts: int
    hits: int
    pose: tuple
    verified: tuple


def run_last(
    host,
    program: str,
    *,
    attempt_limit: int = 3,
    use_roughness_pass: bool = True,
    pose_solver: str = "archw",
    support_mode: str = "unknown",
    front_judge=None,
    cache_key_fn=None,
    stretch_guards=(),
) -> PoseDecision:
    if not isinstance(program, str) or not program:
        raise ValueError("missing control")
    if type(attempt_limit) is not int or not 0 <= attempt_limit <= 3:
        raise ValueError("attempt cap")
    state = host.ledger

    def clean() -> None:
        state.verify_clean()
        if state.guard_breached:
            raise ValueError("guard")

    clean()
    if state is not host.renderer.ledger:
        raise ValueError("mismatched ledger")
    started = state.used_renders

    def unchanged(why: str, hits: int = 0, ok: tuple = ()) -> PoseDecision:
        return PoseDecision(program, why, state.used_renders - started, hits, BASE, ok)

    baseline = cache_key_fn(program, front_judge)
    if baseline not in host.renderer._cache:
        return unchanged("unconfirmed_control")
    if not min(attempt_limit, host.renderer.remaining_unreserved()):
        return unchanged("no_capacity")
    pending: list[BaseException] = []
    approved: dict[str, bytes] = {}
    hit: list[str] = []

    class Limited:
        def render(self, source: str, options) -> bytes:
            if pending:
                raise ValueError("provider already failed")
            for guard_fn in stretch_guards:
                if guard_fn(source):
                    raise ValueError("program guard")
            key = cache_key_fn(source, options)
            if key in host.renderer._cache:
                hit.append(key)
                return host.renderer._cache[key]
            if key in approved:
                hit.append(key)
                return approved[key]
            if state.used_renders - started >= attempt_limit or not state.record_render():
                raise ValueError("no further attempts")
            try:
                blob = host.renderer._renderer.render(source, options)
            except RenderRejected:
                raise
            except Exception as exc:
                pending.append(exc)
                raise
            if not isinstance(blob, bytes) or not 0 < len(blob) <= 33554432:
                raise ValueError("grid size")
            approved[key] = blob
            return blob

    ask = sdk_preview(Limited(), RenderOptions)
    verified: list[Request] = []

    def preview(src: str, req: Request) -> Evidence:
        if req not in (make_request(src, VIEWS[:4]), make_request(src, VIEWS[4:])):
            raise ValueError("unsupported view request")
        if len(verified) >= 3:
            raise ValueError("observation cap")
        reply = ask(src, req)
        check_observation(reply, req)
        verified.append(req)
        return reply

    try:
        if use_roughness_pass:
            out = roughness_and_pose_policy(
                host.image,
                program,
                preview,
                solver=pose_solver,
                support_mode=support_mode,
            )
        elif pose_solver == "y7":
            front_ev = split_sheet(host.renderer._cache[baseline], make_request(program, VIEWS[:4]))
            out = refine(host.image, program, preview, material=False, orient=True, max_grids=3, front=front_ev)
        else:
            front_ev = split_sheet(host.renderer._cache[baseline], make_request(program, VIEWS[:4]))
            out = refine_archw(host.image, program, preview, support_mode=support_mode, max_grids=3, front=front_ev)
    finally:
        clean()
        if pending:
            raise pending[0]
    log = tuple(t.js_hash for t in verified)
    if not isinstance(out, Result) or type(out.calls) is not int or out.calls > 3 or out.calls < 0:
        return unchanged("bad_return", len(hit), log)
    if out.source == program:
        return unchanged(out.status, len(hit), log)
    if out.status != "verified" or out.calls != len(verified):
        return unchanged("unverified", len(hit), log)
    if make_request(out.source, VIEWS[:4]) not in verified:
        return unchanged("unknown_output", len(hit), log)
    return PoseDecision(out.source, "verified", state.used_renders - started, len(hit), out.pose, log)
