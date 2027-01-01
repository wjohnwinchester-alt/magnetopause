from dataclasses import replace
from io import BytesIO
from PIL import Image
import numpy as np

def decode(raw):
    with Image.open(BytesIO(raw))as im:
        return im.convert('RGB')
def inspected(grid,paint=None):
    canvas=np.asarray(decode(grid))
    if canvas.shape!=(2048,2048,3):raise ValueError('expected four white views')
    painted=np.asarray(decode(paint))if paint else None
    if painted is not None and painted.shape!=canvas.shape:raise ValueError('paint size')
    planes=[]
    for i in range(4):
        y,x=divmod(i,2)
        loc=np.s_[y*1024:y*1024+1024,x*1024:x*1024+1024]
        ma=canvas[loc].min(axis=2)<250
        yy,xx=np.nonzero(ma)
        if not len(xx):raise ValueError('empty silhouette')
        x0,y0,x1,y1=map(int,(xx.min(),yy.min(),xx.max()+1,yy.max()+1))
        if painted is not None:
            p=painted[loc]
            rim=np.concatenate((p[0],p[-1],p[:,0],p[:,-1]))
            bg=np.median(rim,axis=0).astype(np.int16)
            ma|=(np.max(np.abs(p.astype(np.int16)-bg),axis=2)>3)
        planes.append((ma,(x0,y0,x1,y1)))
    m=max(max(x1-x0,y1-y0)for _,(x0,y0,x1,y1)in planes)
    side=min(1024,int(m*1.16)+2)
    n=min(768,max(512,side))
    masks=[]
    tiles=[]
    src=canvas if painted is None else painted
    for slot,(arr,(x0,y0,x1,y1))in enumerate(planes):
        x=min(max(0,(x0+x1)//2-side//2),1024-side)
        y=min(max(0,(y0+y1)//2-side//2),1024-side)
        local=arr[y:y+side,x:x+side]
        if local.sum()!=arr.sum():raise ValueError('foreground outside original camera crop')
        m=np.asarray(Image.fromarray(local.astype(np.uint8)*255).resize((n,n),Image.Resampling.BOX))>0
        masks.append(m)
        dy,dx=divmod(slot,2)
        ay=dy*1024+y
        ax=dx*1024+x
        sample=Image.fromarray(src[ay:ay+side,ax:ax+side])
        if sample.width!=n:sample=sample.resize((n,n),Image.Resampling.LANCZOS)
        tiles.append(sample)
    return masks,tiles

def bounds(m):
    if not m.any()or m.ndim!=2 or m.shape[0]!=m.shape[1]:raise ValueError('mask')
    y,x=np.nonzero(m)
    return int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)
def rectangle(box,n,d):
    x,y,u,v=box
    pad=max(8,round(.035*d))
    return max(0,x*d//n-pad),max(0,y*d//n-pad),min(d,(u*d+n-1)//n+pad),min(d,(v*d+n-1)//n+pad)
def arrangement(masks):
    if len(masks)!=2 or masks[0].shape!=masks[1].shape:raise ValueError('two masks')
    ranges=[bounds(m)for m in masks]
    n=masks[0].shape[0]
    if not 512<=n<=768:raise ValueError('size')
    for d in range(n,512,-1):
        crops=[rectangle(r,n,d)for r in ranges]
        w,h=zip(*[(x1-x,y1-y)for x,y,x1,y1 in crops])
        for horiz in (True,False):
            span=w if horiz else h
            axis=1024 if max(w if not horiz else h)<=768 else None
            if axis is None or sum(span)+8>axis:continue
            origin=(axis-8-sum(span))//2
            positions=[(origin,(768-h[0])//2),(origin+w[0]+8,(768-h[1])//2)]if horiz else [
                 ((768-w[0])//2,origin),((768-w[1])//2,origin+h[0]+8)]
            return dict(scale=d,source=n,crop=crops,origin=positions,horizontal=horiz)
    return None

def build(white,paint,primary,names):
    if len(primary)!=2 or len(set(primary))!=2 or not set(primary)<=set(range(4))or len(names)!=4:raise ValueError('angles')
    masks,tiles=inspected(white,paint)
    other=[i for i in range(4)if i not in primary]
    spec=arrangement([masks[k]for k in other])
    if spec is None:return None
    horiz=spec['horizontal']
    d=spec['scale']
    ox=min(a for a,b in spec['origin'])
    oy=min(b for a,b in spec['origin'])
    spec['origin']=[(a-ox,b-oy)for a,b in spec['origin']]
    w=max(p[0]+c[2]-c[0]for p,c in zip(spec['origin'],spec['crop']))
    h=max(p[1]+c[3]-c[1]for p,c in zip(spec['origin'],spec['crop']))
    if not (0<w<=1024 and 0<h<=1024 and min(w,h)<=768):raise ValueError('size')
    sheet=Image.new('RGB',(w,h),(200,200,200))
    for k,box,pos in zip(other,spec['crop'],spec['origin']):
        im=tiles[k]
        if im.width!=d:im=im.resize((d,d),Image.Resampling.LANCZOS)
        sheet.paste(im.crop(box),pos)
    desc='Other views left/right 'if horiz else'Other views top/bottom '
    caption=desc+names[other[0]]+' / '+names[other[1]]
    io=BytesIO()
    sheet.save(io,'PNG',compress_level=2)
    return caption,io.getvalue(),dict(spec,other=other)

def upgrade(api,packet,slot,primary,white,paint=None):
    if packet is None:return None
    try:
        if slot.policy!='upgrade':return packet
        index,=[i for i,z in enumerate(packet.content)if z.get('type')=='input_text'and
                z.get('text')=='Current 2x2 front overview (front_left, front_right, front_below, front_above):']
        if packet.content[index+1]['type']!='input_image':return packet
        names=tuple(v[2]for v in api.selector.S1_ANGLES)
        if any(not any(v.get('text','').startswith('`'+names[k]+'` comparison (TARGET left')for v in packet.content)for k in primary):
            return packet
        out=build(white,paint,primary,names)
        if out is None:return packet
        caption,data,_=out
        content=list(packet.content)
        content[index]=dict(content[index],text=caption)
        content[index+1]=dict(content[index+1],image_url=api.data_url(data))
        cap,wire=api.estimate_input_tokens(packet.instructions,content,model=slot.model,
                                           js_bytes=len(packet.displayed_source.encode()))
        if cap>min(slot.in_cap,packet.estimated_tokens)or wire>api.MAX_WIRE_BYTES:return packet
        return replace(packet,content=content,estimated_tokens=cap,wire_bytes=wire,
                       estimate_trace=tuple(packet.estimate_trace)+(cap,))
    except (AttributeError,ValueError,OSError,IndexError,TypeError,KeyError,OverflowError,MemoryError):
        return packet
