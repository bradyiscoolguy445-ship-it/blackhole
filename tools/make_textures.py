"""Generates every texture (1024x1024, Starfall's native URL-texture size)."""
import numpy as np, os, cv2
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","textures"); N=1024
rng=np.random.RandomState(7); Y,X=np.mgrid[0:N,0:N].astype(np.float32); x=X/N; y=Y/N
def noise(beta=1.6,seed=0,sx=1,sy=1,lo=1):
    """tileable spectral noise 0..1"""
    r=np.random.RandomState(seed); f=np.fft.rfft2(r.randn(N,N)); fy=np.fft.fftfreq(N)[:,None]*N*sy; fx=np.fft.rfftfreq(N)[None]*N*sx
    k=np.sqrt(fx*fx+fy*fy); k[0,0]=1e9; k=np.maximum(k,lo); n=np.fft.irfft2(f/k**beta,s=(N,N)); n=(n-n.mean())/n.std(); return np.clip(n*.2+.5,0,1).astype(np.float32)
def blur(a,s): return cv2.GaussianBlur(np.pad(a,((64,64),(64,64)),mode='wrap'),(0,0),s)[64:-64,64:-64]
def lerp(a,b,t): return a+(b-a)*t
def col(*c): return np.array(c,np.float32)/255
def save(n,a,q=False):
    a=np.clip(a,0,1); a=(a*255+.5).astype(np.uint8)
    if a.ndim==2: a=np.repeat(a[...,None],3,2)
    n=n if "normal" in n else n.replace(".png",".jpg")
    cv2.imwrite(os.path.join(OUT,n),a[...,::-1],[cv2.IMWRITE_PNG_COMPRESSION,9] if n.endswith("png") else [cv2.IMWRITE_JPEG_QUALITY,88]); print(n,os.path.getsize(os.path.join(OUT,n))//1024,"KB")
def normal(h,s):
    gx=(np.roll(h,-1,1)-np.roll(h,1,1))*s; gy=(np.roll(h,-1,0)-np.roll(h,1,0))*s
    n=np.dstack([-gx,-gy,np.ones_like(h)]); n/=np.linalg.norm(n,axis=2,keepdims=True); return n*.5+.5
def tint(v,c0,c1): return c0[None,None]*(1-v[...,None])+c1[None,None]*v[...,None]

# ---- hull plating -------------------------------------------------------------
h=np.ones((N,N),np.float32); tone=np.zeros((N,N),np.float32); rects=[]
def split(a,b,w,hh,d):
    if d==0 or (d<3 and rng.rand()<.25) or min(w,hh)<150: rects.append((a,b,w,hh)); return
    if w>hh*(.8+.4*rng.rand()): c=int(w*rng.choice([.375,.5,.625])); split(a,b,c,hh,d-1); split(a+c,b,w-c,hh,d-1)
    else: c=int(hh*rng.choice([.375,.5,.625])); split(a,b,w,c,d-1); split(a,b+c,w,hh-c,d-1)
split(0,0,N,N,4); lab=np.zeros((N,N,3),np.float32)
for a,b,w,hh in rects:
    s=np.s_[b:b+hh,a:a+w]; dx=np.minimum(X[s]-a,a+w-1-X[s]); dy=np.minimum(Y[s]-b,b+hh-1-Y[s]); d=np.minimum(dx,dy); d=np.minimum(d,(dx+dy)*.5-6)
    h[s]=np.clip((d-3)/5,0,1); tone[s]=rng.uniform(-.5,.5)
    if min(w,hh)>=180 and rng.rand()<.55:                                       # inset plate or vent
        d2=d-34
        if rng.rand()<.5: h[s]-=.45*np.clip(d2/4,0,1); tone[s]-=.35*(d2>2)
        else:
            sl=(np.sin((Y[s]-b)*2*np.pi/24)>0)*np.clip(d2/3,0,1); h[s]-=.6*blur(np.pad(sl,((0,N-hh),(0,N-w))),1.2)[:hh,:w]; tone[s]-=.9*sl
    for px in(a+20,a+w-21):
        for py in(b+20,b+hh-21):
            r=np.hypot(X-px,Y-py); h+=.35*np.clip((9-r)/2,0,1)*(r<10); h-=.5*((abs(X-px+.4*(Y-py))<1.4)&(r<6)); tone-=.25*((r>9)&(r<11.5))
gr=noise(1.3,1); fine=noise(.45,2); brushed=noise(.7,3,sx=.06,sy=1); wear=np.clip((noise(1.25,4)-.52)*5,0,1)
edge=np.clip(1-h,0,1); near=np.clip(blur(edge,5)*2.2,0,1); chip=np.clip(near*wear*2.2-.35,0,1)
ao=1-.62*np.clip(blur(edge,2.5)*1.3,0,1)
v=.33+.045*tone+(gr-.5)*.16+(fine-.5)*.07+(brushed-.5)*.06
rgb=tint(np.clip(v,0,1),col(18,24,32),col(168,182,198))
streak=np.clip((noise(1.1,5,sx=1.5,sy=.12)-.55)*3,0,1); rgb*=1-.33*streak[...,None]*(1-gr[...,None]*.5)
rgb=lerp(rgb,tint(.4+.6*fine,col(105,108,112),col(196,200,206)),(chip*.75)[...,None]); rgb*=ao[...,None]
save("hull.png",rgb*1.12)
save("hull_normal.png",normal(blur(h,1.0)*1.0+(fine-.5)*.05-chip*.12,2.6))
# ---- dark deck / machinery ----------------------------------------------------
g=N/16; dx=(X%g)/g; dy=(Y%g)/g; row=((Y//g)%2); dxx=((X+row*g/2)%g)/g
def pill(ang):
    u=(dxx-.5); w=(dy-.5); c,s=np.cos(ang),np.sin(ang); return np.clip(1.15-np.hypot((u*c+w*s)/.36,(-u*s+w*c)/.12),0,1)
alt=(((X+row*g/2)//g+row)%2)>0; tread=np.where(alt,pill(.8),pill(-.8)); tread=np.clip(tread*3,0,1)
sm=np.zeros((N,N),np.float32)
for k in range(4): sm=np.maximum(sm,np.clip(1-abs((X-k*256+128)%N-128-0)/3.5,0,1)); 
v=.17+(gr-.5)*.12+(fine-.5)*.06+blur(tread,1)*.12; hi=np.clip(blur(tread,1)-np.roll(blur(tread,1),2,0),0,1)
rgb=tint(np.clip(v+hi*.35,0,1),col(10,12,15),col(150,158,168)); rgb*=(1-.4*np.clip(blur(tread,4)-tread,0,1))[...,None]
rgb=lerp(rgb,rgb*col(150,112,80)*1.5,(np.clip((noise(1.5,8)-.6)*3,0,1)*.6)[...,None]); save("dark.png",rgb*1.15)
# ---- copper winding (v = along the tube, u = around) -------------------------
p=(Y/N*32)%1; w=np.sqrt(np.clip(1-(2*p-1)**2,0,1)); j=noise(1,11)
hl=np.clip(1-abs(((x*2)%1)-.35)*3,0,1); v=w*(.35+.4*j)+hl*w**4*.35
rgb=tint(np.clip(v,0,1),col(38,12,4),col(255,170,104)); save("copper.png",rgb)
# ---- hazard stripe -----------------------------------------------------------
s=((x*4+y*4)%1); m=np.clip((abs(s-.5)-.25)*60,-.5,.5)+.5; wr=np.clip((noise(1.2,12)-.56)*7,0,1)
rgb=tint(m,col(16,16,17),col(240,172,14)); rgb=lerp(rgb,tint(fine,col(60,62,66),col(120,122,126)),wr[...,None]*.8); save("hazard.png",rgb*(.8+.35*gr[...,None]))
# ---- rock --------------------------------------------------------------------
c=noise(1.5,13); cr=np.clip(1-abs(noise(1.35,14)-.5)*24,0,1)
rgb=tint(c,col(30,24,22),col(140,118,104)); rgb=rgb*(1-.6*cr[...,None])+cr[...,None]**2*col(255,96,18)*.95; save("rock.png",rgb)
# ---- accretion disk: u around (tiles), v 0 inner(bottom) 1 outer(top) --------
r=1-y                                                                          # image top = v 1
def swirl(seed,sh,b=1.25,a=.10):
    n=noise(b,seed,sx=1,sy=a); xs=((x+sh*(r**1.0))*N)%N
    return cv2.remap(np.pad(n,((0,0),(0,8)),mode='wrap'),xs.astype(np.float32),Y,cv2.INTER_LINEAR)
n1,n2,n3=swirl(21,.9,1.15,.10),swirl(22,.6,.9,.07),swirl(23,1.4,1.4,.25)
f=np.clip((n1*.55+n2*.3+n3*.35-.36)*2.3,0,1)
prof=np.clip(r/.05,0,1)*np.exp(-r*2.7)*1.35+np.exp(-((r-.06)/.035)**2)*.9
rg=.62+.38*np.sin(r*70+np.sin(r*23)*2); I=prof*(.22+1.15*f**1.4)*rg*np.clip((1-r)/.22,0,1)**1.3
t=np.clip(I,0,1.7)
rgb=np.dstack([np.clip(t*1.75,0,1),np.clip(t*1.02-.05,0,1)**1.15,np.clip(t*.85-.28,0,1)**1.2]); save("accretion.png",rgb)
# ---- lensed halo, camera facing. horizon radius = .30 of half size -----------
cx=x*2-1; cy=1-y*2; R=np.hypot(cx,cy); A=np.arctan2(cy,cx); H=.30
def polar(seed,k,b=1.1,a=.08):
    n=noise(b,seed,sx=1,sy=a); return cv2.remap(np.pad(n,((0,8),(0,8)),mode='wrap'),((A/(2*np.pi)+.5)*N*1.0).astype(np.float32),np.clip(R*N*k,0,N-1).astype(np.float32),cv2.INTER_LINEAR)
ring=np.exp(-((R-H*1.07)/.012)**2)*1.5+np.exp(-((R-H*1.10)/.035)**2)*.55
q=(R-H*1.16)/(.27); lens=np.where(q>0,np.exp(-q*1.5)*np.clip(q/.05,0,1)*np.clip((1-q)/.55,0,1),0)*(.45+.55*np.abs(np.sin(A))**.7)
lens*=.35+1.1*np.clip((polar(31,.9)*.7+polar(32,1.0,.8,.05)*.5-.35)*2.2,0,1)
glow=np.exp(-np.clip(R-H,0,9)*5.2)*.30*np.clip((1-R)/.35,0,1)
dop=1+.38*np.clip(-cx/.5,-1,1)*np.exp(-R)                                        # doppler: brighter approaching side
t=(ring+lens*1.05+glow)*dop*(R>H*.985)
rgb=np.dstack([np.clip(t*1.6,0,1),np.clip(t*.98-.03,0,1)**1.12,np.clip(t*.8-.18,0,1)**1.15])*np.clip((.98-R)/.1,0,1)[...,None]; save("halo.png",rgb)
# ---- white hot energy, tileable both ways (tinted by material colour) ---------
e=np.clip(1-abs(noise(1.45,41,sx=1.0,sy=.35)-.5)*7,0,1); e2=np.clip(1-abs(noise(1.3,42,sx=1.4,sy=.5)-.5)*10,0,1)
save("energy.png",np.clip(.5+.22*noise(1.4,43)+.35*e+.25*e2,0,1))
# ---- jet blade: u across, v bottom->top --------------------------------------
u=abs(x*2-1); z=1-y; wv=noise(1.3,51,sx=.7,sy=.3); w=.16+.55*z; core_=np.exp(-(u/(w*.28))**2); sheath=np.exp(-(u/w)**2*2.2)*(.3+.9*np.clip((wv-.35)*2.4,0,1))
f=np.clip(z/.03,0,1)*(1-z)**1.5*np.clip((1-u)/.25,0,1); t=(core_*1.0+sheath*.55)*f
save("jet.png",np.dstack([np.clip(t*1.05-.18,0,1),np.clip(t*1.05-.02,0,1),np.clip(t*1.7,0,1)]))
# ---- containment hex field ----------------------------------------------------
nx=8; sx_=x*nx; sy_=y*8*2/np.sqrt(3)*np.sqrt(3)/2                               # 8 cols x 8 rows, tiles
def hexd(px,py):
    b=np.full_like(px,9)
    for oy in(-1,0,1,2):
        ry=np.floor(py)+oy; off=np.where(ry%2==0,0,.5)
        for ox in(-1,0,1,2):
            c=np.floor(px)+ox+off; d=np.maximum(abs(px-c)*1.0,abs(px-c)*.5+abs(py-ry)*.75*1.0); b=np.minimum(b,d)
    return b
d=hexd(sx_,sy_); ln=np.clip((d-.45)/.045,0,1); cell=noise(1.7,61); t=ln**2*.85+np.clip((d-.25)/.25,0,1)**3*.22+.035*cell
save("shield.png",np.dstack([t*.45,t*.85,t*1.0]))
# ---- soft shock ring (quad) ---------------------------------------------------
t=np.exp(-((R-.8)/.05)**2)+.5*np.exp(-np.clip(.8-R,0,1)*6)*(R<.8)+.0; t*=np.clip((1-R)/.08,0,1)*(.6+.6*polar(71,.8,1.0,.2))
save("shock.png",np.dstack([t,t*.72,t*.45]))
# ---- facility wall: clean composite panels, tile = 128 units --------------------
yy=(Y%512); xx=(X%256); dx=np.minimum(xx,255-xx); dy=np.minimum(yy,511-yy); d=np.minimum(np.minimum(dx,dy),(dx+dy)*.5-5)
hh=np.clip((d-2)/3,0,1); idx=(X//256+4*(Y//512)).astype(int); tn=np.random.RandomState(2).uniform(-1,1,16)[idx]
gr=noise(1.4,81); fn=noise(.5,82); st=np.clip((noise(1.1,83,sx=1.4,sy=.1)-.5)*3,0,1)
v=.72+tn*.03+(gr-.5)*.14+(fn-.5)*.05; rgb=tint(np.clip(v,0,1),col(60,66,74),col(226,230,233))
band=((yy>70)&(yy<100)); rgb=np.where((band&(Y<512))[...,None],lerp(rgb,col(214,108,34)[None,None]*(.75+.4*gr[...,None]),.85),rgb)
slot=((yy>380)&(yy<460)&(xx>50)&(xx<206)&(np.sin((yy-380)*2*np.pi/16)>0)&(idx%3==0)); rgb*=np.where(slot,.45,1)[...,None]
for px,py in((18,18),(238,18),(18,494),(238,494)): q=np.hypot(xx-px,yy-py); rgb*=np.where(q<5,.62,1)[...,None]
rgb*=(.35+.65*hh)[...,None]*(1-.25*st[...,None]*(1-fn[...,None]*.5)); save("wall.png",rgb)
# ---- floor: large polished tiles, tile = 96 units ---------------------------------
xx=X%512; yy=Y%512; d=np.minimum(np.minimum(xx,511-xx),np.minimum(yy,511-yy)); hh=np.clip((d-3)/3,0,1); chk=((X//512+Y//512)%2)
v=.42+.06*chk+(gr-.5)*.2+(fn-.5)*.08; rgb=tint(np.clip(v,0,1),col(20,24,30),col(182,192,202)); sc=np.clip(1-abs(noise(1.2,86,sx=.5)-.5)*60,0,1); rgb=rgb*(.4+.6*hh)[...,None]+sc[...,None]*.05
save("floor.png",rgb)
# ---- door leaf: u 0 = inner edge, bottom = image bottom ----------------------------
v=.5+(gr-.5)*.16+(noise(.7,87,sx=.08)-.5)*.1; rgb=tint(np.clip(v,0,1),col(26,34,44),col(170,184,198)); e=np.minimum(np.minimum(X,N-1-X),np.minimum(Y,N-1-Y)); rgb*=(.45+.55*np.clip(e/14,0,1))[...,None]
hz=(((x*3+y*8)%1)<.5); m=(Y>820)&(Y<950)&(e>24); rgb=np.where(m[...,None],np.where(hz[...,None],col(236,166,16),col(20,20,22))*(.7+.5*gr[...,None]),rgb)
ins=(X>90)&(X<940)&(Y>470)&(Y<770); q=np.minimum(np.minimum(X-90,940-X),np.minimum(Y-470,770-Y)); rgb*=np.where(ins,.72+.28*np.clip((q-6)/6,0,1)*0,1)[...,None]
wn=(X>150)&(X<760)&(Y>150)&(Y<360); q=np.minimum(np.minimum(X-150,760-X),np.minimum(Y-150,360-Y)); rgb=np.where(wn[...,None],lerp(col(8,12,18)[None,None],col(70,170,215)[None,None],np.clip(q/90,0,1)[...,None]*.55+.12),rgb)
rgb=np.where((X<16)[...,None],col(90,215,255),rgb); save("door.png",rgb)
