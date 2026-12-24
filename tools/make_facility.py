"""Generates the building around the reactor: models/facility.obj (light is baked into vertex colours),
models/facility_fx.obj, and the collision table that is pasted into the Starfall script."""
import numpy as np, math, os, sys
from make_models import M, I3, TAU, rotz, roty, rotx, LIFT, OUT, catmull
m=M(True); fx=M(); SOL=[]; COL=[]; rng=np.random.RandomState(5)
def solid(a,b,vis=True,col=True):
    a,b=np.minimum(a,b),np.maximum(a,b)
    if vis: SOL.append((np.array(a,float),np.array(b,float)))
    if col: COL.append([int(round(v)) for v in (*a,*b)])
QUADS=[]                                                                       # deferred so hidden faces can be culled
def tbox(g,a,b,step=44,tile=128,skip=()):
    """tessellated axis aligned box, planar world UVs"""
    a,b=np.array(a,float),np.array(b,float); a,b=np.minimum(a,b),np.maximum(a,b)
    for ax in range(3):
        u,v=[(1,2),(2,0),(0,1)][ax]
        for sgn in(-1,1):
            if (ax,sgn) in skip: continue
            nu,nv=max(1,math.ceil((b[u]-a[u])/step)),max(1,math.ceil((b[v]-a[v])/step))
            for i in range(nu):
                for j in range(nv):
                    c=[]
                    for di,dj in((0,0),(1,0),(1,1),(0,1)):
                        p=np.zeros(3); p[ax]=b[ax] if sgn>0 else a[ax]; p[u]=a[u]+(b[u]-a[u])*(i+di)/nu; p[v]=a[v]+(b[v]-a[v])*(j+dj)/nv; c.append(p)
                    if sgn<0: c=c[::-1]
                    uv=[((q[1] if ax==0 else q[0])/tile,(q[2] if ax!=2 else q[1])/tile) for q in c]
                    n=np.zeros(3); n[ax]=sgn; QUADS.append((g,c,uv,n))
def flush():
    A=np.array([s[0] for s in SOL]); B=np.array([s[1] for s in SOL]); k=0
    for g,c,uv,n in QUADS:
        mid=sum(c)/4; pts=[mid+(q-mid)*.98+n*.4 for q in c]                    # only when one solid hides the whole quad
        if np.logical_and.reduce([((p>A+.01)&(p<B-.01)).all(1) for p in pts]).any(): k+=1; continue
        m.quad(g,*c,*uv)
    print("culled",k,"of",len(QUADS))
def wall(axis,at,a,b,z0,z1,holes=(),t=6,g="wall"):
    """wall centred on `at`, running a..b along the other axis. holes: (lo,hi,zlo,zhi)"""
    def box(p,q,u,v):
        lo,hi=((at-t,p,u),(at+t,q,v)) if axis=="x" else ((p,at-t,u),(q,at+t,v))
        solid(lo,hi); tbox(g,lo,hi)
    pos=a
    for lo,hi,zl,zh in sorted(holes):
        if lo>pos: box(pos,lo,z0,z1)
        if zl>z0: box(lo,hi,z0,zl)
        if zh<z1: box(lo,hi,zh,z1)
        pos=hi
    if pos<b: box(pos,b,z0,z1)
H,LOW=420,170; DH=108
DOORS=[("x",245,160,32),("x",245,300,32),("x",245,-300,32),("x",560,0,32),("x",560,-300,32),("y",200,730,32),("y",-200,730,32),("x",906,0,48)]
def dh(i): ax,at,c,w=DOORS[i]; return (c-w,c+w,0,DH)
# ---- shell
wall("x",-406,-412,412,0,H); wall("y",406,-400,251,0,H); wall("y",-406,-400,251,0,H)
wall("x",245,-400,400,0,H,[(-190,112,34,158),dh(0),dh(1),dh(2)])
wall("y",406,251,912,0,LOW); wall("y",-406,251,912,0,LOW); wall("x",906,-400,400,0,LOW,[dh(7)])
wall("y",200,251,900,0,LOW,[dh(5)]); wall("y",-200,251,900,0,LOW,[dh(6)])
wall("x",560,-194,194,0,LOW,[dh(3)]); wall("x",560,-400,-206,0,LOW,[dh(4)])
for a,b in(((239,-412,LOW),(912,412,LOW+12)),((-412,-412,H),(251,412,H+12))): solid(a,b); tbox("wall",a,b,60)
tbox("floor",(-400,-400,-6),(900,400,1.2),34,96,skip=((2,-1),(0,-1),(0,1),(1,-1),(1,1)))
# window
for y in(-114,-39,36): tbox("dark",(241,y-2,34),(249,y+2,158)); 
tbox("hazard",(238,-190,31),(252,112,34),tile=32); solid((244,-190,34),(246,112,158),vis=False)
fx.quad("glass",(245,-190,34),(245,112,34),(245,112,158),(245,-190,158),(0,0),(3,0),(3,1),(0,1))
# door frames
for i,(ax,at,c,w) in enumerate(DOORS):
    for s in(-1,1):
        lo,hi=c+s*w,c+s*(w+7)
        lo,hi=min(lo,hi),max(lo,hi); t=9
        tbox("hull",(at-t,lo,0) if ax=="x" else (lo,at-t,0),(at+t,hi,DH+8) if ax=="x" else (hi,at+t,DH+8))
        k=c+s*(w+3.5)
        for f in(-1,1): tbox("lamp",(at+f*t-.6,k-1,20) if ax=="x" else (k-1,at+f*t-.6,20),(at+f*t+.6,k+1,DH-10) if ax=="x" else (k+1,at+f*t+.6,DH-10),200)
    tbox("hull",(at-9,c-w,DH) if ax=="x" else (c-w,at-9,DH),(at+9,c+w,DH+8) if ax=="x" else (c+w,at+9,DH+8))
    tbox("hazard",(at-9,c-w,.2) if ax=="x" else (c-w,at-9,.2),(at+9,c+w,1.8) if ax=="x" else (c+w,at+9,1.8),tile=32)
# ---- lights: ceiling fixtures
LIGHTS=[((0,0,160),(1.0,.58,.28),52000)]
def lamp(x,y,z,l=60,w=10,ax=0,I=9000,c=(.86,.95,1.05)):
    d=(l/2,w/2) if ax==0 else (w/2,l/2)
    tbox("hull",(x-d[0]-3,y-d[1]-3,z-4),(x+d[0]+3,y+d[1]+3,z)); tbox("lamp",(x-d[0],y-d[1],z-5),(x+d[0],y+d[1],z-3.6),200); LIGHTS.append(((x,y,z-14),c,I))
for x in(330,470):
    for y in(-110,110): lamp(x,y,LOW,80)
for x in(630,830):
    for y in(-110,110): lamp(x,y,LOW,80)
lamp(730,0,LOW,90,90,I=12000)
for x in(330,480,630,800): lamp(x,300,LOW,90,c=(1.05,.95,.8))
for x in(330,480): lamp(x,-300,LOW,80,c=(.7,1.,1.15))
for x in(640,820): lamp(x,-300,LOW,90,c=(.9,1.05,1.))
for x in(-280,0,170):
    for y in(-330,330): lamp(x,y,H,110,16,I=42000)
for y in(-340,340): LIGHTS.append(((-260,y,150),(1.,.75,.5),7000))              # under the catwalk
LIGHTS+=[((950,0,140),(.9,.95,1),14000)]
# ---- reactor hall
for y in(-398,398):
    for x in range(-340,240,116):
        s=-1 if y>0 else 1; tbox("hull",(x-8,y,0),(x+8,y+s*12,H)); tbox("lamp",(x-1,y+s*12,210),(x+1,y+s*12.8,390),200)
for y in range(-330,331,110): tbox("hull",(-400,y-8,0),(-388,y+8,H)); 
for y in(-275,-165,165,275): tbox("lamp",(-399,y-1,220),(-398,y+1,390),200)
for z in(196,404): 
    for y in(-399,399): tbox("dark",(-400,y-3,z),(239,y+3,z+10),80)
for x in(-200,0,150): tbox("hull",(x-9,-400,H-26),(x+9,400,H-4)); 
for y in(-60,60): tbox("dark",(-400,y-5,H-34),(239,y+5,H-26),80)                 # crane rails
tbox("hazard",(-60,-74,H-52),(60,74,H-36),tile=48); m.cyl("dark",(0,0,H-62),16,22,16); m.tube("dark",[(0,0,H-70),(0,0,338)],2.2,8)
m.lathe("hazard",[(222,1.5),(212,1.5)],64,tile=48)
# catwalk + stairs
Z=176
for a,b in(((-340,340,Z-6),(-120,400,Z)),((-340,-400,Z-6),(-120,-340,Z)),((-400,-400,Z-6),(-340,400,Z))): solid(a,b); tbox("dark",a,b,44,64)
def rail(p,q,z0=Z,z1=Z,ramp=False):
    p,q=np.array([*p,z0],float),np.array([*q,z1],float); n=max(1,round(np.linalg.norm(q-p)/44))
    for i in range(n+1): c=p+(q-p)*i/n; m.box("hull",c+[0,0,20],(3,3,40))
    for h in(20,40): m.tube("hazard" if h==40 else "dark",[p+(q-p)*i/n+[0,0,h] for i in range(n+1)],1.6,6)
for s in(-1,1):
    rail((-340,s*341),(-120,s*341)); COL.append([-340,min(s*339,s*343),Z,-120,max(s*339,s*343),Z+42])
    n=22                                                                        # stairs, x 180 -> -120
    for i in range(n):
        x1=180-300*i/n; x0=180-300*(i+1)/n; z=Z*(i+1)/n; tbox("dark",(x0,min(s*344,s*396),z-4),(x1,max(s*344,s*396),z),60,64)
    m.tube("hull",[(180,s*343,2),(-120,s*343,Z-4)],4,6); m.tube("hull",[(180,s*397,2),(-120,s*397,Z-4)],4,6); rail((180,s*343),(-120,s*343),0,Z)
rail((-341,-339),(-341,339)); COL.append([-343,-339,Z,-339,339,Z+42])
for s in(-1,1):
    for x in(-330,-230,-130): tbox("hull",(x-5,s*346-5,0),(x+5,s*346+5,Z-6)); SOL.append((np.array([x-5,s*346-5,0.]),np.array([x+5,s*346+5,Z-6.])))
for y in(-200,0,200): tbox("hull",(-351,y-5,0),(-341,y+5,Z-6))
def cabinet(x,y,z,yaw):
    """service cabinet, screen plane at (x,y,z+59) facing yaw"""
    R=rotz(math.radians(yaw)); T=np.array([x,y,z]); P=lambda *q:T+R@np.array(q,float)
    m.box("hull",P(-9,0,36),(16,32,72),R,2); m.box("dark",P(-1.4,0,59),(2,25,26),R,.8); m.box("dark",P(-10,0,4),(22,38,8),R,1); m.box("hazard",P(-1,0,75),(1.4,28,3),R,tile=16)
    m.box("dark",P(-.6,0,40),(3,18,5),R,.6)
    for k in(-6,-2,2,6): m.box("lamp",P(1,k,40),(.5,2,2),R)
    c=P(-9,0,36); SOL.append((c-[14,14,36],c+[14,14,36])); COL.append([int(v) for v in(*(c-[13,13,36]),*(c+[13,13,36]))])
cabinet(-378,0,Z,0)                                                             # breaker, on the catwalk
def pipe(g,pts,r,n=5): m.tube(g,catmull(pts,n),r,10)
for k in range(5): pipe("dark",[(-392,14+k*7,Z+60),(-392,14+k*7,Z+130),(-392,30+k*12,Z+200),(-392,30+k*12,H-30)],2.4)
for k in range(6): 
    y=-150+k*60; tbox("hull",(-399,y-22,20),(-380,y+22,120)); tbox("dark",(-381,y-17,30),(-378,y+17,110)); tbox("lamp",(-378,y-12,96),(-377.4,y+12,99),200); solid((-399,y-22,20),(-380,y+22,120),col=False)
# ---- control room dressing
for y in(-190,190):
    s=-1 if y>0 else 1
    for x in(420,460,500):
        tbox("hull",(x-18,y,0),(x+18,y+s*20,92)); tbox("dark",(x-15,y+s*20,8),(x+15,y+s*21,86)); 
        for z in range(18,82,9): tbox("lamp",(x-11+rng.randint(0,6),y+s*21,z),(x-4+rng.randint(6,12),y+s*21.5,z+1.6),200)
    solid((402,y,0),(518,y+s*20,92),True)
for y in(-196,196): tbox("hazard",(251,y-2,120),(554,y+2,124),tile=48)
for x in(300,400,500): tbox("dark",(x-4,-194,LOW-10),(x+4,194,LOW),80)
# ---- hub
m.lathe("hull",[(34,0),(34,6),(26,12),(26,26),(30,32),(30,36),(24,36)],24); 
for g in("hull",): 
    pass
hub=M(); hub.lathe("hull",[(34,0),(34,6),(26,12),(26,26),(30,32),(30,36),(23,36)],32); hub.lathe("dark",[(23,36),(0,35)],32); hub.lathe("lamp",[(30.3,32.5),(30.3,35.5)],32)
m.g["hull"]=[t for t in m.g["hull"] if not (abs(t[0][:,:2]).max()<=34.01 and t[0][:,2].max()<=36.01)]   # drop the origin copy
m.add(hub,I3,(730,0,1)); COL.append([704,-26,0,756,26,37]); SOL.append((np.array([706,-24,0.]),np.array([754,24,36.])))
for x in(590,870):
    for y in(-180,180): m.prism("hull",[(-12,-12),(12,-12),(12,12),(-12,12)],0,LOW,I3,(x,y,0),0) if 0 else tbox("hull",(x-11,y-11,0),(x+11,y+11,LOW))
def bench(x,y,yaw):
    R=rotz(math.radians(yaw)); T=np.array([x,y,0.]); m.box("hull",T+[0,0,17],(26,90,6),R,1.5)
    for k in(-34,34): m.box("dark",T+R@np.array([0,k,8.]),(20,6,14),R)
    e=np.abs(R@np.array([13.,45,0])); COL.append([int(v) for v in(*(T-e),*(T+e+[0,0,20]))]); SOL.append((T-e+[0,0,14],T+e+[0,0,20]))
bench(640,176,90); bench(820,176,90); bench(640,-176,90); bench(820,-176,90)
m.box("dark",(568,115,98),(3,158,84),I3,1)                                       # big board frame
for x in(566.6,):
    for y in(-150,-90): tbox("hull",(x,y-24,40),(x+5,y+24,130)); tbox("lamp",(x+5,y-20,125),(x+5.6,y+20,127),200); tbox("dark",(x+5,y-20,46),(x+6,y+20,120))
# ---- turbine hall
T=M(); T.lathe("hull",[(0,-4),(20,0),(30,8),(48,14),(48,70),(44,74)],28); T.lathe("hull",[(44,150),(50,154),(50,190),(40,214),(40,226)],28); T.lathe("dark",[(40,226),(46,230),(46,320),(40,326),(0,326)],24)
for z in(20,42,64): T.lathe("dark",[(48,z-3),(51,z-3),(51,z+3),(48,z+3)],28)
for z in range(238,320,10): T.lathe("hull",[(46,z-2),(48.5,z-2),(48.5,z+2),(46,z+2)],24)
R=np.array([[0,0,1.],[1,0,0],[0,1,0]]); m.add(T,R,(360,336,62))
for x in(395,530,620): tbox("hull",(x-14,300,0),(x+14,372,24)); 
for x in(440,510): m.box("hull",(x,336,20),(8,70,40),I3,1)
solid((356,288,0),(690,386,112)); SOL.pop()                                      # collision only
SOL.append((np.array([370,300,24.]),np.array([680,372,100.])))
for k in range(3): pipe("dark",[(600+k*26,372,70),(600+k*26,390,86),(600+k*26,394,130),(600+k*26,394,168)],5)
pipe("copper",[(352,336,62),(300,336,62),(275,350,70),(262,380,110),(258,392,168)],11,7)
cabinet(800,384,0,-90)
for k in range(3): tbox("hull",(840+k*20-9,360,0),(840+k*20+7,398,100)); tbox("lamp",(840+k*20-6,359.4,84),(840+k*20+4,360,88),200)
solid((830,360,0),(888,398,100))
for s in(214,): tbox("hazard",(290,278,1.3),(700,282,1.9),tile=48)
# ---- cryo plant
for k in range(3):
    x=300+k*52; t=M(); t.lathe("hull",[(21,0),(21,8),(17,14),(17,96),(21,102),(16,116),(0,122)],24); t.lathe("dark",[(17.4,40),(19.5,40),(19.5,48),(17.4,48)],24); t.lathe("lamp",[(17.3,56),(17.3,80)],24)
    m.add(t,I3,(x,-368,0)); pipe("copper",[(x,-368,118),(x,-368,140),(x+10,-385,150),(x+20,-396,152)],4)
solid((278,-392,0),(426,-346,122))
for k in range(4): pipe("dark",[(251,-222-k*9,30+k*12),(330,-222-k*3,30+k*12),(440,-222-k*3,30+k*12),(540,-222-k*3,30+k*12),(554,-222,30+k*12)],3.6)
solid((251,-248,0),(554,-206,76),False)
cabinet(490,-384,0,90)
for x in(300,400,500): t=M(); t.lathe("hazard",[(9,0),(9,3),(7,3)],16,tile=16); m.add(t,R@np.diag([1,1,1]) if 0 else rotx(-math.pi/2),(x,-233,48)) if 0 else m.box("dark",(x,-234,48),(16,14,16),I3,2)
# ---- lab
for k in range(3):
    x=640+k*70; t=M(); t.lathe("hull",[(24,0),(24,10),(20,14),(20,20)],20); t.lathe("lamp",[(20,20),(0,20.1)],20); t.lathe("hull",[(20,96),(24,100),(24,112),(0,116)],20); t.lathe("lamp",[(0,95.9),(20,96)][::1],20); m.add(t,I3,(x,-368,0))
    g=M(); g.lathe("glass",[(18,20),(18,96)],20,tile=64); fx.add(g,I3,(x,-368,0)); pipe("dark",[(x,-368,114),(x,-368,140),(x,-390,150),(x,-398,150)],4)
solid((614,-394,0),(806,-344,116),False)
tbox("hull",(586,-290 + 40,0),(676,-212,34)); tbox("dark",(584,-252,34),(678,-210,38)); solid((584,-252,0),(678,-210,38))
for k in range(3): m.box("dark",(604+k*28,-226,50),(20,3,16),I3,.5); m.box("lamp",(604+k*28,-227.8,50),(17,.4,13)); m.cyl("hull",(604+k*28,-222,41),3,6,8)
cabinet(886,-300,0,180)
for x,y,z in((850,-380,0),(884,-382,0),(866,-380,32),(850,-232,0)): tbox("hull",(x-15,y-15,z),(x+15,y+15,z+30)); tbox("hazard",(x-15.4,y-15.4,z+12),(x+15.4,y+15.4,z+17),tile=32); solid((x-15,y-15,z),(x+15,y+15,z+30))
# ---- outside
for y in(-60,60): tbox("hull",(912,y-6,0),(980,y+6,130)); solid((912,y-6,0),(980,y+6,130))
solid((908,-70,130),(986,70,140)); tbox("hull",(908,-70,130),(986,70,140)); tbox("hazard",(985,-70,131),(987,70,139),tile=32); tbox("lamp",(930,-40,129),(970,40,130),200)
for k in range(3):
    t=M(); t.lathe("hull",[(40,0),(36,20),(30,60),(33,86),(29,86),(26,60),(20,20)],24); t.lathe("dark",[(24,22),(0,22)],24); m.add(t,I3,(420+k*100,300,LOW+12))
for x,y in((600,-250),(700,-250),(800,120),(400,-100)): tbox("hull",(x-28,y-20,LOW+12),(x+28,y+20,LOW+40)); tbox("dark",(x-22,y-20.6,LOW+17),(x+22,y+20.6,LOW+35))
for y in(-300,300): m.tube("dark",[(-300,y,H+12),(-300,y,H+130)],3,8); m.box("lamp",(-300,y,H+132),(6,6,6))
for x in range(-340,900,116):
    for y,s in((-412,-1),(412,1)): tbox("hull",(x-9,y,0),(x+9,y+s*8,H if x<239 else LOW))
for y in range(-360,361,120): tbox("hull",(-420,y-9,0),(-412,y+9,H))
flush(); m.g['lamp']=[(p,uv*.002) for p,uv in m.g['lamp']]                        # flat, even light panels
# ---- moving / glowing pieces
D=fx
def leaf(g,w):                                                                   # door leaf: y 0..w, centre plane x=0
    a,b=np.array([-3,0,1.5]),np.array([3,w,DH])
    for s in(-1,1):
        c=[(s*3,0,1.5),(s*3,w,1.5),(s*3,w,DH),(s*3,0,DH)]; uv=[(0,0),(1,0),(1,1),(0,1)]
        if s<0: c,uv=c[::-1],uv[::-1]
        D.quad(g,*c,*uv)
    D.quad(g,(-3,0,1.5),(3,0,1.5),(3,0,DH),(-3,0,DH),(0,0),(.04,0),(.04,1),(0,1))
leaf("door",32); leaf("gate",48)
r=M(); 
for ring in range(4):
    z=78+ring*18; r.lathe("rotor",[(14,z-7),(16,z-3),(16,z+3),(14,z+7)],16)
    for i in range(14):
        a=TAU*i/14+ring*.2; r.box("rotor",rotz(a)@np.array([28,0,z]),(28,7,1.4),rotz(a)@rotx(.6))
r.lathe("rotor",[(9,60),(9,160)],16); D.add(r,R,(0,0,0))
def scr(g,C,yaw,w,h,px,size=1024):
    x,y,W,Hh=px; u0,u1,v1,v0=x/1024,(x+W)/1024,1-y/1024,1-(y+Hh)/1024; Rm=rotz(math.radians(yaw)); P=lambda a,b:np.array(C,float)+Rm@np.array([0,a*w/2,b*h/2]); D.quad(g,P(-1,-1),P(1,-1),P(1,1),P(-1,1),(u0,v0),(u1,v0),(u1,v1),(u0,v1))
scr("board",(570,115,98),0,150,75,(0,0,1024,512))
for i,(p,yaw) in enumerate((((800,384.4,59),-90),((-377.6,0,Z+59),0),((490,-383.6,59),90),((885.6,-300,59),180))): scr("board",p,yaw,21,22.3,(i*128,512,128,136))
scr("board",(460,393.5,120),-90,110,55,(0,768,512,256)); scr("board",(893.5,-262,110),180,90,45,(512,768,512,256))
tbox_=None
# signs: (index of text, position, yaw)
SG=[(0,(236,160),180),(1,(254,160),0),(0,(236,300),180),(2,(236,300),180)]
S=[(1,235.5,160,180),(0,254.5,160,0),(2,235.5,300,180),(0,254.5,300,0),(3,235.5,-300,180),(0,254.5,-300,0),(4,550.5,0,180),(1,569.5,0,0),(5,550.5,-300,180),(3,569.5,-300,0),(4,730,190.5+19,90),(2,730,190.5,-90),(4,730,-209.5,-90),(5,730,-190.5,90),(6,896.5,0,180)]
for t,x,y,yaw in S: scr("board",(x,y,DH+19),yaw,68,17,((t%4)*256,664 if t<4 else 728,256,64 if t<4 else 40))
scr("board",(987.4,0,135+18),0,140,24,(768,512,256,44)); m.box("dark",(985.5,0,153),(3,146,28),I3,.6)
D.save("facility_fx.obj")
# ---- light bake
A=np.array([s[0] for s in SOL]); B=np.array([s[1] for s in SOL]); 
def blocked(o,d,tmax):
    """any box between o and o+d*tmax. o,d: (n,3)"""
    inv=1/np.where(abs(d)<1e-6,1e-6,d); hit=np.zeros(len(o),bool)
    for a,b in zip(A,B):
        t0,t1=(a-o)*inv,(b-o)*inv; lo=np.minimum(t0,t1).max(1); hi=np.maximum(t0,t1).min(1); hit|=(lo>.3)&(hi>lo)&(lo<tmax-1)
    return hit
hs=rng.randn(20,3); hs/=np.linalg.norm(hs,axis=1)[:,None]
def bake(g,P,N):
    if g=="lamp": return np.ones_like(P)
    key=np.round(np.hstack([P*4,N*8])).astype(int); _,ix,inv=np.unique(key,axis=0,return_index=True,return_inverse=True); inv=inv.ravel(); p,n=P[ix],N[ix]
    o=p+n*1.2; ao=np.zeros(len(p))
    for h in hs: d=h[None]+n*1.05; d/=np.linalg.norm(d,axis=1)[:,None]; ao+=~blocked(o,d,np.full(len(p),70.))
    ao=np.maximum(ao/len(hs),.22)**.9; inside=(p[:,0]>-405)&(p[:,0]<905)&(abs(p[:,1])<405)&(p[:,2]<np.where(p[:,0]<245,H,LOW))
    c=np.where(inside[:,None],np.array([[.10,.12,.155]]),np.array([[.42,.46,.52]])*(.55+.45*np.clip(n[:,2:]+.5+n[:,1:2]*-.3,0,1)))*ao[:,None]
    for q,col,I in LIGHTS:
        d=np.array(q)-o; r=np.linalg.norm(d,axis=1); d/=r[:,None]; k=np.clip((d*n).sum(1)*.85+.15,0,1)*I/(r*r+1800); w=np.where(k>.012)[0]
        if len(w): k[w]*=~blocked(o[w],d[w],r[w])
        c+=k[:,None]*np.array(col)*(k>.012)[:,None]*.44
    c=1-np.exp(-c*2.5); return np.round(c[inv],2)
m.save("facility.obj",bake)
if "-c" in sys.argv:
    print(len(COL),"collision boxes"); open("/tmp/col.lua","w").write(",\n    ".join(", ".join("{%s}"%",".join(map(str,c)) for c in COL[i:i+5]) for i in range(0,len(COL),5)))
