"""Generates every .obj used by the reactor.  python3 make_models.py  -> ../models/*.obj
Units are Source units (inches), Z up. Console side of the reactor is +X."""
import numpy as np, math, os, random
from collections import defaultdict
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","models")
TAU=math.tau; random.seed(9)
def rotz(a): c,s=math.cos(a),math.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
def roty(a): c,s=math.cos(a),math.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def rotx(a): c,s=math.cos(a),math.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
I3=np.eye(3)
LIFT=40   # floor-standing meshes hang from an origin 40 units up, so Source lights them from above the floor
class M:
    """group -> list of (3 positions, 3 uvs)"""
    def __init__(s,lift=False): s.lift=lift; s.g=defaultdict(list); s.crease=defaultdict(lambda:35)
    def tri(s,g,p,uv): s.g[g].append((np.array(p,float),np.array(uv,float)))
    def quad(s,g,a,b,c,d,ua,ub,uc,ud): s.tri(g,(a,b,c),(ua,ub,uc)); s.tri(g,(a,c,d),(ua,uc,ud))
    def add(s,o,R=I3,T=(0,0,0),pre=None):
        for g,ts in o.g.items():
            for p,uv in ts: s.g[(pre or "")+g].append((p@R.T+np.array(T),uv))
        return s
    def lathe(s,g,prof,n=48,phase=0,a0=0,a1=TAU,tile=64.,caps=False,uvmode=None):
        """prof: list of (r,z) bottom->top on the outside (outward facing)"""
        L=[0]
        for (r0,z0),(r1,z1) in zip(prof,prof[1:]): L.append(L[-1]+math.hypot(r1-r0,z1-z0))
        rm=max(r for r,_ in prof); reps=max(1,round(rm*(a1-a0)/tile))
        for i in range(n):
            t0,t1=a0+(a1-a0)*i/n+phase,a0+(a1-a0)*(i+1)/n+phase
            u0,u1=reps*i/n,reps*(i+1)/n
            for j in range(len(prof)-1):
                (r0,z0),(r1,z1)=prof[j],prof[j+1]
                P=lambda r,z,t:(r*math.cos(t),r*math.sin(t),z)
                v0,v1=(L[j]/tile,L[j+1]/tile) if uvmode is None else (L[j]/L[-1],L[j+1]/L[-1])
                a,b,c,d=P(r0,z0,t0),P(r0,z0,t1),P(r1,z1,t1),P(r1,z1,t0)
                if r0>1e-6: s.tri(g,(a,b,c),((u0,v0),(u1,v0),(u1,v1)))
                if r1>1e-6: s.tri(g,(a,c,d),((u0,v0),(u1,v1),(u0,v1)))
        if caps and a1-a0<TAU-1e-6:
            for t,fl in ((a0+phase,False),(a1+phase,True)):
                pts=[(r*math.cos(t),r*math.sin(t),z) for r,z in prof]; uv=[(r/tile,z/tile) for r,z in prof]
                if fl: pts,uv=pts[::-1],uv[::-1]
                for k in range(1,len(pts)-1): s.tri(g,(pts[0],pts[k],pts[k+1]),(uv[0],uv[k],uv[k+1]))
    def prism(s,g,poly,h0,h1,R=I3,T=(0,0,0),bev=0,tile=64.):
        """extrude CCW polygon (x,y) from z=h0 to h1, optional top/bottom bevel"""
        poly=[np.array(p,float) for p in poly]; c=sum(poly)/len(poly); n=len(poly)
        def inset(b):
            out=[]
            for i in range(n):
                a,p,q=poly[i-1],poly[i],poly[(i+1)%n]
                e0=(p-a)/np.linalg.norm(p-a); e1=(q-p)/np.linalg.norm(q-p)
                n0=np.array([-e0[1],e0[0]]); n1=np.array([-e1[1],e1[0]]); m=n0+n1
                out.append(p+m*b/max(.3,1+n0@n1))
            return out
        layers=[(poly,h0),(poly,h1)] if bev==0 else [(inset(bev),h0),(poly,h0+bev),(poly,h1-bev),(inset(bev),h1)]
        W=lambda p,z:R@np.array([p[0],p[1],z])+np.array(T)
        per=[0]
        for i in range(n): per.append(per[-1]+np.linalg.norm(poly[(i+1)%n]-poly[i]))
        for (A,za),(B,zb) in zip(layers,layers[1:]):
            for i in range(n):
                j=(i+1)%n; u0,u1=per[i]/tile,per[i+1]/tile
                s.quad(g,W(A[i],za),W(A[j],za),W(B[j],zb),W(B[i],zb),(u0,za/tile),(u1,za/tile),(u1,zb/tile),(u0,zb/tile))
        for (A,z),up in ((layers[0],0),(layers[-1],1)):
            idx=list(range(n)) if up else list(range(n))[::-1]
            for k in range(1,n-1):
                t=[idx[0],idx[k],idx[k+1]]; s.tri(g,[W(A[i],z) for i in t],[(A[i][0]/tile,A[i][1]/tile) for i in t])
    def box(s,g,c,size,R=I3,bev=0,tile=64.):
        x,y,z=[v/2 for v in size]
        s.prism(g,[(-x,-y),(x,-y),(x,y),(-x,y)],-z,z,R,c,bev,tile)
    def cyl(s,g,c,r,h,n=16,R=I3,bev=0,tile=64.):
        s.prism(g,[(r*math.cos(TAU*i/n),r*math.sin(TAU*i/n)) for i in range(n)],-h/2,h/2,R,c,bev,tile)
    def tube(s,g,path,r,n=12,tile=32.,close=False,cap=True):
        P=[np.array(p,float) for p in path]; m=len(P)
        rr=r if hasattr(r,'__len__') else [r]*m
        up=np.array([0,0,1.]); rings=[]; L=0; Ls=[]
        prev=None
        for i in range(m):
            a=P[i-1] if (i>0 or close) else P[i]; b=P[(i+1)%m] if (i<m-1 or close) else P[i]
            t=(b-a)/np.linalg.norm(b-a)
            if prev is None:
                x=np.cross(up,t); 
                if np.linalg.norm(x)<.1: x=np.cross(np.array([1.,0,0]),t)
            else: x=prev-t*(prev@t)
            x/=np.linalg.norm(x); prev=x; y=np.cross(t,x)
            rings.append([P[i]+rr[i]*(x*math.cos(TAU*k/n)+y*math.sin(TAU*k/n)) for k in range(n)])
            if i: L+=np.linalg.norm(P[i]-P[i-1])
            Ls.append(L)
        ru=max(1,round(max(rr)*TAU/tile))
        for i in range(m-1):
            for k in range(n):
                q=(k+1)%n; u0,u1=ru*k/n,ru*(k+1)/n; v0,v1=Ls[i]/tile,Ls[i+1]/tile
                s.quad(g,rings[i][k],rings[i][q],rings[i+1][q],rings[i+1][k],(u0,v0),(u1,v0),(u1,v1),(u0,v1))
        if cap and not close:
            for ring,rev in ((rings[0],True),(rings[-1],False)):
                o=ring[::-1] if rev else ring
                for k in range(1,n-1): s.tri(g,(o[0],o[k],o[k+1]),((0,0),(.1,0),(.1,.1)))
    def bolts(s,g,r,z,n,size=1.6,h=1.2,phase=0):
        for i in range(n):
            t=TAU*i/n+phase; s.cyl(g,(r*math.cos(t),r*math.sin(t),z+h/2),size,h,6)
    def save(s,fn,bake=None):
        """bake(group, positions, normals) -> rgb: written as 'v x y z r g b'"""
        V,VT,VN={}, {}, {}
        def idx(d,k): 
            if k not in d: d[k]=len(d)+1
            return d[k]
        F=[]; nt=0
        for g,ts in s.g.items():
            P=np.array([t[0] for t in ts]); U=np.array([t[1] for t in ts])
            fn_=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]); A=np.linalg.norm(fn_,axis=1); keep=A>1e-5
            P,U,fn_,A=P[keep],U[keep],fn_[keep],A[keep]; N=fn_/A[:,None]
            if s.lift and g not in ("tank_liquid",) and not g.startswith("site"): P=P-np.array([0,0,LIFT])
            key=np.round(P*50).astype(int); at=defaultdict(list)
            for i in range(len(P)):
                for k in range(3): at[tuple(key[i,k])].append(i)
            cc=math.cos(math.radians(s.crease[g])); F.append("o "+g)
            C=bake(g,P.reshape(-1,3)+np.array([0,0,LIFT if s.lift else 0]),np.repeat(N,3,0)).reshape(-1,3,3) if bake else None
            for i in range(len(P)):
                L=[]
                for k in range(3):
                    js=at[tuple(key[i,k])]; js=[j for j in js if N[j]@N[i]>=cc]
                    n=fn_[js].sum(0); n/=np.linalg.norm(n)
                    f=lambda a,d:" ".join(("%.*f"%(d,x+0.0)).rstrip("0").rstrip(".") or "0" for x in a).replace("-0 ","0 ")
                    L.append("%d/%d/%d"%(idx(V,f(P[i,k],3)+(" "+f(C[i,k],2) if bake else "")),idx(VT,f(U[i,k],4)),idx(VN,f(n,3))))
                F.append("f "+" ".join(L)); nt+=1
        with open(os.path.join(OUT,fn),"w") as o:
            o.write("# Singularity-9 black hole reactor\n")
            # the first "o" must exist before anything else for Starfall's parser
            first=F.pop(0); o.write(first+"\n")
            for d,t in ((V,"v"),(VT,"vt"),(VN,"vn")): o.write("\n".join(t+" "+k for k in d)+"\n")
            o.write("\n".join(F)+"\n")
        print(f"{fn:14s} {nt:6d} tris {os.path.getsize(os.path.join(OUT,fn))//1024:5d} KB  {' '.join(s.g)}")

# ---------------------------------------------------------------- base
def base():
    m=M(True)
    m.lathe("hull",[(205,0),(205,9),(201,14),(172,14)],48)
    m.lathe("dark",[(172,14),(171,12.5),(150,12.5),(149,14)],48)              # grated walkway
    m.lathe("hull",[(149,14),(147,30),(140,44),(126,47)],48)
    m.lathe("hazard",[(126,47),(118,47)],48,tile=32)
    m.lathe("hull",[(118,47),(108,38)],48)
    m.lathe("dark",[(108,38),(92,24),(60,15),(30,12)],48)                     # dish
    m.lathe("dark",[(30,12),(29,20),(22,23),(12,24),(9,30),(0,31)],32)        # lower collimator
    m.lathe("glow",[(22.5,23.4),(12.5,24.4)],32,tile=16)
    m.lathe("glow",[(148.6,20),(147.7,25)],48,tile=32)                         # light strip
    m.lathe("glow",[(205.4,5),(205.4,7)],48,tile=32)
    for i in range(24):                                                         # dish ribs
        R=rotz(TAU*i/24)
        for (r0,z0),(r1,z1) in (((108,39),(92,25)),((92,25),(60,16)),((60,16),(33,13))):
            c=R@np.array([(r0+r1)/2,0,(z0+z1)/2]); m.box("hull",c,(math.hypot(r1-r0,z1-z0),3,2.5),R@roty(-math.atan2(z0-z1,r0-r1)))
    for i in range(12):                                                         # skirts and greebles
        a=TAU*(i+.5)/12; R=rotz(a)
        m.box("dark",R@np.array([203,0,6]),(8,34,9),R,1.5)
        if i%2==0: m.box("glow",R@np.array([207.2,0,6]),(.6,24,2),R)
        m.box("hull",R@np.array([146,0,34]),(12,26,16),R@roty(-.35),2)
        for k in (-8,0,8): m.box("dark",R@np.array([151.5,k,33]),(3,4,10),R@roty(-.35),.6)
        m.box("hull",R@np.array([113,0,46]),(12,9,7),R,1.4)
        m.cyl("dark",R@np.array([113,0,51]),2.4,5,10)
    m.bolts("dark",195,14,48); m.bolts("dark",122,47,36,1.2)
    for i in range(6):                                                          # radial cable runs on the walkway
        R=rotz(TAU*i/6); 
        for k in (-7,-3.5,0,3.5,7): m.tube("dark",[R@np.array(p) for p in ((201,k,14.5),(180,k,15),(158,k,15),(148,k,20))],1.3,6)
    m.save("base.obj")
# ---------------------------------------------------------------- pylon (modelled along +X, instanced 6x)
def catmull(pts,n):
    P=[np.array(p,float) for p in pts]; P=[2*P[0]-P[1]]+P+[2*P[-1]-P[-2]]; out=[]
    for i in range(1,len(P)-2):
        for k in range(n):
            t=k/n; a,b,c,d=P[i-1:i+3]
            out.append(.5*((2*b)+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
    out.append(P[-2]); return out
def sweep_box(m,g,path,wh,tile=64.,ch=.25):
    """swept chamfered rectangle in XZ plane, width along Y"""
    rings=[]; L=0; Ls=[]
    for i,p in enumerate(path):
        a=path[max(0,i-1)]; b=path[min(len(path)-1,i+1)]; t=(b-a)/np.linalg.norm(b-a)
        nrm=np.array([t[2],0,-t[0]]); y=np.array([0,1.,0]); w,h=wh(i/(len(path)-1)); c=ch*min(w,h)
        sec=[(h,-w+c),(h,w-c),(h-c,w),(-h+c,w),(-h,w-c),(-h,-w+c),(-h+c,-w),(h-c,-w)]
        rings.append([p+nrm*q0+y*q1 for q0,q1 in sec]); 
        if i: L+=np.linalg.norm(path[i]-path[i-1])
        Ls.append(L)
    us=[0,.4,.45,.8,.85,1.25,1.3,1.65,1.7]
    for i in range(len(path)-1):
        for k in range(8):
            q=(k+1)%8; m.quad(g,rings[i][k],rings[i][q],rings[i+1][q],rings[i+1][k],(us[k],Ls[i]/tile),(us[k+1],Ls[i]/tile),(us[k+1],Ls[i+1]/tile),(us[k],Ls[i+1]/tile))
    for ring,rev in ((rings[0],1),(rings[-1],0)):
        o=ring[::-1] if rev else ring
        for k in range(1,7): m.tri(g,(o[0],o[k],o[k+1]),((0,0),(.2,0),(.2,.2)))
def pylon():
    m=M(True); path=catmull([(168,0,12),(178,0,70),(186,0,130),(180,0,190),(150,0,250),(104,0,288),(74,0,300)],7)
    sweep_box(m,"hull",path,lambda t:(13-5*t,11-4.5*t))
    # spine rail and glow channel on inner face
    inner=[]
    for i,p in enumerate(path):
        a=path[max(0,i-1)]; b=path[min(len(path)-1,i+1)]; t=(b-a)/np.linalg.norm(b-a); n=np.array([t[2],0,-t[0]]); h=11-4.5*i/(len(path)-1)
        inner.append(p-n*(h+.4))
        if i in(6,12,18,24,30,36):
            R=np.column_stack([n,[0,1,0],t]); f=1-.36*i/(len(path)-1)
            m.box("dark",p,(26*f,30*f,6),R,1.4)
    sweep_box(m,"glow",inner[2:],lambda t:(2.2,.8))
    for s in(-1,1): m.tube("dark",[p+np.array([0,s*(15-5*i/len(path)),0]) for i,p in enumerate(path)][1:-3],2,8)
    # magnet coil stack aimed at the core
    core=np.array([0,0,160.])
    for z0,sz in ((160,1.),):
        o=np.array([172,0,z0]); d=np.array([-1.,0,0]); R=roty(-math.pi/2)
        for k in range(5):
            rad=17-k*1.8; c=o+d*(4+k*6.2); ring=[c+R@np.array([rad*math.cos(TAU*i/24),rad*math.sin(TAU*i/24),0]) for i in range(25)]
            m.tube("coil",ring,2.6,8,tile=16,cap=False)
        m.cyl("dark",o+d*16,8,36,16,R,1.5); m.cyl("hull",o+d*1,20,6,16,R,1.5)
        m.cyl("dark",o+d*36,5,8,12,R,1); m.cyl("glow",o+d*41,3.4,3,12,R)
    # foot
    m.box("hull",(172,0,22),(46,42,20),I3,4); m.box("dark",(172,0,15),(54,50,4),I3,1)
    for x in(-22,22):
        for y in(-20,20): m.cyl("dark",(172+x,y,18),2.4,3,6)
    # service cabinet
    m.box("hull",(191,0,56),(12,28,42),I3,2); m.box("dark",(196.6,0,59),(2.4,24,26),I3,.8)
    m.box("dark",(197,0,40),(2,18,5),I3,.6); 
    for k in(-6,-2,2,6): m.box("glow",(198.2,k,40),(.5,2,2))
    m.box("hazard",(197.1,0,75.2),(.8,26,2.6),I3,tile=16)
    m.save("pylon.obj")
def crown():
    m=M(True)
    prof=[(66,292),(80,290),(88,296),(88,306),(78,314),(62,312),(58,302),(66,292)]
    m.lathe("hull",prof,48); m.lathe("glow",[(88.4,299),(88.4,303)],48,tile=32)
    for i in range(6):
        R=rotz(TAU*i/6+TAU/12); m.box("dark",R@np.array([80,0,302]),(26,30,20),R,3)
        R=rotz(TAU*i/6); m.box("hull",R@np.array([42,0,305]),(46,7,7),R,1.5); m.tube("dark",[R@np.array(p) for p in((62,5,309),(40,5,312),(22,5,309))],1.5,6)
        m.box("glow",R@np.array([42,0,301.2]),(34,2,.6),R)
    # upper collimator, points down
    m.lathe("dark",[(0,289),(8,290),(11,296),(22,297),(26,302),(26,316),(18,322),(18,330),(8,336),(0,337)],32)
    m.lathe("glow",[(12,295.8),(21,296.6)],32,tile=16)
    for k in range(3): m.lathe("coil",[(20+2,324+k*3-1),(23.2,324+k*3),(22,324+k*3+1),(18,324+k*3+1)],24,tile=16)
    m.bolts("dark",72,313,24,1.4)
    m.save("crown.obj")
def rings():
    m=M()
    for n,(R0,seg,w,h) in enumerate(((118,12,8,5),(102,10,7,4.5),(87,8,6,4)),1):
        g=f"ring{n}_"; gap=.05
        m.lathe(g+"dark",[(R0-h*.6,-w*.55),(R0+h*.6,-w*.55),(R0+h*.6,w*.55),(R0-h*.6,w*.55),(R0-h*.6,-w*.55)],64)
        for i in range(seg):
            a=TAU*i/seg; b=a+TAU/seg-gap
            pr=[(R0-h+1.5,-w),(R0+h-1.5,-w),(R0+h,-w+1.5),(R0+h,w-1.5),(R0+h-1.5,w),(R0-h+1.5,w),(R0-h,w-1.5),(R0-h,-w+1.5),(R0-h+1.5,-w)]
            m.lathe(g+"hull",pr,max(4,64//seg),a0=a,a1=b,caps=True)
            Rm=rotz((a+b)/2)
            for z in(-1,1): m.box(g+"dark",Rm@np.array([R0,0,z*w]),(h*1.3,12,2.2),Rm,.6)
            m.box(g+"dark",Rm@np.array([R0+h,0,0]),(2.4,16,w*1.1),Rm,.7)
            m.lathe(g+"glow",[(R0-h-.35,w*.25),(R0-h-.35,-w*.25)],max(4,64//seg),a0=a+.03,a1=b-.03,tile=24)
        for s in(0,math.pi):                                                    # gimbal axles
            Rm=rotz(s); m.cyl(g+"hull",Rm@np.array([R0+h+3,0,0]),5,8,12,Rm@roty(math.pi/2),1)
    m.save("rings.obj")
def core():
    m=M(); 
    def sph(g,nu,nv,ut,vt):
        for i in range(nu):
            for j in range(nv):
                P=lambda a,b:(math.cos(TAU*a/nu)*math.sin(math.pi*b/nv),math.sin(TAU*a/nu)*math.sin(math.pi*b/nv),-math.cos(math.pi*b/nv))
                q=[(i,j),(i+1,j),(i+1,j+1),(i,j+1)]; uv=[(a/nu*ut,b/nv*vt) for a,b in q]; p=[P(*x) for x in q]
                if j>0: m.tri(g,(p[0],p[1],p[2]),(uv[0],uv[1],uv[2]))
                if j<nv-1: m.tri(g,(p[0],p[2],p[3]),(uv[0],uv[2],uv[3]))
        m.crease[g]=80
    sph("sphere",40,20,1,1); sph("shield",40,20,6,3)
    n=72                                                                        # disk: inner edge .3, outer 1; v 0 inner -> 1 outer
    rr=[.3,.42,.6,.8,1.]
    for i in range(n):
        a,b=TAU*i/n,TAU*(i+1)/n
        for j in range(4):
            P=lambda r,t:(r*math.cos(t),r*math.sin(t),0); r0,r1=rr[j],rr[j+1]; v0,v1=(r0-.3)/.7,(r1-.3)/.7
            m.quad("disk",P(r0,a),P(r1,a),P(r1,b),P(r0,b),(2*i/n,v0),(2*i/n,v1),(2*(i+1)/n,v1),(2*(i+1)/n,v0))
    m.quad("quad",(0,-1,-1),(0,1,-1),(0,1,1),(0,-1,1),(0,0),(1,0),(1,1),(0,1))   # faces +X
    for k in range(4):                                                          # jet: 4 crossed blades, z 0..1
        R=rotz(math.pi*k/4); p=[R@np.array(q) for q in((0,-1,0),(0,1,0),(0,1,1),(0,-1,1))]; m.quad("jet",*p,(0,0),(1,0),(1,1),(0,1))
    m.save("core.obj")
def debris():
    m=M(); rng=np.random.RandomState(4)
    for r in(1,2):
        s=[]; nu,nv=10,6; off=rng.rand(nu,nv+1)*.55+.65
        for i in range(nu):
            for j in range(nv):
                def P(a,b):
                    a%=nu; k=off[a if 0<b<nv else 0,b]; return (k*1.25*math.cos(TAU*a/nu)*math.sin(math.pi*b/nv),k*.85*math.sin(TAU*a/nu)*math.sin(math.pi*b/nv),-k*.8*math.cos(math.pi*b/nv))
                q=[(i,j),(i+1,j),(i+1,j+1),(i,j+1)]; uv=[(a/nu,b/nv) for a,b in q]; p=[P(*x) for x in q]
                if j>0: m.tri(f"rock{r}",(p[0],p[1],p[2]),(uv[0],uv[1],uv[2]))
                if j<nv-1: m.tri(f"rock{r}",(p[0],p[2],p[3]),(uv[0],uv[2],uv[3]))
        m.crease[f"rock{r}"]=20
    for a in(1,2,3):                                                            # lightning along +X, unit length
        g=f"arc{a}"
        def bolt(p0,p1,j,w,d):
            n=14 if d==0 else 6; pts=[]
            for i in range(n+1):
                t=i/n; q=p0*(1-t)+p1*t; e=math.sin(math.pi*t)**.5 if 0<t<1 else 0
                pts.append(q+np.array([0,*(rng.randn(2)*j*e)]))
            for i in range(n):
                A,B=pts[i],pts[i+1]; w0,w1=w*(1-.5*i/n),w*(1-.5*(i+1)/n)
                for ax in(np.array([0,1.,0]),np.array([0,0,1.])):
                    m.quad(g,A-ax*w0,A+ax*w0,B+ax*w1,B-ax*w1,(0,i/n),(1,i/n),(1,(i+1)/n),(0,(i+1)/n))
                if d==0 and rng.rand()<.22: bolt(A,A+np.array([.18,*(rng.randn(2)*.12)]),.02,w*.6,1)
        bolt(np.zeros(3),np.array([1.,0,0]),.045,.03,0)
    m.save("effects.obj")
# ---------------------------------------------------------------- console. see LAYOUT in the starfall script
CX=300; DC=np.array([302.,0,44.]); DN=np.array([12.,0,44.]); DN/=np.linalg.norm(DN); DU=np.array([0,1.,0]); DV=np.cross(DN,DU)
DW,DH=168.,46.
def mon_frame(side):
    yaw=math.radians(-side*28); R=rotz(yaw)@roty(math.radians(-8)); return R,np.array([288.,side*104,80.])
def console():
    m=M(True); D=np.column_stack([DU,DV,DN])                                       # local x=u y=v z=n
    P=lambda u,v,n:DC+D@np.array([u,v,n])
    m.box("dark",P(0,0,-1.6),(DW+2,DH+2,2.4),D,.5)
    m.box("hull",P(0,0,-6),(DW+10,DH+8,7),D,2)
    for s in(-1,1): m.box("hull",P(s*(DW/2+3),0,-.5),(4,DH+7,4),D,1)
    m.box("hull",P(0,-DH/2-2.6,-.6),(DW+8,3,4),D,1); m.box("hazard",P(0,-DH/2-2.6,1.5),(DW+2,1.6,.3),D,tile=16)
    for y in(-62,0,62):
        m.prism("hull",[(-14,-11),(12,-11),(12,11),(-14,11)],0,38,I3,(296,y,0),2)
        m.box("dark",(308.6,y,18),(2,15,24),I3,.6)
        for k in range(5): m.box("dark",(309.8,y,10+k*4),(1.2,12,1.6),I3,.3)
        m.box("glow",(309.9,y,33),(.6,12,1.2))
    m.box("dark",(296,0,2),(44,168,4),I3,1); m.box("dark",(288,0,24),(8,120,30),I3,2)
    # riser
    RR=roty(math.radians(-14)); m.box("hull",(271,0,58),(6,112,22),RR,1.6); m.box("dark",(274.1,0,58.8),(1,105,18.6),RR,.3)
    # monitor arms
    for s in(-1,1):
        R,T=mon_frame(s); W=lambda x,y,z:T+R@np.array([x,y,z])
        m.box("hull",W(-3.6,0,0),(6,63,56),R,2); m.box("dark",W(-.9,0,0),(1.4,59.5,52.5),R,.4); m.box("dark",W(-8,0,0),(5,30,30),R,1.5)
        m.box("glow",W(-.2,0,-27),(1,30,1),R)
        for z in(-18,-6,6,18): m.box("dark",W(-7.2,0,z),(2,50,3),R,.5)
        for y in(-24,24): m.cyl("glow",W(-1,y,29.2),1.4,2.5,8)
        m.tube("dark",[W(-9,0,-6),W(-13,0,-26),(284,s*96,30),(288,s*88,10)],4,10); m.cyl("hull",(286,s*92,3),13,6,12,I3,1.5)
    m.save("console.obj")
def controls():
    m=M()
    m.lathe("bezel",[(5.2,0),(5.2,.8),(4.6,1.2),(3.9,1.2),(3.9,.2)],24,tile=16)
    m.lathe("cap",[(3.6,0),(3.6,1.6),(3.2,2.1),(0,2.25)],24,tile=400)
    m.lathe("scram_bezel",[(9.6,0),(9.6,.9),(8.6,1.6),(5,1.8),(4.6,.4)],32,tile=12)
    m.lathe("scram_cap",[(3.6,0),(3.6,2.6),(6.4,3),(7.1,3.8),(6.6,5),(4,6),(0,6.4)],32,tile=400)
    # slider: x=u, y=v, z=normal; travel +-14
    for s in(-1,1): m.box("track",(s*1.7,0,.5),(1.4,32,1),I3,.25)
    for s in(-1,1): m.box("track",(0,s*16,.5),(4.8,1.4,1),I3,.25)
    m.prism("knob",[(-3.4,-2.2),(3.4,-2.2),(3.4,2.2),(-3.4,2.2)],.8,3.4,I3,(0,0,0),.7); m.box("knob",(0,0,.6),(1.4,2.4,1.2))
    m.box("knob_led",(0,0,3.45),(5.2,.7,.25))
    m.save("controls.obj")
def plant():
    m=M(True)
    # coolant tank (origin at its own floor centre)
    m.lathe("tank_hull",[(34,0),(34,8),(30,12),(30,16)],32); m.lathe("tank_dark",[(30,16),(24,17),(0,17)][:2],32)
    m.lathe("tank_hull",[(24,108),(30,110),(30,116),(26,124),(14,130),(0,132)],32); m.lathe("tank_hull",[(0,17.5),(24,17.5)],32) if 0 else None
    for i in range(6):
        t=TAU*(i+.5)/6; m.box("tank_hull",(28*math.cos(t),28*math.sin(t),63),(5,6,94),rotz(t),1)
    for z in(38,62,86): m.lathe("tank_dark",[(27,z-2),(31,z-2),(31,z+2),(27,z+2),(27,z-2)],32)
    m.lathe("tank_liquid",[(22,0),(22,1)],32,tile=48); m.lathe("tank_liquid",[(22,1),(0,1.0001)],32,tile=48)  # z scaled by level
    m.box("tank_hull",(33,0,56),(14,28,42),I3,2); m.box("tank_dark",(39.6,0,59),(2.4,24,26),I3,.8); m.box("tank_hazard",(40.1,0,75.2),(.8,26,2.6),I3,tile=16)
    wheel=[(43+0,7*math.cos(TAU*i/20),38+7*math.sin(TAU*i/20)) for i in range(21)]; m.tube("tank_hazard",wheel,1,6,cap=False,tile=16)
    for i in range(4): t=TAU*i/8; m.tube("tank_dark",[(43,7*math.cos(t),38+7*math.sin(t)),(43,-7*math.cos(t),38-7*math.sin(t))],.6,6)
    m.tube("tank_dark",[(38,0,38),(44,0,38)],1.6,8)
    # matter silo
    m.lathe("silo_hull",[(34,0),(34,10),(28,16),(28,96),(33,102),(33,112),(20,126),(0,130)],10)
    for z in(30,56,82): m.lathe("silo_dark",[(28,z-3),(31,z-3),(31,z+3),(28,z+3)],10)
    for i in range(5):
        t=TAU*(i+.5)/5+.3; R=rotz(t); m.box("silo_glow",R@np.array([27.6,0,69]),(1.4,4,18),R); m.box("silo_glow",R@np.array([27.6,0,43]),(1.4,4,18),R)
    m.box("silo_hull",(33,0,56),(14,28,42),I3,2); m.box("silo_dark",(39.6,0,59),(2.4,24,26),I3,.8); m.box("silo_hazard",(40.1,0,75.2),(.8,26,2.6),I3,tile=16)
    m.box("silo_dark",(40.5,0,40),(3,18,5),I3,.6)
    m.lathe("silo_hazard",[(34.3,3),(34.3,8)],10,tile=16)
    # pipes, reactor space. tank (60,250) silo (60,-250)
    for k,z in((-9,8),(0,8),(9,8)):
        m.tube("pipe_dark",catmull([(60+k,218,z),(56+k,205,z),(50+k,190,z+2),(44+k,172,20),(40+k,150,26)],5),3.2,10)
        m.tube("pipe_dark",catmull([(60+k,-218,z),(56+k,-205,z),(50+k,-190,z+2),(44+k,-172,20),(40+k,-150,26)],5),3.2,10)
    m.tube("pipe_glow",catmull([(60,218,14),(56,205,14),(50,190,16),(44,172,27),(40,150,32)],5),1.8,8); m.tube("pipe_glow",catmull([(60,-218,14),(56,-205,14),(50,-190,16),(44,-172,27),(40,-150,32)],5),1.8,8)
    for y in(-9,9):                                                             # trunk line reactor -> console
        m.tube("trunk_dark",catmull([(200,y,8),(215,y,4),(240,y,4),(275,y,4),(290,y,8)],4),3.4,10)
    m.tube("trunk_glow",catmull([(200,0,8),(215,0,4),(240,0,4),(275,0,4),(290,0,8)],4),2.4,8)
    for x in(222,245,268): m.box("trunk_hull",(x,0,4),(6,32,9),I3,1.5)
    m.save("plant.obj")
def screens():
    """UVs address the 1024x1024 UI render target. px rects match ATLAS in the script"""
    m=M(True); D=np.column_stack([DU,DV,DN])
    def scr(g,C,R,w,h,px):
        x,y,W,H=px; u0,u1,v1,v0=x/1024,(x+W)/1024,1-y/1024,1-(y+H)/1024
        P=lambda a,b:np.array(C)+R@np.array([0,a*w/2,b*h/2]); m.quad(g,P(-1,-1),P(1,-1),P(1,1),P(-1,1),(u0,v0),(u1,v0),(u1,v1),(u0,v1))
    for s,g,x in((-1,"left",0),(1,"right",512)):
        R,T=mon_frame(s); scr(g,T,R,56,49,(x,0,512,448))
    RR=roty(math.radians(-14)); scr("riser",np.array([274.1,0,58.8])+RR@np.array([.7,0,0]),RR,102.4,16,(0,448,1024,160))
    scr("desk",DC,np.column_stack([DN,DU,DV]),DW,DH,(0,608,1024,280))
    for i in range(8): scr(f"site{i+1}",(0,0,0),I3,21,22.3,(i*128,888,128,136))
    m.save("screens.obj")
if __name__=="__main__":
    for f in(base,pylon,crown,rings,core,debris,console,controls,plant,screens): f()
