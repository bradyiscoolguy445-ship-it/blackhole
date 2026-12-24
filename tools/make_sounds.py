"""Generates every sound (mono OGG). Voice lines need piper-tts and the public domain ljspeech voice:
python3 make_sounds.py path/to/en_US-ljspeech-high.onnx"""
import numpy as np, os, sys, subprocess, wave
from scipy.signal import butter, sosfilt, fftconvolve, resample_poly
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","sounds"); SR=44100; rng=np.random.RandomState(3); TAU=2*np.pi
def T(d): return np.arange(int(d*SR))/SR
def filt(x,lo=None,hi=None,o=2):
    if lo: x=sosfilt(butter(o,lo,'high',fs=SR,output='sos'),x)
    if hi: x=sosfilt(butter(o,hi,'low',fs=SR,output='sos'),x)
    return x
def nz(d): return rng.randn(int(d*SR))
def env(t,a,d): return np.clip(t/a,0,1)*np.exp(-np.clip(t-a,0,None)/d)
def sweep(f): return np.sin(TAU*np.cumsum(f)/SR)
def loopn(d,lo,hi,tilt=0):
    """noise that loops perfectly: built in the frequency domain"""
    n=int(d*SR); f=np.fft.rfftfreq(n,1/SR); m=(1/(1+(lo/np.maximum(f,1))**4))*(1/(1+(f/hi)**4))*np.maximum(f,1)**tilt
    x=np.fft.irfft(m*np.exp(1j*rng.uniform(0,TAU,len(f))),n); return x/np.std(x)
def cyc(f,d): return round(f*d)/d                                             # snap to whole cycles so loops are seamless
def verb(x,d=1.6,mix=.35,hi=5000):
    ir=filt(nz(d)*np.exp(-T(d)/(d*.22)),150,hi); ir/=np.sqrt((ir**2).sum()); w=fftconvolve(np.r_[x,np.zeros(int(d*SR*.8))],ir)[:len(x)+int(d*SR*.8)]
    return np.r_[x,np.zeros(len(w)-len(x))]*(1-mix)+w*mix
def save(n,x,peak=.9,q=4,fade=True):
    x=x-np.mean(x); x=x/np.abs(x).max()*1.0
    if fade: k=int(.02*SR); x[-k:]*=np.linspace(1,0,k)
    x*=peak; p=subprocess.run(["ffmpeg","-v","error","-y","-f","f32le","-ar",str(SR),"-ac","1","-i","-","-c:a","libvorbis","-q:a",str(q),os.path.join(OUT,n+".ogg")],input=x.astype(np.float32).tobytes(),capture_output=True)
    if p.returncode: sys.exit(p.stderr.decode())
    print(f"{n:18s}{len(x)/SR:6.2f}s {os.path.getsize(os.path.join(OUT,n+'.ogg'))//1024:4d} KB")
# ---- seamless loops
d=8; t=T(d); hum=0
for f,a in((41,1),(41.5,.8),(55,.55),(82.25,.5),(110.5,.25),(164.5,.16),(220,.07)): hum=hum+a*np.sin(TAU*cyc(f,d)*t+1.3*np.sin(TAU*cyc(.25,d)*t))
save("loop_core",np.tanh((hum*(1+.18*np.sin(TAU*cyc(.5,d)*t))+.45*loopn(d,30,160))*.55),.8,fade=False)
sw=1+.45*np.sin(TAU*cyc(1.5,d)*t)+.2*np.sin(TAU*cyc(3.25,d)*t); save("loop_disk",np.tanh((loopn(d,90,900,-.4)*sw+.35*loopn(d,1500,5200,-.3)*(1+.5*np.sin(TAU*cyc(1.5,d)*t+2)))*.5),.75,fade=False)
d=6; t=T(d); pump=np.clip(np.sin(TAU*cyc(2,d)*t),0,1)**3; save("loop_coolant",loopn(d,500,3500,-.3)*(.45+.25*pump)+.7*loopn(d,60,240)*pump+.3*np.sin(TAU*cyc(98,d)*t),.7,fade=False)
d=2; t=T(d); g=((t%1)<.42).astype(float); g=np.convolve(g,np.ones(400)/400,'same'); a=np.sign(np.sin(TAU*620*t))*.5+np.sin(TAU*620*t); b=np.sign(np.sin(TAU*465*t))*.5+np.sin(TAU*465*t)
save("loop_alarm",filt(np.where((t%2)<1,a,b)*g,250,3800),.6,fade=False)
d=4; ph=np.arange(int(d*SR))/SR; f=330+260*(.5-.5*np.cos(TAU*ph/2)); f*=round(f.sum()/SR)/(f.sum()/SR); p=TAU*np.cumsum(f)/SR; si=np.sin(p)+.5*np.sin(2*p)+.35*np.sin(3*p)+.2*np.sin(5*p)
save("loop_siren",np.tanh(si*1.6)+.15*loopn(d,40,200),.8,fade=False)
# ---- one shots
t=T(.16); save("ui_click",(np.sin(TAU*1900*t)*np.exp(-t/.008)+.8*np.sin(TAU*240*t)*np.exp(-t/.02)+.5*nz(.16)*np.exp(-t/.004)),.8)
t=T(.35); save("ui_deny",np.sign(np.sin(TAU*150*t))*(((t<.13)|((t>.17)&(t<.33)))*.8)*np.ones_like(t)+.2*np.sin(TAU*75*t),.5)
t=T(.7); x=0
for k,fr in enumerate((880,1174.7,1760)): s=np.clip(t-k*.08,0,None); x=x+np.sin(TAU*fr*s)*np.exp(-s/.13)*(t>k*.08)
save("ui_reward",verb(x,.7,.25),.6)
t=T(.9); x=sweep(np.where(t<.45,180+500*t,420))*env(t,.02,.25)*.5
for k in(0,.12,.24,.5): s=np.clip(t-k,0,None); x=x+(t>k)*(filt(nz(.9),800,6000)*np.exp(-s/.02)+.7*np.sin(TAU*320*s)*np.exp(-s/.04))
save("repair",verb(x,.8,.25),.8)
t=T(8.5); ch=np.clip(t/7,0,1); rise=sweep(32+260*ch**2.4)+.5*sweep(48+400*ch**2.6)+.3*sweep(65+1500*ch**3); x=rise*(.15+.85*ch**1.5)*(t<7.1)+filt(nz(8.5),100,2500)*ch**3*.7*(t<7.1)
s=np.clip(t-7.1,0,None); x=x*.7+(t>7.1)*(2.3*np.sin(TAU*(28*s+30*.18*(1-np.exp(-s/.18))*4))*np.exp(-s/.7)+1.2*filt(nz(8.5),40,1400)*np.exp(-s/.35))
save("ignite",np.tanh(verb(x,2.4,.35)),.95)
t=T(4); fall=np.exp(-t/1.1); x=sweep(30+420*fall)*np.exp(-t/1.6)+.6*sweep(45+800*fall)*np.exp(-t/1.1)+1.4*filt(nz(4),60,900)*np.exp(-t/.12)+.5*filt(nz(4),900,7000)*env(t,.3,.9)
save("scram",verb(np.tanh(x),1.8,.3),.9)
t=T(2.6); save("vent",filt(nz(2.6),700,9000)*env(t,.05,.75)+.5*filt(nz(2.6),80,400)*env(t,.03,.4),.8)
t=T(2.2); x=sweep(700*np.exp(-t/.25)+42)*np.exp(-t/.55)+.5*sweep(90+900*np.clip(t,0,.2)*4)*(t<.2)+.4*filt(nz(2.2),2000,9000)*np.exp(-t/.09); save("pulse",verb(x,1.9,.4),.9)
t=T(11); suck=np.clip(t/1.9,0,1); s=np.clip(t-2.1,0,None); on=t>2.1
x=(sweep(900-840*suck**.6)+filt(nz(11),200,5000)*.7)*suck**2*(t<1.95)*.7
x=x+on*(3*np.sin(TAU*(22*s+90*.16*(1-np.exp(-s/.16))))*np.exp(-s/1.7)+2.4*filt(nz(11),25,500)*np.exp(-s/1.5)+1.3*filt(nz(11),500,8000)*np.exp(-s/.3)+.8*filt(nz(11),25,140)*np.exp(-s/3))
save("breach",np.tanh(verb(x,3,.35)*1.15),.98)
t=T(1.1); x=filt(nz(1.1),300,4500)*(np.exp(-t/.12)+.5*np.exp(-((t-.45)/.2)**2))+.8*sweep(90+60*t)*np.exp(-((t-.45)/.25)**2)+1.6*np.sin(TAU*70*t)*np.exp(-np.clip(t-.8,0,None)/.05)*(t>.8)
save("door",verb(x,.8,.25),.7)
d=6; t=T(d); save("loop_turbine",np.tanh((sum(a*np.sin(TAU*cyc(f,d)*t) for f,a in((58,1),(116,.6),(174,.35),(406,.22),(812,.12),(1218,.05)))*(1+.1*np.sin(TAU*cyc(4,d)*t))+.5*loopn(d,200,2600,-.4))*.6),.7,fade=False)
# ---- facility announcer
V={"ignition":"Ignition sequence started. Collapsing matter seed.","online":"Singularity stable. Reactor online.","scram":"Emergency shutdown. Evaporating singularity.",
"meltdown":"Warning! Containment failure imminent. Restore the field, or evacuate.","saved":"Containment restored. Meltdown averted.","breach":"Containment lost.",
"coil":"Magnet coil fault. Manual repair required.","leak":"Coolant leak detected. Close the tank valve.","jam":"Matter injector jammed. Clear the silo.",
"flare":"Caution. Accretion flare incoming.","wave":"Gravitational wave detected. Brace the field.","mass_low":"Singularity mass critically low.","mass_high":"Singularity mass exceeds safe limits.",
"temp":"Core temperature critical.","field":"Containment field weakening.","level":"Grid contract upgraded. Well done, operator.","evaporated":"Singularity evaporated. Reactor offline.","fuel":"Matter reserves depleted.","trip":"Turbine trip. Reset the generator.","blackout":"Main breaker open. Facility on emergency power.","stall":"Cryo pump stalled. Restart the pump.","research":"Research complete. Excellent work.","ready":"Reactor systems ready."}
for k in sys.argv[2:]: V={q:V[q] for q in sys.argv[2:]}
if len(sys.argv)>1:
    from piper import PiperVoice
    voice=PiperVoice.load(sys.argv[1])
    for k,txt in V.items():
        p="/tmp/_v.wav"
        with wave.open(p,"wb") as w: voice.synthesize_wav(txt,w)
        with wave.open(p) as w: r=w.getframerate(); x=np.frombuffer(w.readframes(w.getnframes()),np.int16)/32768
        x=resample_poly(x,SR//50,r//50); t=np.arange(len(x))/SR
        dl=int(.011*SR); c=x.copy(); c[dl:]+=.55*x[:-dl]; d2=int(.023*SR); c[d2:]+=.3*x[:-d2]        # metallic comb
        c=c*(1+.12*np.sin(TAU*52*t)); c=np.tanh(filt(c,320,5200)*3.2/np.abs(c).max())
        bt=T(.34); beep=(np.sin(TAU*784*bt)*(bt<.15)+np.sin(TAU*1046.5*bt)*(bt>=.17))*.35*np.clip(bt/.005,0,1); save("voice_"+k,verb(np.r_[beep,c],1.3,.2),.9,3)
