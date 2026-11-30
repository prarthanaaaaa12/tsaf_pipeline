import numpy as np
from scipy.signal import butter, lfilter

SR=24000


def env(n,a=.01,r=.12):
    e=np.ones(n)
    ai=max(1,int(n*a)); ri=max(1,int(n*r))
    e[:ai]=np.linspace(0,1,ai); e[-ri:]=np.linspace(1,0,ri)
    return e


def midi_hz(m): return 440*2**((m-69)/12)


def kick(n,deep=True):
    t=np.arange(n)/SR
    f=(48 if deep else 62)+55*np.exp(-24*t)
    phase=2*np.pi*np.cumsum(f)/SR
    return np.sin(phase)*np.exp(-18*t)*env(n,.002,.10)


def snare(n):
    t=np.arange(n)/SR; rng=np.random.default_rng(120)
    return (rng.normal(0,.45,n)+np.sin(2*np.pi*190*t)*.32)*np.exp(-34*t)*env(n,.002,.08)


def hat(n,open_hat=False):
    t=np.arange(n)/SR; rng=np.random.default_rng(88)
    decay=11 if open_hat else 65
    return rng.normal(0,.16,n)*np.exp(-decay*t)


def bass(freq,n,style="sub"):
    t=np.arange(n)/SR
    if style=="rock":
        sig=np.sin(2*np.pi*freq*t)+.38*np.sign(np.sin(2*np.pi*2*freq*t))*np.exp(-5*t)
    elif style=="tabla":
        sig=np.sin(2*np.pi*freq*t)+.20*np.sin(2*np.pi*1.5*freq*t)
    elif style=="violin":
        sig=np.sin(2*np.pi*freq*t)+.12*np.sin(2*np.pi*2*freq*t)
    elif style=="flute":
        sig=np.sin(2*np.pi*freq*t)+.05*np.sin(2*np.pi*3*freq*t)
    else:
        sig=np.sin(2*np.pi*freq*t)+.14*np.sin(2*np.pi*1.5*freq*t)
    return sig*env(n,.008,.16)


def guitar(freq,n):
    t=np.arange(n)/SR
    sig=np.sin(2*np.pi*freq*t)+.34*np.sin(2*np.pi*1.5*freq*t)+.18*np.sin(2*np.pi*2*freq*t)
    return sig*np.exp(-3.4*t)*env(n,.003,.10)


def tabla(n,low=True):
    t=np.arange(n)/SR; f=145 if low else 210
    rng=np.random.default_rng(402)
    sig=np.sin(2*np.pi*f*t)+.52*np.sin(2*np.pi*2*f*t)+rng.normal(0,.12,n)
    return sig*.40*np.exp(-26*t)*env(n,.002,.08)


def sitar(freq,n):
    t=np.arange(n)/SR
    sig=0
    for r,level in ((1,.38),(1.25,.20),(2,.15),(2.5,.08),(4,.04)):
        sig+=level*np.sin(2*np.pi*freq*r*t + .02*np.sin(2*np.pi*11*t))
    return sig*np.exp(-3.8*t)*env(n,.002,.14)


def violin(freq,n):
    t=np.arange(n)/SR
    sig=np.sin(2*np.pi*freq*t+.04*np.sin(2*np.pi*5*t))
    sig+=.22*np.sin(2*np.pi*freq*2*t+.04*np.sin(2*np.pi*5*t))
    sig+=.08*np.sin(2*np.pi*freq*3*t)
    return sig*env(n,.12,.18)


def flute(freq,n):
    t=np.arange(n)/SR
    vibrato=1+.003*np.sin(2*np.pi*5.2*t)
    phase=2*np.pi*freq*np.cumsum(vibrato)/SR
    sig=np.sin(phase)+.10*np.sin(3*phase)
    return sig*env(n,.08,.22)


def strings(freq,n):
    t=np.arange(n)/SR
    sig=0
    for r,level in ((.5,.10),(1,.14),(1.5,.09),(2,.06)):
        sig+=level*np.sin(2*np.pi*freq*r*t+r*.09)
    return sig*env(n,.10,.20)


def make_genre(duration,genre,speed,seed=3216):
    profiles={
        "Classical":{"bpm":72,"root":48,"prog":[0,4,7,5],"lead":"tabla","drums":"tabla","bass":"tabla","scale":[0,2,4,5,7,9,11]},
        "Rock":{"bpm":124,"root":43,"prog":[0,5,7,3],"lead":"guitar","drums":"rock","bass":"rock","scale":[0,2,4,5,7,9]},
        "Pop":{"bpm":104,"root":48,"prog":[0,5,3,7],"lead":"pop","drums":"pop","bass":"pop","scale":[0,2,4,7,9]},
        "Normal":{"bpm":88,"root":48,"prog":[0,5,7,3],"lead":"sitar_violin","drums":"tabla","bass":"violin","scale":[0,2,4,7,9,12]},
        "Calm":{"bpm":68,"root":45,"prog":[0,3,7,5],"lead":"flute","drums":"soft","bass":"flute","scale":[0,3,5,7,10]},
        "Melancholy":{"bpm":68,"root":45,"prog":[0,3,7,5],"lead":"flute","drums":"soft","bass":"flute","scale":[0,3,5,7,10]},
    }
    c=profiles.get(genre,profiles["Normal"])
    factor={"Slow":.78,"Medium":1.0,"Fast":1.18}.get(speed,1.0)
    beat=60/(c["bpm"]*factor)
    n=int(duration*SR); mix=np.zeros(n)
    prog=c["prog"]

    for bar in range(int(duration/(beat*4))+1):
        for chord_index,chord in enumerate(prog):
            pos=int((bar*4+chord_index)*beat*SR)
            if pos>=n: continue
            length=min(int(beat*4*SR),n-pos)
            freq=midi_hz(c["root"]+chord)
            if genre=="Classical":
                layer=strings(freq,length)
            elif genre=="Rock":
                layer=guitar(freq,length)
            elif genre=="Pop":
                layer=(np.sin(2*np.pi*freq*np.arange(length)/SR)+.35*np.sin(2*np.pi*freq*1.25*np.arange(length)/SR))*env(length,.02,.18)
            elif genre=="Normal":
                layer=(sitar(freq,length)+violin(freq,length)*.55)
            else:
                layer=flute(freq,length)*.18
            mix[pos:pos+length]+=layer*.58

    for beat_index,b in enumerate(np.arange(0,duration,beat)):
        pos=int(b*SR)
        if pos>=n: continue
        degree=prog[(beat_index//2)%len(prog)]
        freq=midi_hz(c["root"]+degree-12)
        bl=min(int(.46*SR),n-pos)
        mix[pos:pos+bl]+=bass(freq,bl,c["bass"])*.46

        if c["drums"]=="pop":
            kl=min(int(.32*SR),n-pos); mix[pos:pos+kl]+=kick(kl,True)*.58
            if beat_index%2:
                sl=min(int(.18*SR),n-pos); mix[pos:pos+sl]+=snare(sl)*.58
            hl=min(int(.10*SR),n-pos); mix[pos:pos+hl]+=hat(hl)*.28
        elif c["drums"]=="rock":
            kl=min(int(.34*SR),n-pos); mix[pos:pos+kl]+=kick(kl,True)*.60
            if beat_index%2:
                sl=min(int(.20*SR),n-pos); mix[pos:pos+sl]+=snare(sl)*.72
            hl=min(int(.10*SR),n-pos); mix[pos:pos+hl]+=hat(hl,True)*.30
        elif c["drums"]=="tabla":
            tl=min(int(.26*SR),n-pos); mix[pos:pos+tl]+=tabla(tl,beat_index%2==0)*.62
        elif c["drums"]=="soft":
            kl=min(int(.25*SR),n-pos); mix[pos:pos+kl]+=kick(kl,False)*.20

        if genre=="Rock":
            gl=min(int(.52*SR),n-pos)
            mix[pos:pos+gl]+=guitar(midi_hz(c["root"]+degree+12),gl)*.82
        elif genre=="Classical":
            tl=min(int(.30*SR),n-pos)
            mix[pos:pos+tl]+=tabla(tl,beat_index%2==0)*.52
        elif genre=="Normal":
            if beat_index%2==0:
                lead=midi_hz(c["root"]+c["scale"][(beat_index//2)%len(c["scale"])]+12)
                gl=min(int(.36*SR),n-pos)
                mix[pos:pos+gl]+=sitar(lead,gl)*.58
            else:
                lead=midi_hz(c["root"]+c["scale"][(beat_index//2)%len(c["scale"])]+12)
                gl=min(int(.32*SR),n-pos)
                mix[pos:pos+gl]+=violin(lead,gl)*.48
        elif genre=="Calm":
            lead=midi_hz(c["root"]+c["scale"][(beat_index//2)%len(c["scale"])]+12)
            fl=min(int(.52*SR),n-pos)
            mix[pos:pos+fl]+=flute(lead,fl)*.68

    rng=np.random.default_rng(seed)
    mix+=rng.normal(0,.001,n)
    peak=np.max(np.abs(mix))
    if peak>0: mix*=.88/peak
    return mix.astype(np.float32),SR
