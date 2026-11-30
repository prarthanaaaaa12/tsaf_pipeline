import numpy as np

SR=24000


def midi_hz(midi):
    return 440.0*2**((midi-69)/12)


def env(n, attack=.01, release=.10):
    e=np.ones(n)
    a=max(1,int(n*attack)); r=max(1,int(n*release))
    e[:a]=np.linspace(0,1,a)
    e[-r:]=np.linspace(1,0,r)
    return e


def kick(n,sr=SR, deep=True):
    t=np.arange(n)/sr
    freq=(43 if deep else 58)+(38 if deep else 24)*np.exp(-22*t)
    phase=2*np.pi*np.cumsum(freq)/sr
    return np.sin(phase)*np.exp(-17*t)*env(n,.002,.12)


def snare(n,sr=SR):
    t=np.arange(n)/sr
    rng=np.random.default_rng(440)
    noise=rng.normal(0,1,n)
    body=np.sin(2*np.pi*(190-90*t)*t)
    return (noise*.55+body*.34)*np.exp(-42*t)*env(n,.002,.08)


def hat(n,sr=SR,open=False):
    t=np.arange(n)/sr
    rng=np.random.default_rng(91)
    noise=rng.normal(0,1,n)
    decay=11 if open else 55
    return noise*.20*np.exp(-decay*t)


def bass(freq,n,style="sub",sr=SR):
    t=np.arange(n)/sr
    if style=="808":
        f=freq*np.exp(-3.5*t)+freq
        sig=np.sin(2*np.pi*np.cumsum(f)/sr)*np.exp(-2.8*t)
    elif style=="growl":
        sig=np.sin(2*np.pi*freq*t)+.35*np.sign(np.sin(2*np.pi*2*freq*t))*np.exp(-5*t)
    elif style=="walking":
        sig=np.sin(2*np.pi*freq*t)+.22*np.sin(2*np.pi*1.5*freq*t)
    elif style=="synth":
        sig=np.sin(2*np.pi*freq*t)+.28*np.sin(2*np.pi*2*freq*t)
    else:
        sig=np.sin(2*np.pi*freq*t)+.10*np.sin(2*np.pi*1.5*freq*t)
    return sig*env(n,.008,.16)


def chord(freq,n,kind="pad",sr=SR):
    t=np.arange(n)/sr
    ratios=(.5,1,1.25,1.5) if kind=="jazz" else (1,1.25,1.5,2)
    sig=sum(level*np.sin(2*np.pi*freq*r*t + r*.07) for r,level in zip(ratios,(.10,.20,.12,.06)))
    if kind=="strings":
        sig += .08*np.sin(2*np.pi*freq*.5*t)*np.sin(2*np.pi*5.1*t)
    elif kind=="lofi":
        sig += rng_noise(len(t),17)*.015
    return sig*env(n,.10 if kind in ("pad","strings") else .02,.22)


def rng_noise(n,seed):
    return np.random.default_rng(seed).normal(0,1,n)


def electric_guitar(freq,n,sr=SR):
    t=np.arange(n)/sr
    sig=np.sin(2*np.pi*freq*t)+.28*np.sin(2*np.pi*1.5*freq*t)+.14*np.sin(2*np.pi*2*freq*t)
    return sig*np.exp(-4*t)*env(n,.003,.12)


def piano(freq,n,sr=SR):
    t=np.arange(n)/sr
    sig=sum(level*np.sin(2*np.pi*freq*r*t)*np.exp(-decay*t) for r,level,decay in ((1,.55,3.2),(2,.22,5.2),(3,.10,7.5)))
    return sig*env(n,.004,.18)


def tabla(n,low=True,sr=SR):
    t=np.arange(n)/sr
    f1=145 if low else 210
    sig=np.sin(2*np.pi*f1*t)+.50*np.sin(2*np.pi*f1*2*t)+.12*rng_noise(n,44)
    return sig*.42*np.exp(-28*t)*env(n,.002,.08)


def dhol(n,sr=SR):
    t=np.arange(n)/sr
    rng=np.random.default_rng(77)
    sig=np.sin(2*np.pi*(145-90*t)*t)+rng.normal(0,.8,n)*np.exp(-38*t)
    return sig*.30*np.exp(-13*t)


def tanpura(freq,n,sr=SR):
    t=np.arange(n)/sr
    sig=0
    for r,level in ((.5,.10),(1,.07),(2,.035),(3,.018)):
        sig += level*np.sin(2*np.pi*freq*r*t+.04*np.sin(2*np.pi*5*t))
    return sig*(.8+.2*np.sin(2*np.pi*.35*t)**2)


def synthesize_genre(duration,genre,speed,voice="Medium Adult Female",seed=3216):
    cfg={
      "Pop":{"bpm":104,"scale":[0,2,4,7,9],"prog":[0,5,3,7],"bass":"sub","kind":"pad","drums":"pop","root":48},
      "English Pop":{"bpm":112,"scale":[0,2,4,7,9],"prog":[0,5,3,7],"bass":"synth","kind":"pad","drums":"pop","root":50},
      "Romantic":{"bpm":78,"scale":[0,2,5,7,9],"prog":[0,4,7,5],"bass":"walking","kind":"pad","drums":"soft","root":48},
      "Sad":{"bpm":68,"scale":[0,3,5,7,10],"prog":[0,3,7,5],"bass":"sub","kind":"piano","drums":"none","root":45},
      "Lo-fi":{"bpm":76,"scale":[0,2,3,5,7,10],"prog":[0,3,5,8],"bass":"walking","kind":"lofi","drums":"lofi","root":48},
      "Jazz":{"bpm":92,"scale":[0,2,3,5,7,9,10],"prog":[0,3,7,10],"bass":"walking","kind":"jazz","drums":"jazz","root":43},
      "Rock":{"bpm":124,"scale":[0,2,4,5,7,9],"prog":[0,5,7,3],"bass":"growl","kind":"guitar","drums":"rock","root":43},
      "R&B":{"bpm":88,"scale":[0,3,5,7,10],"prog":[0,3,7,10],"bass":"808","kind":"jazz","drums":"rb","root":45},
      "EDM":{"bpm":128,"scale":[0,2,5,7,10],"prog":[0,5,7,3],"bass":"synth","kind":"synth","drums":"edm","root":43},
      "Upbeat":{"bpm":132,"scale":[0,2,4,7,11],"prog":[0,5,3,7],"bass":"808","kind":"pad","drums":"edm","root":50},
      "Rap":{"bpm":92,"scale":[0,2,3,5,7],"prog":[0,3,7,5],"bass":"808","kind":"pad","drums":"rap","root":43},
      "Hindi Film":{"bpm":100,"scale":[0,2,4,5,7,9,11],"prog":[0,7,5,3],"bass":"pluck","kind":"strings","drums":"tabla","root":48},
      "Tamil Film":{"bpm":106,"scale":[0,2,4,7,9,11],"prog":[0,7,5,3],"bass":"pluck","kind":"strings","drums":"tabla","root":48},
      "Malayalam Film":{"bpm":88,"scale":[0,2,5,7,9,12],"prog":[0,5,7,3],"bass":"walking","kind":"strings","drums":"tabla","root":48},
      "Bollywood Dance":{"bpm":118,"scale":[0,2,4,7,9,11],"prog":[0,5,3,7],"bass":"growl","kind":"strings","drums":"dhol","root":48},
      "Classical":{"bpm":72,"scale":[0,2,4,5,7,9,11],"prog":[0,4,7,5],"bass":"walking","kind":"strings","drums":"none","root":48},
      "Carnatic - Mohanam":{"bpm":84,"scale":[0,2,4,7,9,12],"prog":[0,2,4,7],"bass":"walking","kind":"tanpura","drums":"tabla","root":48},
      "Carnatic - Hamsadhwani":{"bpm":96,"scale":[0,2,4,7,11,12],"prog":[0,2,4,7],"bass":"walking","kind":"tanpura","drums":"tabla","root":48},
      "Carnatic - Bhairavi":{"bpm":72,"scale":[0,1,4,7,8,11],"prog":[0,1,4,7],"bass":"walking","kind":"tanpura","drums":"tabla","root":45},
      "Carnatic - Kalyani":{"bpm":82,"scale":[0,2,4,6,7,9,11],"prog":[0,2,4,6],"bass":"walking","kind":"tanpura","drums":"tabla","root":48},
    }
    c=cfg.get(genre,cfg["Pop"])
    factor={"Slow":.78,"Medium":1.0,"Fast":1.18}.get(speed,1.0)
    beat=60/(c["bpm"]*factor)
    n=int(duration*SR)
    mix=np.zeros(n,dtype=np.float64)

    progression=c["prog"]
    for bar in range(int(duration/(beat*4))+1):
        for i,chord in enumerate(progression):
            pos=int((bar*4+i)*beat*SR)
            if pos>=n: continue
            freq=midi_hz(c["root"]+chord)
            length=min(int(beat*4*SR),n-pos)
            if c["kind"]=="guitar": layer=electric_guitar(freq,length)
            elif c["kind"]=="piano": layer=piano(freq,length)
            elif c["kind"]=="strings" or c["kind"]=="pad": layer=chord(freq,length,"strings" if c["kind"]=="strings" else "pad")
            elif c["kind"]=="lofi" or c["kind"]=="jazz": layer=chord(freq,length,c["kind"])
            elif c["kind"]=="tanpura": layer=tanpura(freq,length)
            else: layer=chord(freq,length,"pad")
            mix[pos:pos+len(layer)]+=layer*.50

    for bi,b in enumerate(np.arange(0,duration,beat)):
        pos=int(b*SR)
        if pos>=n: continue
        degree=progression[(bi//2)%len(progression)]
        f=midi_hz(c["root"]+degree-12)
        bl=min(int(.46*SR),n-pos)
        mix[pos:pos+bl]+=bass(f,bl,c["bass"])*.42

        drums=c["drums"]
        klen=min(int(.32*SR),n-pos)
        if drums in ("pop","soft","edm","rap","rb","rock","lofi","jazz"):
            mix[pos:pos+klen]+=kick(klen,deep=drums in ("edm","rap","rb"))*.55
        if drums=="rock" and bi%2:
            slen=min(int(.22*SR),n-pos)
            mix[pos:pos+slen]+=snare(slen)*.72
        if drums in ("pop","edm","rap","rb","dhol"):
            if bi%2:
                slen=min(int(.18*SR),n-pos)
                mix[pos:pos+slen]+=snare(slen)*.55
        if drums in ("pop","edm","lofi","jazz","rb"):
            hlen=min(int(.10*SR),n-pos)
            mix[pos:pos+hlen]+=hat( hlen, open=(drums=="edm" and bi%4==3))*.30
        if drums=="jazz":
            brush=rng_noise(klen,seed+bi)*np.exp(-np.arange(klen)/SR*18)
            mix[pos:pos+klen]+=brush*.12
        if drums=="lofi":
            mix[pos:pos+klen]+=rng_noise(klen,seed+bi)*.018
        if drums=="tabla":
            tlen=min(int(.24*SR),n-pos)
            mix[pos:pos+tlen]+=tabla(tlen,low=(bi%2==0))*.42
        if drums=="dhol":
            dlen=min(int(.28*SR),n-pos)
            mix[pos:pos+dlen]+=dhol(dlen)*.60

        if genre=="Rock":
            glen=min(int(.55*SR),n-pos)
            mix[pos:pos+glen]+=electric_guitar(midi_hz(c["root"]+degree+12),glen)*.55
        if genre=="EDM":
            lead=midi_hz(c["root"]+c["scale"][(bi*2)%len(c["scale"])]+12)
            t=np.arange(min(int(.38*SR),n-pos))/SR
            sig=(np.sin(2*np.pi*lead*t)+.25*np.sin(2*np.pi*lead*2*t))*env(len(t),.02,.12)
            mix[pos:pos+len(sig)]+=sig*.48

    mix+=rng_noise(n,seed)*.002
    peak=np.max(np.abs(mix)) if n else 0
    if peak>0: mix*=.88/peak
    return mix.astype(np.float32),SR
