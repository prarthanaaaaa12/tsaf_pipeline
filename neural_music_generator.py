import numpy as np

SR=24000

SCALES={
    "Pop":[0,2,4,7,9], "English Pop":[0,2,4,7,9], "Romantic":[0,2,5,7,9],
    "Sad":[0,3,5,7,10], "Rap":[0,2,3,5,7], "Lo-fi":[0,2,5,7,10],
    "Classical":[0,2,4,7,9], "Upbeat":[0,2,4,7,11],
    "Carnatic - Mohanam":[0,2,4,7,9,12], "Carnatic - Hamsadhwani":[0,2,4,7,11,12],
    "Carnatic - Bhairavi":[0,1,4,7,8,11], "Carnatic - Kalyani":[0,2,4,6,7,9,11],
    "Hindi Film":[0,2,4,5,7,9,11], "Tamil Film":[0,2,4,7,9,11],
    "Malayalam Film":[0,2,5,7,9,12], "R&B":[0,3,5,7,10], "Rock":[0,2,4,5,7,9,11],
    "EDM":[0,2,5,7,10], "Bollywood Dance":[0,2,4,7,9,11], "Jazz":[0,2,3,5,7,9,10]
}

KEYS={"Female":261.6256,"Male":130.8128,"Samantha":277.1826,"Alex":146.8324}

def midi_to_hz(midi): return 440.0*2**((midi-69)/12)

def bpm_for(speed): return {"Slow":72,"Medium":104,"Fast":132}.get(speed,104)

def envelope(n, attack=.01, release=.12):
    env=np.ones(n,dtype=float)
    a=min(n,max(1,int(n*attack))); r=min(n,max(1,int(n*release)))
    env[:a]=np.linspace(0,1,a)
    env[-r:]=np.linspace(1,0,r)
    return env

def synth_pad(freq,duration,sr=SR,brightness=.18):
    t=np.arange(int(duration*sr))/sr
    sig=sum((brightness/(i+1))*np.sin(2*np.pi*(freq*(i+1))*t+(i*.37)) for i in range(1,4))
    sig+=(np.sin(2*np.pi*freq*.5*t)*.12)
    return sig*envelope(len(sig),.08,.20)

def synth_pluck(freq,duration,sr=SR,decay=3.5):
    n=int(duration*sr); t=np.arange(n)/sr
    phase=2*np.pi*freq*t
    sig=np.sin(phase)+.35*np.sin(2*phase)+.16*np.sin(3*phase)
    sig*=np.exp(-decay*t)*envelope(n,.005,.25)
    return sig

def synth_kick(duration,sr=SR):
    n=int(duration*sr); t=np.arange(n)/sr
    f=48+70*np.exp(-18*t)
    phase=2*np.pi*np.cumsum(f)/sr
    return np.sin(phase)*np.exp(-14*t)*envelope(n,.002,.8)

def synth_hat(duration,sr=SR):
    n=int(duration*sr); rng=np.random.default_rng(42)
    noise=rng.normal(0,1,n)
    t=np.arange(n)/sr
    return noise*np.exp(-55*t)*.18

def synth_tanpura(freq,duration,sr=SR):
    n=int(duration*sr); t=np.arange(n)/sr
    sig=np.zeros(n,dtype=np.float64)
    for harmonic,level in ((.5,.13),(1.0,.08),(2.0,.035),(3.0,.018)):
        sig += level*np.sin(2*np.pi*freq*harmonic*t + .08*np.sin(2*np.pi*5*t))
    sig *= (0.72 + 0.28*np.sin(2*np.pi*0.42*t)**2)
    return sig

def synth_ghatam(duration,sr=SR):
    n=int(duration*sr); t=np.arange(n)/sr
    rng=np.random.default_rng(912)
    noise=rng.normal(0,1,n)
    body=np.sin(2*np.pi*(780+180*np.exp(-35*t))*t)
    return (noise*.16+body*.75)*np.exp(-32*t)

def synth_tabla(duration,sr=SR,low=True):
    n=int(duration*sr); t=np.arange(n)/sr
    freqs=(145,290) if low else (210,420)
    sig=np.sin(2*np.pi*freqs[0]*t)+.5*np.sin(2*np.pi*freqs[1]*t)
    sig*=np.exp(-25*t)
    return sig*.32

def synth_bass(freq,duration,sr=SR,style="sub"):
    n=int(duration*sr); t=np.arange(n)/sr
    if style=="pluck": sig=np.sin(2*np.pi*freq*t)+.22*np.sin(2*np.pi*2*freq*t)
    elif style=="slap": sig=np.sin(2*np.pi*freq*t)+.35*np.sin(2*np.pi*3*freq*t)*np.exp(-14*t)
    elif style=="growl": sig=np.sin(2*np.pi*freq*t)+.28*np.sign(np.sin(2*np.pi*2*freq*t))
    else: sig=np.sin(2*np.pi*freq*t)+.12*np.sin(2*np.pi*1.5*freq*t)
    return sig*np.exp(-2.5*t)*envelope(n,.01,.18)

def synth_brush(duration,sr=SR):
    n=int(duration*sr); rng=np.random.default_rng(7); t=np.arange(n)/sr
    noise=rng.normal(0,1,n)
    return np.convolve(noise,np.ones(100)/100,mode="same")*.16*np.exp(-14*t)

def synth_clap(duration,sr=SR):
    n=int(duration*sr); t=np.arange(n)/sr; rng=np.random.default_rng(91)
    noise=rng.normal(0,1,n)
    sig=noise*.20*(np.exp(-85*t)+.7*np.exp(-125*(t-.025))+.5*np.exp(-160*(t-.050)))
    return sig*(t<.12)

def synth_dhol(duration,sr=SR):
    n=int(duration*sr); t=np.arange(n)/sr
    sig=np.sin(2*np.pi*(120-75*t)*t)*np.exp(-18*t)+.25*np.random.default_rng(19).normal(0,1,n)*np.exp(-25*t)
    return sig*.42

def synth_guitar(freq,duration,sr=SR):
    n=int(duration*sr); t=np.arange(n)/sr
    phase=2*np.pi*freq*t
    sig=np.sin(phase)+.18*np.sin(2*phase)+.12*np.sin(3*phase)
    sig*=np.exp(-6*t)*envelope(n,.002,.12)
    return sig

def synth_synth_lead(freq,duration,sr=SR):
    n=int(duration*sr); t=np.arange(n)/sr
    detune=2*np.pi*freq*np.cumsum(1+.001*np.sin(2*np.pi*5*t))/sr
    sig=np.sin(detune)+.35*np.sin(detune*2+np.pi/4)
    return sig*np.exp(-1.8*t)*envelope(n,.015,.18)

def synth_snare(duration,sr=SR):
    n=int(duration*sr); t=np.arange(n)/sr
    rng=np.random.default_rng(503)
    noise=rng.normal(0,1,n)
    body=np.sin(2*np.pi*(190-100*t)*t)
    return (noise*.34+body*.25)*np.exp(-32*t)*envelope(n,.002,.10)

def synth_power_chord(freq,duration,sr=SR):
    n=int(duration*sr); t=np.arange(n)/sr
    sig=0
    for ratio,level in ((1,.38),(1.5,.22),(2,.15),(3,.07)):
        sig += level*np.sin(2*np.pi*freq*ratio*t + .02*np.sin(2*np.pi*18*t))
    return sig*np.exp(-2.8*t)*envelope(n,.004,.16)

def synth_orchestra(freq,duration,sr=SR):
    n=int(duration*sr); t=np.arange(n)/sr
    sig=0
    for ratio,level in ((.5,.10),(1,.16),(1.5,.10),(2,.08),(3,.04)):
        sig += level*np.sin(2*np.pi*freq*ratio*t + ratio*.11)
    return sig*envelope(n,.12,.20)

def compose_arrangement(duration,genre,speed,vocal_gender="Female",seed=None):
    cfg = GENRE_CONFIG.get(genre, GENRE_CONFIG["Pop"])
    sr=SR
    speed_factor={"Slow":.78,"Medium":1.0,"Fast":1.18}.get(speed,1.0)
    beat=60/(cfg["bpm"]*speed_factor)
    n=int(duration*sr); rng=np.random.default_rng(seed or 3216)
    mix=np.zeros(n,dtype=np.float64)
    scale=SCALES.get(genre,SCALES["Pop"])
    root_hz=KEYS.get(vocal_gender,KEYS["Female"])
    root_midi=69+12*np.log2(root_hz/440)

    indian = genre.startswith("Carnatic") or genre in ("Hindi Film","Tamil Film","Malayalam Film","Bollywood Dance")
    progression = cfg["progression"]
        
    for bar in range(int(duration/(beat*4))+1):
        for ch,chord_step in enumerate(progression):
            start=int((bar*4+ch)*beat*sr)
            if start>=n: break
            avail=n-start
            base=midi_to_hz(root_midi+chord_step)
            pad=synth_pad(base,min(avail/sr,beat*4),sr,.12)
            mix[start:start+len(pad)]+=pad[:avail]*cfg["pad"]

    if genre.startswith("Carnatic"):
        tan=synth_tanpura(root_hz*.5,duration,sr)
        mix += tan*.55

    beat_positions=np.arange(0,duration,beat)
    for bi,b in enumerate(beat_positions):
        pos=int(b*sr)
        # Warm kick and tabla/percussion blend
        kick=synth_kick(min(.34,duration-b),sr)
        mix[pos:pos+len(kick)]+=kick*cfg["kick"]
        if cfg["hat"] > .06:
            hat=synth_hat(min(.12,duration-b),sr)
            if pos+int(.5*beat*sr)+len(hat)<=n:
                mix[pos+int(.5*beat*sr):pos+int(.5*beat*sr)+len(hat)] += hat*cfg["hat"]
        if bi%2==1:
            tabla=synth_tabla(min(.20,duration-b),sr,low=(bi%4!=3))
            mix[pos:pos+len(tabla)]+=tabla*.22
        if genre.startswith("Carnatic") and bi%2==0:
            ghat=synth_ghatam(min(.12,duration-b),sr)
            mix[pos:pos+len(ghat)]+=ghat*.20
        if indian and bi%4==3:
            tabla=synth_tabla(min(.16,duration-b),sr,low=False)
            mix[pos:pos+len(tabla)]+=tabla*.16

        degree=progression[(bi//2)%len(progression)]
        bass_hz=midi_to_hz(root_midi+degree-12)
        bass_style="growl" if genre in ("Rap","EDM") else "slap" if genre in ("R&B","Jazz") else "pluck" if genre in ("Rock","Hindi Film","Tamil Film","Bollywood Dance") else "sub"
        bass=synth_bass(bass_hz,min(.42,duration-b),sr,bass_style)
        mix[pos:pos+len(bass)]+=bass*cfg["bass"]

        if genre=="Rock":
            guitar=synth_power_chord(midi_to_hz(root_midi+degree),min(.55,duration-b),sr)
            mix[pos:pos+len(guitar)]+=guitar*.72
            if bi%2==1:
                snare=synth_snare(min(.18,duration-b),sr)
                mix[pos:pos+len(snare)]+=snare*.65
        if genre in ("Jazz","Lo-fi"):
            brush=synth_brush(min(.22,duration-b),sr)
            mix[pos:pos+len(brush)]+=brush*.42
        if genre in ("EDM","Bollywood Dance"):
            clap=synth_clap(min(.18,duration-b),sr)
            clap_pos=min(n,pos+int(.5*beat*sr))
            if clap_pos+len(clap)<=n:
                mix[clap_pos:clap_pos+len(clap)]+=clap*.58
        if genre in ("Bollywood Dance","Hindi Film","Tamil Film"):
            dhol=synth_dhol(min(.25,duration-b),sr)
            mix[pos:pos+len(dhol)]+=dhol*.40
        if genre=="Classical":
            orch=synth_orchestra(midi_to_hz(root_midi+degree),duration-b,sr)
            mix[pos:pos+len(orch)]+=orch*.70
        if genre=="EDM":
            stab=synth_synth_lead(midi_to_hz(root_midi+degree+12),min(.45,duration-b),sr)
            mix[pos:pos+len(stab)]+=stab*.62

    # Detuned plucked arpeggio
    for i,b in enumerate(np.arange(0,duration,beat/2)):
        pos=int(b*sr); degree=scale[(i*2+progression[int(i/8)%4])%len(scale)]
        freq=midi_to_hz(root_midi+degree+12)
        pl=synth_pluck(freq,min(.32,duration-b),sr,2.8)
        mix[pos:pos+len(pl)]+=pl*cfg["pluck"]

    mix+=rng.normal(0,.001,n)
    mix/=max(1.0,np.max(np.abs(mix))/0.82)
    return mix.astype(np.float32),sr

GENRE_CONFIG = {
    "Pop": {"bpm":104,"progression":[0,5,3,7],"kick":.42,"hat":.20,"bass":.24,"pad":.28,"pluck":.16,"style":"bright four-on-the-floor pop"},
    "English Pop": {"bpm":112,"progression":[0,5,3,7],"kick":.44,"hat":.22,"bass":.26,"pad":.24,"pluck":.18,"style":"polished contemporary English pop"},
    "Romantic": {"bpm":82,"progression":[0,4,7,5],"kick":.18,"hat":.08,"bass":.16,"pad":.38,"pluck":.13,"style":"warm romantic piano and strings"},
    "Sad": {"bpm":68,"progression":[0,3,7,5],"kick":.12,"hat":.04,"bass":.12,"pad":.42,"pluck":.10,"style":"slow melancholic minor-key piano"},
    "Rap": {"bpm":92,"progression":[0,3,7,5],"kick":.58,"hat":.28,"bass":.46,"pad":.16,"pluck":.08,"style":"punchy rap 808 drums and bass"},
    "Lo-fi": {"bpm":76,"progression":[0,3,5,8],"kick":.22,"hat":.15,"bass":.18,"pad":.35,"pluck":.12,"style":"dusty lo-fi drums and jazzy chords"},
    "Rock": {"bpm":124,"progression":[0,5,7,3],"kick":.55,"hat":.18,"bass":.38,"pad":.14,"pluck":.22,"style":"driving rock drums and electric guitar"},
    "R&B": {"bpm":88,"progression":[0,3,7,10],"kick":.34,"hat":.24,"bass":.34,"pad":.34,"pluck":.12,"style":"velvety R&B groove and deep bass"},
    "EDM": {"bpm":128,"progression":[0,5,7,3],"kick":.70,"hat":.32,"bass":.42,"pad":.22,"pluck":.24,"style":"festival EDM sidechain and synth lead"},
    "Jazz": {"bpm":96,"progression":[0,3,7,10],"kick":.20,"hat":.18,"bass":.30,"pad":.30,"pluck":.18,"style":"swing jazz piano and brushed drums"},
    "Hindi Film": {"bpm":100,"progression":[0,7,5,3],"kick":.34,"hat":.16,"bass":.28,"pad":.32,"pluck":.16,"style":"cinematic Hindi film drums, tabla and melody"},
    "Tamil Film": {"bpm":106,"progression":[0,7,5,3],"kick":.38,"hat":.18,"bass":.30,"pad":.30,"pluck":.18,"style":"modern Tamil film percussion and cinematic melody"},
    "Malayalam Film": {"bpm":88,"progression":[0,5,7,3],"kick":.30,"hat":.12,"bass":.24,"pad":.36,"pluck":.16,"style":"Malayalam film romantic strings and rhythm"},
    "Bollywood Dance": {"bpm":118,"progression":[0,5,3,7],"kick":.48,"hat":.24,"bass":.38,"pad":.24,"pluck":.20,"style":"energetic Bollywood dance beat and dhol"},
    "Classical": {"bpm":72,"progression":[0,4,7,5],"kick":.08,"hat":.02,"bass":.10,"pad":.44,"pluck":.12,"style":"orchestral classical chamber arrangement"},
    "Upbeat": {"bpm":132,"progression":[0,5,3,7],"kick":.50,"hat":.30,"bass":.32,"pad":.26,"pluck":.24,"style":"bright upbeat festival pop"},
    "Carnatic - Mohanam": {"bpm":84,"progression":[0,2,4,7,9],"kick":.18,"hat":.10,"bass":.20,"pad":.34,"pluck":.22,"style":"Carnatic Mohanam raga, tanpura and ghatam"},
    "Carnatic - Hamsadhwani": {"bpm":96,"progression":[0,2,4,7,11],"kick":.16,"hat":.10,"bass":.18,"pad":.32,"pluck":.24,"style":"Carnatic Hamsadhwani raga, brisk swara and ghatam"},
    "Carnatic - Bhairavi": {"bpm":72,"progression":[0,1,4,7,8,11],"kick":.14,"hat":.06,"bass":.16,"pad":.38,"pluck":.20,"style":"Carnatic Bhairavi raga, devotional phrase and tanpura"},
    "Carnatic - Kalyani": {"bpm":82,"progression":[0,2,4,6,7,9,11],"kick":.16,"hat":.08,"bass":.18,"pad":.36,"pluck":.22,"style":"Carnatic Kalyani raga, veena texture and ghatam"}
}
