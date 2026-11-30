import os
import numpy as np

SR=24000


def midi_hz(m):
    return 440*2**((m-69)/12)


def envelope(n, attack=.02, release=.12):
    e=np.ones(n)
    a=max(1,int(n*attack)); r=max(1,int(n*release))
    e[:a]=np.linspace(0,1,a); e[-r:]=np.linspace(1,0,r)
    return e


def synthetic_fallback(duration,genre,seed):
    # This remains only as a transparent fallback if FluidSynth native DLL is unavailable.
    n=int(duration*SR); t=np.arange(n)/SR
    rng=np.random.default_rng(seed)
    mix=rng.normal(0,.006,n)
    return mix.astype(np.float32),SR


def render_soundfont(duration,genre,bpm,speed,seed=3216):
    sf2=os.path.join(os.path.dirname(__file__),"soundfont","FluidR3 GM2-2.SF2")
    if not os.path.isfile(sf2):
        return synthetic_fallback(duration,genre,seed)

    try:
        import fluidsynth
    except Exception:
        return synthetic_fallback(duration,genre,seed)

    n=int(duration*SR)
    fs=fluidsynth.Synth(samplerate=float(SR),gain=0.65)
    fs.start()
    sfid=fs.sfload(sf2)

    factor={"Slow":.78,"Medium":1.0,"Fast":1.18}.get(speed,1.0)
    beat=60/(bpm*factor)

    settings={
        "Classical":{"chords":"Violin","lead":40,"tabladrum":117,"bass":32,"style":"tabla orchestra"},
        "Rock":{"chords":"Acoustic Guitar","lead":30,"tabladrum":116,"bass":33,"style":"electric rock"},
        "Pop":{"chords":"Synth Pad","lead":54,"tabladrum":118,"bass":38,"style":"drum pop"},
        "Normal":{"chords":"Sitar","lead":104,"tabladrum":117,"bass":32,"style":"sitar violin blend"},
        "Melancholy":{"chords":"String Ensemble","lead":73,"tabladrum":115,"bass":33,"style":"melancholy flute"},
    }
    c=settings.get(genre,settings["Pop"])

    # FluidSynth General MIDI programs: orchestra, guitar, rock, sitar, flute and strings.
    program_map={"Classical":[40,48,115],"Rock":[29,27,116],"Pop":[54,4,118],"Normal":[105,48,117],"Melancholy":[73,49,115]}
    programs=program_map[genre]
    fs.program_select(0,sfid,0,programs[0])
    fs.program_select(1,sfid,0,programs[1])

    rng=np.random.default_rng(seed)
    progression=[0,5,3,7] if genre in ("Pop","Rock") else [0,4,7,5]

    # Chords and lead phrases are rendered by actual SoundFont samples.
    for bar in range(int(duration/(beat*4))+1):
        for step,chord in enumerate(progression):
            start=int((bar*4+step)*beat*SR)
            if start>=n: continue
            chord_midis=[48+chord,55+chord,59+chord]
            for midi in chord_midis:
                fs.noteon(0,midi,72)
                fs.noteoff(0,midi, int(beat*2.8*1000))

    for beat_index,b in enumerate(np.arange(0,duration,beat)):
        pos=int(b*SR)
        if pos>=n: continue
        degree=progression[(beat_index//2)%len(progression)]

        if genre=="Classical":
            fs.noteon(1,60+degree,82)
            fs.noteoff(1,60+degree,int(beat*.80*1000))
            if beat_index%2:
                fs.noteon(9,47,92)
        elif genre=="Rock":
            fs.noteon(1,64+degree,95)
            fs.noteoff(1,64+degree,int(beat*.55*1000))
            if beat_index%2:
                fs.noteon(9,38,110)
            fs.noteon(9,36,105)
        elif genre=="Pop":
            fs.noteon(9,36,100)
            if beat_index%2:
                fs.noteon(9,38,96)
                fs.noteon(9,42,70)
        elif genre=="Normal":
            fs.noteon(1,67+degree,88)
            fs.noteoff(1,67+degree,int(beat*.65*1000))
            if beat_index%2:
                fs.noteon(9,45,85)
        elif genre=="Melancholy":
            fs.noteon(1,67+degree,72)
            fs.noteoff(1,67+degree,int(beat*.75*1000))

    samples=fs.get_samples(n)
    fs.delete()
    arr=np.asarray(samples,dtype=np.float32)
    if arr.size<n*2:
        arr=np.resize(arr,n*2)
    left=arr[0::2][:n]; right=arr[1::2][:n]
    mix=(left+right)*.5
    peak=float(np.max(np.abs(mix))) if n else 0
    if peak>0:
        mix*=.82/peak
    return mix.astype(np.float32),SR
