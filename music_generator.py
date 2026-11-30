import threading
import numpy as np
import os
import soundfile as sf
from neural_music_generator import compose_arrangement
from vocal_engine import synthesize_lyrics, profile_custom_voice

_lock=threading.Lock()

def hardware_info():
    try:
        import torch
        if torch.cuda.is_available():
            return f"CUDA: {torch.cuda.get_device_name(0)}"
        return "CPU mode (portable fallback); Apple MPS supported by optional PyTorch model"
    except Exception:
        return "CPU mode"

def generate_song(lyrics,genre="Pop",speed="Medium",duration=10.0,voice="Medium Adult Female",custom_voice_path=None):
    with _lock:
        if os.getenv("ACESTEP_API_URL"):
            try:
                from acemusic_backend import try_acestep_api
                ace_path = try_acestep_api(lyrics, genre, speed, duration, voice)
                if ace_path:
                    ace_wav, ace_sr = sf.read(ace_path, dtype="float32", always_2d=False)
                    if ace_wav.ndim > 1:
                        ace_wav = ace_wav.mean(axis=1)
                    return ace_wav.astype(np.float32), ace_sr
            except Exception:
                pass
        try:
            from soundfont_arranger import render_soundfont
            backing,sr=render_soundfont(duration,genre,{"Classical":72,"Rock":124,"Pop":104,"Normal":88,"Melancholy":68}.get(genre,88),speed,seed=sum(map(ord,lyrics)))
        except Exception:
            backing,sr=compose_arrangement(duration,genre,speed,voice,seed=sum(map(ord,lyrics)))
        profile=None
        if custom_voice_path:
            try: profile=profile_custom_voice(custom_voice_path)
            except Exception: profile=None
        vocals,_=synthesize_lyrics(lyrics,duration,genre,speed,voice,profile)
        # Keep vocals in front of the arrangement instead of burying words under drums.
        vocal_env=np.abs(vocals)
        vocal_active=np.sqrt(vocal_env/(np.max(vocal_env)+1e-8))
        duck=np.clip(1-.82*vocal_active,.20,1.0)
        mix=(backing*.18)*duck+(vocals*2.10)
        peak=float(np.max(np.abs(mix))) if len(mix) else 0.0
        if peak>.95: mix=mix*(.95/peak)
        return mix.astype(np.float32),sr
