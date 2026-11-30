import asyncio
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.io import wavfile
from scipy.signal import resample_poly

SR = 24000

voice_profiles = {
    "Western Female Low Pitch": ("en-US-JennyNeural", "-6", "-6%", "western-low"),
    "Western Male High Hoarse": ("en-US-GuyNeural", "+1", "-10%", "western-hoarse"),
    "Indian Female High Pitch": ("en-IN-NeerjaNeural", "+5", "-2%", "indian-high"),
    "Indian Male Low Hoarse": ("en-IN-PrabhatNeural", "-8", "-10%", "indian-hoarse"),
}


def profile_custom_voice(audio_path):
    sr, y = wavfile.read(str(audio_path))
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float32)
    y /= max(32768.0, float(np.max(np.abs(y))))
    if len(y) < 512:
        return {"f0_hz": 220.0, "rms": 0.0, "brightness_hz": 1800.0}
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    freqs = np.fft.rfftfreq(len(y), 1 / sr)
    band = (freqs >= 70) & (freqs <= 500)
    idx = np.where(band)[0]
    f0 = float(freqs[idx[np.argmax(spec[idx])]]) if len(idx) else 220.0
    brightness = float(np.sum(freqs * spec) / max(spec.sum(), 1e-9))
    return {"f0_hz": f0, "rms": float(np.sqrt(np.mean(y**2))), "brightness_hz": brightness}


def _system_tts_audio(text, preferred_voice):
    try:
        import pyttsx3
        fd, path = tempfile.mkstemp(suffix=".wav")
        import os
        os.close(fd)
        engine = pyttsx3.init()
        engine.setProperty("rate", 155)
        engine.setProperty("volume", 1.0)
        voices = engine.getProperty("voices")
        if voices:
            engine.setProperty("voice", voices[-1].id)
        engine.save_to_file(text, path)
        engine.runAndWait()
        y, sr = sf.read(path, dtype="float32", always_2d=False)
        try:
            os.unlink(path)
        except Exception:
            pass
        return y, sr
    except Exception:
        return None, None


def _edge_tts_audio(text, voice, pitch="-2%", rate="-2%"):
    try:
        import edge_tts

        async def render():
            fd, path = tempfile.mkstemp(suffix=".mp3")
            import os
            os.close(fd)
            communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch, volume="+8%")
            await communicate.save(path)
            return path

        path = asyncio.run(render())
        y, sr = sf.read(path, dtype="float32", always_2d=False)
        Path(path).unlink(missing_ok=True)
        if y.ndim > 1:
            y = y.mean(axis=1)
        return y, sr
    except Exception:
        return None, None


def _resample(y, src_sr, target_sr):
    if src_sr == target_sr:
        return y.astype(np.float32)
    from math import gcd
    g = gcd(src_sr, target_sr)
    return resample_poly(y, target_sr // g, src_sr // g).astype(np.float32)


def _fit_to_duration(vocal, duration, sr):
    target = int(duration * sr)
    if len(vocal) == 0:
        return np.zeros(target, dtype=np.float32)
    # Preserve pronunciation: time-stretch only slightly instead of changing pitch.
    ratio = target / len(vocal)
    ratio = min(1.35, max(0.72, ratio))
    fitted = resample_poly(vocal, int(ratio * 1000), 1000).astype(np.float32)
    fitted = np.tanh(fitted * 1.15)
    if len(fitted) < target:
        out = np.zeros(target, dtype=np.float32)
        start = int((target - len(fitted)) * 0.12)
        start = min(start, target - len(fitted))
        out[start:start + len(fitted)] = fitted
        return out
    return fitted[:target]


def synthesize_lyrics(lyrics, duration, genre, speed, voice="Medium Adult Female", custom_profile=None):
    lines = [x.strip() for x in lyrics.replace("\r", "").splitlines() if x.strip()] or ["let the music rise"]
    selected_voice, pitch, rate, texture = voice_profiles.get(voice, ("en-US-AvaNeural", "-2", "-2%", "warm"))
    target = int(duration * SR)
    vocal = np.zeros(target, dtype=np.float32)
    bpm = {"Slow":72, "Medium":104, "Fast":132}.get(speed,104)
    beat = 60.0/bpm

    for i, line in enumerate(lines):
        spoken, src_sr = _edge_tts_audio(line, selected_voice, pitch, rate)
        if spoken is None or len(spoken) == 0:
            spoken, src_sr = _system_tts_audio(line, voice)
        if spoken is None or len(spoken) == 0:
            continue
        spoken = _resample(spoken, src_sr, SR)
        line_slot = max(beat, (duration - 0.8) / max(len(lines), 1))
        fitted_target = min(int(line_slot * SR), max(int(.65 * SR), int(len(spoken))))
        ratio = min(1.25, max(.65, fitted_target / len(spoken)))
        fitted = resample_poly(spoken, int(ratio*1000), 1000).astype(np.float32)
        fitted = np.tanh(fitted * 1.18)
        start = int((0.35 + i * line_slot) * SR)
        if start >= target:
            continue
        length = min(len(fitted), target-start)
        vocal[start:start+length] += fitted[:length]

    if np.max(np.abs(vocal)) == 0:
        return vocal.astype(np.float32), SR

    peak = float(np.max(np.abs(vocal)))
    if peak:
        vocal *= 0.68 / peak
    return vocal.astype(np.float32), SR
