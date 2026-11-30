import numpy as np
import soundfile as sf
import pandas as pd

SR = 24000

def frame_signal(x, frame_length=2400, hop=2400):
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    n = 1 + (len(x) - frame_length) // hop
    if n <= 0:
        return np.array([x], dtype=np.float32)
    starts = np.arange(n) * hop
    return np.array([x[s:s+frame_length] for s in starts])

def spectral_centroid(frame, sr=SR):
    if len(frame) < 2:
        return 0.0
    spectrum = np.abs(np.fft.rfft(frame * np.hanning(len(frame))))
    freqs = np.fft.rfftfreq(len(frame), 1/sr)
    total = float(np.sum(spectrum))
    return float(np.sum(freqs * spectrum) / total) if total else 0.0

def extract_features(wav, sr=SR, hop_seconds=0.1):
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    frame_len = max(1, int(sr * hop_seconds))
    frames = frame_signal(wav, frame_len, frame_len)
    rows=[]
    for i, frame in enumerate(frames):
        rms = float(np.sqrt(np.mean(frame.astype(np.float64)**2)))
        if len(frame) > 1:
            zcr = float(np.mean(np.abs(np.diff(np.sign(frame))))) / 2.0
        else:
            zcr = 0.0
        rows.append({"frame": i+1, "time_s": i*hop_seconds,
                     "rms_energy": rms,
                     "zero_crossing_rate": zcr,
                     "mean_absolute_amplitude": float(np.mean(np.abs(frame))),
                     "spectral_centroid_hz": spectral_centroid(frame, sr)})
    return pd.DataFrame(rows)

def write_wav(path, wav, sr=SR):
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 0:
        wav = wav / max(1.0, peak) * 0.95
    sf.write(path, wav, sr, subtype="PCM_16")
    return path

def descriptive_stats(series):
    s = pd.Series(series).dropna()
    x = s.to_numpy(dtype=float)
    if len(x)==0:
        return {}
    return {"mean": float(s.mean()), "median": float(s.median()),
            "variance": float(s.var(ddof=1)) if len(x)>1 else 0.0,
            "std": float(s.std(ddof=1)) if len(x)>1 else 0.0,
            "min": float(s.min()), "max": float(s.max()),
            "range": float(s.max()-s.min()), "skewness": float(s.skew()),
            "kurtosis": float(s.kurtosis())}
