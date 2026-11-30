import os
import json
import time
import urllib.request
from pathlib import Path


def _post_json(url, payload, timeout=120):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def try_acestep_api(lyrics, genre, speed, duration, voice):
    base = os.getenv("ACESTEP_API_URL", "").strip().rstrip("/")
    if not base:
        return None

    try:
        with urllib.request.urlopen(base + "/health", timeout=3) as response:
            health = json.loads(response.read().decode("utf-8"))
        health_data = health.get("data", {})
        if not health_data.get("models_initialized", False):
            return None
    except Exception:
        return None

    bpm = {"Slow": 72, "Medium": 104, "Fast": 132}.get(speed, 104)
    language = (
        "ta"
        if "Tamil" in voice
        else "hi"
        if "Hindi" in voice or "Indian" in voice
        else "en"
    )
    gender = "female" if "Female" in voice or "Samantha" in voice else "male"
    payload = {
        "prompt": f"{genre}, {speed.lower()} tempo, original music, adult professional {gender} lead singer, expressive pitch and breath control, clear consonants, natural emotional phrasing, clean on-beat lyric delivery, no robotic vocals, polished full-band production, vocal and instrumental perfectly synchronized",
        "lyrics": lyrics,
        "global_caption": f"{genre} song with clear lead vocals and blended production",
        "bpm": bpm,
        "vocal_language": language,
        "audio_duration": float(duration),
        "batch_size": 1,
        "inference_steps": 8,
        "guidance_scale": 7.0,
        "thinking": False,
        "use_format": False,
        "use_cot_caption": False,
        "use_cot_language": False,
        "use_random_seed": True,
        "model": "acestep-v15-turbo",
        "task_type": "text2music",
        "audio_format": "wav",
        "audio_cover_strength": 1.0,
    }

    try:
        released = _post_json(base + "/release_task", payload)
        data = released.get("data", released)
        task_id = data.get("task_id") if isinstance(data, dict) else None
        if not task_id:
            return None

        deadline = time.time() + 300
        while time.time() < deadline:
            queried = _post_json(
                base + "/query_result", {"task_id_list": json.dumps([task_id])}
            )
            records = queried.get("data", [])
            if not records:
                time.sleep(2)
                continue
            record = records[0]
            status = record.get("status", -1)
            if status in (1, "1", "succeeded", "completed"):
                result = record.get("result", record)
                if isinstance(result, str):
                    try:
                        parsed = json.loads(result)
                        result = parsed[0] if isinstance(parsed, list) and parsed else parsed
                    except Exception:
                        pass
                candidates = []
                if isinstance(result, dict):
                    candidates = [result.get("audio_path"), result.get("file"), result.get("url"), result.get("wave")]
                for candidate in candidates:
                    if candidate:
                        if str(candidate).startswith("http"):
                            path = os.path.join(os.getenv("TEMP", "."), "lyriclab_acestep.wav")
                            urllib.request.urlretrieve(candidate, path)
                            return path
                        if os.path.isfile(candidate):
                            return candidate
            if status in (-1, "failed"):
                return None
            time.sleep(2)
    except Exception:
        return None
    return None
