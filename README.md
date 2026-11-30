# LyricLab AI — CS3216

LyricLab AI is a local Gradio music studio that combines synthesized melodic backing, a lyric workstation, and an academic TSAF dashboard.

> Important: this project uses an original, ethical local synthesis fallback. It does not claim to replicate named artists or impersonate them. A 15-second studio-quality release requires licensed singing and stem datasets plus a dedicated singing-synthesis model.

## Requirements

- Windows, macOS or Linux
- Python 3.10 or 3.11

## Setup

```powershell
cd LyricLab_AI
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

On macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

The application prints a local URL and opens a browser automatically.

## Workflow

1. Enter at least two lyric lines or use the lyric composer.
2. Choose genre, speed, duration, and a built-in synthetic voice profile.
3. Optionally upload or record a 10–20 second custom voice sample.
4. Generate the song and download 16-bit PCM WAV.
5. Inspect 100 ms RMS, ZCR, centroid, ADF, OLS, ACF/PACF, SMA, ARIMA, SES and Holt outputs.
6. Download `LyricLab_TimeSeries_Dataset.csv` from the dashboard workflow.

## Pipeline

- `lyrics_generator.py`: deterministic seed lyric interface, replaceable by a trained attention checkpoint.
- `neural_music_generator.py`: scale-aware arrangement, pads, arpeggios, percussion and tabla synthesis.
- `vocal_engine.py`: melodic syllable synthesis, vibrato, formant harmonics and custom F0 profiling.
- `music_generator.py`: thread-safe dispatcher, vocal ducking and peak limiting.
- `time_series.py`: OLS trend, ADF, differencing and ACF/PACF.
- `forecasting.py`: chronological holdout, ARIMA candidate search, SES and Holt benchmarks.
- `app.py`: complete Gradio UI and viva tab.

## Training scripts

```bash
python train_lyrics_model.py --corpus data/corpus.txt --epochs 20
python train_music_model.py --data data --epochs 20
```

The demo generators are intentionally CPU-safe and are not presented as commercial AI artist clones. Production natural singing requires consenting singer recordings and a licensed aligned singing dataset.

## Tests

```bash
python test_pipeline.py
pytest -q
```

## Academic formula summary

- RMS: $RMS_k=\sqrt{\frac1M\sum x_i^2}$
- ZCR: $ZCR_k=\frac1{2M}\sum|sign(x_{i+1})-sign(x_i)|$
- First difference: $\Delta y_t=y_t-y_{t-1}$
- ARIMA: $(1-\sum\phi_iL^i)(1-L)^d y_t=(1+\sum\theta_jL^j)\epsilon_t$
- AIC: $-2\log L+2k$

## Project limitations

- Synthetic singing is a melodic signal synthesis demonstration, not pretrained natural singing.
- Statistically, TSAF models an RMS-energy feature, not uncompressed raw audio samples.
- SARIMA is only recommended when at least three seasonal cycles exist.
