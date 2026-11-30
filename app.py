import os
import tempfile
import threading
import matplotlib.pyplot as plt

import gradio as gr
import numpy as np
import pandas as pd

from music_generator import generate_song, hardware_info
from lyrics_generator import generate_lyrics
from audio_processor import extract_features, write_wav, descriptive_stats
from time_series import sma, ols_trend, adf_report, differencing, acf_pacf
from forecasting import fit_forecasts
from visualizations import waveform_plot, tsa_plots, acf_pacf_plot, forecast_plot
from viva_content import viva_markdown

_lock = threading.Lock()

CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@700;800&family=Space+Mono:wght@400;700&display=swap');
:root { --midnight:#07111f; --panel:#13283f; --turquoise:#55c8c4; --teal:#3a7d7d; --pink:#e58ca4; --rose:#d86f8a; --ink:#f2f6f7; }
body,.gradio-container { min-height:100vh; background:radial-gradient(circle at 82% 12%,rgba(85,200,196,.10),transparent 24%),radial-gradient(circle at 16% 84%,rgba(229,140,164,.08),transparent 20%),linear-gradient(135deg,#091525 0%,#101d32 58%,#08101d 100%)!important; color:var(--ink)!important; font-family:'DM Sans',sans-serif!important; }
.gradio-container:before { content:''; position:fixed; inset:-20%; z-index:-1; pointer-events:none; background:radial-gradient(ellipse at 30% 45%,rgba(91,195,191,.10),transparent 18%),radial-gradient(ellipse at 70% 55%,rgba(229,140,164,.08),transparent 19%); filter:blur(38px); animation:ambient 14s ease-in-out infinite alternate; }
@keyframes ambient { to { transform:translate3d(3%,-2%,0) scale(1.08); } }
#studio-title { min-height:82px; margin:-8px -8px 16px!important; padding:0 32px!important; display:flex!important; align-items:center!important; border-bottom:1px solid rgba(126,203,200,.12)!important; background:rgba(6,15,28,.72)!important; backdrop-filter:blur(18px)!important; }
.app-title-text { display:flex; align-items:center; font-family:'Playfair Display',serif!important; font-size:30px!important; letter-spacing:-1px!important; }
.app-title-text:before { content:'♪'; width:46px; height:46px; display:grid; place-items:center; margin-right:12px; border-radius:12px; background:linear-gradient(135deg,var(--pink),#f1a5b7); color:#10243a; box-shadow:0 10px 30px rgba(229,140,164,.16); }
#studio-title:after { content:'AUDIO ANALYSIS  •  24 KHZ'; margin-left:auto; font:700 10px 'Space Mono'; letter-spacing:1.8px; color:#72aaa9; }
.tabs { border:none!important; }.tab-nav { border-bottom:1px solid rgba(145,211,206,.10)!important; }
.tab-nav button { height:48px!important; border:none!important; color:#91a6b5!important; font:700 11px 'Space Mono'!important; letter-spacing:1.3px!important; text-transform:uppercase!important; }
.tab-nav button.selected { color:#edf5f5!important; border-bottom:3px solid var(--pink)!important; background:linear-gradient(transparent,rgba(229,140,164,.05))!important; }
.panel { border:1px solid rgba(126,203,200,.10)!important; border-radius:12px!important; background:linear-gradient(145deg,rgba(19,42,64,.96),rgba(10,27,45,.96))!important; box-shadow:0 24px 70px rgba(0,0,0,.22)!important; }
.panel h3 { margin-bottom:18px!important; font-family:'Playfair Display',serif!important; font-size:25px!important; color:var(--ink)!important; }.panel h3:first-letter { color:var(--pink); }
label span,.prose { color:#9fb1bf!important; }label span { font:700 10px 'Space Mono'!important; letter-spacing:1.2px!important; text-transform:uppercase!important; }
textarea,input,.wrap.svelte-1ipelgc { background:rgba(7,18,32,.58)!important; border:1px solid rgba(113,184,181,.14)!important; border-radius:8px!important; color:#edf5f5!important; }
textarea { min-height:190px!important; font-size:15px!important; line-height:1.8!important; }textarea::placeholder,input::placeholder { color:#668090!important; }
fieldset { border:1px solid rgba(113,184,181,.10)!important; border-radius:8px!important; background:rgba(7,18,32,.32)!important; }
button { font-family:'DM Sans',sans-serif!important; }button.primary { min-height:58px!important; border-radius:8px!important; border:none!important; background:linear-gradient(90deg,#c86f88,#ed9ab0)!important; color:#101827!important; box-shadow:0 14px 34px rgba(229,140,164,.17)!important; font-weight:800!important; letter-spacing:.8px!important; }
button.primary:hover { transform:translateY(-2px)!important; filter:saturate(1.1)!important; box-shadow:0 18px 42px rgba(229,140,164,.24)!important; }button.secondary { border-radius:8px!important; border:1px solid rgba(113,184,181,.16)!important; background:rgba(68,133,131,.14)!important; color:#dce9e8!important; }
footer { opacity:.38!important; }
/* LyricLab final component override: eliminate browser-style white surfaces */
.gradio-container * { box-sizing:border-box; }
.gradio-container,.main,.tabitem,.block,.form,.wrap,.panel,
[data-testid="block"],[data-testid="form"],fieldset { background:transparent!important; }
.gradio-container .block,.gradio-container .panel,[data-testid="block"] { background:rgba(9,22,38,.96)!important; border:1px solid rgba(85,200,196,.12)!important; }
.gradio-container input,.gradio-container textarea,.gradio-container select,
.gradio-container [role="combobox"],.gradio-container [role="slider"] { background:#091827!important; color:#edf6f5!important; border-color:rgba(85,200,196,.18)!important; }
.gradio-container .group,.gradio-container .upload-container,.gradio-container .audio-container,
.gradio-container [data-testid="textbox"],[data-testid="dropdown"],[data-testid="audio"] { background:#091827!important; color:#edf6f5!important; border-color:rgba(85,200,196,.14)!important; }
.gradio-container svg { color:#55c8c4!important; stroke:#55c8c4!important; }
.gradio-container label,.gradio-container .label-wrap,.gradio-container .wrap-inner { color:#91aaa9!important; }
.gradio-container .secondary-wrap,.gradio-container .secondary { background:rgba(17,48,62,.72)!important; color:#edf6f5!important; }
.gradio-container audio { filter:sepia(.15) hue-rotate(115deg) saturate(.8); }
.gradio-container .progress-bar { background:var(--pink)!important; }

.hero-header { min-height:112px; display:flex; align-items:center; margin:-8px -8px 20px; padding:18px 34px; border-bottom:1px solid rgba(123,213,208,.12); background:linear-gradient(90deg,rgba(7,17,31,.96),rgba(16,38,57,.94)); }
.brand-mark { width:66px; height:66px; display:grid; place-items:center; margin-right:18px; border-radius:18px; background:linear-gradient(135deg,#55c8c4,#e58ca4); color:#091827; font-size:34px; box-shadow:0 16px 45px rgba(229,140,164,.16); }
.brand-copy { display:flex; flex-direction:column; gap:2px; }.brand-copy .eyebrow { font:700 10px 'Space Mono'; letter-spacing:3px; color:#63aaa8; }.brand-copy h1 { margin:0; font:800 42px 'Playfair Display',serif; letter-spacing:-2px; color:#f3f7f7; }.brand-copy h1 span { color:#e58ca4; }
.header-status { margin-left:auto; font:700 10px 'Space Mono'; letter-spacing:1.5px; color:#83aaa8; }.header-status i { display:inline-block; width:8px; height:8px; margin-right:8px; border-radius:50%; background:#55c8c4; box-shadow:0 0 18px #55c8c4; }
.panel { padding:22px!important; }.tab-nav button { font-size:12px!important; }.gradio-container { max-width:1500px!important; margin:auto!important; }
"""


def make_lyrics(prompt, genre, mood, count):
    return generate_lyrics(prompt, genre, mood, num_lines=int(count))


def analyze_forecast(csv_file, horizon):
    if csv_file is None:
        raise gr.Error("Upload a generated LyricLab CSV first.")
    df=pd.read_csv(csv_file)
    column=next((c for c in ("rms_energy","RMS","rms","amplitude") if c in df.columns),None)
    if column is None:
        for c in df.columns:
            if pd.api.types.is_numeric_dtype(df[c]):
                column=c
                break
    if column is None:
        raise gr.Error("No numeric RMS or beat-energy column found.")
    series=df[column].dropna().astype(float).to_numpy()
    if len(series)<8:
        raise gr.Error("At least 8 time-frame observations are required.")
    corr=acf_pacf(series)
    h=int(horizon)
    forecast_values=np.full(h,series[-1])
    try:
        from statsmodels.tsa.arima.model import ARIMA
        fitted=ARIMA(series,order=(corr["suggested_p"],1,corr["suggested_q"]),trend="n").fit()
        forecast_values=np.asarray(fitted.forecast(h),float)
    except Exception:
        pass
    rows=[{"Future Frame":i,"Predicted RMS":round(float(v),6),"ACF Lag":corr["lags"][min(i,len(corr["lags"])-1)] if corr["lags"] else 0} for i,v in enumerate(forecast_values,1)]
    table=pd.DataFrame(rows)
    fig,ax=plt.subplots(figsize=(10,3.5)); fig.patch.set_facecolor("#091827"); ax.set_facecolor("#091827")
    ax.plot(np.arange(len(series)),series,color="#55c8c4",lw=1.5,label="Historical RMS")
    ax.plot(np.arange(len(series),len(series)+h),forecast_values,color="#e58ca4",lw=2.2,label="ARIMA Forecast")
    ax.axhspan(series.mean()-series.std(),series.mean()+series.std(),color="#55c8c4",alpha=.10,label="Typical energy band")
    ax.grid(True,alpha=.12,color="#d7e8eb"); ax.tick_params(colors="#aebfc9")
    ax.set_xlabel("100 ms frame",color="#aebfc9"); ax.set_ylabel("RMS energy",color="#aebfc9")
    ax.legend(facecolor="#091827",labelcolor="white")
    sarima_note="SARIMA suitable with at least 3 complete seasonal cycles."
    if len(series)>=60:
        sarima_note="Seasonal candidates: 10, 20 or 40 frames (1, 2 or 4 seconds)."
    trend="rising" if series[-1]>series.mean() else "falling" if series[-1]<series.mean() else "stable"
    summary=(f"Mean RMS {series.mean():.5f}; peak RMS {series.max():.5f}.\n"
             f"Dynamics trend: {trend}.\nACF structure: p={corr['suggested_p']}, q={corr['suggested_q']}.\n"
             f"{sarima_note}\nUse high forecast regions for drops and snare entrances; use low regions for rests or breakdown fills.")
    return summary,table,fig


def generate(lyrics, genre, speed, duration, voice, custom_voice):
    if not lyrics or len([x for x in lyrics.splitlines() if x.strip()]) < 2:
        raise gr.Error("Please enter at least two lyric lines.")
    wav, sr = generate_song(lyrics, genre, speed, float(duration), voice, custom_voice)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    write_wav(tmp.name, wav, sr)
    df = extract_features(wav, sr)
    csv_path = tmp.name.replace(".wav", "_features.csv")
    df.to_csv(csv_path, index=False)
    wf = waveform_plot(wav, sr)
    profile = {
        "Classical":"Indian tabla pulse + strings/orchestra",
        "Rock":"Electric guitar + punchy rock drums",
        "Pop":"Pop kick, snare and hat pattern",
        "Normal":"Piano, violin and sitar blend",
        "Calm":"Flute and soft ambient harmony",
    }[genre]
    return tmp.name, wf, csv_path, f"{genre} • {speed} • {duration:g}s\n{profile}"


with gr.Blocks(css=CSS, title="LyricLab AI", theme=gr.themes.Base()) as demo:
    gr.HTML("""
    <header class="hero-header">
      <div class="brand-mark">♪</div>
      <div class="brand-copy">
        <div class="eyebrow">AI MUSIC STUDIO</div>
        <h1>Lyric<span>Lab</span></h1>
      </div>
      <div class="header-status"><i></i> STUDIO ONLINE</div>
    </header>
    """)
    with gr.Tabs():
        with gr.Tab("Music Studio"):
            with gr.Row():
                with gr.Column(scale=1, elem_classes="panel"):
                    gr.Markdown("### 01  LYRICS")
                    genre = gr.Dropdown([
                        "Classical","Rock","Pop","Normal","Calm"
                    ], value="Pop", label="Genre / tone")
                    lyrics = gr.Textbox(label="Your lyrics", lines=8, placeholder="Write 7–8 lines...", value="dreams shine bright\nwe can fly tonight\nheartbeats paint the sky\nwe never say goodbye\nchasing every light\nheld together by the night\ndawn will find us soon")
                with gr.Column(scale=1, elem_classes="panel"):
                    gr.Markdown("### 02  ARRANGEMENT")
                    speed = gr.Radio(["Slow","Medium","Fast"], value="Medium", label="Speed")
                    duration = gr.Slider(5,15,10,step=1,label="Duration (seconds)")
                    voice = gr.Dropdown([
                        "Western Female Low Pitch",
                        "Western Male High Hoarse",
                        "Indian Female High Pitch",
                        "Indian Male Low Hoarse"
                    ], value="Indian Female High Pitch", label="Singing voice")
                    custom_voice = gr.Audio(label="Optional custom voice profile", type="filepath", sources=["upload","microphone"])
                    generate_button = gr.Button("GENERATE MUSIC", variant="primary")
                    hardware = gr.Textbox(label="Hardware", interactive=False)
            with gr.Row():
                with gr.Column(scale=2):
                    audio_out = gr.Audio(label="Generated master", type="filepath")
                    waveform_out = gr.Plot(label="Live waveform")
                    download_csv = gr.File(label="Download Time Series CSV")
                with gr.Column(scale=1):
                    gr.Markdown("### MASTER OUTPUT")
                    gr.Markdown("16-bit PCM WAV • 24 kHz • peak limited")
                    active_profile = gr.Markdown("Choose a genre and generate to see the active production profile")

        with gr.Tab("Forecasting"):
            gr.Markdown("### Beat & Dynamics Forecast Studio")
            gr.Markdown("Upload generated or external 100 ms feature data to forecast energy, rhythm and production intensity.")
            with gr.Row():
                forecast_csv = gr.File(label="Upload CSV", file_types=[".csv"])
                forecast_horizon = gr.Slider(1,30,10,step=1,label="Forecast horizon (100 ms frames)")
                run_forecast = gr.Button("FORECAST BEAT ENERGY", variant="primary")
            forecast_summary = gr.Textbox(label="Musician Forecast Summary", lines=8)
            with gr.Row():
                forecast_table = gr.Dataframe(label="ARIMA / SARIMA / ACF Forecast Table")
                forecast_plot = gr.Plot(label="Future Beat-Energy Forecast")

    run_forecast.click(analyze_forecast,[forecast_csv,forecast_horizon],[forecast_summary,forecast_table,forecast_plot])
    generate_button.click(generate,[lyrics,genre,speed,duration,voice,custom_voice],
                          [audio_out,waveform_out,download_csv,active_profile])

if __name__ == "__main__":
    os.environ.setdefault("ACESTEP_API_URL", "http://127.0.0.1:8001")
    demo.launch(inbrowser=True)
