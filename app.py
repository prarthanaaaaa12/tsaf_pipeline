import os
import tempfile
import threading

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


def generate(lyrics, genre, speed, duration, voice, custom_voice):
    if not lyrics or len([x for x in lyrics.splitlines() if x.strip()]) < 2:
        raise gr.Error("Please enter at least two lyric lines.")
    custom_path = custom_voice if custom_voice else None
    with _lock:
        wav, sr = generate_song(lyrics, genre, speed, float(duration), voice, custom_path)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    write_wav(tmp.name, wav, sr)
    df = extract_features(wav, sr)
    df.to_csv(tmp.name.replace(".wav", "_features.csv"), index=False)
    wf = waveform_plot(wav, sr)
    stats = descriptive_stats(df["rms_energy"])
    trend = ols_trend(df["rms_energy"])
    adf = adf_report(df["rms_energy"])
    sma5 = sma(df["rms_energy"], 5)
    sma15 = sma(df["rms_energy"], 15)
    diff = differencing(df["rms_energy"])
    corr = acf_pacf(df["rms_energy"])
    tsa_fig = tsa_plots(df["rms_energy"], sma5, sma15, diff)
    acf_fig = acf_pacf_plot(corr)
    model_results, forecasts, cut = fit_forecasts(df["rms_energy"])
    forecast_fig = forecast_plot(df["rms_energy"][:cut], df["rms_energy"][cut:], forecasts, cut)

    stats_text = "\n".join([f"{k.replace('_',' ').title()}: {v:.6g}" for k, v in stats.items()])
    trend_text = f"OLS slope: {trend['slope']:.8g}\nR²: {trend['r_squared']:.4f}\nDynamics: {trend['classification']}"
    if adf.get("p_value") is not None:
        adf_text = (f"ADF statistic: {adf['statistic']:.6f}\np-value: {adf['p_value']:.6f}\n"
                    f"Stationary at 5%: {'YES' if adf['stationary'] else 'NO'}\n"
                    f"Lag used: {adf['lag_used']}\nCritical values: {adf['critical_values']}")
    else:
        adf_text = adf["error"]
    model_table = pd.DataFrame([{ "Model": k, **v } for k, v in model_results.items() if isinstance(v, dict)])
    sarima_text = ("SARIMA feasibility: " + ("candidate seasonal periods available: " + str(forecasts.get("SARIMA_feasible_seasons"))
                   if forecasts.get("SARIMA_feasible_seasons") else "insufficient observations for reliable seasonal fitting (<3 complete cycles)"))
    return (tmp.name, wf, df, stats_text, trend_text, adf_text,
            f"Suggested p: {corr['suggested_p']}\nSuggested q: {corr['suggested_q']}\nBartlett band: ±{corr['confidence_band']:.4f}",
            tsa_fig, acf_fig, forecast_fig, model_table, sarima_text,
            tmp.name.replace(".wav", "_features.csv"), hardware_info(),
            f"**ACTIVE PROFILE:** {genre}\n\n" + ("Rock: power chords + snare + 124 BPM" if genre=="Rock" else "EDM: synth stab + growl bass + 128 BPM" if genre=="EDM" else "Jazz: swing harmony + slap bass + brushes" if genre=="Jazz" else "Lo-fi: dusty kick + brushes + jazzy chords" if genre=="Lo-fi" else "Classical: orchestral harmonics + chamber pulse" if genre=="Classical" else f"{genre}: dedicated chords, rhythm, bass and texture"))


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
                    seed = gr.Textbox(label="Seed prompt", placeholder="A story about tomorrow...")
                    genre = gr.Dropdown([
                        "Classical","Rock","Pop","Normal","Melancholy"
                    ], value="Pop", label="Genre / tone")
                    mood = gr.Dropdown(["Happy","Melancholic","Energetic","Dreamy","Nostalgic"], value="Happy", label="Mood")
                    line_count = gr.Slider(2,10,7,step=1,label="Lyric lines")
                    lyrics = gr.Textbox(label="Your lyrics", lines=8, placeholder="Write 7–8 lines...", value="dreams shine bright\nwe can fly tonight\nheartbeats paint the sky\nwe never say goodbye\nchasing every light\nheld together by the night\ndawn will find us soon")
                    generate_lyrics_button = gr.Button("Compose Lyrics", variant="secondary")
                with gr.Column(scale=1, elem_classes="panel"):
                    gr.Markdown("### 02  ARRANGEMENT")
                    speed = gr.Radio(["Slow","Medium","Fast"], value="Medium", label="Speed")
                    duration = gr.Slider(6,15,10,step=1,label="Duration (seconds)")
                    voice = gr.Dropdown([
                        "High Adult Female",
                        "Medium Adult Female",
                        "Low Adult Female",
                        "Hoarse Adult Voice"
                    ], value="Medium Adult Female", label="Singing voice")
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

        with gr.Tab("TSAF Dashboard"):
            with gr.Row():
                stats_out = gr.Textbox(label="Descriptive Statistics", lines=10)
                trend_out = gr.Textbox(label="OLS Linear Trend", lines=8)
                adf_out = gr.Textbox(label="ADF Stationarity Test", lines=10)
            corr_out = gr.Textbox(label="ACF / PACF Suggestion", lines=5)
            tsa_table = gr.Dataframe(label="100 ms Frame Dataset", wrap=True)
            with gr.Row():
                tsa_plot_out = gr.Plot(label="RMS, SMA and Differencing")
                acf_plot_out = gr.Plot(label="Autocorrelation")
            forecast_plot_out = gr.Plot(label="ARIMA / SES / Holt Forecast")
            model_table_out = gr.Dataframe(label="Held-out Forecast Metrics")
            sarima_out = gr.Textbox(label="SARIMA Assessment")

        with gr.Tab("Viva Preparation"):
            gr.Markdown(viva_markdown())

    generate_lyrics_button.click(make_lyrics,[seed,genre,mood,line_count],lyrics)
    generate_button.click(generate,[lyrics,genre,speed,duration,voice,custom_voice],
                          [audio_out,waveform_out,tsa_table,stats_out,trend_out,adf_out,corr_out,
                           tsa_plot_out,acf_plot_out,forecast_plot_out,model_table_out,sarima_out,download_csv,hardware,active_profile])

if __name__ == "__main__":
    os.environ.setdefault("ACESTEP_API_URL", "http://127.0.0.1:8001")
    demo.launch(inbrowser=True)
