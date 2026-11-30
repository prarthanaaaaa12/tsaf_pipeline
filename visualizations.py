import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DARK="#0b1324"; PANEL="#111d32"; GOLD="#f4b942"; CYAN="#61d7d1"; PINK="#da7b93"

def style_ax(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax.xaxis.label.set_color("#cbd5e1"); ax.yaxis.label.set_color("#cbd5e1")
    ax.title.set_color("white")
    ax.grid(True,alpha=.12,color="#dbeafe")

def waveform_plot(wav, sr):
    fig,ax=plt.subplots(figsize=(10,2.2)); fig.patch.set_facecolor(DARK); style_ax(ax)
    t=np.arange(len(wav))/sr
    ax.plot(t,wav,color=CYAN,lw=.7); ax.fill_between(t,wav,color=CYAN,alpha=.12)
    ax.set_xlim(0,t[-1] if len(t) else 1); ax.set_ylim(-1,1); ax.set_xlabel("Time (seconds)"); ax.set_ylabel("Amplitude")
    fig.tight_layout(); return fig

def tsa_plots(rms, sma_short=None, sma_long=None, differenced=None):
    fig,axs=plt.subplots(2,2,figsize=(10,6)); fig.patch.set_facecolor(DARK)
    for ax in axs.ravel(): style_ax(ax)
    axs[0,0].plot(rms,color=CYAN,label="RMS"); axs[0,0].set_title("RMS Energy & Moving Averages")
    if sma_short is not None: axs[0,0].plot(sma_short,color=GOLD,lw=1.5,label="SMA 5")
    if sma_long is not None: axs[0,0].plot(sma_long,color=PINK,lw=1.5,label="SMA 15")
    axs[0,0].legend(facecolor=PANEL,labelcolor="white",fontsize=8)
    if differenced is not None:
        axs[0,1].plot(differenced,color=GOLD); axs[0,1].set_title("First Difference ΔRMS")
    else:
        axs[0,1].axis("off")
    axs[1,0].hist(rms,bins=20,color=CYAN,alpha=.8); axs[1,0].set_title("RMS Distribution")
    axs[1,1].set_title("Signal Dynamics")
    axs[1,1].plot(np.abs(rms-np.mean(rms)),color=PINK)
    fig.tight_layout(); return fig

def acf_pacf_plot(acf_result):
    fig,axs=plt.subplots(1,2,figsize=(10,3)); fig.patch.set_facecolor(DARK)
    for ax in axs: style_ax(ax)
    lags=acf_result["lags"]; band=acf_result["confidence_band"]
    axs[0].stem(lags,acf_result["acf"],linefmt=CYAN,markerfmt="o",basefmt="#64748b"); axs[0].axhspan(-band,band,color=GOLD,alpha=.12); axs[0].set_title("ACF")
    axs[1].stem(lags,acf_result["pacf"],linefmt=PINK,markerfmt="o",basefmt="#64748b"); axs[1].axhspan(-band,band,color=GOLD,alpha=.12); axs[1].set_title("PACF")
    fig.tight_layout(); return fig

def forecast_plot(train,test,forecasts,cut):
    fig,ax=plt.subplots(figsize=(10,3.5)); fig.patch.set_facecolor(DARK); style_ax(ax)
    ax.plot(np.arange(len(train)),train,color="#94a3b8",lw=1,label="Train")
    ti=np.arange(cut,cut+len(test)); ax.plot(ti,test,color=CYAN,lw=2,label="Actual")
    colors={"ARIMA":GOLD,"SES":"#60a5fa","Holt":"#c084fc"}
    for name, value in forecasts.items():
        if name not in colors:
            continue
        if not isinstance(value, (tuple, list)) or len(value) < 1:
            continue
        pred = value[0]
        ax.plot(ti,np.asarray(pred)[:len(ti)],color=colors[name],lw=1.5,label=name)
    ax.set_title("Chronological Forecast Evaluation") ; ax.set_xlabel("Frame"); ax.set_ylabel("RMS Energy")
    ax.legend(facecolor=PANEL,labelcolor="white",fontsize=8)
    fig.tight_layout(); return fig
