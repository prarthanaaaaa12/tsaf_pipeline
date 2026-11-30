import os, tempfile
import numpy as np
from music_generator import generate_song
from audio_processor import extract_features, write_wav
from time_series import adf_report, ols_trend, sma, acf_pacf
from forecasting import fit_forecasts

def test_end_to_end():
    wav,sr=generate_song("dreams shine bright\nwe can fly tonight","Pop","Medium",6.0,"Medium Adult Female")
    assert len(wav)==sr*6
    df=extract_features(wav,sr)
    assert len(df)>=50
    y=df.rms_energy.to_numpy()
    assert np.isfinite(y).all()
    assert ols_trend(y)["classification"] in ("Crescendo","Decrescendo","Stable")
    assert len(sma(y,5))==len(y)
    acf_pacf(y)
    results,forecasts,cut=fit_forecasts(y)
    assert "ARIMA" in results

if __name__=="__main__":
    test_end_to_end(); print("LyricLab end-to-end pipeline passed")
