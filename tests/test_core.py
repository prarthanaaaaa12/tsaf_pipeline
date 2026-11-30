def test_project_imports():
    import sys
    sys.path.insert(0, ".")
    from music_generator import generate_song
    from time_series import ols_trend
    wav,sr=generate_song("dream\nshine","Sad","Slow",6.0,"Indian Female")
    assert sr==24000 and len(wav)==144000
    assert ols_trend([0.1]*10)["classification"]=="Stable"
