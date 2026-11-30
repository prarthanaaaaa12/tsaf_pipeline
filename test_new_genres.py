import sys
import soundfile as sf
import numpy as np
sys.path.insert(0, r"C:\Users\Admin\Desktop\TSAF\LyricLab_AI")
from music_generator import generate_song

def main():
    genres = ["Rock", "Jazz", "Lo-fi", "EDM", "Classical", "Rap", "Hindi Film", "Carnatic - Mohanam", "Sad", "Bollywood Dance"]
    rows = []
    for genre in genres:
        wav, sr = generate_song("dreams shine bright\nwe can fly tonight", genre, "Medium", 6, "Medium Adult Female")
        name = "new_" + genre.replace(" ", "_").replace("-", "_") + ".wav"
        sf.write(name, wav, sr)
        rows.append((genre, round(float(np.sqrt(np.mean(wav * wav))), 5)))
    print(rows)

if __name__ == "__main__":
    main()
