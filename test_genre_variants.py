import soundfile as sf
import numpy as np
from music_generator import generate_song

def main():
    genres = ["Pop", "Rock", "Lo-fi", "Jazz", "Sad", "Upbeat", "EDM", "Rap", "Hindi Film", "Carnatic - Mohanam"]
    rows = []
    for genre in genres:
        wav, sr = generate_song("dreams shine bright\nwe can fly tonight", genre, "Medium", 6, "Indian Female 1 (Priya)")
        name = "distinct_" + genre.replace(" ", "_").replace("-", "_") + ".wav"
        sf.write(name, wav, sr)
        rows.append((genre, round(float(np.sqrt(np.mean(wav * wav))), 5)))
    print(rows)

if __name__ == "__main__":
    main()
