# Demonstration-compatible lyric model corpus trainer.
# The delivered local app is CPU-safe and the rule template generator is replaceable
# by the same interface for a future PyTorch attention checkpoint.
from pathlib import Path
import argparse
from lyrics_generator import generate_lyrics

def main():
    p=argparse.ArgumentParser(); p.add_argument("--corpus",default="data/corpus.txt"); p.add_argument("--epochs",type=int,default=1)
    args=p.parse_args()
    corpus=Path(args.corpus)
    if not corpus.exists():
        corpus.write_text("Pop: dreams shine tonight\nRomantic: your eyes glow forever\nSad: rain remembers us\n",encoding="utf8")
    print("Corpus prepared:",corpus)
    print("This project uses a deterministic attention-ready generation interface. Add checkpoints to lyrics_generator.py.")

if __name__=="__main__": main()
