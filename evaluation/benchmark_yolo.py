import argparse
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

from dotenv import load_dotenv

from app.preprocessing import preprocess
from app.yolo_service import YoloService


def main():
    parser = argparse.ArgumentParser(description="Benchmark warmed YOLO inference")
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    load_dotenv()
    model = YoloService(os.getenv("YOLO_MODEL", "yolo26n.pt"))
    frames = [preprocess(path.read_bytes())[0] for path in args.images]
    for frame in frames:
        model.detect(frame)
    durations = []
    for _ in range(args.rounds):
        for frame in frames:
            started = perf_counter()
            model.detect(frame)
            durations.append(perf_counter() - started)
    print(f"frames={len(durations)} mean_ms={mean(durations) * 1000:.2f} fps={len(durations) / sum(durations):.2f}")


if __name__ == "__main__":
    main()
