"""Prepare the text embeddings for a simulation or trial application."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "simulation"))
from textlaw import draw_text, sentences

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def field(filename, name):
    with (ROOT / "data" / filename).open(newline="", encoding="utf-8-sig") as f:
        return [row[name] for row in csv.DictReader(f)]


def synthetic_text(rep):
    _, phrase, code = draw_text(rep)
    return sentences(phrase, code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["synthetic", "brighten", "applications"])
    parser.add_argument("--replicates", type=int, default=500)
    parser.add_argument("--cache", type=Path, default=ROOT/"cache")
    parser.add_argument("--model", type=Path, help="Local snapshot of the MiniLM model")
    parser.add_argument("--apple-binary", type=Path, help="Apple sentence encoder for the supplementary simulations")
    args = parser.parse_args()
    if args.apple_binary and args.study != "synthetic":
        parser.error("The Apple encoder is used for synthetic text.")
    if args.replicates < 1:
        parser.error("Use at least one replicate.")
    if args.apple_binary:
        def encode(strings):
            result = subprocess.run([str(args.apple_binary.resolve())], input=json.dumps(strings).encode(),
                                    stdout=subprocess.PIPE, check=True)
            return np.frombuffer(result.stdout, dtype="<f4").reshape(len(strings), 512)
        tag = "apple"
    else:
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(3 if args.study == "applications" else 4)
        model = (SentenceTransformer(str(args.model.resolve()), device="cpu", local_files_only=True)
                 if args.model else SentenceTransformer(MODEL, revision=REVISION, device="cpu"))
        tag = "minilm"

        def encode(strings):
            clinical = args.study == "applications"
            return model.encode(strings, normalize_embeddings=clinical, batch_size=32 if clinical else 64,
                                convert_to_numpy=True, show_progress_bar=False)

    if args.study == "applications":
        folder = args.cache / "applications"
        folder.mkdir(parents=True, exist_ok=True)
        fields = [("Brighten data.csv", "download_reason"), ("CGM_full.csv", "X_conditions_0m"),
                  ("CGM_full.csv", "X_medications_0m")]
        for filename, column in fields:
            with NamedTemporaryFile(dir=folder, delete=False, mode="w") as f:
                np.savetxt(f, encode(field(filename, column)), delimiter=",")
            os.replace(f.name, folder / (column + ".csv"))
        return
    folder = args.cache / tag / args.study
    folder.mkdir(parents=True, exist_ok=True)
    if args.study == "brighten":
        jobs = [("profiles", field("Brighten data.csv", "download_reason"))]
    else:
        jobs = ((f"{rep:04d}", synthetic_text(rep)) for rep in range(args.replicates))
    for name, strings in jobs:
        target = folder / (name + ".npy")
        unique, inverse = np.unique(strings, return_inverse=True)
        values = encode(unique.tolist())[inverse].astype("float32")
        with NamedTemporaryFile(dir=folder, delete=False) as f:
            np.save(f, values, allow_pickle=False)
        os.replace(f.name, target)


if __name__ == "__main__":
    main()
