import ast
import csv
import hashlib
import io
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

FILES = json.loads(Path(__file__).with_name("release.json").read_text())


def checksum(path):
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, (file_id, expected) in FILES.items():
        path = root / name
        if not path.exists():
            temp = path.with_suffix(".part")
            url = f"https://ndownloader.figshare.com/files/{file_id}"
            with urlopen(url, timeout=120) as src, temp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if checksum(temp) != expected:
                raise ValueError(f"download checksum mismatch for {name}")
            temp.replace(path)
        elif checksum(path) != expected:
            raise ValueError(f"checksum mismatch for {path}")
    conditions = json.loads((root / "release_conditions.json").read_text())
    evidence = json.loads((root / "release_evidences.json").read_text())
    questions = [k for k, v in evidence.items() if v["data_type"] == "B"]
    return conditions, questions


@dataclass
class Patients:
    intake: np.ndarray
    answers: np.ndarray
    labels: np.ndarray
    differential: np.ndarray
    indices: np.ndarray

    def __getitem__(self, index):
        return Patients(*(v[index] for v in vars(self).values()))


def sample(root, split, count, conditions, questions, rng):
    labels = {v["condition_name"]: i for i, v in enumerate(conditions.values())}
    keys = {q: i for i, q in enumerate(questions)}
    intake = np.empty((count, 3), dtype=int)
    answers = np.zeros((count, len(keys)), dtype=bool)
    y = np.empty(count, dtype=int)
    weights = np.zeros((count, len(labels)))
    with ZipFile(root / f"release_{split}_patients.zip") as archive:
        (name,) = archive.namelist()
        with archive.open(name) as stream:
            total = sum(1 for _ in stream) - 1
        indices = rng.choice(total, count, replace=False)
        selected = {idx: i for i, idx in enumerate(indices)}
        with archive.open(name) as stream:
            rows = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))
            for idx, row in enumerate(rows):
                if idx not in selected:
                    continue
                i = selected.pop(idx)
                initial = keys[row["INITIAL_EVIDENCE"]]
                intake[i] = int(row["AGE"]), int(row["SEX"] == "F"), initial
                for token in ast.literal_eval(row["EVIDENCES"]):
                    if token in keys:
                        answers[i, keys[token]] = True
                if not answers[i, initial]:
                    raise ValueError("initial finding missing from evidence")
                y[i] = labels[row["PATHOLOGY"]]
                for disease, mass in ast.literal_eval(row["DIFFERENTIAL_DIAGNOSIS"]):
                    if mass > 0.01:
                        weights[i, labels[disease]] = mass
                if not weights[i, y[i]]:
                    weights[i, y[i]] = 0.01
        if selected:
            raise ValueError("unexpected patient file layout")
    weights /= weights.sum(axis=1, keepdims=True)
    return Patients(intake, answers, y, weights, indices)


if __name__ == "__main__":
    prepare(Path("data/ddxplus"))
