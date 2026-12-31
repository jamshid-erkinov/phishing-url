"""Is this link phishing? API and page. The address is only read as text, never opened.   uvicorn backend.app:app"""
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .features import clean, extra, host_of, owner, soften, vectorizer

ROOT = Path(__file__).resolve().parent.parent
# "async def" everywhere: requests run one after another, so a model is never loaded twice at the same time
app = FastAPI(title="Phishing address")


class Address(BaseModel):
    url: str = Field(min_length=4, max_length=2000)


@lru_cache(maxsize=1)
def svm():
    m = np.load(ROOT / "model" / "svm.npz")
    return m["letters"].astype("float32"), m["extra"], float(m["start"])


@lru_cache(maxsize=1)
def report_data():
    return json.loads((ROOT / "model" / "report.json").read_text())


@app.get("/api/report")
async def report():
    return report_data()


def heat(text, letters):
    """How much every letter pushes the answer towards phishing: the sum over all the pieces it is part of."""
    marked, warm = "^" + text, np.zeros(len(text) + 1)
    pieces = [(i, n) for n in range(2, 6) for i in range(len(marked) - n + 1)]
    for (i, n), row in zip(pieces, one_piece([marked[i:i + n] for i, n in pieces])):
        warm[i:i + n] += letters[row[0]] * row[1] / n
    return warm[1:]


def one_piece(pieces):
    """Column number and sign of single letter pieces in the hashed table."""
    from sklearn.utils import murmurhash3_32
    for p in pieces:
        h = murmurhash3_32(p.encode(), seed=0)
        yield abs(h) % vectorizer.n_features, 1 if h >= 0 else -1


@app.post("/api/predict")
async def predict(address: Address):
    text = clean(address.url)
    host = host_of(text)
    if re.search(r"\s", address.url.strip()) or not re.fullmatch(r"[^\s.]+(\.[^\s.]+)+", host):
        raise HTTPException(422, "not_url")
    letters, more, begin = svm()
    points = float((vectorizer.transform(["^" + text]) @ letters)[0] + np.array(extra(text), float) * 0.3 @ more + begin)
    r = report_data()
    points = soften(text, points, r["level"], r["unsure"])
    name, place, before = owner(text)
    warm = heat(text, letters)
    warm = np.convolve(np.pad(warm, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    warm = np.clip(warm / max(np.abs(warm).max(), 1e-9), 0, 1)
    return {"answer": "phishing" if points > r["level"] else "unsure" if points > r["unsure"] else "ordinary", "points": points - r["level"],
            "text": text, "heat": warm.round(2).tolist(), "host": host, "site": name, "place": place, "inside": name is not None and before > 0}


app.mount("/", StaticFiles(directory=ROOT / "static", html=True))
