"""An address as the model reads it. Only text: nothing here ever opens the address."""
import html
import json
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer

KNOWN = Path(__file__).resolve().parent.parent / "model" / "known.txt"
ABUSED = KNOWN.with_name("abused.json")
SIZE = 2 ** 18
vectorizer = HashingVectorizer(analyzer="char", ngram_range=(2, 5), n_features=SIZE, binary=True, lowercase=False, norm="l2", dtype=np.float32)


def clean(url):
    """No http(s) and no www: in the training data they give away the answer, in life they mean nothing."""
    url = unquote(html.unescape(url.strip().lower()))
    url = re.sub(r"^\w+://", "", url)
    url = re.sub(r"^www\.", "", url)
    host, slash, path = url.partition("/")
    return (host + "/" + path)[:200]


def host_of(text):
    return re.split(r"[/?#]", text)[0].rsplit("@")[-1].split(":")[0]


@lru_cache(maxsize=1)
def known_sites():
    return {name: place for place, name in enumerate(KNOWN.read_text().split(), 1)}


def owner(text):
    """The part of the host that somebody had to register, if it is one of the 100,000 most visited sites."""
    parts = host_of(text).split(".")
    for i in range(len(parts) - 1):
        name = ".".join(parts[i:])
        if name in known_sites():
            return name, known_sites()[name], i  # i = how many names stand before it
    return None, None, len(parts)


def extra(text):
    """What letters cannot say: is the site famous, and is the address on somebody's free hosting?"""
    _, place, before = owner(text)
    host = host_of(text)
    return [place is not None and place <= 1_000, place is not None and place <= 10_000, place is not None, place is not None and before > 0,
            bool(re.fullmatch(r"[\d.]+", host)), "@" in text, text.endswith("/") and text.count("/") == 1]


@lru_cache(maxsize=1)
def abused():
    return {k: set(v) for k, v in json.loads(ABUSED.read_text()).items()}


def soften(text, points, level, unsure):
    """Pages of a famous site often look bad by letters alone ("accounts.google.com/signin"). On weebly.com anybody can open
    a page, on google.com nobody can add a new host. So a famous site without free hosting is trusted, unless this very host
    was used for phishing before (docs.google.com, bit.ly): then the answer is "be careful"."""
    name, place, _ = owner(text)
    if place is None or place > 10_000 or name in abused()["hosting"]:
        return points
    return min(points, level - 0.01 if host_of(text) in abused()["hosts"] else unsure - 0.01)


def matrix(texts):
    letters = vectorizer.transform("^" + t for t in texts)
    return sp.hstack([letters, sp.csr_matrix(np.array([extra(t) for t in texts], dtype="float32") * 0.3)], format="csr")
