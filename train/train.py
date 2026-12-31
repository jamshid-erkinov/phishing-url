"""Train the phishing address model.

    python train/train.py          # download (80 MB, only the first time), train, test, write model/

Phishing: PhishTank (reports checked by people) and PhiUSIIL (A. Prasad, S. Chandra, UCI, CC BY 4.0).
Ordinary: PhiUSIIL home pages and a random sample of the web from the Common Crawl index.
Famous sites, also 30,000 of their home pages as ordinary ones: the Tranco list (V. Le Pochat et al., 2019).
PhishTank changes every hour, so a new download gives slightly different numbers.
"""
import json
import random
import re
import sys
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.features import ABUSED, KNOWN, SIZE, abused, clean, host_of, matrix, owner, soften  # noqa: E402

RAW = ROOT / "data" / "raw"
FILES = {"uci_967.zip": "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip",
         "phishtank.csv": "https://data.phishtank.com/data/online-valid.csv", "tranco.zip": "https://tranco-list.eu/top-1m.csv.zip"}
CRAWL = "https://data.commoncrawl.org/cc-index/collections/CC-MAIN-2026-51/indexes/cdx-{:05d}.gz"
TUNE_FROM, TEST_FROM = "2026-07-01", "2026-10-01"
FALSE_ALARMS = 0.02


def raw_file(name):
    path = RAW / name
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(FILES[name], path)
    return path


def crawl_piece(number):
    """Half a megabyte from a random place of one index file: about 150 sites, at most two pages of each."""
    rng, address = random.Random(number), CRAWL.format(number)
    with urllib.request.urlopen(urllib.request.Request(address, method="HEAD"), timeout=30) as r:
        begin = rng.randrange(int(r.headers["Content-Length"]) - 700_000)
    with urllib.request.urlopen(urllib.request.Request(address, headers={"Range": f"bytes={begin}-{begin + 500_000}"}), timeout=60) as r:
        data, sites = r.read(), {}
    for block in re.finditer(b"\x1f\x8b\x08", data):
        try:
            lines = zlib.decompressobj(31).decompress(data[block.start():]).decode("utf8", "ignore").split("\n")[:-1]
        except zlib.error:
            continue
        for line in lines:
            try:
                page = json.loads(line[line.index("{"):])
            except ValueError:
                continue
            if page.get("status") == "200" and "html" in page.get("mime", ""):
                sites.setdefault(line.split(")", 1)[0], []).append(page["url"])
    return [u for pages in sites.values() for u in rng.sample(pages, min(2, len(pages)))]


def crawl():
    path = RAW / "cc_urls.txt"
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(12) as pool:
            path.write_text("\n".join(u for piece in pool.map(crawl_piece, range(300)) for u in piece))
    return path.read_text().split("\n")


def write_known(top=100_000):
    with zipfile.ZipFile(raw_file("tranco.zip")) as z:
        names = pd.read_csv(z.open("top-1m.csv"), header=None, nrows=top)[1]
    KNOWN.parent.mkdir(exist_ok=True)
    KNOWN.write_text("\n".join(names))


def load():
    """Every address once, with its part: train, tune (summer 2026) or test (autumn 2026)."""
    tank = pd.read_csv(raw_file("phishtank.csv"), usecols=["url", "submission_time"])
    part = np.where(tank.submission_time < TUNE_FROM, "train", np.where(tank.submission_time < TEST_FROM, "tune", "test"))
    with zipfile.ZipFile(raw_file("uci_967.zip")) as z:
        old = pd.read_csv(z.open("PhiUSIIL_Phishing_URL_Dataset.csv"), usecols=["URL", "label"])
    d = pd.concat([pd.DataFrame({"url": tank.url, "bad": 1, "part": part, "source": "phishtank"}),
                   pd.DataFrame({"url": old.URL, "bad": 1 - old.label, "part": "train", "source": "phiusiil"}),
                   pd.DataFrame({"url": crawl(), "bad": 0, "part": "", "source": "crawl"}),
                   pd.DataFrame({"url": KNOWN.read_text().split()[:30_000], "bad": 0, "part": "", "source": "famous"})], ignore_index=True)
    d["text"] = d.url.map(clean)
    d["site"] = d.text.map(lambda t: ".".join(host_of(t).split(".")[-3:]))
    web = d.source.isin(["crawl", "famous"])  # ordinary pages are divided by site, so a site is never in two parts
    share = d.site[web].map(lambda s: zlib.crc32(s.encode()) % 10)
    d.loc[web, "part"] = np.where(share < 5, "train", np.where(share < 7, "tune", "test"))
    d = d.drop_duplicates("text")
    before = set(d.text[d.part == "train"].map(host_of))  # a host seen in training is not a fair test
    return d[(d.part == "train") | ~d.text.map(host_of).isin(before)].reset_index(drop=True)


def write_abused(train):
    """Famous sites that were used for phishing, learned from the training part only."""
    hosts = {}
    for text in train.text[train.bad == 1]:
        name, place, _ = owner(text)
        if place is not None and place <= 10_000:
            hosts.setdefault(name, []).append(host_of(text))
    # Five different hosts mean that strangers can open pages here. Google has many hosts of its own (docs, drive, sites), so it is set by hand.
    hosting = sorted(n for n, h in hosts.items() if len(set(h)) >= 5 and n != "google.com")
    often = sorted(h for n, some in hosts.items() if n not in hosting for h in set(some) if some.count(h) >= 5)
    ABUSED.write_text(json.dumps({"hosting": hosting, "hosts": often}))
    abused.cache_clear()


def fit(train):
    """A linear SVM on pieces of 2-5 letters. Ordinary inner pages are few, so each counts more."""
    weight = train.source.map({"crawl": 5.0, "famous": 3.0}).fillna(1.0)
    return LinearSVC(C=0.5, class_weight="balanced", random_state=0).fit(matrix(train.text), train.bad, sample_weight=weight)


def checklist(text):
    """Baseline: the advice people get. One point for each bad sign."""
    host = host_of(text)
    return (bool(re.fullmatch(r"[\d.]+", host)) + ("@" in text) + (host.count(".") >= 3) + (host.count("-") >= 2) + (len(text) > 60) + (len(host) > 28)
            + (sum(c.isdigit() for c in host) >= 4) + bool(re.search(r"login|signin|secure|verify|account|update|wallet|bank|support", text)))


def border(bad, points, false=FALSE_ALARMS):
    """The lowest border that stops at most 2% of ordinary addresses."""
    ordinary = np.sort(points[bad == 0])
    return float(ordinary[int(len(ordinary) * (1 - false))]) + 1e-6


def main():
    write_known()
    d = load()
    train, tune, test = (d[d.part == p] for p in ("train", "tune", "test"))
    famous, tune, test = test[test.source == "famous"], tune[tune.source != "famous"], test[test.source != "famous"]
    write_abused(train)
    svm = fit(train)
    points, simple = {}, {}
    for name, part in (("tune", tune), ("test", test)):
        points[name], simple[name] = svm.decision_function(matrix(part.text)), part.text.map(checklist).to_numpy()
    raw = points["test"]
    level = border(tune.bad.to_numpy(), points["tune"])
    unsure = border(tune.bad.to_numpy(), points["tune"], 0.08)  # between the two borders the page says "be careful"
    bad = test.bad.to_numpy()
    soft = lambda part, p: np.array([soften(t, x, level, unsure) for t, x in zip(part.text, p)])  # noqa: E731
    points["test"] = soft(test, raw)
    stop = points["test"] > level
    false = stop[bad == 0].mean()
    simple_caught = np.interp(false, *roc_curve(bad, simple["test"])[:2])  # the checklist with exactly as many false alarms
    free = test.text.map(lambda t: owner(t)[1] is not None and owner(t)[2] > 0).to_numpy()
    facts = {"train": len(train), "train_bad": int(train.bad.sum()), "test": len(test), "test_bad": int(bad.sum()), "test_good": int((1 - bad).sum()),
             "caught": stop[bad == 1].mean() * 100, "false": false * 100, "auc": roc_auc_score(bad, points["test"]) * 100, "letters_caught": (raw > level)[bad == 1].mean() * 100, "letters_false": (raw > level)[bad == 0].mean() * 100,
             "base_caught": simple_caught * 100, "base_auc": roc_auc_score(bad, simple["test"]) * 100,
             "hosted": free[bad == 1].mean() * 100, "hosted_caught": stop[(bad == 1) & free].mean() * 100, "own_caught": stop[(bad == 1) & ~free].mean() * 100}
    facts["famous_false"] = (soft(famous, svm.decision_function(matrix(famous.text))) > level).mean() * 100
    facts = {k: float(v) for k, v in facts.items()}
    print(json.dumps(facts, indent=1))
    show = lambda rows: test.url[rows].sample(min(8, int(rows.sum())), random_state=0).tolist()  # noqa: E731
    print("false alarms:", *show(stop & (bad == 0)), "missed:", *show(~stop & (bad == 1)), sep="\n  ")
    np.savez_compressed(ROOT / "model" / "svm.npz", letters=svm.coef_[0][:SIZE].astype("float16"), extra=svm.coef_[0][SIZE:], start=svm.intercept_[0])
    (ROOT / "model" / "report.json").write_text(json.dumps({"facts": facts, "level": level, "unsure": unsure}, indent=1))


if __name__ == "__main__":
    main()
