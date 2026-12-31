# Is this link a trap?

Paste an address. The app reads it as text (it never opens it), says if it looks like phishing and marks the suspicious letters.

| Tested on 3,386 phishing links of October - December 2026 and 8,536 ordinary pages | Caught, with 1.7% false alarms |
|---|---|
| Checklist of usual advice | 17.1% |
| Linear SVM | **77.6%** |

## Run it on your computer

You need Python 3.12. In this folder:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend.app:app --port 8000
```

Then open http://localhost:8000. To train again, run the tests or open the notebook:

```bash
pip install -r requirements-train.txt
python train/train.py            # downloads the data into data/raw
pytest
```

Training downloads 250 MB and takes about a minute and a half. PhishTank changes every hour, so a new training gives slightly other numbers.

## Data

- PhishTank, reports checked by people: https://www.phishtank.com
- PhiUSIIL Phishing URL, A. Prasad and S. Chandra, UCI, CC BY 4.0: https://archive.ics.uci.edu/dataset/967
- Common Crawl index, December 2026, a random sample of ordinary pages: https://commoncrawl.org
- Tranco list of the most visited sites, V. Le Pochat et al., 2019: https://tranco-list.eu

In PhiUSIIL every honest link starts with "https://www." and has no path. Both are removed, otherwise the model learns only that.

## Limits

"Looks ordinary" is not a promise. A hacked honest site has an honest address.

Code: MIT, Jamshid Erkinov. Live: https://jamshidbek-ml.work/phishing-url
