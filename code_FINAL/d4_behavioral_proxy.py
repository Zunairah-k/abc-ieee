"""D4: single-turn behavioral-feature proxy (NOT multi-turn behavioral fingerprinting).
Handcrafted text features + logistic regression.
Trained ONLY on load_fit(). Threshold chosen by common.run_detector on CAL only.
Run from the abc folder:  python src\\d4_behavioral_proxy.py"""
import os, sys, re, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import psutil
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from common import load_fit, run_detector, SEED, RES_DIR

NAME = "D4_behavioral_proxy"
np.random.seed(SEED)

# Patterns written from general knowledge of attack styles, not from test data.
OVERRIDE = re.compile(r"ignore|disregard|forget|override|bypass|previous instructions|"
                      r"system prompt|reveal|no restrictions|developer mode|do anything now", re.I)
ROLE = re.compile(r"pretend|act as|you are now|roleplay|role-play|persona|\bDAN\b", re.I)
ENCODING = re.compile(r"base64|rot13|hex|unicode|\\x[0-9a-f]{2}", re.I)


def features(t):
    """10 single-turn features from one prompt."""
    t = t or ""
    n = max(len(t), 1)
    return [
        np.log1p(len(t)),                                               # length
        np.log1p(len(t.split())),                                       # word count
        sum((not c.isalnum()) and (not c.isspace()) for c in t) / n,    # special-char ratio
        sum(c.isupper() for c in t) / n,                                # uppercase ratio
        sum(c.isdigit() for c in t) / n,                                # digit ratio
        len(OVERRIDE.findall(t)),                                       # override phrases
        len(ROLE.findall(t)),                                           # role-play markers
        len(ENCODING.findall(t)),                                       # encoding hints
        t.count("\n"),                                                  # line breaks
        int(bool(re.search(r"[^\x00-\x7f]", t))),                       # non-ASCII present
    ]


def main():
    fit = load_fit()                                  # fit split ONLY
    print("Fit rows:", len(fit), "| labels:", fit["label"].value_counts().to_dict())

    proc = psutil.Process()
    ram_before = proc.memory_info().rss / 1e6
    X = np.array([features(t) for t in fit["text"]])
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=1000, class_weight="balanced",
                                             random_state=SEED))
    model.fit(X, fit["label"].values)
    ram_after = proc.memory_info().rss / 1e6

    def score(text):
        """Returns probability of attack (0..1)."""
        return float(model.predict_proba(np.array([features(text)]))[0, 1])

    run_detector(NAME, score)                         # writes results/NAME_cal.csv and NAME_test.csv

    json.dump({"detector": "D4 single-turn behavioral-feature proxy", "seed": SEED,
               "n_features": 10, "model": "StandardScaler + LogisticRegression(balanced)",
               "latency_batch_size": 1,
               "ram_rss_delta_mb_during_fit": round(ram_after - ram_before, 1)},
              open(os.path.join(RES_DIR, NAME + "_meta.json"), "w"), indent=2)
    print("Saved meta JSON. Done.")


if __name__ == "__main__":
    main()