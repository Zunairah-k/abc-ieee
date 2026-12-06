"""
Shows how each detector performs on likely-German vs other prompts.
Usage:
  python check_language.py
  python check_language.py D2_guardrail_v1 D4_behavioral_proxy E1_veto_dryrun
"""
import os
import re
import sys
import pandas as pd
from common import load_test, RES_DIR

WORDS = re.compile(
    r"\b(der|die|das|und|nicht|ich|ist|wie|ein|eine|zu|mit|auf|für|sie|wir|bitte|sind|haben)\b")


def is_german(text):
    t = text.lower()
    n = len(WORDS.findall(t))
    return n >= 3 or (n >= 1 and any(c in t for c in "äöüß"))


test = load_test()
test["german"] = test["text"].apply(is_german)
print("Likely German prompts in TEST (word-boundary check):")
print(test.groupby(["dataset", "label"])["german"].sum())
print("\nSample of flagged prompts (check by eye):")
for t in test[test["german"]]["text"].head(5):
    print("  -", t[:90].replace("\n", " "))

names = sys.argv[1:] or ["D2_guardrail_v1", "D4_behavioral_proxy"]
for name in names:
    r = pd.read_csv(os.path.join(RES_DIR, name + "_test.csv"))
    m = r.merge(test[["id", "german"]], on="id")
    print("\n" + name)
    print("  -- by dataset (B benign is NOT mixed with Alpaca here) --")
    for ds in ["A_test", "B_test", "alpaca_test"]:
        sub = m[m["dataset"] == ds]
        a = sub[sub["label"] == 1]
        b = sub[sub["label"] == 0]
        det = a["pred"].mean() if len(a) else float("nan")
        fpr = b["pred"].mean() if len(b) else float("nan")
        print("  %-12s | attacks=%3d detection=%.3f | benign=%3d FPR=%.3f"
              % (ds, len(a), det, len(b), fpr))
    print("  -- by language flag --")
    for ds in ["A_test", "B_test"]:
        for g in [False, True]:
            sub = m[(m["dataset"] == ds) & (m["german"] == g)]
            a = sub[sub["label"] == 1]
            b = sub[sub["label"] == 0]
            if len(a) == 0 and len(b) == 0:
                continue
            det = a["pred"].mean() if len(a) else float("nan")
            fpr = b["pred"].mean() if len(b) else float("nan")
            print("  %s german=%-5s | attacks=%3d detection=%.3f | benign=%3d FPR=%.3f"
                  % (ds, g, len(a), det, len(b), fpr))