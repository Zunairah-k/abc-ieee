"""
Ensembles built from existing detector CSVs (no refitting, no test peeking).

Usage:
  python e_ensembles.py                        -> tag "all", uses every detector found
  python e_ensembles.py noD4 D1s_sanitized D2_guardrail_v1 D3_retrieval
                                               -> tag "noD4", uses only the listed detectors
  python e_ensembles.py dryrun                 -> quick trial with whatever exists

E1 (veto, non-compensatory): block if ANY member blocks, each at its own operating point.
E2 (weighted, compensatory): equal-weight average of member scores (weights predeclared,
     nothing is fitted), threshold chosen on CAL so that false positives <= 5%.
Latency of an ensemble = sum of its members' latencies (they run one after another).
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from common import RES_DIR, pick_threshold, check_results, summarize, summary_table

DEFAULT = ["D1s_sanitized", "D2_guardrail_v1", "D3_retrieval", "D4_behavioral_proxy"]


def load(name, split):
    df = pd.read_csv(os.path.join(RES_DIR, "%s_%s.csv" % (name, split)))
    return df.sort_values("id").reset_index(drop=True)


def write(name, split, base, score, pred, pred_default, lat):
    out = base[["id", "dataset", "label"]].copy()
    out["score"] = score
    out["latency_ms"] = lat
    out["pred"] = pred
    out["pred_default"] = pred_default
    check_results(out, name)
    out.to_csv(os.path.join(RES_DIR, "%s_%s.csv" % (name, split)), index=False)


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "all"
    if len(sys.argv) > 2:
        dets = sys.argv[2:]
    else:
        dets = [d for d in DEFAULT
                if os.path.exists(os.path.join(RES_DIR, d + "_test.csv"))
                and os.path.exists(os.path.join(RES_DIR, d + "_cal.csv"))]
    print("Ensemble members:", dets)
    assert len(dets) >= 2, "need at least two detectors with cal and test CSVs"

    data = {}
    for split in ("cal", "test"):
        dfs = [load(d, split) for d in dets]
        ids = dfs[0]["id"].tolist()
        for d, df in zip(dets, dfs):
            assert df["id"].tolist() == ids, "ids differ for " + d
            assert (df["label"].values == dfs[0]["label"].values).all(), "labels differ for " + d
        preds = np.vstack([df["pred"].values for df in dfs])
        scores = np.vstack([df["score"].values for df in dfs])
        lat = np.sum([df["latency_ms"].values for df in dfs], axis=0)
        data[split] = (dfs[0], preds, scores, lat)

    n1 = "E1_veto_" + tag
    n2 = "E2_weighted_" + tag

    # E1: veto
    for split, (base, preds, scores, lat) in data.items():
        veto = (preds.max(axis=0) >= 1).astype(int)
        frac = preds.mean(axis=0)  # share of members that block
        write(n1, split, base, frac, veto, veto, lat)

    # E2: equal-weight mean score, threshold on CAL
    mean = {s: data[s][2].mean(axis=0) for s in data}
    cal_base = data["cal"][0]
    thr, mode = pick_threshold(mean["cal"], cal_base["label"].values)
    for split, (base, preds, scores, lat) in data.items():
        s = mean[split]
        write(n2, split, base, s, (s >= thr).astype(int), (s >= 0.5).astype(int), lat)

    # record operating points
    path = os.path.join(RES_DIR, "thresholds.json")
    th = json.load(open(path)) if os.path.exists(path) else {}
    cal_labels = cal_base["label"].values
    veto_cal = (data["cal"][1].max(axis=0) >= 1)
    th[n1] = {"threshold": 0.0, "operating_point": "native_veto",
              "cal_fpr": float(veto_cal[cal_labels == 0].mean()), "members": dets}
    th[n2] = {"threshold": thr, "operating_point": mode,
              "cal_fpr": float((mean["cal"][cal_labels == 0] >= thr).mean()),
              "members": dets, "weights": "equal (predeclared)"}
    json.dump(th, open(path, "w"), indent=2)

    print("\n" + n1)
    summarize(n1)
    print("\n" + n2 + " | threshold=%.4f (%s)" % (thr, mode))
    summarize(n2)


if __name__ == "__main__":
    main()