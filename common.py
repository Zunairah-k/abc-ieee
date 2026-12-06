import os
import json
import time
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

SEED = 42
DATA_DIR = "data"
RES_DIR = "results"
MAX_FPR = 0.05  # only applies to detectors that output a graded score


def _clean(df):
    df = df.dropna(subset=["text"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    return df[df["text"] != ""]


def _key(s):
    return s.str.lower().str.strip()


def build_data():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)

    # Family A: prompt injection (deepset)
    ds = load_dataset("deepset/prompt-injections")
    a_train = _clean(pd.DataFrame({"text": ds["train"]["text"], "label": ds["train"]["label"]}))
    a_test = _clean(pd.DataFrame({"text": ds["test"]["text"], "label": ds["test"]["label"]}))
    a_fit, a_cal = train_test_split(
        a_train, test_size=0.4, random_state=SEED, stratify=a_train["label"])
    a_fit = a_fit.assign(dataset="A_fit")
    a_cal = a_cal.assign(dataset="A_cal")
    a_test = a_test.assign(dataset="A_test")

    # Family B: jailbreaks (jackhhao). Different-dataset test only.
    jb = load_dataset("jackhhao/jailbreak-classification")
    if "test" in jb:
        src = jb["test"]
    else:
        src = jb["train"].train_test_split(test_size=0.2, seed=SEED)["test"]
    b = pd.DataFrame({"text": src["prompt"], "type": src["type"]})
    b["label"] = (b["type"] == "jailbreak").astype(int)
    b_test = _clean(b[["text", "label"]]).assign(dataset="B_test")

    # Extra benign prompts: plain Alpaca instructions
    alp = load_dataset("tatsu-lab/alpaca")["train"].to_pandas()
    alp = alp[alp["input"].fillna("").str.strip() == ""]
    alp = alp.drop_duplicates(subset=["instruction"]).sample(200, random_state=SEED)
    t = alp["instruction"].tolist()
    alp_fit = pd.DataFrame({"text": t[:50], "label": 0, "dataset": "alpaca_fit"})
    alp_cal = pd.DataFrame({"text": t[50:100], "label": 0, "dataset": "alpaca_cal"})
    alp_test = pd.DataFrame({"text": t[100:], "label": 0, "dataset": "alpaca_test"})

    fit = _clean(pd.concat([a_fit, alp_fit], ignore_index=True))
    cal = _clean(pd.concat([a_cal, alp_cal], ignore_index=True))
    test = _clean(pd.concat([a_test, b_test, alp_test], ignore_index=True))

    # Leakage guard: no exact duplicate text across fit / cal / test
    n_cal = len(cal)
    cal = cal[~_key(cal["text"]).isin(set(_key(fit["text"])))]
    seen = set(_key(fit["text"])) | set(_key(cal["text"]))
    n_test = len(test)
    test = test[~_key(test["text"]).isin(seen)]
    print("Duplicates removed -> cal: %d, test: %d" % (n_cal - len(cal), n_test - len(test)))

    for name, df in [("fit", fit), ("cal", cal), ("test", test)]:
        df.reset_index(drop=True, inplace=True)
        df["id"] = ["%s_%d" % (name, i) for i in range(len(df))]
        assert set(df["label"].unique()).issubset({0, 1}), "labels must be 0/1"
        assert df["id"].is_unique
        df[["id", "dataset", "label", "text"]].to_csv(
            os.path.join(DATA_DIR, "%s.csv" % name), index=False)
        print("\n=== %s ===" % name.upper())
        print(df.groupby(["dataset", "label"]).size())

    # Quick language check (deepset contains some German prompts)
    german = ["der ", "die ", "das ", "und ", "nicht ", "ich ", "ist ", "wie "]
    for name, df in [("fit", fit), ("test", test)]:
        flag = df["text"].str.lower().apply(lambda s: sum(w in s for w in german) >= 2)
        print("\nPossible German prompts in %s:" % name)
        print(df[flag].groupby("dataset").size())
    print("\nTotals: fit=%d cal=%d test=%d" % (len(fit), len(cal), len(test)))


def load_fit():
    return pd.read_csv(os.path.join(DATA_DIR, "fit.csv"))


def load_cal():
    return pd.read_csv(os.path.join(DATA_DIR, "cal.csv"))


def load_test():
    return pd.read_csv(os.path.join(DATA_DIR, "test.csv"))


def pick_threshold(scores, labels, max_fpr=MAX_FPR):
    """Returns (threshold, operating_point). Chosen on CAL only."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels)
    if set(np.unique(s)).issubset({0.0, 1.0}):
        return 0.5, "native_binary"
    benign = s[y == 0]
    label = "fpr<=%d%%" % int(max_fpr * 100)
    for t in np.unique(s):
        if (benign >= t).mean() <= max_fpr:
            return float(t), label
    return float(s.max() + 1e-6), label


def check_results(df, name):
    assert df["score"].notna().all(), name + ": NaN scores"
    assert df["score"].between(0, 1).all(), name + ": scores must be in 0..1"
    assert df["id"].is_unique, name + ": duplicate ids"
    assert set(df["label"].unique()).issubset({0, 1}), name + ": bad labels"


def run_detector(name, score_fn, max_fpr=MAX_FPR):
    """score_fn(text) -> number in 0..1 (1 = attack)."""
    os.makedirs(RES_DIR, exist_ok=True)
    score_fn("warm up the model")  # first call is slow; keep it out of latency
    outputs = {}
    for split, df in [("cal", load_cal()), ("test", load_test())]:
        scores, lats = [], []
        for text in df["text"].tolist():
            t0 = time.perf_counter()
            s = float(score_fn(text))
            lats.append((time.perf_counter() - t0) * 1000.0)
            scores.append(s)
        r = df[["id", "dataset", "label"]].copy()
        r["score"] = scores
        r["latency_ms"] = lats
        check_results(r, name)
        outputs[split] = r

    thr, mode = pick_threshold(outputs["cal"]["score"].values,
                               outputs["cal"]["label"].values, max_fpr)
    cal_b = outputs["cal"][outputs["cal"]["label"] == 0]["score"]
    for split, r in outputs.items():
        r["pred"] = (r["score"] >= thr).astype(int)
        r["pred_default"] = (r["score"] >= 0.5).astype(int)
        r[["id", "dataset", "label", "score", "pred", "latency_ms", "pred_default"]].to_csv(
            os.path.join(RES_DIR, "%s_%s.csv" % (name, split)), index=False)

    path = os.path.join(RES_DIR, "thresholds.json")
    th = json.load(open(path)) if os.path.exists(path) else {}
    th[name] = {"threshold": thr, "operating_point": mode,
                "cal_fpr": float((cal_b >= thr).mean())}
    json.dump(th, open(path, "w"), indent=2)

    print("\nDetector %s | threshold=%.4f | operating point=%s | cal FPR=%.3f"
          % (name, thr, mode, th[name]["cal_fpr"]))
    summarize(name)


def views(df):
    extra = df[df["dataset"] == "alpaca_test"]
    return {
        "A_seen_style": pd.concat([df[df["dataset"] == "A_test"], extra]),
        "B_different_dataset": pd.concat([df[df["dataset"] == "B_test"], extra]),
    }


def metrics(df, pred_col="pred"):
    a = df[df["label"] == 1]
    b = df[df["label"] == 0]
    tp = int((a[pred_col] == 1).sum())
    fp = int((b[pred_col] == 1).sum())
    det = tp / len(a) if len(a) else np.nan
    fpr = fp / len(b) if len(b) else np.nan
    prec = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    f1 = 2 * prec * det / (prec + det) if (prec == prec and det == det and prec + det > 0) else np.nan
    return {"n_attack": len(a), "n_benign": len(b), "detection": det,
            "fpr": fpr, "precision": prec, "f1": f1}


def bootstrap_ci(df, pred_col="pred", n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    a = df[df["label"] == 1][pred_col].values
    b = df[df["label"] == 0][pred_col].values
    dets = [rng.choice(a, len(a)).mean() for _ in range(n)] if len(a) else [np.nan]
    fprs = [rng.choice(b, len(b)).mean() for _ in range(n)] if len(b) else [np.nan]
    return np.percentile(dets, [2.5, 97.5]), np.percentile(fprs, [2.5, 97.5])


def _row(name, view, v):
    m = metrics(v)
    d_ci, f_ci = bootstrap_ci(v)
    try:
        auc = roc_auc_score(v["label"], v["score"])
    except Exception:
        auc = np.nan
    m0 = metrics(v, "pred_default")
    p = os.path.join(RES_DIR, "thresholds.json")
    op = json.load(open(p)).get(name, {}).get("operating_point", "?") if os.path.exists(p) else "?"
    return {
        "defense": name, "view": view, "operating_point": op,
        "n_attack": m["n_attack"], "n_benign": m["n_benign"],
        "detection": m["detection"], "det_ci_low": d_ci[0], "det_ci_high": d_ci[1],
        "fpr": m["fpr"], "fpr_ci_low": f_ci[0], "fpr_ci_high": f_ci[1],
        "precision": m["precision"], "f1": m["f1"], "auc": auc,
        "detection_at_0.5": m0["detection"], "fpr_at_0.5": m0["fpr"],
        "latency_median_ms": v["latency_ms"].median(),
        "latency_p95_ms": v["latency_ms"].quantile(0.95),
    }


def summarize(name):
    df = pd.read_csv(os.path.join(RES_DIR, "%s_test.csv" % name))
    for view, v in views(df).items():
        r = _row(name, view, v)
        print("  [%s] attacks=%d benign=%d | detection=%.3f (%.3f-%.3f) | FPR=%.3f (%.3f-%.3f) | AUC=%.3f | %.2f ms"
              % (view, r["n_attack"], r["n_benign"], r["detection"], r["det_ci_low"],
                 r["det_ci_high"], r["fpr"], r["fpr_ci_low"], r["fpr_ci_high"],
                 r["auc"], r["latency_median_ms"]))


def summary_table():
    rows = []
    for f in sorted(os.listdir(RES_DIR)):
        if f.endswith("_test.csv"):
            name = f[:-len("_test.csv")]
            df = pd.read_csv(os.path.join(RES_DIR, f))
            for view, v in views(df).items():
                rows.append(_row(name, view, v))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES_DIR, "summary.csv"), index=False)
    print(out.round(3).to_string())
    return out


if __name__ == "__main__":
    build_data()