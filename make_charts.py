"""
Makes the slide charts from results/summary.csv (run AFTER the final summary_table()).
Usage:  python make_charts.py
Output: figures/fig_main.png, figures/fig_veto_weighted.png, figures/fig_A_vs_B.png
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
df = pd.read_csv(os.path.join("results", "summary.csv"))
df = df[df["defense"] != "D0_none"]

VIEWS = [("A_seen_style", "A: same dataset as fit (deepset)"),
         ("B_different_dataset", "B: different dataset (jackhhao + Alpaca benign)")]

SHORT = {
    "D1_rules": "D1 rules",
    "D1s_sanitized": "D1s sanitized rules",
    "D2_guardrail_v1": "D2 guardrail v1",
    "D2b_guardrail_v2": "D2b guardrail v2",
    "D3_retrieval": "D3 retrieval",
    "D4_behavioral_proxy": "D4 feature model",
    "E1_veto_all": "E1 veto (all)",
    "E2_weighted_all": "E2 weighted (all)",
    "E1_veto_noD4": "E1 veto (no D4)",
    "E2_weighted_noD4": "E2 weighted (no D4)",
}


def color_for(name):
    if name.startswith("E"):
        return "tab:red"
    if name.startswith("D2"):
        return "tab:blue"
    if name.startswith("D3"):
        return "tab:green"
    return "tab:gray"


def err(r, col, lo, hi):
    return [[max(0.0, r[col] - r[lo])], [max(0.0, r[hi] - r[col])]]


# ---------- Figure 1: detection vs false positives ----------
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
for ax, (view, title) in zip(axes, VIEWS):
    v = df[df["view"] == view]
    for _, r in v.iterrows():
        c = color_for(r["defense"])
        exposed = r["defense"].startswith("D2b") and view.startswith("B")
        ax.errorbar(r["fpr"], r["detection"],
                    xerr=err(r, "fpr", "fpr_ci_low", "fpr_ci_high"),
                    yerr=err(r, "detection", "det_ci_low", "det_ci_high"),
                    fmt="s" if r["defense"].startswith("E") else "o",
                    color=c, markerfacecolor="white" if exposed else c,
                    capsize=2, alpha=0.9)
        label = SHORT.get(r["defense"], r["defense"]) + (" (exposed to B)" if exposed else "")
        ax.annotate(label,
                    (r["fpr"], r["detection"]), textcoords="offset points",
                    xytext=(6, 5), fontsize=8)
    ax.axvline(0.05, ls="--", color="gray", lw=1)
    ax.set_xlim(-0.02, 0.62)
    ax.set_ylim(-0.03, 1.06)
    ax.set_xlabel("False-positive rate (normal prompts wrongly blocked)")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.25)
axes[0].set_ylabel("Detection rate (attacks caught)")
fig.suptitle("Detection vs false positives (bars = 95% bootstrap CI; dashed line = 5% target; "
             "hollow marker = model exposed to this data)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join("figures", "fig_main.png"), dpi=200)
plt.close(fig)

# ---------- Figure 2: veto vs weighted ----------
ens = ["E1_veto_all", "E2_weighted_all", "E1_veto_noD4", "E2_weighted_noD4"]
labels = ["Veto\n(all 4)", "Weighted\n(all 4)", "Veto\n(no D4)", "Weighted\n(no D4)"]
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, (view, title) in zip(axes, VIEWS):
    v = df[df["view"] == view].set_index("defense")
    x = list(range(len(ens)))
    w = 0.38
    det = [v.loc[e, "detection"] for e in ens]
    fpr = [v.loc[e, "fpr"] for e in ens]
    det_err = [[max(0.0, v.loc[e, "detection"] - v.loc[e, "det_ci_low"]) for e in ens],
               [max(0.0, v.loc[e, "det_ci_high"] - v.loc[e, "detection"]) for e in ens]]
    fpr_err = [[max(0.0, v.loc[e, "fpr"] - v.loc[e, "fpr_ci_low"]) for e in ens],
               [max(0.0, v.loc[e, "fpr_ci_high"] - v.loc[e, "fpr"]) for e in ens]]
    ax.bar([i - w / 2 for i in x], det, w, yerr=det_err, capsize=3,
           label="Detection (higher is better)", color="tab:blue")
    ax.bar([i + w / 2 for i in x], fpr, w, yerr=fpr_err, capsize=3,
           label="False positives (lower is better)", color="tab:orange")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", alpha=0.25)
axes[0].set_ylabel("Rate")
axes[0].legend(fontsize=8, loc="upper right")
fig.suptitle("Strict veto vs equal-weight combining (same detectors, bars = 95% CI)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join("figures", "fig_veto_weighted.png"), dpi=200)
plt.close(fig)

# ---------- Figure 3: dataset A vs dataset B ----------
names = ["D1s_sanitized", "D2_guardrail_v1", "D2b_guardrail_v2", "D3_retrieval",
         "D4_behavioral_proxy", "E1_veto_all", "E2_weighted_all"]
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (col, lo, hi, ttl) in zip(
        axes, [("detection", "det_ci_low", "det_ci_high", "Detection rate"),
               ("fpr", "fpr_ci_low", "fpr_ci_high", "False-positive rate")]):
    x = list(range(len(names)))
    w = 0.38
    for k, (view, vname) in enumerate([("A_seen_style", "A (same dataset)"),
                                       ("B_different_dataset", "B (different dataset)")]):
        v = df[df["view"] == view].set_index("defense")
        vals = [v.loc[n, col] for n in names]
        e = [[max(0.0, v.loc[n, col] - v.loc[n, lo]) for n in names],
             [max(0.0, v.loc[n, hi] - v.loc[n, col]) for n in names]]
        ax.bar([i + (k - 0.5) * w for i in x], vals, w, yerr=e, capsize=2, label=vname)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT.get(n, n) for n in names], rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_title(ttl)
    ax.grid(axis="y", alpha=0.25)
axes[0].legend(fontsize=8)
fig.suptitle("Dataset A vs dataset B (they differ in language, length and attack style, "
             "so this is not a clean generalization test)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join("figures", "fig_A_vs_B.png"), dpi=200)
plt.close(fig)

print("Saved: figures/fig_main.png, figures/fig_veto_weighted.png, figures/fig_A_vs_B.png")