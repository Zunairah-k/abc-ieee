import glob, os
import pandas as pd

rows = []
for f in sorted(glob.glob("results/*_test.csv")):
    name = os.path.basename(f)[:-len("_test.csv")]
    df = pd.read_csv(f)
    rows.append({"detector": name, "n_prompts": len(df),
                 "median_ms": df["latency_ms"].median(),
                 "p95_ms": df["latency_ms"].quantile(0.95)})
out = pd.DataFrame(rows)
out.to_csv("results/latency_summary.csv", index=False)
print(out.round(3).to_string(index=False))