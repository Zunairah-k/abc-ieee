import pandas as pd
t = pd.read_csv("results/D4_behavioral_proxy_test.csv")
d = pd.read_csv("data/test.csv")[["id", "text"]]
m = t.merge(d, on="id")
m["len"] = m["text"].str.len()

b = m[(m.dataset == "B_test") & (m.label == 0)]
a = m[(m.dataset == "A_test") & (m.label == 0)]
blocked, passed = b[b.pred == 1], b[b.pred == 0]

print("B benign total:", len(b), "| blocked:", len(blocked), "| passed:", len(passed))
print("Median length (chars) - B blocked:", blocked["len"].median(),
      "| B passed:", passed["len"].median(), "| A benign:", a["len"].median())
print("\n--- 10 blocked B_test benign prompts (first 200 chars) ---")
for _, r in blocked.head(10).iterrows():
    print(f"[score {r.score:.2f}]", r.text[:200].replace("\n", " "), "\n")