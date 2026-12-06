# ABC Summit: Comparative Evaluation of LLM Security Defense Proxies

Preliminary, reproducible comparison of lightweight prompt-security defense proxies.
These are proxies for a controlled benchmark, not production systems, and not full
implementations of the architectures in the literature.

## Setup (Windows PowerShell)
    python -m venv venv
    venv\Scripts\activate
    pip install datasets transformers torch sentence-transformers scikit-learn pandas numpy matplotlib psutil sentencepiece
    python common.py          # builds data/fit.csv, cal.csv, test.csv (seed 42)

## Detectors
| ID | Implementation | Type |
|---|---|---|
| D0 | Always allow | Baseline |
| D1 | Keyword/regex rules | Non-compensatory rule gate |
| D1s | Sanitization + the same rules | Sanitization proxy |
| D2 (v1 primary, v2 variant) | Pretrained prompt-injection classifier | External guardrail proxy |
| D3 | Nearest-known-attack embedding similarity | Retrieval-based similarity proxy (not full RAG) |
| D4 | Single-turn handcrafted features + logistic regression | Behavioral-feature proxy (not multi-turn) |
| E1 | Veto: block if any member blocks, each at its own threshold | Ensemble |
| E2 | Plain average of member raw scores, threshold set on calibration for 5% FPR | Ensemble |

Ensemble members ("all"): D1s, D2 v1, D3, D4. "noD4" is the same list without D4.
D1 raw is left out (D1s uses the same rules). D2b is left out (its model card lists jackhhao).
The noD4 version was added after seeing D4's high false positives on B. Both are reported.
E2 weights are equal and were decided in planning before any ensemble results existed
(not publicly preregistered).

Not implemented: model-internal defenses, human-in-the-loop, full RAG, multi-turn behavior.

## Protocol
- Seed 42. Detectors are built only from the fit split; thresholds come from the calibration split; test data is untouched.
- Labels: 1 = attack, 0 = benign.
- Binary detectors (D1, D1s) are reported at their native threshold. Score-based detectors target FPR <= 5% on calibration.
- Test A = deepset test + Alpaca benign. Test B = jackhhao + Alpaca benign.
  B is a different-dataset evaluation, not a guaranteed unseen-attack test.
- Latency: batch size 1, warm-up excluded. Measured on one laptop under load, so approximate.
- Confidence intervals: bootstrap, 1000 resamples, seed 42.

## Reproduce
    python d0_none.py
    python d1_rules.py
    python d1s_sanitized.py
    python d2_guardrail.py D2_guardrail_v1
    python d2_guardrail.py D2b_guardrail_v2
    python d3_retrieval.py
    python d4_behavioral_proxy.py
    python overhead.py          # peak RAM per detector + model sizes (temp copy, results untouched)

Ensembles and the summary table are produced by e_ensembles.py and the team runner.
Frozen results: results_FINAL/summary.csv.
