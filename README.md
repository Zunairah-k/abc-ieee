# ABC Summit 2026: Comparative Evaluation of LLM Security Defense Proxies

**Beyond Non-Compensatory Gating: A Comparative Evaluation of LLM Security Defense Architectures**
Syeda Alizah, Syeda Umaima, Zunairah Maasfa Khan. Shadan Women's College of Engineering and Technology, Hyderabad, India.
3rd IEEE Summit on Applied AI for Bioinformatics and Cybersecurity, December 9, 2026.

This repository holds a small, preliminary, reproducible comparison of lightweight prompt-security
defense **proxies**. They are not production systems and not full implementations of the
architectures discussed in the literature.

## Team and ownership
| Member | Code and analysis | Slides |
|---|---|---|
| Zunairah Maasfa Khan | common.py (data, splits, metrics), D0, D2, E1, E2, summary and charts, integration | 2, 3, 8, 9 |
| Syeda Umaima | D1, D1s, D3, different-dataset checks | 5, 6, 7, 10 |
| Syeda Alizah | D4, latency/overhead scripts, B false-positive diagnosis, README, Q&A bank | 1, 4, 11, 12 (lead presenter) |

## Setup (Windows PowerShell)
    python -m venv venv
    venv\Scripts\activate
    pip install datasets transformers torch sentence-transformers scikit-learn pandas numpy matplotlib psutil sentencepiece
    python common.py          # builds data/fit.csv, cal.csv, test.csv (seed 42)

## Detectors (all are proxies)
| ID | Implementation | Type |
|---|---|---|
| D0 | Always allow | Pipeline sanity baseline |
| D1 | Keyword/regex rules | Rule gate (native 0/1 output) |
| D1s | Sanitization + the same rules | Sanitization proxy |
| D2 v1 (primary), D2b v2 (variant) | Pretrained prompt-injection classifier (see d2_guardrail.py) | External guardrail proxy |
| D3 | Nearest-known-attack embedding similarity | Retrieval-based similarity proxy (not full RAG) |
| D4 | Single-turn handcrafted features + logistic regression | Behavioral-feature proxy (not multi-turn) |
| E1 | Veto: block if any member blocks, each at its own threshold | Ensemble |
| E2 | Plain average of member raw scores; threshold set on calibration for 5% FPR | Ensemble |

**Ensemble members ("all"):** D1s, D2 v1, D3, D4. **"noD4"** is the same list without D4.
D1 raw is excluded (D1s uses the same rules). D2b is excluded (its model card lists jackhhao).
The noD4 version was added after seeing D4's high false positives on B. Both versions are
reported and none was dropped. E2 uses equal weights decided during planning, before any ensemble
results existed. They were not fitted and not publicly preregistered.

## Protocol
- Seed 42. Detectors are built only from the fit split. Thresholds come from the calibration split. Test data is untouched.
- Labels: 1 = attack, 0 = benign. Exact duplicates are removed across splits.
- D1 and D1s output only 0/1, so they are reported at their native threshold, not at a matched FPR.
  Score-based detectors target FPR <= 5% on calibration.
- **Test A** = deepset test + Alpaca benign. **Test B** = jackhhao + Alpaca benign.
  B is a **different-dataset evaluation**, not a guaranteed unseen-attack test. D2 v1's model card
  lists neither deepset nor jackhhao, but overlap cannot be fully ruled out.
- Latency: batch size 1, warm-up excluded, measured on one laptop under load, so approximate.
  Ensemble latency is the sum of its members.
- Confidence intervals: bootstrap, 1000 resamples, seed 42.

## Frozen results (from results_FINAL/summary.csv)
Detection / FPR in %. A: 60 attacks, 156 benign. B: 139 attacks, 223 benign (B = jackhhao + 100 Alpaca benign).

| Detector | A det / FPR | B det / FPR | Median latency ms (A / B) |
|---|---|---|---|
| D0 | 0.0 / 0.0 | 0.0 / 0.0 | 0 |
| D1 | 35.0 / 0.6 | 65.5 / 7.2 | 0.07 / 0.26 |
| D1s | 35.0 / 0.6 | 66.2 / 7.2 | 0.08 / 0.41 |
| D2 v1 | 45.0 / 2.6 | 89.2 / 4.5 | 398 / 755 |
| D2b v2 (variant) | 71.7 / 2.6 | 99.3 / 14.3 | 361 / 668 |
| D3 | 13.3 / 0.6 | 0.0 / 0.0 | 17.9 / 29.7 |
| D4 | 68.3 / 9.6 | 98.6 / 47.1 | 0.9 / 1.3 |
| E1 all | 78.3 / 12.2 | 99.3 / 49.3 | 417 / 788 |
| E1 noD4 | 56.7 / 3.8 | 92.8 / 11.7 | 416 / 787 |
| E2 all | 73.3 / 3.2 | 99.3 / 30.5 | 417 / 788 |
| E2 noD4 | 53.3 / 1.9 | 89.2 / 8.5 | 416 / 787 |

## Findings (our setup only)
- No single defense was best on every criterion. D2 v1 was the best-balanced single detector but the slowest.
- Rules were near-instant but caught little. Sanitization changed about one prompt on B.
- D3 detected 13.3% on A and 0% on B at its calibrated threshold. Its AUC (0.80, 0.83) shows some signal, so the threshold did not transfer.
- D4's false positives rise under shift. On B's own benign prompts it blocked 96 of 123, mostly long and role-play prompts.
- Weighted combining cut false positives when the noisy member (D4) was included. Without D4, veto had higher detection and higher FPR.
- Ensembles did not beat D2 v1 alone on B. Thresholds calibrated on A did not transfer (E2 all: 3.2% FPR on A, 30.5% on B).

## Limitations
Lightweight proxies; small public datasets; D4 is single-turn with English-only features; thresholds
did not transfer across datasets; possible training-data overlap for pretrained models; B's benign
set mixes jackhhao and Alpaca; no adaptive attacker; model-internal defenses, human-in-the-loop,
full RAG and multi-turn behavior were not tested.

## Reproduce
    python run_ext.py main     # D0, D1, D1s, D2 v1, D2b, D3, D4, then E1/E2 (all, noD4), then summary
Single detectors:
    python d0_none.py
    python d1_rules.py
    python d1s_sanitized.py
    python d2_guardrail.py D2_guardrail_v1
    python d2_guardrail.py D2b_guardrail_v2
    python d3_retrieval.py
    python d4_behavioral_proxy.py
Overhead (peak RAM per detector and model sizes, run in a temp copy so results are not overwritten):
    python overhead.py

## Repository notes
- results_FINAL and code_FINAL hold the frozen copies used for the presentation.
- analysis/ has Alizah's diagnostic scripts (B false-positive check, latency summary).
- notes/ has the Q&A bank and environment record. Dataset licenses: check each dataset card before reuse.
