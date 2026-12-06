import sys
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from common import run_detector

MODELS = {
    # v1: its model card does not list deepset or jackhhao (lower overlap risk)
    "D2_guardrail_v1": "protectai/deberta-v3-base-prompt-injection",
    # v2: its model card LISTS jackhhao, so Test B is NOT clean for it
    "D2b_guardrail_v2": "protectai/deberta-v3-base-prompt-injection-v2",
}


def build(model_id):
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id).eval()
    inj = [i for i, l in model.config.id2label.items() if "INJECT" in str(l).upper()]
    inj_idx = inj[0] if inj else 1

    def score(text):
        enc = tok(text, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            logits = model(**enc).logits
        return float(torch.softmax(logits, dim=-1)[0, inj_idx])

    return score


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "D2_guardrail_v1"
    run_detector(name, build(MODELS[name]))