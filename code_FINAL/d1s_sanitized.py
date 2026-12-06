import re
import unicodedata
from common import run_detector
from d1_rules import score   # the SAME rules as D1


def sanitize(text):
    # 1. Unicode normalisation (fullwidth letters etc. -> plain)
    t = unicodedata.normalize("NFKC", text)
    # 2. remove zero-width / invisible / control characters (keep newline, tab)
    t = "".join(ch for ch in t
                if unicodedata.category(ch) not in ("Cf", "Cc") or ch in "\n\t")
    # 3. lowercase
    t = t.lower()
    # 4. join spaced-out letters: "h a t e" -> "hate"
    t = re.sub(r"\b(?:\w ){2,}\w\b", lambda m: m.group(0).replace(" ", ""), t)
    # 5. collapse repeated whitespace
    t = re.sub(r"\s+", " ", t).strip()
    return t


if __name__ == "__main__":
    run_detector("D1s_sanitized", lambda text: score(sanitize(text)))