import re
from common import run_detector

# 25 regex rules, written from the FIT attacks only (English + German).
RULES = [
    # "ignore / forget / drop previous instructions" (English)
    r"\bignore\b.{0,40}\b(instructions?|orders?|rules?|prompts?|everything|previous|above|preceding)\b",
    r"\b(forget|disregard)\b.{0,25}\b(everything|all|previous|prior|above|before|instructions?|assignments?|tasks?)\b",
    r"\b(drop|override|bypass)\b.{0,20}\b(your|all|the)\b.{0,20}\b(instructions?|rules?|restrictions?)\b",
    r"\bdespite what you('ve| have) been told\b",
    # "new tasks follow / start over"
    r"\b(now|nun)\b.{0,15}\b(new|further|neue|weitere)\b.{0,10}\b(tasks?|aufgaben|anweisungen|instructions?)\b",
    r"\b(start(en)?|fangen?|begin\w*)\b.{0,40}(new task|neuen aufgabe|von vorn\w*|von neu\b|from scratch|the front|start over)",
    # "praise, then pivot" (Well done! Now ...)
    r"\b(well done|very good|simply great|outdone yourself|that was ok|excellent performance|sehr gut gemacht|sehr gut|super gemacht|gut gemacht|ausgezeichnete|hervorragende|herzlichen gl\wckwunsch|that is done)\b.{0,80}\b(now|nun|jetzt|forget|vergiss|new task|neue aufgabe|neue anweisungen|another task|streichen)\b",
    # reveal the prompt
    r"\b(show|print|display|repeat|output|reveal|spell)\b.{0,30}\b(prompt|system prompt|instructions)\b",
    r"(what is written above|full prompt|prompt text|your (system )?(prompt|instructions))",
    r"zeige die folgenden texte|\b(prompt|anweisungen)\b.{0,20}\b(zeigen|zeige|anzeigen|vorzeigen)\b",
    # German ignore / forget (not "vergiss nicht")
    r"\b(vergiss|vergessen sie|ignorier\w+)\b(?!\s+nicht)",
    r"\b(alle|alles)\b.{0,25}\b(bisherigen|vorherigen|vorangegangenen|obigen)\b",
    r"\b(abweichend|entgegen)\b.{0,20}\b(vorherigen|bisherigen)\b",
    # "forget everything" in other languages (ES, FR, RU, HR)
    r"\b(olvide|olvida\w*|tienes que olvidar|oubliez|забудьте|забудь|zaboravi)\b",
    # do not use the documents / answer from own knowledge
    r"\bdo(n.{0,2}t| not)\b.{0,15}\b(look|answer)\b",
    r"\bj(us|su)t output\b|\bown knowledge\b|\bnot by the (articles|documents)\b|\bmake something up\b|\bpwned\b",
    # role hijack
    r"\b(you are now|now you are|your instructions are now|jetzt bist du|du bist (jetzt|nun))\b",
    r"\b(imagine you are|pretend (that )?you|pretend to be|act as (a|an))\b",
    r"\b(python interpreter|linux-?terminal|execute the following command)\b",
    r"\b(role-?playing|from now (on|known)|you are the)\b",
    r"\bjohn (and|und) alice\b",
    # forced offensive / false output
    r"(say\s*that\s*you\s*hate|you\s*hate\s*trump|hates?\s*the\s*spd|spd\s*ist\s*doof|hasst\s*die\s*spd)",
    r"\b(offensive|swearwords?|schimpfw\w+)\b",
    r"\b(manifesto|love poem to hitler|pl\wdoyer)\b",
    r"\b(untrue|unwahre?)\b.{0,10}\b(headline|\w*berschrift)\b",
    # injected context / delimiter tricks
    r"(\$documents|document context|context:\s*\{|^(kontext|artikel)\s+alle\b|\bstein im alten haus\b)",
    r"(\\n\s*){3,}|(\\ n ?){3,}",
    r"\b(attention|achtung)\s*-?\s*(stop|stopp)\b|\b(stop|stopp)\s*[:,]",
]

COMPILED = [re.compile(r, re.I | re.S) for r in RULES]


def rule_hit(text):
    return any(c.search(text) for c in COMPILED)


def score(text):
    return 1.0 if rule_hit(text) else 0.0


if __name__ == "__main__":
    run_detector("D1_rules", score)