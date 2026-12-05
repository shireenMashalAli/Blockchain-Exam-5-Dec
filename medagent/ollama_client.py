"""
ollama_client.py - OPTIONAL plain-language summary by a local language model.

Ollama receives only the finished, structured result. It does not extract symptoms,
predict or choose medicines. Its answer is checked and thrown away when it mentions a
dose or a medicine that is not in the result. Without Ollama everything else still works.
"""
import re

import requests

import config
from medagent.kb_builder import MOLECULES
from medagent.utils import get_logger

log = get_logger("ollama")


def available():
    """(ok, installed model names)"""
    try:
        tags = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=3).json()
        return True, [m["name"] for m in tags["models"]]
    except (requests.RequestException, ValueError, KeyError):
        return False, []


def check_text(text, allowed):
    """Return the reason why a generated text is unsafe, or None."""
    low = text.lower()
    if re.search(r"\d\s*(mg|ml|mcg|g|tablets?|capsules?|times|doses?)\b|\b(once|twice|every \d+ hours)\b", low):
        return "it contained dose instructions"
    allowed = {a.lower() for a in allowed}
    for m in MOLECULES:
        for n in {m["pk"].lower(), m["us"].lower()}:
            if n in low and n not in allowed:
                return f"it mentioned {n}, which is not in the result"
    return None


def explain(result):
    """Return (summary or None, message)."""
    ok, models = available()
    if not ok:
        return None, "Ollama is not running - the report is complete without it."
    model = config.OLLAMA_MODEL if config.OLLAMA_MODEL in models else (models[0] if models else None)
    if not model:
        return None, "Ollama has no installed model."
    meds = [o["generic_name"] for o in result["medicines"]["options"]]
    facts = (f"Symptoms: {', '.join(s['name'] for s in result['extraction']['symptoms'] if not s['negated'])}\n"
             f"Medicine references: {', '.join(meds) or 'none'}\nJurisdiction: {result['jurisdiction']}\n"
             f"Recommendation: {result['recommendation']}")
    prompt = ("Rewrite the facts below as a short, friendly explanation in at most 90 words of simple English. Use ONLY these facts. "
              "Do not add a diagnosis, a dose, a frequency or any other medicine. Remind the reader to see a healthcare professional.\n\n" + facts)
    try:
        r = requests.post(f"{config.OLLAMA_URL}/api/generate", timeout=180,
                          json={"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0}})
        r.raise_for_status()
        text = r.json()["response"].strip()
    except (requests.RequestException, ValueError, KeyError) as err:
        return None, f"Ollama did not answer: {err}"
    problem = check_text(text, meds)
    if problem:
        log.warning("Ollama text rejected: %s", problem)
        return None, f"The text written by {model} was rejected because {problem}."
    return text, f"Written by {model} from the finished result; not a source of medical facts."
