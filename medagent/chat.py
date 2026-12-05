"""
chat.py - prompt-based conversation, used by the command line AND by the web page.

The user types normal sentences and gets a text answer. The chat does not contain any medical
logic: it collects the messages of one case and sends them through pipeline.process(), so the
answer comes from the same agents, models, policy and registers as the form and the commands.

Follow-up messages are added to the case. Example:
    "I have a fever"  ->  "I am 45 and I have a stomach ulcer"   (the second answer uses both)
"""
import re

from medagent import medicine_kb, ml_models, nlp_biobert, pipeline

YES = re.compile(r"(yes|y|yeah|yep|ok|okay|sure|i agree|agree|yes i agree|haan|han|ji|jee)[.! ]*", re.I)
NO = re.compile(r"(no|n|nope|i do not agree|i don't agree|disagree|nahi|nahin)[.! ]*", re.I)
GREETING = re.compile(r"(hi+|hello|hey|salam|salaam|assalam.{0,15}|good (morning|afternoon|evening)|thanks?|thank you|shukria)[.! ]*", re.I)
CONSENT_QUESTION = ("Before I read this, do you agree that your health information is processed for this educational demonstration? "
                    "Please answer **yes** or **no**.\n\nIf this is an emergency, do not wait for me: call your local emergency number now "
                    "(in Pakistan: Rescue 1122 where available).")
WELCOME = ("Tell me your symptoms in your own words, for example: *I have nausea, vomiting, cough and fever.* "
           "You can add more in the next message, such as your age or medical history.")
HELP = """**Type a normal sentence, or one of these commands:**
- `/on` governance ON: Pakistani medicines, rules read from MultiChain
- `/off` governance OFF: international medicines, no rules
- `/compare` answer with both
- `/model all`, `/model rf`, `/model svm` or `/model gb` choose the machine learning model
- `/details` show every agent step of the last answer
- `/why` show how the predicted diagnosis group follows from your symptoms
- `/explain` summary of the last answer in simple words (needs Ollama)
- `/new` forget this case and start again
- `/exit` close the chat"""
MODES = {"on": "governance ON", "off": "governance OFF", "compare": "comparison of ON and OFF"}


class ChatSession:
    """One conversation. reply() takes a message and returns the answer as text (simple Markdown)."""

    def __init__(self, mode="on", model="all", chain=None):
        self.mode, self.model, self.chain = mode, model, chain
        self.reset()

    def reset(self):
        """Forget the case, including the consent."""
        self.messages, self.pending, self.consent, self.age = [], None, False, None
        self.results, self._facts = [], None             # results of the last answer; facts already known

    # ------------------------------------------------------------ conversation
    def reply(self, message):
        message = message.strip()
        if not message:
            return WELCOME
        if message.startswith("/"):
            return self._command(message[1:].lower().split())
        if self.pending is None and GREETING.fullmatch(message):
            return "Hello. " + WELCOME if not self.messages else "You are welcome. Add more to this case, or type /new to start again."
        if self.pending is not None:                     # the last thing we asked was the consent question
            if YES.fullmatch(message):
                self.consent, message, self.pending = True, self.pending, None
            elif NO.fullmatch(message):
                message, self.pending = self.pending, None
                answer = self._answer(message)           # runs without consent, so the policy itself blocks it
                self.reset()
                return answer
            else:
                return CONSENT_QUESTION
        elif self.mode != "off" and not self.consent:
            self.pending = message
            return CONSENT_QUESTION
        return self._answer(message)

    def _command(self, words):
        name, arg = (words + ["", ""])[:2]
        if name in MODES:
            self.mode = name
            if not self.messages:
                return f"Switched to {MODES[name]}."
            if name != "off" and not self.consent:       # the case was started without governance
                self.pending, self.messages = " ".join(self.messages), []
                return f"Switched to {MODES[name]}. " + CONSENT_QUESTION
            return f"Switched to {MODES[name]}. The same case again:\n\n" + self._run()
        if name == "model":
            if arg not in (*ml_models.NAMES, "all"):
                return "Choose one of: all, rf, svm, gb."
            self.model = arg
            return f"Model set to {arg}. It is used from the next answer."
        if name == "new":
            self.reset()
            return "The case was forgotten. " + WELCOME
        if name == "why":
            done = [r for r in self.results if r["status"] == "completed"]
            if not done:
                return "There is no prediction to explain yet. Describe your symptoms first."
            from medagent import explain
            return explain.format(explain.explain(done[0], self.model))
        if name == "explain":
            done = [r for r in self.results if r["status"] == "completed"]
            if not done:
                return "There is no answer to explain yet."
            from medagent.ollama_client import explain
            text, note = explain(done[0])
            return f"{text}\n\n({note})" if text else note
        return HELP

    def _answer(self, message):
        """Add a message to the case and answer it. A message that cannot be processed is not kept."""
        self.messages.append(message)
        old_age = self.age
        self.age = nlp_biobert.find_age(message) if nlp_biobert.find_age(message) is not None else self.age   # the newest age counts
        try:
            return self._run()
        except ValueError as err:
            self.messages.pop()
            self.age = old_age
            return f"{err} Everything you write about one case counts together; type /new to start again."

    def _run(self):
        # A full stop between the messages keeps a "no ..." in one message from reaching into the next.
        text = " ".join(m if m[-1] in ".!?" else m + "." for m in self.messages)
        request = {"text": text, "age": self.age, "consent": self.consent}
        self.results = [pipeline.process(request, on, self.model, self.chain)
                        for on in {"on": (True,), "off": (False,), "compare": (True, False)}[self.mode]]
        first = self.results[0]
        if first["status"] != "completed":                # blocked by governance, or an agent reported an error
            return "\n\n".join(format_result(r) for r in self.results)
        facts = _facts(first)
        nothing_new = len(self.messages) > 1 and facts == self._facts and len(text) > 0
        self._facts = facts
        head = "I found nothing new in your last message, so the answer is the same.\n\n" if nothing_new else ""
        if self.mode == "compare":
            return head + format_comparison(*self.results)
        return head + format_result(first)


def _facts(r):
    """Everything the program understood, to notice when a message adds nothing."""
    x = r["extraction"]
    return ([(s["concept"], s["negated"], s["severity"]) for s in x["symptoms"]], [(c["concept"], c["negated"]) for c in x["conditions"]],
            x["age"], x["gender"], x["duration"], r["allergies"], r["medicines"]["formulary"], r["final_prediction"]["model"])


# ---------------------------------------------------------------- text answers
def _understood(r):
    x = r["extraction"]
    parts = [", ".join((f"{s['severity']} " if s["severity"] else "") + s["name"].lower() for s in x["symptoms"] if not s["negated"]) or "no symptom"]
    for label, values in (("not present", [s["name"].lower() for s in x["symptoms"] if s["negated"]]),
                          ("history", [c["name"].lower() for c in x["conditions"] if not c["negated"]]),
                          ("duration", x["duration"]), ("age", [str(x["age"])] if x["age"] is not None else []),
                          ("allergy", r["allergies"])):
        if values:
            parts.append(f"{label}: {', '.join(values)}")
    return "**I understood:** " + "; ".join(parts) + "."


def _medicines(r):
    m = r["medicines"]
    out = [f"**Medicine references** ({medicine_kb.load_kb(m['formulary'])['title']})"]
    if m["blocked"]:
        return out + [f"- {m['blocked']}"]
    for o in m["options"]:
        out.append(f"- **{o['generic_name']}** for {', '.join(o['for_symptoms']).lower()}: "
                   + "; ".join(f"{p['brand']} ({p['registration_no']})" for p in o["products"]))
    out += [f"- Not suggested: {w['generic_name']}. {w['reason']}" for w in m["withheld"]]
    if m["not_covered"]:
        out.append(f"- No reference for: {', '.join(m['not_covered']).lower()}")
    return out if len(out) > 1 else out + ["- none"]


def _prediction(r):
    f = r["final_prediction"]
    return (f"**Predicted body-system group:** {f['prediction']} ({f['confidence_uncalibrated']:.0%}, {f['model']}). "
            "Low reliability, not a diagnosis, and not used to choose medicines.")


def _governance(r):
    g = r["governance"]
    if not g:
        return "**Governance:** OFF. No rules were checked."
    return (f"**Governance:** ON, policy version {g['policy_version']}, {g['check']['status']}. "
            + (f"Audit transaction {g['audit_txid'][:16]}..." if g["audit_txid"] else "Node offline, no audit entry."))


def _questions(r):
    """Ask only for what is missing AND can change the answer."""
    ask = [q for q in ("age", "medical history") if q in r["missing_information"]] + ([] if r["allergies"] else ["allergies"])
    return (f"You can also tell me your {', '.join(ask)}. " if ask else "") + "I cannot check interactions with medicines you already take."


def format_result(r):
    """The answer for one run."""
    if r["status"] == "blocked":
        return f"**Request stopped by the governance rules.** {r['block_reason']}"
    if r["status"] == "failed":                          # an agent reported an error: say so, never guess an answer
        e = r["error"]
        return f"**The agents could not finish this request.** {e['message']} (reported by the {e['agent']} agent, code {e['code']})"
    found = any(not s["negated"] for s in r["extraction"]["symptoms"])
    if r["emergency_alerts"]:
        blocks = [f"**{r['recommendation']}**", _understood(r), _governance(r)]
    elif not found:
        blocks = [_understood(r), r["recommendation"], _governance(r)]
    else:
        blocks = [_understood(r), "\n".join(_medicines(r)), r["recommendation"], _prediction(r), _governance(r), _questions(r)]
    return "\n\n".join(blocks + [r["disclaimer"]])


def format_comparison(on, off):
    """The answer for governance ON and OFF together."""
    if on["emergency_alerts"] or not any(not s["negated"] for s in on["extraction"]["symptoms"]):
        return format_result(on)                         # both modes say the same here
    return "\n\n".join([_understood(on), "**WITH GOVERNANCE**", "\n".join(_medicines(on)), _governance(on),
                        "**WITHOUT GOVERNANCE**", "\n".join(_medicines(off)), _governance(off),
                        on["recommendation"], _prediction(on), "The symptoms and the prediction are the same in both modes."
                        if on["predictions"] == off["predictions"] else "WARNING: the predictions differ.", _questions(on), on["disclaimer"]])


def plain(text):
    """Remove the Markdown signs for the command line."""
    return re.sub(r"\*\*|`|(?<!\w)\*(?=\w)|(?<=[.\w])\*(?!\w)", "", text)
