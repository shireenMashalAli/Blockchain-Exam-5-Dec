"""
build_diagram.py - draws documentation/images/agent_collaboration_workflow.png (the agent collaboration workflow).
Run:  python scripts/build_diagram.py
The boxes and arrows follow the task graph in medagent/orchestrator.py (Orchestrator.plan).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "documentation" / "images" / "agent_collaboration_workflow.png"
COLORS = {"user": "#DCE9F5", "gov": "#FCE8C8", "chain": "#E4DDF4", "clin": "#D8EEDC", "orch": "#F1F1F1"}

# name: (x, y, text, colour)
BOX = {
    "USER": (0.2, 5.0, "USER\nCMD chat, web chat,\nHTTPS API", "orch"),
    "user": (3.4, 5.0, "1 User Interaction Agent\nvalidate, session id,\nredacted copy", "user"),
    "policy": (6.4, 7.1, "6 Blockchain Agent\nverify policy: SHA-256,\nversion, txid (retry)", "chain"),
    "prep": (6.4, 2.9, "2 NLP Agent (prepare)\nload BioBERT v1.1\nno data", "clin"),
    "pre": (9.5, 5.0, "5 Governance Agent\npre-check: consent, purpose,\nminimise, redact, formulary", "gov"),
    "nlp": (12.7, 5.0, "2 Biomedical NLP Agent\nBioBERT entities,\n517 features", "clin"),
    "map": (15.9, 6.7, "3 Feature Mapping Agent\nvalidate 517, file hashes,\nMIMIC-IV 2.2 mapping", "clin"),
    "ml": (19.1, 6.7, "4 ML Agent\nRF | SVM | GB\n+ ensemble", "clin"),
    "kb": (17.4, 3.2, "7 Knowledge Base Agent\nformulary from policy\n(no text, no prediction)", "clin"),
    "rel": (22.2, 5.0, "5 Governance Agent\nrelease check\naudit entry", "gov"),
    "audit": (22.2, 1.9, "6 Blockchain Agent\npublish audit,\nread back (no health data)", "chain"),
    "rep": (18.2, 0.6, "8 Final Reporting Agent\nreport, CSV, HTML, JSON", "user"),
    "out": (13.6, 0.6, "1 User Interaction Agent\ndeliver result -> USER", "user"),
}
ARROWS = [("USER", "user", ""), ("user", "policy", "parallel"), ("user", "prep", "parallel"), ("policy", "pre", "policy"),
          ("user", "pre", "request"), ("pre", "nlp", "cleaned text"), ("prep", "nlp", ""), ("nlp", "map", "517 vector"),
          ("map", "ml", "517 numbers"), ("nlp", "kb", "concepts"), ("pre", "kb", "formulary"), ("ml", "rel", "prediction"),
          ("kb", "rel", "formulary used"), ("rel", "audit", "audit entry"), ("audit", "rep", "txid"), ("rel", "rep", ""),
          ("rep", "out", "result")]
W, H = 2.55, 1.25


def main():
    fig, ax = plt.subplots(figsize=(24, 9.2))
    ax.set_xlim(-1.2, 23.8)
    ax.set_ylim(-0.4, 8.4)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((1.9, -0.25), 21.8, 8.45, boxstyle="round,pad=0.05", fc="none", ec="#888", ls="--"))
    ax.text(2.05, 8.0, "Central AI Agent Orchestrator: dependency graph, sealed JSON messages (SHA-256), schema validation, "
                       "timeouts, retries, collaboration log", fontsize=11, color="#444")
    for name, (x, y, text, col) in BOX.items():
        ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0.04", fc=COLORS[col], ec="#555"))
        ax.text(x, y, text, ha="center", va="center", fontsize=9)
    for a, b, label in ARROWS:
        (x1, y1), (x2, y2) = BOX[a][:2], BOX[b][:2]
        dx, dy = x2 - x1, y2 - y1
        # where the line from centre to centre leaves the box: the smaller of the two edge distances
        s = min((W / 2 + 0.08) / abs(dx) if dx else 9, (H / 2 + 0.08) / abs(dy) if dy else 9)
        start, end = (x1 + dx * s, y1 + dy * s), (x2 - dx * s, y2 - dy * s)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, color="#333", lw=1.2))
        if label:
            ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.12, label, fontsize=8, ha="center", color="#1f4e79",
                    bbox=dict(fc="white", ec="none", pad=0.5))
    legend = [("governance", "gov"), ("MultiChain", "chain"), ("clinical", "clin"), ("user / report", "user")]
    for i, (t, c) in enumerate(legend):
        ax.add_patch(FancyBboxPatch((-1.0, 2.4 - i * 0.6), 0.35, 0.35, boxstyle="round,pad=0.02", fc=COLORS[c], ec="#555"))
        ax.text(-0.55, 2.57 - i * 0.6, t, fontsize=9, va="center")
    ax.text(0.2, 7.4, "Governance OFF:\npolicy, governance and\naudit tasks are skipped\nand logged as skipped", fontsize=9, ha="center", color="#444")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=130, bbox_inches="tight")
    print(OUT)


if __name__ == "__main__":
    main()
