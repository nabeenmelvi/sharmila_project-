"""Interactive / single-question CLI for VeriMed-RAG.

Examples:
    python src/ask.py "What is first-line pharmacologic therapy for type 2 diabetes?"
    python src/ask.py --system M5 "Does metformin improve survival in type 2 diabetes?"
    python src/ask.py                  # interactive prompt loop (type 'exit' to quit)
"""
import argparse
import os
import sys
from pathlib import Path

# Apply dev-tuned Evidence Agent weights by default unless overridden.
if "--ev_weights" in sys.argv:
    _i = sys.argv.index("--ev_weights")
    os.environ["EV_A"], os.environ["EV_B"], os.environ["EV_C"] = sys.argv[_i + 1:_i + 4]
    del sys.argv[_i:_i + 4]
else:
    os.environ.setdefault("EV_A", "0.75")
    os.environ.setdefault("EV_B", "0.15")
    os.environ.setdefault("EV_C", "0.1")

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
try:
    from src.pipeline import SYSTEMS, VeriMedPipeline
except ImportError:
    from pipeline import SYSTEMS, VeriMedPipeline


def show_answer(pipe: VeriMedPipeline, system: str, question: str) -> None:
    res = pipe.run(system, question)
    print(f"\n[{system}] ({res['latency_s']}s, {res['llm_calls']} LLM calls)")
    print(res["answer"])
    if res.get("claims"):
        kept = len(res["claims"]) - res.get("dropped", 0)
        print(f"\nClaims kept: {kept}/{len(res['claims'])} (loops: {res.get('loops', 0)})")
    if res.get("contexts"):
        print("\nTop retrieved contexts:")
        for c in res["contexts"][:5]:
            print(f"  - PMID {c['pmid']} | {c.get('evidence_level', 'other')} | {c.get('year', '')}")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask clinical questions using VeriMed-RAG.")
    ap.add_argument("question", nargs="?", default=None, help="Question string (omit for interactive mode)")
    ap.add_argument("--system", default="M6", choices=list(SYSTEMS), help="System variant (default: M6)")
    args = ap.parse_args()

    pipe = VeriMedPipeline()
    if args.question:
        show_answer(pipe, args.system, args.question)
        return

    print(f"VeriMed-RAG interactive mode (system={args.system}). Type 'exit' to quit.")
    while True:
        q = input("\nQuestion> ").strip()
        if not q or q.lower() in {"exit", "quit"}:
            break
        show_answer(pipe, args.system, q)


if __name__ == "__main__":
    main()
