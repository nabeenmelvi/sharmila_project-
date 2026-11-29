"""Run systems M1-M6 on the question set. Resumable: finished questions are skipped.

    python src/run_experiments.py --systems M1 M2 --split dev
    python src/run_experiments.py --systems M1 M2 M3 M4 M5 M6 --split test

Evidence Agent weights can be given directly (works in any shell, PowerShell or cmd):
    python src/run_experiments.py --systems M3 M6 --split test --limit 40 --ev_weights 0.75 0.15 0.1
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

# --ev_weights A B C must be handled BEFORE the pipeline is imported (weights are read at import).
if "--ev_weights" in sys.argv:
    _i = sys.argv.index("--ev_weights")
    try:
        os.environ["EV_A"], os.environ["EV_B"], os.environ["EV_C"] = sys.argv[_i + 1:_i + 4]
        float(os.environ["EV_A"]), float(os.environ["EV_B"]), float(os.environ["EV_C"])
    except (ValueError, TypeError):
        raise SystemExit("Usage: --ev_weights A B C   (three numbers, e.g. --ev_weights 0.75 0.15 0.1)")
    del sys.argv[_i:_i + 4]

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
try:
    from src.pipeline import SYSTEMS, VeriMedPipeline
except ImportError:
    from pipeline import SYSTEMS, VeriMedPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
RUNS_DIR = BASE_DIR / "results" / "runs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=list(SYSTEMS))
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--questions", default="data/questions.json")
    ap.add_argument("--retriever", default="dense", choices=["dense", "bm25", "hybrid"],
                    help="Retrieval backend for RAG systems")
    ap.add_argument("--limit", type=int, default=0, help="Only first N questions (smoke test)")
    args = ap.parse_args()

    questions = json.load(open(BASE_DIR / args.questions, encoding="utf-8"))
    questions = [q for q in questions if args.split == "all" or q.get("split") == args.split]
    if args.limit:
        questions = questions[: args.limit]
    logger.info(f"{len(questions)} questions ({args.split}, retriever={args.retriever})")

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        from src.evidence import DEFAULT_WEIGHTS
    except ImportError:
        from evidence import DEFAULT_WEIGHTS
    logger.info(f"Evidence Agent weights (a, b, c) = {DEFAULT_WEIGHTS}  [used by M3, M6, M7]")
    pipe = VeriMedPipeline(retriever_mode=args.retriever)
    suffix = "" if args.retriever == "dense" else f"_{args.retriever}"
    for system in args.systems:
        path = RUNS_DIR / f"{system}_{args.split}{suffix}.jsonl"
        done = set()
        if path.exists():
            done = {json.loads(l)["question_id"] for l in open(path, encoding="utf-8") if l.strip()}
        with open(path, "a", encoding="utf-8") as f:
            for i, q in enumerate(questions, 1):
                if q["id"] in done:
                    continue
                try:
                    res = pipe.run(system, q["question"])
                except Exception as e:  # keep going; failures are logged, not hidden
                    logger.error(f"{system} {q['id']} failed: {e}")
                    continue
                res["question_id"] = q["id"]
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
                logger.info(f"{system} {i}/{len(questions)} {q['id']} {res['latency_s']}s")


if __name__ == "__main__":
    main()
