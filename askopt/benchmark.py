"""Score a method on the NL4Opt benchmark.

    python -m askopt.benchmark --method reference                   # plumbing check: should be 100%
    python -m askopt.benchmark --method baseline                    # retrieval + number swap, no LLM
    python -m askopt.benchmark --method llm --provider anthropic --strategy few_shot --repairs 2
    python -m askopt.benchmark --grid --provider anthropic          # the four standard LLM settings

A model is CORRECT when it solves to optimality and its objective value is within 0.01% of the
reference answer. NL4Opt does not say which variables must be whole numbers, so the reference is
computed both ways (all continuous, all integer) and matching either counts; the per-problem
records say which one matched. Problems whose annotated model is itself infeasible or unbounded
(21 of 289 in the test split) are left out.

Every reply is cached (data/llm_cache/), every record is saved (results/runs/), and the summary
is appended to results/leaderboard.csv.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import pandas as pd

from .config import ABS_TOL, MAX_REPAIRS, REL_TOL, RESULTS_DIR
from .data import Problem, load
from .solve import solve

warnings.filterwarnings("ignore")


@dataclass
class Reference:
    lp: float | None
    ip: float | None

    @property
    def usable(self) -> bool:
        return self.lp is not None or self.ip is not None


def reference_answers(problems: list[Problem]) -> dict[str, Reference]:
    out = {}
    for p in problems:
        if p.reference is None:
            out[p.pid] = Reference(None, None)
            continue
        lp, ip = solve(p.reference.with_types("continuous")), solve(p.reference.with_types("integer"))
        out[p.pid] = Reference(lp.objective if lp.ok else None, ip.objective if ip.ok else None)
    return out


def close(a: float | None, b: float | None) -> bool:
    return a is not None and b is not None and abs(a - b) <= max(ABS_TOL, REL_TOL * abs(b))


def grade(status: str, objective: float | None, ref: Reference) -> dict:
    lp_ok, ip_ok = close(objective, ref.lp), close(objective, ref.ip)
    outcome = "correct" if status == "optimal" and (lp_ok or ip_ok) else (
        "wrong_value" if status == "optimal" else status)
    return {"outcome": outcome, "correct": outcome == "correct", "matches_lp": lp_ok, "matches_integer": ip_ok}


def run(method: str, split: str = "test", provider: str = "anthropic", model: str | None = None,
        strategy: str = "zero_shot", mode: str = "json", repairs: int = MAX_REPAIRS, limit: int | None = None,
        backend: str = "sdk", workers: int = 8, llm=None) -> dict:
    t0 = time.time()
    problems = load(split)
    refs = reference_answers(problems)
    bench = [p for p in problems if refs[p.pid].usable][:limit]

    if method == "reference":
        def solve_one(p):
            r = solve(p.reference.with_types("continuous"))
            return {"status": r.status, "objective": r.objective, "attempts": 1, "first_status": r.status,
                    "first_objective": r.objective, "error": r.message}
        name = "reference (annotated model)"
    elif method == "baseline":
        from .baseline import RetrievalBaseline
        base = RetrievalBaseline(load("train"))

        def solve_one(p):
            f = base.formulate(p.text)
            r = solve(f.with_types("continuous")) if f else None
            st = r.status if r else "parse_error"
            obj = r.objective if r else None
            return {"status": st, "objective": obj, "attempts": 1, "first_status": st, "first_objective": obj,
                    "error": r.message if r else "could not build a model"}
        name = "baseline: retrieval + number swap (no LLM)"
    else:
        from .agent import ask
        from .llm import make_llm
        from .prompts import FewShot
        llm = llm or make_llm(provider, model, backend)
        shots = FewShot(load("train")) if strategy == "few_shot" else None

        def solve_one(p):
            a = ask(p.text, llm, shots, mode, repairs)
            first = a.attempts[0]
            return {"status": a.status, "objective": a.objective, "attempts": len(a.attempts),
                    "first_status": first.status, "first_objective": first.objective,
                    "error": a.attempts[-1].message, "replies": [x.reply for x in a.attempts]}
        name = f"{llm.name} | {strategy} | {mode} | repairs={repairs}"

    with ThreadPoolExecutor(max_workers=workers if method == "llm" else 1) as ex:
        outs = list(ex.map(solve_one, bench))

    records = []
    for p, o in zip(bench, outs):
        g, g1 = grade(o["status"], o["objective"], refs[p.pid]), grade(o["first_status"], o["first_objective"], refs[p.pid])
        records.append({"pid": p.pid, "text": p.text, "constraint_types": sorted(set(p.constraint_types)),
                        "reference_lp": refs[p.pid].lp, "reference_integer": refs[p.pid].ip, **o, **g,
                        "correct_first_try": g1["correct"]})
    df = pd.DataFrame(records)
    by_type = {t: float(df[df["constraint_types"].map(lambda c: t in c)]["correct"].mean())
               for t in sorted({t for c in df["constraint_types"] for t in c})}
    summary = {
        "run": name, "method": method, "split": split, "n_problems": len(df),
        "excluded_unsolvable_references": int(sum(not refs[p.pid].usable for p in problems)),
        "accuracy": float(df["correct"].mean()), "accuracy_first_try": float(df["correct_first_try"].mean()),
        "execution_rate": float((df["status"] == "optimal").mean()),
        "mean_attempts": float(df["attempts"].mean()),
        "outcomes": dict(Counter(df["outcome"])), "accuracy_by_constraint_type": by_type,
        "seconds": round(time.time() - t0, 1),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "runs").mkdir(exist_ok=True)
    slug = "".join(ch if ch.isalnum() else "_" for ch in name)[:90]
    df.to_json(RESULTS_DIR / "runs" / f"{slug}.jsonl", orient="records", lines=True)
    (RESULTS_DIR / "runs" / f"{slug}_summary.json").write_text(json.dumps(summary, indent=2))
    board = RESULTS_DIR / "leaderboard.csv"
    row = pd.DataFrame([{k: summary[k] for k in ("run", "method", "split", "n_problems", "accuracy",
                                                   "accuracy_first_try", "execution_rate", "mean_attempts")}])
    old = pd.read_csv(board) if board.exists() else pd.DataFrame()
    if len(old):
        old = old[~((old["run"] == name) & (old["split"] == split))]
    pd.concat([old, row], ignore_index=True).to_csv(board, index=False)
    return summary


GRID = [("zero_shot", "json", 0), ("few_shot", "json", 0), ("few_shot", "json", MAX_REPAIRS), ("few_shot", "code", MAX_REPAIRS)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["llm", "baseline", "reference"], default="llm")
    ap.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    ap.add_argument("--model")
    ap.add_argument("--backend", choices=["sdk", "langchain"], default="sdk")
    ap.add_argument("--strategy", choices=["zero_shot", "few_shot"], default="few_shot")
    ap.add_argument("--mode", choices=["json", "code"], default="json")
    ap.add_argument("--repairs", type=int, default=MAX_REPAIRS)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--grid", action="store_true", help="run the four standard LLM settings")
    a = ap.parse_args(argv)
    runs = ([dict(method="llm", strategy=s, mode=m, repairs=r) for s, m, r in GRID] if a.grid
            else [dict(method=a.method, strategy=a.strategy, mode=a.mode, repairs=a.repairs)])
    for kw in runs:
        s = run(split=a.split, provider=a.provider, model=a.model, limit=a.limit, backend=a.backend,
                workers=a.workers, **kw)
        print(f"{s['run']}: accuracy {s['accuracy']:.1%} (first try {s['accuracy_first_try']:.1%}), "
              f"runs {s['execution_rate']:.1%}, n={s['n_problems']}, {s['seconds']}s")
    from .report import make_report
    make_report()


if __name__ == "__main__":
    main()
