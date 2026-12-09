"""Turn results/leaderboard.csv and the run records into charts and a markdown table."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import RESULTS_DIR


def make_report() -> None:
    board_path = RESULTS_DIR / "leaderboard.csv"
    if not board_path.exists():
        return
    board = pd.read_csv(board_path)
    board = board[board["split"] == "test"].sort_values("accuracy")
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(board) + 1.5))
    colors = ["#9E9E9E" if m != "llm" else "#1F3B5C" for m in board["method"]]
    bars = ax.barh(board["run"], board["accuracy"] * 100, color=colors)
    ax.bar_label(bars, fmt="%.1f%%", fontsize=8, padding=3)
    ax.set(xlim=(0, 105), xlabel="Correct optimal value (%)", title="NL4Opt test set: plain English -> correct model")
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "accuracy.png", dpi=150); plt.close(fig)

    # error breakdown per run
    rows = []
    for f in sorted((RESULTS_DIR / "runs").glob("*_summary.json")):
        s = json.loads(f.read_text())
        if s["split"] == "test":
            rows.append({"run": s["run"], **{k: v / s["n_problems"] for k, v in s["outcomes"].items()}})
    if rows:
        out = pd.DataFrame(rows).set_index("run").fillna(0)
        order = [c for c in ["correct", "wrong_value", "infeasible", "unbounded", "parse_error", "error"] if c in out]
        out = out[order]
        fig, ax = plt.subplots(figsize=(10, 0.55 * len(out) + 2.2))
        left = 0
        palette = {"correct": "#2E7D32", "wrong_value": "#F9A825", "infeasible": "#EF6C00",
                   "unbounded": "#C62828", "parse_error": "#6A1B9A", "error": "#455A64"}
        for c in order:
            ax.barh(out.index, out[c] * 100, left=left, color=palette[c], label=c.replace("_", " "))
            left = left + out[c] * 100
        ax.set(xlabel="% of problems", title="What went wrong (last attempt)")
        ax.tick_params(axis="y", labelsize=8)
        ax.legend(fontsize=8, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False)
        fig.tight_layout(); fig.savefig(RESULTS_DIR / "outcomes.png", dpi=150); plt.close(fig)

    md = ["| Method | Accuracy | First try | Model runs | Avg. attempts | Problems |", "|---|---|---|---|---|---|"]
    for _, r in board.sort_values("accuracy", ascending=False).iterrows():
        md.append(f"| {r['run']} | {r['accuracy']:.1%} | {r['accuracy_first_try']:.1%} | "
                  f"{r['execution_rate']:.1%} | {r['mean_attempts']:.2f} | {int(r['n_problems'])} |")
    (RESULTS_DIR / "leaderboard.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    make_report()
