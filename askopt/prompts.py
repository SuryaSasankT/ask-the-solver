"""Prompts: zero-shot, few-shot (similar solved examples retrieved by TF-IDF), repair, and code mode."""
from __future__ import annotations

import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .formulation import Formulation

SYSTEM_JSON = """You are an operations research analyst. Turn the word problem into a linear or integer \
optimization model.

Reply with ONE JSON object and nothing else, in exactly this format:
{
  "variables":   [{"name": "<short_snake_case>", "type": "continuous" | "integer", "lower": 0, "upper": null}],
  "objective":   {"sense": "maximize" | "minimize", "terms": {"<variable>": <coefficient>, ...}},
  "constraints": [{"name": "<short label>", "terms": {"<variable>": <coefficient>, ...}, "sense": "<=" | ">=" | "=", "rhs": <number>}]
}

Rules:
- One decision variable per quantity the problem asks you to choose. Variables are non-negative.
- Use "integer" for things that come in whole units (trucks, people, trips, ads); "continuous" otherwise.
- Coefficients and right-hand sides are plain numbers (no units, no "$", no "%"). Write 35% as 0.35.
- Move every variable to the left-hand side. "x is at least twice y" becomes x - 2 y >= 0.
  "At most 35% of all units are x" becomes x - 0.35 (x + y) <= 0, i.e. 0.65 x - 0.35 y <= 0.
- Include every condition stated in the problem, and nothing that is not stated.
- Think through the problem silently; output only the JSON."""

SYSTEM_CODE = """You are an operations research analyst. Turn the word problem into a Pyomo model.

Reply with ONE Python code block that defines `def build_model():` returning a
`pyomo.environ.ConcreteModel` with exactly one active objective. Use only `import pyomo.environ as pyo`
(and `math` if needed). Do not solve the model, read files, or print anything.

Rules: one non-negative variable per quantity to choose; pyo.NonNegativeIntegers for whole units
(trucks, people, trips), pyo.NonNegativeReals otherwise; include every stated condition and nothing else;
write percentages as fractions (35% -> 0.35)."""

REPAIR = """Your model could not be used: {error}

Re-read the problem and return a corrected, complete model in the same format."""


def user_message(problem: str) -> str:
    return f"Problem:\n{problem.strip()}"


class FewShot:
    """Retrieve the k most similar training problems and show their (annotated) models."""

    def __init__(self, train_problems: list, k: int = 3):
        self.pool = [p for p in train_problems if p.reference is not None]
        self.k = k
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")
        self.mat = self.vec.fit_transform([p.text for p in self.pool])

    def examples(self, text: str):
        sims = linear_kernel(self.vec.transform([text]), self.mat).ravel()
        return [self.pool[i] for i in sims.argsort()[::-1][: self.k]]

    def messages(self, text: str, mode: str = "json") -> list[dict]:
        msgs = []
        for ex in self.examples(text):
            msgs.append({"role": "user", "content": user_message(ex.text)})
            msgs.append({"role": "assistant", "content": render_example(ex.reference, mode)})
        return msgs


def render_example(f: Formulation, mode: str) -> str:
    """Show a reference model as the assistant would write it (snake_case names)."""
    ren = {v.name: _snake(v.name) for v in f.variables}
    if mode == "json":
        d = {"variables": [{"name": ren[v.name], "type": "continuous", "lower": 0, "upper": None}
                           for v in f.variables],
             "objective": {"sense": f.objective.sense, "terms": {ren[k]: v for k, v in f.objective.terms.items()}},
             "constraints": [{"name": c.name.split("_", 1)[-1], "terms": {ren[k]: round(v, 6) for k, v in c.terms.items()},
                              "sense": c.sense, "rhs": c.rhs} for c in f.constraints]}
        return json.dumps(d)
    lines = ["```python", "import pyomo.environ as pyo", "", "def build_model():", "    m = pyo.ConcreteModel()"]
    for v in f.variables:
        lines.append(f"    m.{ren[v.name]} = pyo.Var(domain=pyo.NonNegativeReals)")

    def expr(terms):
        return " + ".join(f"{c:g} * m.{ren[n]}" for n, c in terms.items()).replace("+ -", "- ") or "0"

    sense = "pyo.maximize" if f.objective.sense == "maximize" else "pyo.minimize"
    lines.append(f"    m.obj = pyo.Objective(expr={expr(f.objective.terms)}, sense={sense})")
    for k, c in enumerate(f.constraints):
        op = {"<=": "<=", ">=": ">=", "=": "=="}[c.sense]
        lines.append(f"    m.c{k} = pyo.Constraint(expr={expr(c.terms)} {op} {c.rhs:g})")
    lines += ["    return m", "```"]
    return "\n".join(lines)


def _snake(name: str) -> str:
    import re
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return ("x_" + s) if (not s or s[0].isdigit()) else s
