"""The structured model format the LLM must produce, and its Pyomo translation.

JSON schema (what the LLM returns):
{
  "variables":   [{"name": "trucks", "type": "integer" | "continuous", "lower": 0, "upper": null}],
  "objective":   {"sense": "maximize" | "minimize", "terms": {"trucks": 50, "vans": 30}, "constant": 0},
  "constraints": [{"name": "budget", "terms": {"trucks": 10, "vans": 8}, "sense": "<=" | ">=" | "=", "rhs": 200}]
}
Keeping the model as data (not code) makes it safe to run, easy to validate, and easy to compare.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field

SENSES = {"<=": "<=", "=<": "<=", "≤": "<=", "le": "<=", ">=": ">=", "=>": ">=", "≥": ">=", "ge": ">=",
          "=": "=", "==": "=", "eq": "="}


class FormulationError(ValueError):
    """The LLM's output is not a valid model (bad JSON, unknown variable, missing field...)."""


@dataclass
class Variable:
    name: str
    type: str = "continuous"
    lower: float | None = 0.0
    upper: float | None = None


@dataclass
class Objective:
    sense: str
    terms: dict
    constant: float = 0.0


@dataclass
class Constraint:
    name: str
    terms: dict
    sense: str
    rhs: float


@dataclass
class Formulation:
    variables: list
    objective: Objective
    constraints: list = field(default_factory=list)

    # ------------------------------------------------------------------ (de)serialisation
    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, d: dict) -> "Formulation":
        try:
            variables = [Variable(str(v["name"]), str(v.get("type", "continuous")).lower(),
                                  _num_or_none(v.get("lower", 0.0)), _num_or_none(v.get("upper")))
                         for v in d["variables"]]
            names = {v.name for v in variables}
            if not variables or len(names) != len(variables):
                raise FormulationError("variables must be a non-empty list of unique names")
            o = d["objective"]
            sense = str(o["sense"]).lower()
            sense = "maximize" if sense.startswith("max") else "minimize" if sense.startswith("min") else sense
            if sense not in ("maximize", "minimize"):
                raise FormulationError(f"objective sense must be maximize or minimize, got {o['sense']!r}")
            objective = Objective(sense, _terms(o["terms"], names), float(o.get("constant", 0) or 0))
            cons = []
            for k, c in enumerate(d.get("constraints", [])):
                s = SENSES.get(str(c["sense"]).strip().lower())
                if s is None:
                    raise FormulationError(f"constraint sense {c['sense']!r} not one of <=, >=, =")
                cons.append(Constraint(str(c.get("name", f"c{k}")), _terms(c["terms"], names), s, float(c["rhs"])))
        except FormulationError:
            raise
        except (KeyError, TypeError, ValueError) as e:
            raise FormulationError(f"missing or invalid field: {e}") from e
        for v in variables:
            if v.type not in ("continuous", "integer", "binary"):
                raise FormulationError(f"variable type {v.type!r} not continuous/integer/binary")
        return cls(variables, objective, cons)

    @classmethod
    def from_text(cls, text: str) -> "Formulation":
        """Parse the first JSON object in an LLM reply (tolerates ```json fences and prose)."""
        return cls.from_dict(extract_json(text))

    def with_types(self, kind: str) -> "Formulation":
        """Same model with every variable continuous or integer (used for the reference answers)."""
        return Formulation([Variable(v.name, kind, v.lower, v.upper) for v in self.variables],
                           self.objective, self.constraints)

    def to_latex(self) -> str:
        def expr(terms):
            parts = []
            for n, c in terms.items():
                sym = r"\text{" + n.replace("_", r"\_") + "}"
                coef = "" if c == 1 else "-" if c == -1 else f"{c:g}\\,"
                parts.append(f"{coef}{sym}")
            return " + ".join(parts).replace("+ -", "- ") or "0"
        ops = {"<=": r"\le", ">=": r"\ge", "=": "="}
        lines = [rf"\{'max' if self.objective.sense == 'maximize' else 'min'}\; & {expr(self.objective.terms)}"]
        lines += [rf"\text{{s.t.}}\; & {expr(c.terms)} {ops[c.sense]} {c.rhs:g}" for c in self.constraints]
        return r"\begin{aligned}" + r" \\ ".join(lines) + r"\end{aligned}"


def _num_or_none(v):
    if v is None or (isinstance(v, str) and v.strip().lower() in ("", "none", "null", "inf", "infinity")):
        return None
    x = float(v)
    return None if math.isinf(x) else x


def _terms(raw, names: set) -> dict:
    if isinstance(raw, list):                       # also accept [{"var": .., "coef": ..}]
        raw = {r.get("var", r.get("name")): r.get("coef", r.get("coefficient")) for r in raw}
    out = {}
    for k, v in dict(raw).items():
        if k not in names:
            raise FormulationError(f"term uses undeclared variable {k!r}")
        out[k] = out.get(k, 0.0) + float(v)
    return out


def extract_json(text: str) -> dict:
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fence.group(1) if fence else None
    if candidate is None:
        start = text.find("{")
        if start < 0:
            raise FormulationError("no JSON object found in the reply")
        depth = 0
        for i in range(start, len(text)):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            if depth == 0:
                candidate = text[start:i + 1]
                break
        if candidate is None:
            raise FormulationError("unterminated JSON object in the reply")
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as e:
        raise FormulationError(f"invalid JSON: {e}") from e
