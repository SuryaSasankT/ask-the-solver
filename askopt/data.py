"""NL4Opt benchmark: download, parse, and turn each annotated problem into a solvable model.

NL4Opt (NeurIPS 2022 competition, MIT licence) has 1,101 linear programming word problems, each
annotated with its objective and constraint declarations. The annotations do not state an
optimal value, so this module builds the model they describe and solves it, giving the reference
answer an LLM's model is checked against.

Constraint declaration types in the annotations:
  linear      sum(coef * var) <op> limit           sum         sum(all vars) <op> limit
  upperbound  var <= limit                         lowerbound  var >= limit
  ratio       var <op> limit% of sum(all vars)     xy          x <op> y
  xby         x <op> param * y   (param like "twice", "a third", "1.5")
and objectives either list terms, or (type "objvar") are the plain sum of some variables.
"""
from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from .config import DATA_DIR
from .formulation import Constraint, Formulation, Objective, Variable

BASE_URL = "https://raw.githubusercontent.com/nl4opt/nl4opt-competition/main/generation_data"
SPLITS = ("train", "dev", "test")

WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
         "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
         "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
         "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
         "a": 1, "an": 1, "once": 1, "twice": 2, "double": 2, "thrice": 3, "triple": 3, "quadruple": 4}
FRACTIONS = {"half": Fraction(1, 2), "halves": Fraction(1, 2), "third": Fraction(1, 3), "thirds": Fraction(1, 3),
             "quarter": Fraction(1, 4), "quarters": Fraction(1, 4), "fourth": Fraction(1, 4),
             "fourths": Fraction(1, 4), "fifth": Fraction(1, 5), "fifths": Fraction(1, 5),
             "sixth": Fraction(1, 6), "tenth": Fraction(1, 10)}
MAX_WORDS = {"maximize", "maximum", "maximized", "maximizing", "maximise", "most", "highest", "max", "largest",
             "greatest", "increase"}


def parse_number(text) -> float | None:
    """'1,200' -> 1200, '$3.5' -> 3.5, '35%' -> 35, 'twice' -> 2, 'a third' -> 1/3, 'two thirds' -> 2/3."""
    if text is None:
        return None
    s = str(text).strip().lower().replace(",", "").replace("$", "").replace("%", "").strip()
    try:
        return float(s)
    except ValueError:
        pass
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", s)
    if m:
        return float(m.group(1)) / float(m.group(2))
    s = re.sub(r"\b(times|time|as many as|as much as|of|the|percent)\b", " ", s)
    toks = [t for t in re.split(r"[\s-]+", s) if t]
    if not toks:
        return None
    if toks[-1] in FRACTIONS:
        num = 1.0
        if len(toks) > 1:
            head = " ".join(toks[:-1])
            num = parse_number(head) if parse_number(head) is not None else 1.0
        return float(num * FRACTIONS[toks[-1]])
    total, ok = 0.0, False
    for t in toks:
        if t in WORDS:
            v = WORDS[t]
            total = total * v if v == 100 and total else total + v
            ok = True
        else:
            try:
                total += float(t)
                ok = True
            except ValueError:
                return None
    return total if ok else None


@dataclass
class Problem:
    pid: str
    split: str
    text: str
    reference: Formulation | None          # None when the annotation cannot be turned into a model
    constraint_types: list = field(default_factory=list)
    issue: str = ""
    raw: dict | None = None                 # the original annotation record


def download(dest: Path = DATA_DIR / "nl4opt") -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        out = dest / f"{split}.jsonl"
        if not out.exists():
            urllib.request.urlretrieve(f"{BASE_URL}/{split}.jsonl", out)
    return dest


def _norm(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).strip().lower())


def reference_formulation(rec: dict) -> tuple[Formulation | None, str]:
    """Build the model an NL4Opt annotation describes. Returns (formulation, issue)."""
    names = list(rec["vars"])                       # one entry per decision variable
    canon = {_norm(n): n for n in names}
    # other spellings of the same variable ("truck" for "trucks") via the annotation's mappings
    for mention, first in (rec.get("var_mention_to_first_var") or {}).items():
        if first in names:
            canon.setdefault(_norm(mention), first)
    for mention, k in (rec.get("order_mapping") or {}).items():
        if isinstance(k, int) and 0 <= k < len(names):
            canon.setdefault(_norm(mention), names[k])

    def var(name):
        key = _norm(name)
        v = canon.get(key) or canon.get(key.rstrip("s")) or canon.get(key + "s")
        if v is None:
            raise KeyError(f"unknown variable '{name}'")
        return v

    def terms(raw: dict) -> dict:
        out = {}
        for k, v in raw.items():
            num = parse_number(v)
            if num is None:
                raise ValueError(f"unparsed coefficient '{v}'")
            out[var(k)] = out.get(var(k), 0.0) + num
        return out

    try:
        obj = rec["obj_declaration"]
        sense = "maximize" if _norm(obj.get("direction", "")) in MAX_WORDS else "minimize"
        if obj.get("type") == "objvar" or "terms" not in obj:      # e.g. "minimize the total number of X and Y"
            objective = Objective(sense, {var(v): 1.0 for v in obj.get("vars", names)})
        else:
            objective = Objective(sense, terms(obj["terms"]))
        cons = []
        for k, c in enumerate(rec["const_declarations"]):
            op = "<=" if c["operator"] == "LESS_OR_EQUAL" else ">="
            t = c["type"]
            if t == "linear":
                lhs, rhs = terms(c["terms"]), parse_number(c["limit"])
            elif t == "sum":
                lhs, rhs = {n: 1.0 for n in names}, parse_number(c["limit"])
            elif t in ("upperbound", "lowerbound"):
                lhs, rhs = {var(c["var"]): 1.0}, parse_number(c["limit"])
            elif t == "ratio":
                r = parse_number(c["limit"])
                if r is None:
                    raise ValueError(f"unparsed ratio '{c['limit']}'")
                r = r / 100 if ("%" in str(c["limit"]) or r > 1) else r
                x = var(c["var"])
                lhs = {n: (1.0 - r if n == x else -r) for n in names}          # x - r * sum <op> 0
                rhs = 0.0
            elif t == "xy":
                lhs, rhs = {var(c["x_var"]): 1.0}, 0.0
                lhs[var(c["y_var"])] = lhs.get(var(c["y_var"]), 0.0) - 1.0
            elif t == "xby":
                p = parse_number(c["param"])
                if p is None:
                    raise ValueError(f"unparsed multiplier '{c['param']}'")
                lhs, rhs = {var(c["x_var"]): 1.0}, 0.0
                lhs[var(c["y_var"])] = lhs.get(var(c["y_var"]), 0.0) - p
            else:
                raise ValueError(f"unknown constraint type {t}")
            if rhs is None:
                raise ValueError(f"unparsed limit '{c.get('limit')}'")
            cons.append(Constraint(f"c{k}_{t}", lhs, op, float(rhs)))
    except (KeyError, ValueError) as e:
        return None, str(e)
    return Formulation([Variable(n) for n in names], objective, cons), ""


def load(split: str = "test", root: Path | None = None) -> list[Problem]:
    root = root or download()
    out = []
    for line in (root / f"{split}.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        pid, rec = next(iter(json.loads(line).items()))
        form, issue = reference_formulation(rec)
        out.append(Problem(str(pid), split, rec["document"].strip(), form,
                           [c["type"] for c in rec["const_declarations"]], issue, rec))
    return out
