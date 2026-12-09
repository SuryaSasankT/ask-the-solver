"""Non-LLM baseline: retrieve the most similar solved problem and swap in the new numbers.

NL4Opt problems often reuse a template ("A company makes X and Y; each X needs ...").
The baseline finds the nearest training problem by TF-IDF, takes its annotated model, and
replaces every number that came from that problem's text with the number in the same position
of the new problem's text. It works when the new problem follows the same template and number
order, and fails otherwise, which shows how much the LLM's actual reading adds.
"""
from __future__ import annotations

import copy
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .data import parse_number, reference_formulation
from .formulation import Formulation

NUM = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")


def numbers(text: str) -> list[float]:
    return [parse_number(t) for t in NUM.findall(text)]


class RetrievalBaseline:
    name = "baseline:retrieval"

    def __init__(self, train_problems: list):
        self.pool = [p for p in train_problems if p.reference is not None and p.raw]
        self.vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.mat = self.vec.fit_transform([p.text for p in self.pool])

    def formulate(self, text: str) -> Formulation | None:
        nn = self.pool[int(linear_kernel(self.vec.transform([text]), self.mat).ravel().argmax())]
        src, dst = numbers(nn.text), numbers(text)
        rec = copy.deepcopy(nn.raw)

        def swap(value):
            v = parse_number(value)
            if v is None or v not in src:
                return value
            j = src.index(v)
            if j >= len(dst):
                return value
            new = dst[j]
            return f"{new:g}%" if "%" in str(value) else f"{new:g}"

        obj = rec["obj_declaration"]
        if "terms" in obj:
            obj["terms"] = {k: swap(v) for k, v in obj["terms"].items()}
        for c in rec["const_declarations"]:
            for key in ("limit", "param"):
                if key in c:
                    c[key] = swap(c[key])
            if "terms" in c:
                c["terms"] = {k: swap(v) for k, v in c["terms"].items()}
        form, _ = reference_formulation(rec)
        return form
