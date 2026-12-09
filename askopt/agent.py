"""Ask the solver: plain-English problem -> LLM -> model -> HiGHS -> answer, with self-correction.

    result = ask(problem_text, llm)                         # zero-shot, JSON model
    result = ask(problem_text, llm, fewshot=FewShot(train))  # with retrieved worked examples
    result = ask(problem_text, llm, mode="code")             # LLM writes Pyomo code instead

If the reply cannot be parsed, the solver fails, or the model is infeasible/unbounded, the
error is sent back to the LLM and it gets another try (up to `max_repairs` times). Infeasible
or unbounded models are usually a missed or flipped constraint, so they count as failures here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import codeexec
from .config import MAX_REPAIRS
from .formulation import Formulation, FormulationError
from .llm import LLM
from .prompts import REPAIR, SYSTEM_CODE, SYSTEM_JSON, FewShot, user_message
from .solve import SolveResult, solve


@dataclass
class Attempt:
    reply: str
    status: str                # parse_error | error | infeasible | unbounded | optimal
    objective: float | None
    message: str = ""


@dataclass
class Answer:
    status: str
    objective: float | None
    formulation: Formulation | None = None
    values: dict = field(default_factory=dict)
    attempts: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "optimal"


def _evaluate_reply(reply: str, mode: str) -> tuple[Attempt, Formulation | None, SolveResult | None]:
    if mode == "code":
        try:
            code = codeexec.extract_code(reply)
            out = codeexec.run(code)
        except codeexec.CodeError as e:
            return Attempt(reply, "parse_error", None, str(e)), None, None
        return Attempt(reply, out["status"], out.get("objective"), out.get("message", "")), None, None
    try:
        f = Formulation.from_text(reply)
    except FormulationError as e:
        return Attempt(reply, "parse_error", None, str(e)), None, None
    r = solve(f)
    return Attempt(reply, r.status, r.objective, r.message), f, r


def ask(problem: str, llm: LLM, fewshot: FewShot | None = None, mode: str = "json",
        max_repairs: int = MAX_REPAIRS) -> Answer:
    system = SYSTEM_CODE if mode == "code" else SYSTEM_JSON
    messages = (fewshot.messages(problem, mode) if fewshot else []) + [
        {"role": "user", "content": user_message(problem)}]
    attempts, form, res = [], None, None
    for _ in range(max_repairs + 1):
        reply = llm.complete(system, messages)
        att, form, res = _evaluate_reply(reply, mode)
        attempts.append(att)
        if att.status == "optimal":
            break
        problem_text = att.message or att.status
        messages = messages + [{"role": "assistant", "content": reply},
                               {"role": "user", "content": REPAIR.format(error=problem_text)}]
    last = attempts[-1]
    return Answer(last.status, last.objective, form if last.status != "parse_error" else None,
                  res.values if res is not None and res.ok else {}, attempts)
