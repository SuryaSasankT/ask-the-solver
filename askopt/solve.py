"""Build a Pyomo model from a Formulation and solve it with HiGHS."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pyomo.environ as pyo
from pyomo.opt import TerminationCondition as TC

from .config import SOLVE_TIME_LIMIT
from .formulation import Formulation

logging.getLogger("pyomo").setLevel(logging.ERROR)


@dataclass
class SolveResult:
    status: str                    # optimal | infeasible | unbounded | error
    objective: float | None = None
    values: dict = field(default_factory=dict)
    message: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "optimal"


def to_pyomo(f: Formulation) -> pyo.ConcreteModel:
    m = pyo.ConcreteModel()
    names = [v.name for v in f.variables]
    m.V = pyo.Set(initialize=range(len(names)))
    domain = {"continuous": pyo.Reals, "integer": pyo.Integers, "binary": pyo.Binary}
    m.x = pyo.Var(m.V)
    for i, v in enumerate(f.variables):
        m.x[i].domain = domain[v.type]
        if v.type != "binary":
            m.x[i].setlb(v.lower)
            m.x[i].setub(v.upper)
    pos = {n: i for i, n in enumerate(names)}

    def expr(terms):
        return sum(c * m.x[pos[n]] for n, c in terms.items())

    m.obj = pyo.Objective(expr=expr(f.objective.terms) + f.objective.constant,
                          sense=pyo.maximize if f.objective.sense == "maximize" else pyo.minimize)
    m.cons = pyo.ConstraintList()
    for c in f.constraints:
        lhs = expr(c.terms)
        if isinstance(lhs, (int, float)):            # constraint with no variables: check it directly
            if not {"<=": lhs <= c.rhs, ">=": lhs >= c.rhs, "=": abs(lhs - c.rhs) < 1e-9}[c.sense]:
                m.cons.add(m.x[0] - m.x[0] >= 1)    # 0 >= 1: infeasible on purpose
            continue
        m.cons.add({"<=": lhs <= c.rhs, ">=": lhs >= c.rhs, "=": lhs == c.rhs}[c.sense])
    return m


def solve_model(m: pyo.ConcreteModel, names: list[str] | None = None, time_limit: int = SOLVE_TIME_LIMIT) -> SolveResult:
    """Solve any Pyomo model with one active objective (also used for LLM-written Pyomo code)."""
    solver = pyo.SolverFactory("appsi_highs")
    solver.config.time_limit = time_limit
    try:
        res = solver.solve(m, load_solutions=False)
    except Exception as e:                            # noqa: BLE001 - report any solver failure
        return SolveResult("error", message=f"{type(e).__name__}: {e}")
    tc = res.solver.termination_condition
    if tc == TC.optimal:
        m.solutions.load_from(res)
        obj = next(m.component_data_objects(pyo.Objective, active=True))
        vals = {}
        if names is not None:
            vals = {n: (pyo.value(m.x[i], exception=False) or 0.0) for i, n in enumerate(names)}
        return SolveResult("optimal", float(pyo.value(obj)), vals)
    if tc in (TC.infeasible, TC.infeasibleOrUnbounded):
        return SolveResult("infeasible", message="the model has no feasible solution"
                           if tc == TC.infeasible else "the model is infeasible or unbounded")
    if tc == TC.unbounded:
        return SolveResult("unbounded", message="the objective can improve without limit (missing constraint?)")
    return SolveResult("error", message=f"solver stopped: {tc}")


def solve(f: Formulation, time_limit: int = SOLVE_TIME_LIMIT) -> SolveResult:
    try:
        m = to_pyomo(f)
    except Exception as e:                            # noqa: BLE001
        return SolveResult("error", message=f"could not build the model: {e}")
    return solve_model(m, [v.name for v in f.variables], time_limit)
