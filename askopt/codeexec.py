"""Run LLM-written Pyomo code safely enough for a benchmark.

Two layers: (1) a static check of the code's syntax tree (only `pyomo` and `math` imports; no
file, process, network or reflection calls; no dunder attributes); (2) execution in a separate
Python process with a time limit and a restricted import function. This is a guard rail for
benchmarking, not a security sandbox for untrusted users.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import textwrap

ALLOWED_MODULES = ("pyomo", "math")
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "vars",
                "getattr", "setattr", "delattr", "breakpoint", "exit", "quit", "help", "memoryview"}


class CodeError(ValueError):
    pass


def extract_code(reply: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", reply, re.S)
    return (m.group(1) if m else reply).strip()


def check(code: str) -> None:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise CodeError(f"syntax error: {e}") from e
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [node.module or ""]
        else:
            mods = []
        for mod in mods:
            if not mod.split(".")[0] in ALLOWED_MODULES:
                raise CodeError(f"import of '{mod}' is not allowed (only pyomo and math)")
        if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            raise CodeError(f"use of '{node.id}' is not allowed")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise CodeError(f"access to '{node.attr}' is not allowed")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "build_model" for n in tree.body):
        raise CodeError("the code must define build_model()")


RUNNER = textwrap.dedent("""
    import builtins, json, sys
    _real_import = builtins.__import__
    def _guarded(name, *a, **k):
        if name.split(".")[0] not in ("pyomo", "math") and not name.startswith(("_", "numpy", "scipy", "highspy")):
            raise ImportError(f"import of {name} blocked")
        return _real_import(name, *a, **k)
    import logging
    logging.disable(logging.CRITICAL)
    import pyomo.environ as pyo
    from askopt.solve import solve_model
    code = sys.stdin.read()
    ns = {}
    builtins.__import__ = _guarded
    exec(compile(code, "<llm>", "exec"), ns)
    model = ns["build_model"]()
    builtins.__import__ = _real_import
    if not isinstance(model, pyo.ConcreteModel):
        raise TypeError("build_model() must return a pyomo ConcreteModel")
    objs = list(model.component_data_objects(pyo.Objective, active=True))
    if len(objs) != 1:
        raise ValueError(f"expected one active objective, found {len(objs)}")
    r = solve_model(model)
    print(json.dumps({"status": r.status, "objective": r.objective, "message": r.message}))
""")


def run(code: str, timeout: int = 60) -> dict:
    """Return {"status", "objective", "message"}; status 'error' covers crashes and timeouts."""
    check(code)
    from pathlib import Path
    root = str(Path(__file__).resolve().parents[1])
    try:
        p = subprocess.run([sys.executable, "-c", RUNNER], input=code, capture_output=True, text=True,
                           timeout=timeout, cwd=root, env={"PYTHONPATH": root, "PATH": "/usr/bin:/bin"})
    except subprocess.TimeoutExpired:
        return {"status": "error", "objective": None, "message": f"timed out after {timeout}s"}
    if p.returncode != 0:
        last = (p.stderr.strip().splitlines() or ["unknown error"])[-1]
        return {"status": "error", "objective": None, "message": last[:400]}
    return json.loads(p.stdout.strip().splitlines()[-1])
