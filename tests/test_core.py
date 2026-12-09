import json

import pytest

from askopt import codeexec
from askopt.agent import ask
from askopt.benchmark import Reference, close, grade, run
from askopt.data import load, parse_number, reference_formulation
from askopt.formulation import Formulation, FormulationError, extract_json
from askopt.llm import CachedLLM, ScriptedLLM
from askopt.prompts import FewShot, render_example
from askopt.solve import solve

COCONUTS = {  # an NL4Opt dev record (trimmed)
    "document": "A coconut seller has to transport coconuts using either rickshaws or ox carts...",
    "vars": ["rickshaws", "ox carts"],
    "var_mention_to_first_var": {"rickshaws": "rickshaws", "ox carts": "ox carts", "ox cart": "ox carts"},
    "order_mapping": {"rickshaws": 0, "ox carts": 1, "ox cart": 1},
    "obj_declaration": {"type": "objective", "direction": "maximize", "terms": {"rickshaws": "50", "ox carts": "30"}},
    "const_declarations": [
        {"type": "linear", "limit": "200", "terms": {"rickshaws": "10", "ox cart": "8"}, "operator": "LESS_OR_EQUAL"},
        {"type": "xy", "x_var": "rickshaws", "y_var": "ox carts", "operator": "LESS_OR_EQUAL"}],
}


@pytest.fixture(scope="module")
def test_problems():
    return [p for p in load("test") if p.reference is not None]


# ----------------------------------------------------------------------------- reference models
@pytest.mark.parametrize("text,value", [("1,200", 1200), ("$3.5", 3.5), ("35%", 35), ("twice", 2), ("a third", 1 / 3),
                                        ("two thirds", 2 / 3), ("three times", 3), ("half", 0.5), ("1/4", 0.25),
                                        ("five", 5), ("one hundred", 100)])
def test_parse_number(text, value):
    assert parse_number(text) == pytest.approx(value)


def test_reference_model_from_annotation():
    f, issue = reference_formulation(COCONUTS)
    assert issue == "" and [v.name for v in f.variables] == ["rickshaws", "ox carts"]   # "ox cart" merged
    lp = solve(f.with_types("continuous"))
    assert lp.ok and lp.objective == pytest.approx(50 * 200 / 18 + 30 * 200 / 18)     # x = y = 200/18
    ip = solve(f.with_types("integer"))
    assert ip.ok and ip.objective == pytest.approx(880)                                # x = y = 11


def test_ratio_and_xby_semantics():
    rec = {"vars": ["a", "b"], "order_mapping": {"a": 0, "b": 1},
           "obj_declaration": {"type": "objective", "direction": "maximize", "terms": {"a": "1", "b": "1"}},
           "const_declarations": [{"type": "sum", "limit": "100", "operator": "LESS_OR_EQUAL"},
                                  {"type": "ratio", "limit": "25%", "var": "a", "operator": "LESS_OR_EQUAL"},
                                  {"type": "xby", "x_var": "b", "param": "twice", "y_var": "a", "operator": "GREATER_OR_EQUAL"}]}
    f, _ = reference_formulation(rec)
    r = solve(f)
    assert r.ok and r.objective == pytest.approx(100)
    assert r.values["a"] <= 25 + 1e-6 and r.values["b"] >= 2 * r.values["a"] - 1e-6


def test_every_usable_test_problem_has_a_reference(test_problems):
    assert len(test_problems) == 289                  # all annotations parse
    ok = sum(solve(p.reference).ok for p in test_problems[:40])
    assert ok >= 35


# ----------------------------------------------------------------------------- LLM output handling
def test_json_extraction_tolerates_prose_and_fences():
    d = {"variables": [{"name": "x"}], "objective": {"sense": "max", "terms": {"x": 1}},
         "constraints": [{"terms": {"x": 1}, "sense": "≤", "rhs": 4}]}
    for text in [json.dumps(d), f"Here you go:\n```json\n{json.dumps(d)}\n```", f"Model: {json.dumps(d)} Done."]:
        f = Formulation.from_text(text)
        assert solve(f).objective == pytest.approx(4)


@pytest.mark.parametrize("bad,msg", [
    ("no json here", "no JSON"),
    ('{"variables": [{"name": "x"}], "objective": {"sense": "max", "terms": {"y": 1}}}', "undeclared"),
    ('{"variables": [{"name": "x"}], "objective": {"sense": "best", "terms": {"x": 1}}}', "sense"),
    ('{"variables": [{"name": "x"}], "objective": {"sense": "max", "terms": {"x": 1}}, '
     '"constraints": [{"terms": {"x": 1}, "sense": "<", "rhs": 1}]}', "sense"),
])
def test_invalid_models_are_rejected(bad, msg):
    with pytest.raises(FormulationError, match=msg):
        Formulation.from_text(bad)


def test_repair_loop_feeds_the_error_back(test_problems):
    p = test_problems[0]
    unbounded = '{"variables": [{"name": "x"}], "objective": {"sense": "maximize", "terms": {"x": 1}}}'
    llm = ScriptedLLM([unbounded, render_example(p.reference, "json")])
    a = ask(p.text, llm, max_repairs=1)
    assert [x.status for x in a.attempts] == ["unbounded", "optimal"]
    assert "without limit" in llm.calls[1][-1]["content"]


def test_code_mode_runs_and_sandbox_blocks(test_problems):
    p = test_problems[0]
    a = ask(p.text, ScriptedLLM([render_example(p.reference, "code")]), mode="code", max_repairs=0)
    assert a.ok and a.objective == pytest.approx(solve(p.reference).objective)
    for bad in ["import subprocess\ndef build_model(): pass", "def build_model():\n    return eval('1')",
                "def build_model():\n    return ().__class__.__bases__"]:
        with pytest.raises(codeexec.CodeError):
            codeexec.check(bad)


def test_cache_returns_same_reply_without_calling_again(tmp_path):
    inner = ScriptedLLM(["first", "second"])
    llm = CachedLLM(inner, cache_dir=tmp_path)
    assert llm.complete("s", [{"role": "user", "content": "q"}]) == "first"
    again = CachedLLM(ScriptedLLM(["other"]), cache_dir=tmp_path)
    assert again.complete("s", [{"role": "user", "content": "q"}]) == "first"
    assert len(inner.calls) == 1


# ----------------------------------------------------------------------------- grading and benchmark
def test_grading_accepts_continuous_or_integer_reference():
    ref = Reference(lp=887.5, ip=880.0)
    assert grade("optimal", 887.5, ref)["matches_lp"] and grade("optimal", 880.0, ref)["matches_integer"]
    assert grade("optimal", 850.0, ref)["outcome"] == "wrong_value"
    assert grade("infeasible", None, ref)["outcome"] == "infeasible"
    assert close(1000.0, 1000.05) and not close(1000.0, 1001.0)


def test_benchmark_with_a_perfect_scripted_llm(test_problems, tmp_path, monkeypatch):
    import askopt.benchmark as B
    monkeypatch.setattr(B, "RESULTS_DIR", tmp_path)
    sub = test_problems[:6]
    replies = {p.text.strip()[:60]: render_example(p.reference, "json") for p in sub}
    llm = ScriptedLLM(replies, name="scripted:gold")
    s = run("llm", limit=6, strategy="zero_shot", repairs=0, llm=llm, workers=1)
    assert s["n_problems"] == 6 and s["accuracy"] == 1.0 and (tmp_path / "leaderboard.csv").exists()


def test_few_shot_retrieves_similar_problems():
    fs = FewShot(load("train"), k=3)
    msgs = fs.messages("A farmer transports chickens by truck or train with a budget.")
    assert len(msgs) == 6 and msgs[0]["role"] == "user" and json.loads(msgs[1]["content"])["variables"]
