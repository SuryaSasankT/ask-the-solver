"""Ask the solver: type an optimization problem in plain English, get a model and an optimal answer.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from askopt.agent import ask                                  # noqa: E402
from askopt.config import DEFAULT_MODELS, RESULTS_DIR         # noqa: E402
from askopt.data import load                                  # noqa: E402
from askopt.formulation import Formulation                    # noqa: E402
from askopt.solve import solve                                # noqa: E402

st.set_page_config(page_title="Ask the solver", layout="wide")


@st.cache_resource
def problems():
    test = [p for p in load("test") if p.reference is not None]
    return test, load("train")


@st.cache_resource
def baseline(_train):
    from askopt.baseline import RetrievalBaseline
    return RetrievalBaseline(_train)


@st.cache_resource
def fewshot(_train):
    from askopt.prompts import FewShot
    return FewShot(_train)


test, train = problems()

with st.sidebar:
    st.header("Settings")
    provider = st.selectbox("Who writes the model?", ["Anthropic", "OpenAI", "Baseline (no API key)"])
    key_env = {"Anthropic": "ANTHROPIC_API_KEY", "OpenAI": "OPENAI_API_KEY"}.get(provider)
    if key_env:
        prov = "anthropic" if key_env.startswith("ANTHROPIC") else "openai"
        model = st.text_input("Model", DEFAULT_MODELS[prov])
        if not os.environ.get(key_env):
            key = st.text_input(f"{key_env}", type="password", help="Used for this session only, never saved.")
            if key:
                os.environ[key_env] = key
        strategy = st.radio("Prompting", ["few_shot", "zero_shot"],
                            format_func=lambda s: "Few-shot (3 similar solved examples)" if s == "few_shot" else "Zero-shot")
        mode = st.radio("Output", ["json", "code"],
                        format_func=lambda s: "Structured JSON model" if s == "json" else "Pyomo code")
        repairs = st.slider("Self-correction rounds", 0, 3, 2)

tab_ask, tab_bench = st.tabs(["Ask", "Benchmark results"])

with tab_ask:
    st.title("Ask the solver")
    st.caption("Plain-English optimization problem -> LLM writes the model -> HiGHS solves it -> answer.")
    pick = st.selectbox("Start from an NL4Opt test problem (or type your own below)",
                        range(len(test)), format_func=lambda i: test[i].text[:110] + "...")
    text = st.text_area("Problem", test[pick].text, height=170)
    if st.button("Solve", type="primary"):
        if provider.startswith("Baseline"):
            f = baseline(train).formulate(text)
            res = solve(f) if f else None
            answer = {"status": res.status if res else "parse_error", "objective": res.objective if res else None,
                      "formulation": f, "values": res.values if res else {}, "attempts": []}
        else:
            if not os.environ.get(key_env):
                st.error(f"Add your {key_env} in the sidebar.")
                st.stop()
            from askopt.llm import make_llm
            llm = make_llm("anthropic" if key_env.startswith("ANTHROPIC") else "openai", model)
            with st.spinner("Writing and solving the model..."):
                a = ask(text, llm, fewshot(train) if strategy == "few_shot" else None, mode, repairs)
            answer = {"status": a.status, "objective": a.objective, "formulation": a.formulation,
                      "values": a.values, "attempts": a.attempts}
        c1, c2 = st.columns([3, 2])
        with c1:
            st.subheader("Model")
            if answer["formulation"] is not None:
                st.latex(answer["formulation"].to_latex())
                with st.expander("JSON"):
                    st.code(answer["formulation"].to_json(), language="json")
            elif answer["attempts"]:
                st.code(answer["attempts"][-1].reply, language="python")
        with c2:
            st.subheader("Answer")
            if answer["status"] == "optimal":
                st.metric("Optimal objective value", f"{answer['objective']:,.4g}")
                if answer["values"]:
                    st.dataframe(pd.Series(answer["values"], name="value").round(4))
            else:
                st.error(f"No optimal solution: {answer['status']}")
            ref = next((p for p in test if p.text.strip() == text.strip()), None)
            if ref is not None:
                lp, ip = solve(ref.reference.with_types("continuous")), solve(ref.reference.with_types("integer"))
                st.caption(f"Reference answer: {lp.objective:,.4g} (continuous)"
                           + (f", {ip.objective:,.4g} (whole numbers)" if ip.ok else ""))
        for k, att in enumerate(answer["attempts"]):
            with st.expander(f"Attempt {k + 1}: {att.status}" + (f" ({att.message})" if att.message else "")):
                st.code(att.reply)

with tab_bench:
    board = RESULTS_DIR / "leaderboard.md"
    if board.exists():
        st.markdown(board.read_text())
        for img in ["accuracy.png", "outcomes.png"]:
            if (RESULTS_DIR / img).exists():
                st.image(str(RESULTS_DIR / img))
        runs = sorted((RESULTS_DIR / "runs").glob("*.jsonl"))
        run = st.selectbox("Inspect a run", runs, format_func=lambda p: p.stem)
        df = pd.read_json(run, lines=True)
        st.dataframe(df[["pid", "outcome", "objective", "reference_lp", "reference_integer", "attempts", "text"]],
                     width="stretch", height=380)
    else:
        st.info("No benchmark runs yet: `python -m askopt.benchmark --method baseline`")
