# Ask the Solver

**Type an optimization problem in plain English; an LLM writes the mathematical model, an open-source solver (HiGHS) solves it, and the answer is checked against the NL4Opt benchmark.**

Generative AI (Anthropic or OpenAI) + operations research (Pyomo, HiGHS), with a reproducible evaluation harness: prompting strategies, self-correction, safe execution of model-written code, and error analysis.

```
 "A coconut seller can use rickshaws or ox carts..."      ┌─────────────── self-correction ───────────────┐
        │                                                 │  parse error / infeasible / unbounded ->       │
        ▼                                                 │  error message sent back, LLM tries again      │
  prompt (zero-shot or few-shot with 3 similar   ──►  LLM ──►  JSON model  ──►  validate ──►  Pyomo ──►  HiGHS ──►  optimal value
  solved problems retrieved by TF-IDF)                      or Pyomo code ──► sandbox ─────────────┘                │
                                                                                                                    ▼
                                                                  compare with the reference answer (NL4Opt annotations)
```

## Results (NL4Opt test set, 268 problems)

| Method | Correct optimal value | Model runs | Notes |
|---|---|---|---|
| Reference check: the annotated model through the same pipeline | **100.0%** | 100.0% | Confirms parsing, solving and grading are right |
| Baseline without an LLM: retrieve the most similar solved problem, swap in the new numbers | **9.0%** | 84.7% | Templates alone rarely transfer |
| Anthropic / OpenAI, 4 prompting settings | *run with your API key* | | see [Run the LLM benchmark](#run-the-llm-benchmark) |

The LLM rows are not filled in here because they need an API key, and this repository only reports numbers that were actually measured. One command runs all four settings and writes the table to `results/leaderboard.md` and the charts to `results/accuracy.png` and `results/outcomes.png`.

**Grading.** A model is correct when it solves to optimality and its objective is within 0.01% of the reference value. NL4Opt does not say which variables must be whole numbers, so the reference is solved both ways (continuous and integer) and either match counts; each record says which one matched.

**About the dataset.** NL4Opt's annotations give the model's terms but not its optimal value, so `askopt/data.py` rebuilds each annotated model and solves it. Of the 289 test problems, **268** have a solvable reference; **21 are infeasible or unbounded as written** and are excluded. Example: an ad campaign that requires at least 15 radio ads ($5,000 each) and 35 social-media ads ($9,150 each) on a $250,000 budget; the minimums alone cost $395,250.

![Baseline outcomes](results/outcomes.png)

## How it works

### 1. The model format (`askopt/formulation.py`)
The LLM returns a model as data, not code:
```json
{"variables":   [{"name": "rickshaws", "type": "integer"}, {"name": "ox_carts", "type": "integer"}],
 "objective":   {"sense": "maximize", "terms": {"rickshaws": 50, "ox_carts": 30}},
 "constraints": [{"name": "budget", "terms": {"rickshaws": 10, "ox_carts": 8}, "sense": "<=", "rhs": 200},
                 {"name": "pollution", "terms": {"rickshaws": 1, "ox_carts": -1}, "sense": "<=", "rhs": 0}]}
```
It is validated (every term uses a declared variable, senses are `<=`, `>=` or `=`, numbers are numbers), turned into a Pyomo model, and solved with HiGHS. A data format is safe to run, easy to check, and easy to compare with the reference.

### 2. Prompting (`askopt/prompts.py`)
- **Zero-shot:** instructions plus the problem. The instructions cover the traps that cause most errors: percentages as fractions, "x is at least twice y" as `x - 2y >= 0`, ratio constraints over the total, and whole-number variables.
- **Few-shot:** the 3 most similar training problems (TF-IDF cosine similarity) are shown with their correct models.
- **Code mode:** the LLM writes a `build_model()` function in Pyomo instead of JSON, to compare structured output with free-form code.

### 3. Self-correction (`askopt/agent.py`)
If the reply cannot be parsed, the solver fails, or the model is infeasible or unbounded (usually a flipped or missing constraint), the error message goes back to the LLM, which gets up to 2 more tries. The benchmark reports first-try and final accuracy, so the value of the repair loop is visible.

### 4. Running model-written code safely (`askopt/codeexec.py`)
Code is checked before it runs (only `pyomo` and `math` imports; no `open`, `eval`, `exec`, `getattr`, dunder attributes), then executed in a separate process with a time limit and an import guard. This is a guard rail for benchmarking, not a sandbox for untrusted users.

### 5. Benchmark harness (`askopt/benchmark.py`)
Every LLM reply is cached on disk (`data/llm_cache/`), so a run can be repeated, inspected or re-graded at no cost, and results are reproducible. Each run saves per-problem records (`results/runs/`), a summary with accuracy by constraint type and an error breakdown (wrong value, infeasible, unbounded, parse error), and a row in `results/leaderboard.csv`.

## Run it

```bash
pip install -r requirements.txt
python -m askopt.benchmark --method reference      # plumbing check, 100%   (downloads NL4Opt on first use)
python -m askopt.benchmark --method baseline       # no-LLM baseline, 9.0%
pytest -q                                          # 25 tests, no API key needed
streamlit run app/streamlit_app.py                 # try your own problems
```

### Run the LLM benchmark
```bash
export ANTHROPIC_API_KEY=...                       # or OPENAI_API_KEY with --provider openai
python -m askopt.benchmark --grid --provider anthropic --model <model name>
```
`--grid` runs four settings on the 268 test problems: zero-shot JSON, few-shot JSON, few-shot JSON with self-correction, and few-shot Pyomo code with self-correction. That is about 1,070 first attempts plus repair rounds. Use `--limit 50` for a cheaper first look, `--model` to choose a model (or set `ASKOPT_ANTHROPIC_MODEL` / `ASKOPT_OPENAI_MODEL`), and `--backend langchain` to route the same calls through LangChain.

The **Streamlit app** lets you pick Anthropic, OpenAI or the no-key baseline, type a problem (or start from a test problem), and see the model in math notation, the JSON, the optimal values, every attempt, and the reference answer. A second tab browses benchmark runs problem by problem.

## Project structure
```
askopt/
  data.py          NL4Opt download and parsing; rebuilds and solves each annotated model (reference answers)
  formulation.py   the JSON model format: validation, parsing LLM replies, LaTeX rendering
  solve.py         Pyomo model building and HiGHS solve (optimal / infeasible / unbounded / error)
  llm.py           Anthropic, OpenAI and LangChain backends; on-disk reply cache; scripted LLM for tests
  prompts.py       zero-shot, few-shot retrieval, repair and code-mode prompts
  agent.py         ask(): prompt -> reply -> model -> solve -> self-correction loop
  codeexec.py      static checks and isolated execution of LLM-written Pyomo code
  baseline.py      retrieval + number-swap baseline (no LLM)
  benchmark.py     grading, runs, leaderboard
  report.py        charts and markdown table
app/streamlit_app.py   interactive demo and run browser
tests/test_core.py     number parsing, constraint semantics, JSON validation, repair loop, sandbox, cache, grading
```

## Design decisions worth noting
- **Reference answers are rebuilt, not assumed.** The annotations had to be read carefully: the same variable appears as "truck" and "trucks", objectives can be a plain sum of variables, and multipliers are words ("a third", "twice"). The reference check scoring 100% shows the rebuilt models and the pipeline agree.
- **Infeasible and unbounded count as failures** for the LLM, but they trigger a repair attempt, because they nearly always mean a constraint was flipped or dropped.
- **Lenient on integrality, strict on value.** Problems rarely say whether answers must be whole numbers, so either reference counts, but the value must match to 0.01%.

## Limitations and next steps
- LLM accuracy numbers need to be produced with an API key (see above).
- The JSON format covers linear and integer programs, which is all of NL4Opt; nonlinear models would need the code mode.
- Next: compare models and prompt variants, add a "self-check" step where the LLM verifies its model against the text before solving, and evaluate on harder benchmarks (for example NL4Opt's successor ORQA, or industrial-size problems).

## Data and credits
NL4Opt competition dataset (NeurIPS 2022), MIT licence: [github.com/nl4opt/nl4opt-competition](https://github.com/nl4opt/nl4opt-competition).
Ramamonjison et al., "NL4Opt Competition: Formulating Optimization Problems Based on Their Natural Language Descriptions", PMLR 220, 2023.

## Tools
Python · Anthropic API · OpenAI API · LangChain (optional) · Pyomo · HiGHS · scikit-learn · pandas · Matplotlib · Streamlit · pytest

## License
MIT. See [LICENSE](LICENSE).

**Author:** Surya Sasank Tadepalli
