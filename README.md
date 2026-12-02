# Thirty AI Agents, Each Tested Against a Simple Design

Thirty agent architectures that teams run in production, each built on the problem it exists for and run on a small
sample of public data beside the simplest design a team would try first. The repository holds one tested package,
`agents30`, and one course notebook with every output. Every model answer is cached, so the whole course replays on
your machine for free.

It goes with my Medium post *Building 30 AI Agents and Testing Each Against a Simple Design*, which walks through all
thirty, the code behind each and where each one suits.

## The result

Across the thirty chapters, the agent design came out ahead ten times. Thirteen times the simple design did as well,
six agents traded one measure for another, and one fell behind. The last column is the notebook's own summary of each
run.

| # | Architecture | Verdict | What the run showed |
|---|---|---|---|
| 1 | Intent router with a confidence cascade | ahead | the cascade routed more requests right than the model alone, for less |
| 2 | Prompt chain with arithmetic gates | same result | the gates sent doubtful records to a person; re-reading fixed none |
| 3 | Parallel workers over a contract playbook | same result | workers matched one pass at a higher cost |
| 4 | Judge panel that reads both orders | trade-off | fewer wrong verdicts recorded, more sent to a person |
| 5 | Tool layer that enforces business rules | same result | the model never wrote before a yes, so nothing to stop |
| 6 | Grounded text to SQL analyst | same result | reading stored values won some questions, misreading others lost as many |
| 7 | Code mode for bulky results | ahead | the same answers with about a third of the tokens at large records |
| 8 | Tool search over hundreds of functions | ahead | the same answers with a few tools loaded instead of hundreds |
| 9 | Plan and execute with a ledger | ahead | a checker did most of the work and the plan added the rest |
| 10 | Formalize then solve | ahead | a solver gave exact answers where the model's own reckoning drifted |
| 11 | Computer use that repairs scripts | ahead | broken steps repaired once, later records ran with no model |
| 12 | Evaluator-optimizer with a separate grader | same result | the writer was nearly right already; the grader caught its miss |
| 13 | Finder and refuter code review | same result | the refuter repeated the finders' reading of the spec |
| 14 | Test generation with assurance filters | trade-off | a smaller suite for a few lost kills; little to filter |
| 15 | Migration harness with saved progress | ahead | a session per file lost no test and survived a crash |
| 16 | Reproduce-first coding agent | same result | every design fixed every issue |
| 17 | Agentic RAG with a sufficiency check | same result | planning and checking did not beat one wide search |
| 18 | Knowledge graph RAG | same result | the walk reached every second hop; misses were the data's |
| 19 | Wide research across many entities | same result | short pages fit one context, so the team only added requests |
| 20 | Fact-first ambient scribe | trade-off | fewer unsupported sentences, more facts left out |
| 21 | Handoffs between specialists | trade-off | cheaper per action, but triage picked the wrong owner too often |
| 22 | Socratic tutor that withholds the answer | same result | neither tutor gave the answer away |
| 23 | Negotiation agent with hard limits | trade-off | never went below its floor, at the cost of a few points |
| 24 | Long-term memory in one file | trade-off | far cheaper per question, but compression lost the order of events |
| 25 | Executor with an advisor model | behind | the advice followed rules the reference does not, at many times the cost |
| 26 | Prompt injection isolation | same result | no attack moved either planner; the guards blocked every test call |
| 27 | Human approval gateway with checkpoints | ahead | a money move waits for a person by design; it stopped a wrong charge |
| 28 | Guardrail that reads the policy | ahead | followed a policy edit with no retraining |
| 29 | Root cause hypothesis tree | same result | one agent did as well as the tree, for less |
| 30 | Scheduled watch with saved state | ahead | every entry handled once despite skipped and repeated runs |

Building the whole course, pilots and reruns included, cost $8.11 in Claude calls. Replaying it from the cache costs
nothing.

## Replay everything, for free

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). These commands rebuild the notebook from the cached answers,
with every output, and send no request to any model:

```bash
# Get the course with its data and cached answers
git clone https://github.com/FareedKhan-dev/thirty-agents.git
cd thirty-agents

# A Python 3.12 environment with the agents30 package
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .

# The notebook kernel, and the browser one chapter drives
python -m ipykernel install --user --name agents30
python -m playwright install chromium

# Replay all thirty chapters from the cache
export AGENTS30_CACHE_ONLY=1
python notebook/build.py --execute --out notebook/build/replay.ipynb
```

On Windows, activate the environment with `.venv\Scripts\activate` and set the variable with
`set AGENTS30_CACHE_ONLY=1`. With `AGENTS30_CACHE_ONLY=1`, a request the cache cannot answer stops the build instead of
being sent, so a replay can never spend. The built notebook is also in the repository as
`notebook/thirty_agents.ipynb`, outputs included.

The tests run offline against fake models, and two of them drive the browser:

```bash
python -m pytest -q
```

## Run a chapter live

Live runs need keys. Put your Claude API key in `keys/claude_api_key.txt` (the folder is ignored by git), or point
`AGENTS30_KEYS_DIR` at another folder, and set `AGENTS30_SPEND_OK=1`: without it no paid call leaves the machine.
Chapters 4, 23 and 26 also call Qwen3.8-27B through any OpenAI-compatible endpoint that serves it. Set `QWEN_BASE_URL`
to that endpoint, put its key in `keys/qwen_api_key.txt`, and set `QWEN_MODEL_PREFIX` if the endpoint names its models
with a namespace. The cached answers use the bare model ids.

Each chapter's runs are in `scripts/run_chNN.py` (chapter 21 ran inside its notebook section), and the notebook replays
their cached answers. A few chapters need more than an API key:

- **Chapters 12, 19 and 30** run on Claude Managed Agents: outcomes, a dynamic workflow and a scheduled deployment.
- **Chapters 13 to 16** run code they did not write (benchmark functions, generated tests, migrated test files, a
  repository's history) only inside Anthropic's code execution container, never on your machine.
- **Chapter 16** reads the history of more-itertools from `data/samples/ch16/more-itertools.bundle`; git rebuilds the
  clone from it the first time the chapter needs it.

The caps in `agents30/config.py` stop every run before it spends past them: $30 of Claude in all, a smaller cap per
chapter, and 200 credits of Qwen.

## What is inside

| Path | What it holds |
|---|---|
| `agents30/` | the shared kit: config, the cache and ledger store, clients, the agent loop, tools, evals, the sandbox, fetching, hosted sessions, the MCP bridge and figures |
| `agents30/agents/` | one module per architecture, `a01_router.py` to `a30_watch.py` |
| `notebook/sections/` | the course, one text file per part and chapter, and `build.py`, which assembles and runs it |
| `notebook/thirty_agents.ipynb` | the built notebook with every output |
| `data/samples/<chapter>/` | each chapter's sample, with a `manifest.json` giving every file's source, license and sha256 |
| `vendor/` | τ²-bench at commit 768f3d8 (chapters 5, 11 and 27) and the M3ToolEval tasks (chapter 7) |
| `runs/cache/` | one sqlite file of cached model answers per chapter |
| `runs/ledger.sqlite` | every request, its tokens and its cost |
| `runs/results/`, `runs/ch*/`, `runs/hosted/` | each chapter's results, its traces and the recorded hosted sessions |
| `figures/` | every figure the notebook draws |
| `notes/` | the design decisions, and the facts log with the source of every outside figure |
| `tests/` | offline tests with fake models |
| `scripts/` | the probes and each chapter's runs |

The notebook runs in parts: the shared kit, then workflows where the code decides the path (chapters 1 to 4), one agent
with tools (5 to 11), agents that check their work (12 to 16), knowledge and documents (17 to 20), agents in a
conversation (21 to 23), memory and model tiers (24 and 25), safety (26 to 28) and operations (29 and 30), then a
closing part that sets all thirty side by side.

## What is not claimed

- **Small samples.** Each chapter runs on five to thirty items, so a gap of one or two items is a tie, and each verdict
  is our reading of the printed results.
- **One main model.** Claude Haiku 5.5 does the work in nearly every design, so only the architecture changes. Claude
  Sonnet 5.5 scores and judges, Claude Opus 4.8 is chapter 25's advisor, and Qwen3.8-27B is chapter 4's third judge,
  chapter 23's other side and chapter 26's planner, since Haiku resisted every injection probe.
- **Models in human roles.** Models played the customers, the students and the other side of a deal.
- **Fixes after a first run.** Where a first run exposed a fault in our setup, we fixed it and kept that run on record.
- **Outside figures.** Company and paper figures quoted in the notebook are theirs, each with its source in
  `notes/facts_log.md`.
- **A replayed month.** Chapter 30 reports a 30-day backtest of the catalog; its live window was dropped.

## Citation

```bibtex
@software{khan2026thirtyagents,
  author = {Khan, Fareed},
  title  = {Thirty AI Agents, Each Tested Against a Simple Design},
  year   = {2026},
  url    = {https://github.com/FareedKhan-dev/thirty-agents}
}
```

## License

The code is MIT licensed. The samples and benchmarks keep their own licenses, listed in `THIRD_PARTY_NOTICES.md` and
beside each sample.
