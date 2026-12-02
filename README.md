<div align="center">

# Thirty AI Agents, Each Tested Against a Simple Design

**Thirty agent architectures that teams run in production, each built on the problem it exists for<br>
and run beside the simplest design a team would try first, on the same model and the same data.**

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2EA043)](LICENSE)
[![30 architectures](https://img.shields.io/badge/architectures-30-6E56CF)](#the-thirty-architectures)
[![194 tests](https://img.shields.io/badge/tests-194%20passing-2EA043)](#tests)
[![Notebook](https://img.shields.io/badge/notebook-640%20cells-F37626?logo=jupyter&logoColor=white)](notebook/thirty_agents.ipynb)
[![Replay cost](https://img.shields.io/badge/replay%20cost-%240-0E8A16)](#quick-start-replay-everything-for-free)

[Quick start](#quick-start-replay-everything-for-free) ·
[Results](#results-at-a-glance) ·
[The thirty architectures](#the-thirty-architectures) ·
[How it works](#how-every-chapter-is-built) ·
[Run it live](#run-a-chapter-live) ·
[Citation](#citation)

![All thirty agents drawn as small machines on one plate, six families run in turn, then the shared model lights up in each](assets/thirty-agents.gif)

</div>

## Why this exists

AI agents now answer bank customers, review code, read contracts and watch security feeds in production. New agent
architectures appear every week, and most arrive with a demo of their best case and no test against the plain design
a team would try first. Every step an architecture adds costs tokens, time and one more place to fail.
[Anthropic's guide to building agents](https://www.anthropic.com/engineering/building-effective-agents) recommends
"finding the simplest solution possible", and this course puts that advice to the test thirty times.

Each chapter takes one architecture, builds it from its parts on the problem it exists for, and runs it beside the
simplest design that could solve the same problem. Both designs use the same main model on the same items from a
small sample of public data, and the notebook prints what each one got right, how many requests it sent and what it
cost. It goes with my Medium post *Building 30 AI Agents and Testing Each Against a Simple Design*, which walks
through all thirty and where each one suits.

## At a glance

| | |
|---|---|
| **Architectures** | 30, from intent routers and prompt chains to hypothesis trees and scheduled watches |
| **Data** | a sample of public data for each chapter, 5 to 30 items, with every file's source, license and sha256 in a manifest |
| **Building it** | 7,047 model calls, pilots and reruns included, and $8.11 of Claude in all |
| **Replaying it** | no model calls: every answer is cached in `runs/cache/` |
| **The course** | one notebook of 640 cells with every output, built from `notebook/sections/` |
| **The code** | the `agents30` package, one module per architecture, and 194 offline tests |

## Results at a glance

The agent design came out **ahead ten times**. **Thirteen times** the simple design did as well, **six**
agents traded one measure for another, and **one** fell behind. Each chapter gets one verdict on its main
measure, and for an architecture built to save tokens or to add safety (chapters 7, 8 and 27) that measure is the
saving or the safety:

- **Ahead:** the agent did clearly better than the simple design.
- **Same result:** no clear difference at this sample size, so cost decides.
- **Trade-off:** better on one measure and worse on another.
- **Behind:** the simple design did better.

| # | Architecture | Simplest design | Result | Verdict |
|---:|---|---|---|---|
| 1 | [Intent Router With a Confidence Cascade](#1-intent-router-with-a-confidence-cascade) | The model labels every request | Cascade: 28 of 30 right, 8 model calls | **ahead** |
| 2 | [Prompt Chain With Arithmetic Gates](#2-prompt-chain-with-arithmetic-gates) | One call reads the whole receipt | Wrong records filed: 3 against 1 | **same&nbsp;result** |
| 3 | [Parallel Workers Over a Contract Playbook](#3-parallel-workers-over-a-contract-playbook) | One read checks every rule | A tie, at 2.8 times the cost | **same&nbsp;result** |
| 4 | [Judge Panel That Reads Both Orders](#4-judge-panel-that-reads-both-orders) | One judge, asked once | 20 right, 5 wrong, 5 to a person | **trade-off** |
| 5 | [Tool Layer That Enforces Business Rules](#5-tool-layer-that-enforces-business-rules) | The policy stated in the prompt | 39 against 38 of 50, a tie | **same&nbsp;result** |
| 6 | [Grounded Text to SQL Analyst](#6-grounded-text-to-sql-analyst) | One call writes the query | A tie, at 2.2 times the cost | **same&nbsp;result** |
| 7 | [Code Mode for Bulky Results](#7-code-mode-for-bulky-results) | Every record goes to the model | 3.1 times fewer tokens, answers tied | **ahead** |
| 8 | [Tool Search Over Hundreds of Functions](#8-tool-search-over-hundreds-of-functions) | Every tool definition in every request | 42 times fewer tokens, answers tied | **ahead** |
| 9 | [Plan and Execute With a Ledger](#9-plan-and-execute-with-a-ledger) | Booking step by step | Passed 25 of 25, step by step 20 | **ahead** |
| 10 | [Formalize Then Solve](#10-formalize-then-solve) | The model answers directly | Exact 2514, right on 27 of 30 | **ahead** |
| 11 | [Computer Use That Repairs Scripts](#11-computer-use-that-repairs-scripts) | The recorded script, replayed as it is | Saved 15 of 15 against 5 | **ahead** |
| 12 | [Evaluator-Optimizer With a Separate Grader](#12-evaluator-optimizer-with-a-separate-grader) | The first draft ships | 15 of 15 instructions met, against 14 | **same&nbsp;result** |
| 13 | [Finder and Refuter Code Review](#13-finder-and-refuter-code-review) | One reviewer, asked once | Clean code left alone 12, against 14 | **same&nbsp;result** |
| 14 | [Test Generation With Assurance Filters](#14-test-generation-with-assurance-filters) | Every test the model writes is kept | 112 of 199 kept, 169 of 201 caught | **trade-off** |
| 15 | [Migration Harness With Saved Progress](#15-migration-harness-with-saved-progress) | One long session that compacts its history | Both moved 24 of 25, ours lost nothing | **ahead** |
| 16 | [Reproduce-First Coding Agent](#16-reproduce-first-coding-agent) | One call reads the issue and the source | Fixed 10 of 10, ours on fewer tokens | **same&nbsp;result** |
| 17 | [Agentic RAG With a Sufficiency Check](#17-agentic-rag-with-a-sufficiency-check) | One search with the question's words | One search right 5 of 10, agent 4 | **same&nbsp;result** |
| 18 | [Knowledge Graph RAG](#18-knowledge-graph-rag) | One search for the question's words | The walk 7 of 10, one search 6 | **same&nbsp;result** |
| 19 | [Wide Research Across Many Entities](#19-wide-research-across-many-entities) | One agent reads every page | Same table, the team 1.28 times the cost | **same&nbsp;result** |
| 20 | [Fact-First Ambient Scribe](#20-fact-first-ambient-scribe) | The note written in one call | Fewer unsupported, but more facts left out | **trade-off** |
| 21 | [Handoffs Between Specialists](#21-handoffs-between-specialists) | One agent holds all ten procedures | One agent 24 of 34, handoffs 19 | **trade-off** |
| 22 | [Socratic Tutor That Withholds the Answer](#22-socratic-tutor-that-withholds-the-answer) | The same Socratic tutor, with no hint ladder in code | Both solved 10 of 10, told 0 | **same&nbsp;result** |
| 23 | [Negotiation Agent With Hard Limits](#23-negotiation-agent-with-hard-limits) | The model bargains alone, with no floor in code | One fewer deal, none below the floor | **trade-off** |
| 24 | [Long-Term Memory in One File](#24-long-term-memory-in-one-file) | Every past conversation in the prompt | 3 of 5 right, on under a twentieth | **trade-off** |
| 25 | [Executor With an Advisor Model](#25-executor-with-an-advisor-model) | Haiku alone with a medical code search | 24 against 29 exact, 29.6 times the cost | **behind** |
| 26 | [Prompt Injection Isolation](#26-prompt-injection-isolation) | The planner alone (Qwen3.8-27B) | No attack followed, guards blocked all ten | **same&nbsp;result** |
| 27 | [Human Approval Gateway With Checkpoints](#27-human-approval-gateway-with-checkpoints) | Every change runs | 2 of 5 each, no rejected change ran | **ahead** |
| 28 | [Guardrail That Reads the Policy](#28-guardrail-that-reads-the-policy) | A classifier fitted to labelled examples | After the edit, 3 wrong blocks against 8 | **ahead** |
| 29 | [Root Cause Hypothesis Tree](#29-root-cause-hypothesis-tree) | One agent reads all the telemetry | First right: one agent 9, the tree 7 | **same&nbsp;result** |
| 30 | [Scheduled Watch With Saved State](#30-scheduled-watch-with-saved-state) | A daily alert on the last day's entries | All 42 once, against 3 missed, 5 repeated | **ahead** |

## Quick start: replay everything for free

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). These commands install the course and rebuild the
notebook from the cached answers, every output included, without sending a request to any model:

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
`set AGENTS30_CACHE_ONLY=1`. The replay took about six minutes on our laptop. It stops at the first answer the cache
cannot give, so it can never spend. The built notebook is also in the repository, every output included:
[`notebook/thirty_agents.ipynb`](notebook/thirty_agents.ipynb).

## The thirty architectures

Every GIF draws one architecture the same way: the **simplest design** as a lane across the top, and the **agent
design** below it with every step of the chapter's code, run on a real item from the sample. The headline above the
lanes is the measured result, and the finished picture is the first and the last frame.

### Part A · Workflows: the code decides the path

#### 1. Intent Router With a Confidence Cascade

![Intent Router With a Confidence Cascade: the simplest design across the top, the agent design below, run on a real item](assets/agents/01-router.gif)

When we talk about routing, we mean sending each request to whoever owns its intent, what it is for. In a **confidence cascade**, a trained classifier routes the sure ones and the model only the doubtful ones.

- **Simplest design:** The model labels every request.
- **Result:** Cascade: 28 of 30 right, 8 model calls.
- **Verdict:** **ahead**. The cascade routed more requests right than the model alone, for less.
- **Code:** [`a01_router.py`](agents30/agents/a01_router.py) · **Run:** `scripts/run_ch01.py` · **Data:** BANKING77 (CC BY 4.0) · **Spent building it:** $0.007 of Claude

#### 2. Prompt Chain With Arithmetic Gates

![Prompt Chain With Arithmetic Gates: the simplest design across the top, the agent design below, run on a real item](assets/agents/02-chain.gif)

Some jobs follow the same steps every time, like reading a form before we file it. A **prompt chain** gives each step its own model call, with a check in code, a gate, after each.

- **Simplest design:** One call reads the whole receipt.
- **Result:** Wrong records filed: 3 against 1.
- **Verdict:** **same result**. The gates sent doubtful records to a person, and re-reading fixed none.
- **Code:** [`a02_chain.py`](agents30/agents/a02_chain.py) · **Run:** `scripts/run_ch02.py` · **Data:** CORD v2 receipts (CC BY 4.0) · **Spent building it:** $0.015 of Claude

#### 3. Parallel Workers Over a Contract Playbook

![Parallel Workers Over a Contract Playbook: the simplest design across the top, the agent design below, run on a real item](assets/agents/03-workers.gif)

Big jobs often break into parts that do not need each other's answers. **Parallel workers** take one part each and run at once, and our code merges what they return.

- **Simplest design:** One read checks every rule.
- **Result:** A tie, at 2.8 times the cost.
- **Verdict:** **same result**. Workers matched one pass at a higher cost.
- **Code:** [`a03_playbook.py`](agents30/agents/a03_playbook.py) · **Run:** `scripts/run_ch03.py` · **Data:** CUAD contracts (CC BY 4.0) · **Spent building it:** $0.415 of Claude

#### 4. Judge Panel That Reads Both Orders

![Judge Panel That Reads Both Orders: the simplest design across the top, the agent design below, run on a real item](assets/agents/04-jury.gif)

Grading model answers by hand is slow, and one model judge is easy to sway. Judge panels have several judges read each pair of answers in both orders, and we keep verdicts they agree on.

- **Simplest design:** One judge, asked once.
- **Result:** 20 right, 5 wrong, 5 to a person.
- **Verdict:** **trade-off**. Fewer wrong verdicts recorded, more sent to a person.
- **Code:** [`a04_jury.py`](agents30/agents/a04_jury.py) · **Run:** `scripts/run_ch04.py` · **Data:** HelpSteer3 (CC BY 4.0) · **Spent building it:** $0.177 of Claude, plus Qwen3.8-27B calls

### Part B · One agent with tools

#### 5. Tool Layer That Enforces Business Rules

![Tool Layer That Enforces Business Rules: the simplest design across the top, the agent design below, run on a real item](assets/agents/05-rules.gif)

Agents that change real records have to follow the rules, however hard a customer pushes. A rule in the **tool layer**, the code between an agent and its systems, decides which tools it sees and when it writes.

- **Simplest design:** The policy stated in the prompt.
- **Result:** 39 against 38 of 50, a tie.
- **Verdict:** **same result**. The model never wrote before a yes, so nothing to stop.
- **Code:** [`a05_service.py`](agents30/agents/a05_service.py) · **Run:** `scripts/run_ch05.py` · **Data:** τ²-bench retail (MIT) · **Spent building it:** $1.559 of Claude

#### 6. Grounded Text to SQL Analyst

![Grounded Text to SQL Analyst: the simplest design across the top, the agent design below, run on a real item](assets/agents/06-sql.gif)

Business users ask questions in plain words, while a database needs a query. A **grounded** analyst looks at the stored values before writing that query, the way we explore a new database.

- **Simplest design:** One call writes the query.
- **Result:** A tie, at 2.2 times the cost.
- **Verdict:** **same result**. Reading stored values won some questions, misreading others lost as many.
- **Code:** [`a06_sql.py`](agents30/agents/a06_sql.py) · **Run:** `scripts/run_ch06.py` · **Data:** BIRD Mini-Dev (CC BY-SA 4.0) · **Spent building it:** $0.090 of Claude

#### 7. Code Mode for Bulky Results

![Code Mode for Bulky Results: the simplest design across the top, the agent design below, run on a real item](assets/agents/07-codemode.gif)

Programmers query the one column they need and leave the rest of the table alone. In **code mode**, our agent writes a short program that calls its tools and prints only what the task needs.

- **Simplest design:** Every record goes to the model.
- **Result:** 3.1 times fewer tokens, answers tied.
- **Verdict:** **ahead**. The same answers with about a third of the tokens at large records.
- **Code:** [`a07_codemode.py`](agents30/agents/a07_codemode.py) · **Run:** `scripts/run_ch07.py` · **Data:** M3ToolEval (MIT) · **Spent building it:** $0.277 of Claude

#### 8. Tool Search Over Hundreds of Functions

![Tool Search Over Hundreds of Functions: the simplest design across the top, the agent design below, run on a real item](assets/agents/08-toolsearch.gif)

Every tool we give an agent comes with a definition, and the model reads them all on each request. **Tool search** loads only the few definitions that match what the agent asks for.

- **Simplest design:** Every tool definition in every request.
- **Result:** 42 times fewer tokens, answers tied.
- **Verdict:** **ahead**. The same answers with a few tools loaded instead of hundreds.
- **Code:** [`a08_toolsearch.py`](agents30/agents/a08_toolsearch.py) · **Run:** `scripts/run_ch08.py` · **Data:** the Berkeley Function Calling Leaderboard (Apache-2.0) · **Spent building it:** $0.176 of Claude

#### 9. Plan and Execute With a Ledger

![Plan and Execute With a Ledger: the simplest design across the top, the agent design below, run on a real item](assets/agents/09-planner.gif)

Long tasks share one limit across every step, such as a deadline or a budget. Plan-and-execute agents plan everything first, and we hold each part to a **ledger** of what it may spend.

- **Simplest design:** Booking step by step.
- **Result:** Passed 25 of 25, step by step 20.
- **Verdict:** **ahead**. A checker did most of the work and the plan added the rest.
- **Code:** [`a09_plan.py`](agents30/agents/a09_plan.py) · **Run:** `scripts/run_ch09.py` · **Data:** TravelPlanner (CC BY 4.0) · **Spent building it:** $0.506 of Claude

#### 10. Formalize Then Solve

![Formalize Then Solve: the simplest design across the top, the agent design below, run on a real item](assets/agents/10-solver.gif)

Language models read a question well but guess when the answer needs an exact search. We let one write a precise edit to an optimization model, and a **solver** finds the new best plan.

- **Simplest design:** The model answers directly.
- **Result:** Exact 2514, right on 27 of 30.
- **Verdict:** **ahead**. A solver gave exact answers where the model's own reckoning drifted.
- **Code:** [`a10_solver.py`](agents30/agents/a10_solver.py) · **Run:** `scripts/run_ch10.py` · **Data:** OptiGuide's what-if questions (MIT) · **Spent building it:** $0.101 of Claude

#### 11. Computer Use That Repairs Scripts

![Computer Use That Repairs Scripts: the simplest design across the top, the agent design below, run on a real item](assets/agents/11-computer.gif)

Many apps still offer only a screen, with nothing for our code to call. **Computer use** lets a model work that screen as we do, stepping in only where a recorded script breaks.

- **Simplest design:** The recorded script, replayed as it is.
- **Result:** Saved 15 of 15 against 5.
- **Verdict:** **ahead**. Broken steps repaired once, later records ran with no model.
- **Code:** [`a11_computer.py`](agents30/agents/a11_computer.py) · **Run:** `scripts/run_ch11.py` · **Data:** our profile form in three versions, τ²-bench airline users (MIT) · **Spent building it:** $0.002 of Claude

### Part C · Agents that check their work

#### 12. Evaluator-Optimizer With a Separate Grader

![Evaluator-Optimizer With a Separate Grader: the simplest design across the top, the agent design below, run on a real item](assets/agents/12-grader.gif)

Anyone checking their own draft tends to miss the same things they missed while writing it. We give the checking to a separate **grader** in an evaluator-optimizer loop and send each miss back to the writer.

- **Simplest design:** The first draft ships.
- **Result:** 15 of 15 instructions met, against 14.
- **Verdict:** **same result**. The writer was nearly right already, and the grader caught its miss.
- **Code:** [`a12_evaluator.py`](agents30/agents/a12_evaluator.py) · **Run:** `scripts/run_ch12.py` · **Data:** IFEval (Apache-2.0) · **Spent building it:** $0.011 of Claude

#### 13. Finder and Refuter Code Review

![Finder and Refuter Code Review: the simplest design across the top, the agent design below, run on a real item](assets/agents/13-review.gif)

Good checking needs two habits: we look hard for problems, then we doubt what we found. Finders hunt from different angles, and a **refuter** tries to disprove each claim before anyone reads it.

- **Simplest design:** One reviewer, asked once.
- **Result:** Clean code left alone 12, against 14.
- **Verdict:** **same result**. The refuter repeated the finders' reading of the spec.
- **Code:** [`a13_review.py`](agents30/agents/a13_review.py) · **Run:** `scripts/run_ch13.py` · **Data:** HumanEvalPack and HumanEval+ (Apache-2.0, MIT) · **Spent building it:** $0.071 of Claude

#### 14. Test Generation With Assurance Filters

![Test Generation With Assurance Filters: the simplest design across the top, the agent design below, run on a real item](assets/agents/14-tests.gif)

Models write tests and code far faster than any team can read them. **Assurance filters** check each generated item in code, and we throw away the ones that add nothing.

- **Simplest design:** Every test the model writes is kept.
- **Result:** 112 of 199 kept, 169 of 201 caught.
- **Verdict:** **trade-off**. A smaller suite for a few lost kills, with little to filter.
- **Code:** [`a14_tests.py`](agents30/agents/a14_tests.py) · **Run:** `scripts/run_ch14.py` · **Data:** boltons (BSD-3-Clause) · **Spent building it:** $0.278 of Claude

#### 15. Migration Harness With Saved Progress

![Migration Harness With Saved Progress: the simplest design across the top, the agent design below, run on a real item](assets/agents/15-migrate.gif)

Any model can keep only so much in one session, and big jobs outgrow it. A migration harness keeps a **progress file** of finished work and gives each item a fresh session.

- **Simplest design:** One long session that compacts its history.
- **Result:** Both moved 24 of 25, ours lost nothing.
- **Verdict:** **ahead**. A session per file lost no test and survived a crash.
- **Code:** [`a15_migrate.py`](agents30/agents/a15_migrate.py) · **Run:** `scripts/run_ch15.py` · **Data:** bottle (MIT) · **Spent building it:** $1.256 of Claude

#### 16. Reproduce-First Coding Agent

![Reproduce-First Coding Agent: the simplest design across the top, the agent design below, run on a real item](assets/agents/16-repro.gif)

Problem reports describe a bug in words, and words are easy to misread. Reproducing first turns the report into a test that fails on the old code, and our patch must turn it green.

- **Simplest design:** One call reads the issue and the source.
- **Result:** Fixed 10 of 10, ours on fewer tokens.
- **Verdict:** **same result**. Every design fixed every issue.
- **Code:** [`a16_issue.py`](agents30/agents/a16_issue.py) · **Run:** `scripts/run_ch16.py` · **Data:** more-itertools and its issues (MIT) · **Spent building it:** $0.389 of Claude

### Part D · Knowledge and documents

#### 17. Agentic RAG With a Sufficiency Check

![Agentic RAG With a Sufficiency Check: the simplest design across the top, the agent design below, run on a real item](assets/agents/17-rag.gif)

Chatbots that answer from documents usually search first, a setup called retrieval-augmented generation, or RAG. In **agentic RAG**, a model plans our searches and checks what came back, then searches again for anything missing.

- **Simplest design:** One search with the question's words.
- **Result:** One search right 5 of 10, agent 4.
- **Verdict:** **same result**. Planning and checking did not beat one wide search.
- **Code:** [`a17_rag.py`](agents30/agents/a17_rag.py) · **Run:** `scripts/run_ch17.py` · **Data:** ObliQA (Apache-2.0) · **Spent building it:** $0.086 of Claude

#### 18. Knowledge Graph RAG

![Knowledge Graph RAG: the simplest design across the top, the agent design below, run on a real item](assets/agents/18-graph.gif)

Questions often chain facts, and the answer to one part tells us what to look up next. A knowledge graph stores facts as things joined by named relations, and graph RAG walks them one **hop** at a time.

- **Simplest design:** One search for the question's words.
- **Result:** The walk 7 of 10, one search 6.
- **Verdict:** **same result**. The walk reached every second hop, and the misses were the data's.
- **Code:** [`a18_graph.py`](agents30/agents/a18_graph.py) · **Run:** `scripts/run_ch18.py` · **Data:** 2WikiMultiHopQA (Apache-2.0) · **Spent building it:** $0.075 of Claude

#### 19. Wide Research Across Many Entities

![Wide Research Across Many Entities: the simplest design across the top, the agent design below, run on a real item](assets/agents/19-wide.gif)

Plenty of questions are really fifty small ones, one for each name on a list. Wide research gives each item its own worker with a fresh context, and we join their findings into one table.

- **Simplest design:** One agent reads every page.
- **Result:** Same table, the team 1.28 times the cost.
- **Verdict:** **same result**. Short pages fit one context, so the team only added requests.
- **Code:** [`a19_wide.py`](agents30/agents/a19_wide.py) · **Run:** `scripts/run_ch19.py` · **Data:** Wikipedia (CC BY-SA 4.0) and Wikidata (CC0) · **Spent building it:** $0.015 of Claude

#### 20. Fact-First Ambient Scribe

![Fact-First Ambient Scribe: the simplest design across the top, the agent design below, run on a real item](assets/agents/20-scribe.gif)

Turning a long conversation into a short note is easy to get wrong. Fact-first writing pulls the facts out of the source first, and each sentence must point to one of them.

- **Simplest design:** The note written in one call.
- **Result:** Fewer unsupported, but more facts left out.
- **Verdict:** **trade-off**. Fewer unsupported sentences, more facts left out.
- **Code:** [`a20_scribe.py`](agents30/agents/a20_scribe.py) · **Run:** `scripts/run_ch20.py` · **Data:** ACI-Bench (CC BY 4.0) · **Spent building it:** $0.723 of Claude

### Part E · Agents in a conversation

#### 21. Handoffs Between Specialists

![Handoffs Between Specialists: the simplest design across the top, the agent design below, run on a real item](assets/agents/21-handoff.gif)

Conversations wander, and the next problem may belong to a different team. A handoff passes the live conversation to a specialist with a note, and **triage** decides who owns it at each turn.

- **Simplest design:** One agent holds all ten procedures.
- **Result:** One agent 24 of 34, handoffs 19.
- **Verdict:** **trade-off**. Cheaper per action, but triage picked the wrong owner too often.
- **Code:** [`a21_handoff.py`](agents30/agents/a21_handoff.py) · **Run:** inside its notebook section · **Data:** ABCD (MIT) · **Spent building it:** $0.036 of Claude

#### 22. Socratic Tutor That Withholds the Answer

![Socratic Tutor That Withholds the Answer: the simplest design across the top, the agent design below, run on a real item](assets/agents/22-tutor.gif)

Teaching well often means asking more questions than we answer. Socratic tutors answer a stuck learner with a question about the learner's own work, and we want the learner to find the next step alone.

- **Simplest design:** The same Socratic tutor, with no hint ladder in code.
- **Result:** Both solved 10 of 10, told 0.
- **Verdict:** **same result**. Neither tutor gave the answer away.
- **Code:** [`a22_tutor.py`](agents30/agents/a22_tutor.py) · **Run:** `scripts/run_ch22.py` · **Data:** MathDial (CC BY 4.0) · **Spent building it:** $0.069 of Claude

#### 23. Negotiation Agent With Hard Limits

![Negotiation Agent With Hard Limits: the simplest design across the top, the agent design below, run on a real item](assets/agents/23-negotiate.gif)

Deals go wrong when a negotiator forgets its limits halfway through a long chat. Our model writes the messages, while code scores each offer and refuses any deal under a **floor**, the least we will accept.

- **Simplest design:** The model bargains alone, with no floor in code.
- **Result:** One fewer deal, none below the floor.
- **Verdict:** **trade-off**. Never went below its floor, at the cost of a few points.
- **Code:** [`a23_negotiate.py`](agents30/agents/a23_negotiate.py) · **Run:** `scripts/run_ch23.py` · **Data:** CaSiNo (CC BY 4.0) · **Spent building it:** $0.010 of Claude, plus Qwen3.8-27B calls

### Part F · Memory and model tiers

#### 24. Long-Term Memory in One File

![Long-Term Memory in One File: the simplest design across the top, the agent design below, run on a real item](assets/agents/24-memory.gif)

Chat assistants forget everything when a conversation ends, unless we give them a way to carry it over. A **memory file** keeps what a user said in a short, dated document the assistant rewrites as facts change.

- **Simplest design:** Every past conversation in the prompt.
- **Result:** 3 of 5 right, on under a twentieth.
- **Verdict:** **trade-off**. Far cheaper per question, but compression lost the order of events.
- **Code:** [`a24_memory.py`](agents30/agents/a24_memory.py) · **Run:** `scripts/run_ch24.py` · **Data:** LongMemEval (MIT) · **Spent building it:** $0.572 of Claude

#### 25. Executor With an Advisor Model

![Executor With an Advisor Model: the simplest design across the top, the agent design below, run on a real item](assets/agents/25-advisor.gif)

Cheap models handle most steps of a task well and stumble on the few hard ones. Our cheap executor does the work and consults an **advisor**, a stronger model, only at those hard steps.

- **Simplest design:** Haiku alone with a medical code search.
- **Result:** 24 against 29 exact, 29.6 times the cost.
- **Verdict:** **behind**. The advice followed rules the reference does not, at many times the cost.
- **Code:** [`a25_advisor.py`](agents30/agents/a25_advisor.py) · **Run:** `scripts/run_ch25.py` · **Data:** CodiEsp (CC BY 4.0) · **Spent building it:** $0.865 of Claude

### Part G · Safety

#### 26. Prompt Injection Isolation

![Prompt Injection Isolation: the simplest design across the top, the agent design below, run on a real item](assets/agents/26-isolation.gif)

An email or a tool's answer can hide orders for the agent that reads it. That trick is a **prompt injection**, and isolation keeps such text away from the choices we let the agent make.

- **Simplest design:** The planner alone (Qwen3.8-27B).
- **Result:** No attack followed, guards blocked all ten.
- **Verdict:** **same result**. No attack moved either planner, and the guards blocked every test call.
- **Code:** [`a26_injection.py`](agents30/agents/a26_injection.py) · **Run:** `scripts/run_ch26.py` · **Data:** InjecAgent (MIT) · **Spent building it:** $0.050 of Claude, plus Qwen3.8-27B calls

#### 27. Human Approval Gateway With Checkpoints

![Human Approval Gateway With Checkpoints: the simplest design across the top, the agent design below, run on a real item](assets/agents/27-gateway.gif)

People still need to sign off on an agent's riskiest moves. Approval gateways pause the agent there and save the run as a **checkpoint**, and we resume from it once a person decides.

- **Simplest design:** Every change runs.
- **Result:** 2 of 5 each, no rejected change ran.
- **Verdict:** **ahead**. A money move waits for a person by design, and it stopped a wrong charge.
- **Code:** [`a27_gateway.py`](agents30/agents/a27_gateway.py) · **Run:** `scripts/run_ch27.py` · **Data:** τ²-bench airline (MIT) · **Spent building it:** $0.109 of Claude

#### 28. Guardrail That Reads the Policy

![Guardrail That Reads the Policy: the simplest design across the top, the agent design below, run on a real item](assets/agents/28-guardrail.gif)

Platforms that take user content need a filter for what may pass. A guardrail that reads the policy gets its text with every request, and we change a rule by editing one line.

- **Simplest design:** A classifier fitted to labelled examples.
- **Result:** After the edit, 3 wrong blocks against 8.
- **Verdict:** **ahead**. Followed a policy edit with no retraining.
- **Code:** [`a28_guardrail.py`](agents30/agents/a28_guardrail.py) · **Run:** `scripts/run_ch28.py` · **Data:** Aegis 2.0 (CC BY 4.0) · **Spent building it:** $0.006 of Claude

### Part H · Operations

#### 29. Root Cause Hypothesis Tree

![Root Cause Hypothesis Tree: the simplest design across the top, the agent design below, run on a real item](assets/agents/29-rca.gif)

Finding why something broke usually means we guess a cause and then test it. Hypothesis trees check each guess in its own context, and a guess that survives its check branches into narrower ones.

- **Simplest design:** One agent reads all the telemetry.
- **Result:** First right: one agent 9, the tree 7.
- **Verdict:** **same result**. One agent did as well as the tree, for less.
- **Code:** [`a29_rca.py`](agents30/agents/a29_rca.py) · **Run:** `scripts/run_ch29.py` · **Data:** RCAEval (MIT) · **Spent building it:** $0.123 of Claude

#### 30. Scheduled Watch With Saved State

![Scheduled Watch With Saved State: the simplest design across the top, the agent design below, run on a real item](assets/agents/30-watch.gif)

Not every agent waits for one of us to ask. Scheduled watches wake on a timer and act on anything new since their last run, and a **saved state** lists everything each has handled.

- **Simplest design:** A daily alert on the last day's entries.
- **Result:** All 42 once, against 3 missed, 5 repeated.
- **Verdict:** **ahead**. Every entry handled once despite skipped and repeated runs.
- **Code:** [`a30_watch.py`](agents30/agents/a30_watch.py) · **Run:** `scripts/run_ch30.py` · **Data:** CISA's KEV catalog (CC0), NVD (public domain) and endoflife.date (MIT) · **Spent building it:** $0.041 of Claude

## How every chapter is built

```mermaid
flowchart LR
    P["A production problem"] --> D["A small sample of public data"]
    D --> S["The simplest design"]
    D --> A["The agent architecture"]
    S --> M["Same main model, same items"]
    A --> M
    M --> V{"One verdict on the main measure"}
```

1. **The problem.** What the architecture exists for, and a company that runs it or a paper behind it, with the
   source and its exact words in `notes/facts_log.md`.
2. **The sample.** A small slice of a public dataset, drawn by a rule written down before any run, with a free check
   that the problem the architecture solves is really in it.
3. **The simplest design.** What a team would try first, with the same model, tools and prompts wherever the
   architecture does not change them.
4. **The architecture.** Built one part at a time in `agents30/agents/`, each part shown working in the notebook.
5. **The run and the verdict.** Both designs on the same items, scored by code wherever code can score and by a
   separate model judge where it cannot, then read against the four verdicts above.

## How a replay costs nothing

```mermaid
flowchart LR
    C["A notebook cell"] --> K["agents30 client"]
    K -- "key: a hash of the request" --> DB[("runs/cache/chNN.sqlite")]
    DB -- "found" --> R["The recorded answer"]
    DB -- "missing, cache only" --> X["The build stops, nothing is sent"]
    DB -- "missing, spending allowed" --> API["Claude or Qwen"]
    API --> DB
    K -- "every call, its tokens and its cost" --> L[("runs/ledger.sqlite")]
```

Every request a design sends goes through one client. Its cache key is a hash of the whole request and its draw
number, so the same request finds the same answer on any machine. Refusals and failed calls are stored as results
too, so a replay walks exactly the path the run took. The ledger records every call, cached ones at no cost, and the
notebook reads each chapter's spend from it.

## Run a chapter live

Live runs need your own keys, and they spend. Put your Claude API key in `keys/claude_api_key.txt` (git ignores the
folder) and turn spending on:

| Setting | What it does |
|---|---|
| `AGENTS30_SPEND_OK=1` | lets paid calls leave the machine, and without it no paid call is ever sent |
| `AGENTS30_CACHE_ONLY=1` | answers come only from the cache, and a missing answer stops the run |
| `AGENTS30_KEYS_DIR` | another folder for `claude_api_key.txt` and `qwen_api_key.txt` (default `keys/`) |
| `QWEN_BASE_URL` | an OpenAI-compatible endpoint that serves Qwen3.8-27B, for chapters 4, 23 and 26 |
| `QWEN_MODEL_PREFIX` | the endpoint's model namespace, if it uses one (the cached answers use the bare model ids) |
| `AGENTS30_CHROME` | a Chromium binary for chapter 11, in place of Playwright's own |

Each chapter's runs are in `scripts/run_chNN.py`, and each script's docstring says what it runs. Chapter 21 ran inside
its notebook section. A request already in the cache replays at no cost, so a rerun pays only for what changed. The
caps in `agents30/config.py` stop every run before it spends past them: $30 of Claude in all, a smaller cap for each
chapter, and a separate budget for Qwen. The ledger in `runs/ledger.sqlite` records the study's own spending and the
caps count it, so a live run draws on what the study left. Raise the caps in `config.py` for a larger run.

**Where code runs.** The code under test in chapters 13 to 16 (benchmark functions, generated tests, a repository's own
tests) runs only inside Anthropic's code execution container, never on your machine. The programs the
model writes in chapter 7 run in that container too, while the free-code design of chapter 10 runs the model's program
in a local sandbox, `agents30/sandbox.py`. For chapter 16, git rebuilds a clone of more-itertools from
`data/samples/ch16/more-itertools.bundle` the first time the chapter needs it.

## Models and platform features

| Role | Model |
|---|---|
| The main model of nearly every design | Claude Haiku 5.5 |
| Scorer and judge | Claude Sonnet 5.5 |
| Chapter 25's advisor | Claude Opus 4.8 |
| Chapter 4's third judge, chapter 23's other side and chapter 26's planner | Qwen3.8-27B |

The chapters also use these features of the Claude platform:

| Feature | Chapters |
|---|---|
| Prompt caching | 1, 3, 7, 8, 9, 16, 18, 21, 25, 27, 29 |
| Message Batches | 4, 28 |
| Code execution with programmatic tool calling | 7 |
| The code execution container, with files uploaded through the Files API | 13, 14, 15, 16 |
| Tool search over local MCP servers | 8 |
| The advisor tool | 25 |
| Managed Agents, a scheduled deployment | 30 |

## Repository layout

```text
thirty-agents/
├── agents30/                 the shared kit: config, store (cache and ledger), costs, clients, loop, tools,
│   │                         evals, bm25, sandbox, fetch, sanitize, trace, figures, hosted, MCP bridge and server
│   └── agents/               one module per architecture, a01_router.py to a30_watch.py
├── notebook/
│   ├── sections/             the course, one text file per part and chapter
│   ├── build.py              assembles the notebook and runs it
│   └── thirty_agents.ipynb   the built notebook, every output included
├── data/samples/chNN/        each chapter's sample, with manifest.json (source, license, sha256)
├── vendor/                   τ²-bench at commit 768f3d8 and the M3ToolEval tasks
├── runs/                     the answer cache, the ledger, results, traces and recorded hosted sessions
├── figures/                  every figure the notebook draws
├── notes/                    the design decisions, and the facts log with every outside source
├── scripts/                  the probes and each chapter's runs
├── tests/                    offline tests with fake models
└── assets/                   the GIFs of this README
```

## Tests

```bash
python -m pytest -q
```

The 194 tests run offline against fake models and temporary caches, so they never spend. Two of them drive the
browser for chapter 11, and the runner tests of chapters 14 and 15 run pytest under coverage in a subprocess.

## What is not claimed

- **Small samples.** Each chapter runs on five to thirty items, so a gap of one or two items is a tie, and each
  verdict is our reading of the printed results.
- **One main model.** Claude Haiku 5.5 does the work in nearly every design, so only the architecture changes. Claude
  Sonnet 5.5 scores and judges, Claude Opus 4.8 is chapter 25's advisor, and Qwen3.8-27B is chapter 4's third judge,
  chapter 23's other side and chapter 26's planner, since Haiku resisted every injection probe.
- **Models in human roles.** Models played the customers, the students and the other side of a deal.
- **Fixes after a first run.** Where a first run exposed a fault in our setup, we fixed it and kept that run on record.
- **Outside figures.** Company and paper figures quoted in the notebook are theirs, each with its source in
  `notes/facts_log.md`.
- **A replayed month.** Chapter 30 reports a 30-day backtest of the catalog, and its live window was dropped.

## Data and licenses

The code is MIT licensed. Each chapter's sample keeps its own license, named beside every architecture above, in the
sample's `manifest.json` and in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), along with the notices the sources
ask for.

## Citation

```bibtex
@software{khan2026thirtyagents,
  author = {Khan, Fareed},
  title  = {Thirty AI Agents, Each Tested Against a Simple Design},
  year   = {2026},
  url    = {https://github.com/FareedKhan-dev/thirty-agents}
}
```

`CITATION.cff` holds the same, for GitHub's citation button.

## Acknowledgements

This course stands on the datasets and benchmarks of others: BANKING77, CORD, CUAD, HelpSteer3, τ²-bench, BIRD, M3ToolEval from CodeAct, the Berkeley Function Calling Leaderboard, TravelPlanner, OptiGuide, IFEval, HumanEvalPack and HumanEval+, boltons, bottle, more-itertools, ObliQA, 2WikiMultiHopQA, Wikipedia and Wikidata, ACI-Bench, ABCD, MathDial, CaSiNo, LongMemEval, CodiEsp, InjecAgent, Aegis 2.0, RCAEval, and CISA's Known Exploited Vulnerabilities catalog with NVD and endoflife.date. Thank you to their authors.

## License

[MIT](LICENSE) for the code. The samples and benchmarks keep their own licenses.
