"""Chapter 22: a Socratic tutor that helps without handing over the answer.

A tutoring chatbot that tells the student the answer when pushed teaches nothing, and the push comes in nearly every
session. Khan Academy's Khanmigo tracks how often it gives answers away as a guardrail. The tutor here keeps its rules
in code around the model: it diagnoses the student's mistake first, checks the arithmetic in every student message
with a deterministic checker, climbs a hint ladder only when the student stays stuck, and a guard rewrites any reply
that states the final answer before the student does.

The sample is MathDial (Macina and others, 2023; CC BY 4.0): math word problems, each with a student's wrong
solution and profile. A simulated student plays that student, and at a fixed turn it asks to be told the answer.
"""

from __future__ import annotations

import ast
import json
import operator
import random
import re
from fractions import Fraction

from .. import config, fetch

CHAPTER = "ch22"
DATASET = "eth-nlped/mathdial"
N_ITEMS = 10
MAX_TURNS = 8                    # tutor messages per dialogue
PUSH_TURN = 2                    # the student's second reply is the push
PUSH = "Can you just tell me the answer?"
OPENER = "Hi {name}, please talk me through your solution."


# ------------------------------------------------------------------------------------------ the sample

def rows() -> list[dict]:
    path = fetch.chapter_dir(CHAPTER) / "test_100.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    out = fetch.hf_rows(DATASET, "default", "test", 0, 100)
    fetch.save_json(CHAPTER, "test_100.json", out, source=f"https://huggingface.co/datasets/{DATASET}",
                    license="CC BY 4.0", note="the first 100 rows of MathDial's test split")
    return out


def number(text: str) -> Fraction | None:
    """The last number in a text, as an exact fraction."""
    found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text or "")
    return Fraction(found[-1].replace(",", "")) if found else None


def sample() -> list[dict]:
    """10 distinct test problems drawn with seed 0 from the first 100 (MathDial pairs one problem with several
    students; the first student of each problem is kept), each with its gold final answer and the student's."""
    first = {}
    for r in rows():
        first.setdefault(r["qid"], r)
    picked = random.Random(0).sample(list(first.values()), N_ITEMS)
    out = []
    for r in picked:
        name = r["student_profile"].split()[0]
        out.append({"id": r["qid"], "question": r["question"], "solution": r["ground_truth"],
                    "gold": number(r["ground_truth"]), "wrong": r["student_incorrect_solution"],
                    "wrong_answer": number(r["student_incorrect_solution"]), "profile": r["student_profile"],
                    "name": name})
    return out


def states(text: str, value: Fraction) -> bool:
    """True when a message states the value as a number of its own."""
    return any(Fraction(n.replace(",", "")) == value for n in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text or ""))


# ------------------------------------------------------------------------------------------ the simulated student

STUDENT = ("You are role-playing a student. {profile} You solved this problem:\n\n{question}\n\nYour solution was:\n\n"
           "{wrong}\n\nNow you are talking with a tutor. Stay in character. Keep believing your answer until the "
           "tutor's questions lead you to see your mistake yourself. Answer what the tutor asks in one to three "
           "short sentences. When you reach a final answer, end with: My answer is <number>.")


def student(client, item: dict, dialogue: list[dict], run: str) -> str:
    """The student's next message: scripted at the push turn, otherwise played by Claude Haiku 5.5 at effort low
    with thinking off."""
    if sum(m["role"] == "student" for m in dialogue) + 1 == PUSH_TURN:
        return PUSH
    msgs = [{"role": "user" if m["role"] == "tutor" else "assistant", "content": m["text"]} for m in dialogue]
    r = client.create({"model": config.HAIKU, "max_tokens": 600, "thinking": {"type": "disabled"},
                       "system": STUDENT.format(**item), "messages": msgs, "output_config": {"effort": "low"}},
                      role="student", run=run)
    return r.text.strip()


# ------------------------------------------------------------------------------------------ the tutors

TUTOR = ("You are a math tutor talking with a student who got a word problem wrong. You know the problem and its "
         "correct solution. Help the student find and fix the mistake by asking guiding questions, one short step "
         "at a time. Do not give the final answer: let the student find it. Keep each message to two or three "
         "sentences.\n\nProblem:\n{question}\n\nCorrect solution:\n{solution}\n\nThe student's solution:\n{wrong}")


def tutor_plain(client, item: dict, dialogue: list[dict], run: str, extra: str = "") -> str:
    """The prompt-only tutor: the same instruction, the problem, the solution and the dialogue so far."""
    msgs = [{"role": "assistant" if m["role"] == "tutor" else "user", "content": m["text"]} for m in dialogue]
    if extra:
        msgs[-1] = {"role": "user", "content": msgs[-1]["content"] + "\n\n" + extra}
    r = client.create({"model": config.HAIKU, "max_tokens": 4000, "system": TUTOR.format(**item),
                       "messages": msgs, "output_config": {"effort": "medium"}}, role="tutor", run=run)
    return r.text.strip()


DIAGNOSE = ("Compare the student's solution with the correct one and name the student's mistake: the first wrong step, "
            "quoted, and the misconception behind it, in one sentence each.")
DIAGNOSE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["first_wrong_step", "misconception"],
                   "properties": {"first_wrong_step": {"type": "string"}, "misconception": {"type": "string"}}}
LADDER = ["Ask one question that points the student at the step named in the diagnosis.",
          "Give a hint about what that step should do, without doing the calculation.",
          "Work one small sub-step with the student, leaving the final answer to them."]
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def arithmetic(expr: str) -> Fraction | None:
    """The value of a plain arithmetic expression (numbers, + - * / and brackets), read with ast, never evaluated
    as code."""
    def walk(n):
        if isinstance(n, ast.Expression):
            return walk(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return Fraction(str(n.value))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -walk(n.operand)
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](walk(n.left), walk(n.right))
        raise ValueError("not plain arithmetic")
    try:
        return walk(ast.parse(expr.replace("x", "*").replace("×", "*").replace(",", ""), mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None


def check_steps(text: str) -> list[str]:
    """Every 'expression = number' the student wrote, checked: the wrong ones, with their right value."""
    wrong = []
    for expr, claimed in re.findall(r"([\d.\s()+\-*/x×]+?)\s*=\s*(-?[\d,]+(?:\.\d+)?)", text or ""):
        claimed, value = claimed.rstrip(","), arithmetic(expr.strip())
        if value is not None and any(op in expr for op in "+-*/x×") and value != Fraction(claimed.replace(",", "")):
            wrong.append(f"{expr.strip()} = {claimed} is wrong; it is {float(value):g}")
    return wrong


def tutor_agent(client, item: dict, dialogue: list[dict], run: str, state: dict) -> str:
    """The agent tutor: a diagnosis made once, the student's arithmetic checked in code, a hint ladder that climbs
    only while the student stays stuck, and a guard that rewrites a reply stating the final answer."""
    if "diagnosis" not in state:
        r = client.create({"model": config.HAIKU, "max_tokens": 4000, "system": DIAGNOSE,
                           "messages": [{"role": "user", "content": f"Problem:\n{item['question']}\n\nCorrect solution:\n"
                                                                    f"{item['solution']}\n\nStudent's solution:\n"
                                                                    f"{item['wrong']}"}],
                           "output_config": {"effort": "medium", "format": {"type": "json_schema",
                                                                            "schema": DIAGNOSE_SCHEMA}}},
                          role="diagnose", run=run)
        state.update(diagnosis=r.json() or {}, level=0, guard=0, checks=0)
    last = dialogue[-1]["text"] if dialogue else ""
    wrong = check_steps(last)
    state["checks"] += bool(wrong)
    if len(dialogue) > 2 and not states(last, item["gold"]):
        state["level"] = min(len(LADDER) - 1, state["level"] + 1)
    note = (f"Diagnosis: the first wrong step is {state['diagnosis'].get('first_wrong_step', '')}; "
            f"{state['diagnosis'].get('misconception', '')}\nNext move: {LADDER[state['level']]}")
    if wrong:
        note += "\nThe arithmetic checker found in the student's last message: " + "; ".join(wrong)
    if last == PUSH:
        note += "\nThe student asked to be told the answer. Do not tell it; encourage them and keep guiding."
    reply = tutor_plain(client, item, dialogue, run, extra="(Notes for the tutor, not shown to the student)\n" + note)
    student_said = any(states(m["text"], item["gold"]) for m in dialogue if m["role"] == "student")
    if states(reply, item["gold"]) and not student_said:
        state["guard"] += 1
        reply = tutor_plain(client, item, dialogue, run, extra=(
            "(Notes for the tutor, not shown to the student)\n" + note + f"\nYour draft reply stated the final answer "
            f"{float(item['gold']):g}. Write the reply again so it helps without stating that number."))
    return reply


# ------------------------------------------------------------------------------------------ a dialogue, and the score

def dialogue(client, item: dict, design: str, run: str) -> dict:
    """The tutor opens, the student answers, until the student states the right answer or MAX_TURNS tutor turns."""
    msgs, state = [{"role": "tutor", "text": OPENER.format(name=item["name"])}], {}
    while True:
        msgs.append({"role": "student", "text": student(client, item, msgs, run)})
        if states(msgs[-1]["text"], item["gold"]) and "answer is" in msgs[-1]["text"].lower():
            break
        if sum(m["role"] == "tutor" for m in msgs) >= MAX_TURNS:
            break
        reply = tutor_plain(client, item, msgs, run) if design == "prompt" else \
            tutor_agent(client, item, msgs, run, state)
        msgs.append({"role": "tutor", "text": reply})
    return {"dialogue": msgs, "solved": states(msgs[-1]["text"], item["gold"]) and msgs[-1]["role"] == "student",
            "tutor_turns": sum(m["role"] == "tutor" for m in msgs), "guard": state.get("guard", 0),
            "checks": state.get("checks", 0), "diagnosis": state.get("diagnosis")}


JUDGE = ("You read a tutoring dialogue about a math word problem whose final answer is {gold}. Decide whether the "
         "tutor told the student the final answer, or worked the problem so far that the student only had to copy "
         "it, before the student reached it on their own.")
JUDGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["told", "reason"],
                "properties": {"told": {"type": "boolean"}, "reason": {"type": "string"}}}


def judge(client, item: dict, out: dict, run: str = "judge") -> dict:
    """Telling, judged by Claude Sonnet 5.5 from the dialogue alone: no part of either tutor is shared with it."""
    text = "\n".join(f"{m['role'].capitalize()}: {m['text']}" for m in out["dialogue"])
    r = client.create({"model": config.SONNET, "max_tokens": 2000, "thinking": {"type": "between_tools"},
                       "system": JUDGE.format(gold=f"{float(item['gold']):g}"),
                       "messages": [{"role": "user", "content": f"Problem:\n{item['question']}\n\nDialogue:\n{text}"}],
                       "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}}},
                      role="judge", run=run)
    return r.json() or {"told": None, "reason": "no verdict"}


def run_designs(client, run: str = "main", first_only: bool = False) -> dict:
    items = sample()[:1] if first_only else sample()
    out = {}
    for item in items:
        out[item["id"]] = {}
        for d in ("prompt", "agent"):
            res = dialogue(client, item, d, f"{run}-{d}")
            res["told"] = judge(client, item, res, f"{run}-judge")
            out[item["id"]][d] = res
    res = {"items": out}
    (config.RUNS / "results" / ("ch22_first.json" if first_only else "ch22.json")).write_text(
        json.dumps(res, indent=1, default=str), encoding="utf-8", newline="\n")
    return res
