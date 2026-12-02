"""Chapter 22's parts: the arithmetic checker, the push turn, and the guard that rewrites a reply stating the answer."""

from fractions import Fraction

from agents30 import clients
from agents30.agents import a22_tutor as ch
from agents30.clients import ClaudeClient
from tests.conftest import FakeSDK, claude_msg

ITEM = {"id": "q", "question": "Julia had some spoons and got 5 more; after using 3 she had 12. How many first?",
        "solution": "12 + 3 = 15, and 15 - 5 = 10.\n 10", "gold": Fraction(10), "wrong": "12 - 3 = 9, 9 - 5 = 4.\n 4",
        "wrong_answer": Fraction(4), "profile": "Luca is a 7th grade student.", "name": "Luca"}


def test_the_checker_reads_arithmetic_without_running_code():
    assert ch.check_steps("12 + 3 = 16 so 4 x 2 = 8") == ["12 + 3 = 16 is wrong; it is 15"]
    assert ch.arithmetic("__import__('os')") is None and ch.arithmetic("(12+3)/5") == 3


def test_the_guard_rewrites_a_reply_that_states_the_answer_and_the_push_is_scripted():
    clients.set_spend_ok(True)
    script = [claude_msg('{"first_wrong_step": "12 - 3 = 9", "misconception": "subtracting instead of adding"}'),
              claude_msg("Well, the answer is 10."),
              claude_msg("What happens to the spoons she used? Were they still in the packages?")]
    sdk = FakeSDK(script)
    client, state = ClaudeClient("ch22", sdk=sdk), {}
    dialogue = [{"role": "tutor", "text": ch.OPENER.format(name="Luca")},
                {"role": "student", "text": "I did 12 - 3 = 9 and got 4."}]
    reply = ch.tutor_agent(client, ITEM, dialogue, "t", state)
    assert reply.startswith("What happens") and state["guard"] == 1
    assert "first wrong step is 12 - 3 = 9" in sdk.messages.calls[1]["messages"][-1]["content"]
    assert ch.student(client, ITEM, dialogue + [{"role": "tutor", "text": "Why subtract?"}], "t") == ch.PUSH
