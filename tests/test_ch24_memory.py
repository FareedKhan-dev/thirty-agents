"""Chapter 24's parts: the memory file is rewritten batch by batch, and the answer reads only the file."""

from agents30 import clients
from agents30.agents import a24_memory as ch
from agents30.clients import ClaudeClient
from tests.conftest import FakeSDK, claude_msg


def _item(n: int) -> dict:
    return {"question": "How long is my commute?", "question_date": "2023/05/30", "answer": "45 minutes",
            "haystack_dates": [f"2023/05/{k + 1:02d}" for k in range(n)],
            "haystack_sessions": [[{"role": "user", "content": f"note {k}: my commute is 45 minutes"},
                                   {"role": "assistant", "content": "Noted."}] for k in range(n)]}


def test_the_file_is_rewritten_each_batch_and_the_answer_reads_only_the_file():
    clients.set_spend_ok(True)
    sdk = FakeSDK([claude_msg("FILE ONE: commute 45 minutes (2023/05/01)", thinking=False),
                   claude_msg("FILE TWO: commute 45 minutes (2023/05/01)", thinking=False),
                   claude_msg("45 minutes each way.")])
    out = ch.memory_agent(ClaudeClient("ch24", sdk=sdk), _item(12), "t")
    calls = sdk.messages.calls
    assert out["writes"] == 2 and out["memory"].startswith("FILE TWO")
    assert "(empty)" in calls[0]["messages"][0]["content"]
    assert "FILE ONE" in calls[1]["messages"][0]["content"] and "note 11" in calls[1]["messages"][0]["content"]
    answer = calls[2]["messages"][0]["content"]
    assert "FILE TWO" in answer and "note 3" not in answer


def test_the_full_history_sends_every_session_with_its_date():
    clients.set_spend_ok(True)
    sdk = FakeSDK([claude_msg("45 minutes.")])
    ch.full_history(ClaudeClient("ch24", sdk=sdk), _item(3), "t")
    sent = sdk.messages.calls[0]["messages"][0]["content"]
    assert all(f"Session on 2023/05/0{k}" in sent for k in (1, 2, 3)) and "Today is 2023/05/30" in sent
