import base64
import io

import pytest

from agents30 import config, costs

H = config.HAIKU


def test_haiku_under_the_step():
    assert costs.claude_usd(H, {"input_tokens": 1000, "output_tokens": 500}) == pytest.approx((1000 * 0.10 + 500 * 0.50) / 1e6)


def test_haiku_over_the_step_bills_the_whole_request_at_the_long_rate():
    u = {"input_tokens": 120_000, "output_tokens": 500}
    assert costs.claude_usd(H, u) == pytest.approx((120_000 * 0.50 + 500 * 2.50) / 1e6)


def test_the_step_counts_cached_tokens_too():
    u = {"input_tokens": 10, "cache_read_input_tokens": 100_000, "output_tokens": 0}
    expect = (10 * 0.50 + 100_000 * 0.50 * config.CACHE_READ[H]) / 1e6
    assert costs.claude_usd(H, u) == pytest.approx(expect)


def test_cache_writes_split_by_lifetime():
    u = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 3000,
         "cache_creation": {"ephemeral_5m_input_tokens": 1000, "ephemeral_1h_input_tokens": 2000}}
    m = config.SONNET
    expect = (1000 * 2.0 * 1.25 + 2000 * 2.0 * 2.0) / 1e6
    assert costs.claude_usd(m, u) == pytest.approx(expect)


def test_iterations_are_summed_at_each_steps_own_model():
    u = {"input_tokens": 50, "output_tokens": 10,
         "iterations": [{"input_tokens": 1000, "output_tokens": 100},
                        {"model": config.OPUS48, "input_tokens": 2000, "output_tokens": 300}]}
    expect = (1000 * 0.10 + 100 * 0.50) / 1e6 + (2000 * 5.0 + 300 * 25.0) / 1e6
    assert costs.claude_usd(H, u) == pytest.approx(expect)


def test_batch_halves_tokens_and_searches_are_added():
    u = {"input_tokens": 1000, "output_tokens": 0, "server_tool_use": {"web_search_requests": 3}}
    assert costs.claude_usd(H, u, batch=True) == pytest.approx(1000 * 0.10 / 1e6 * 0.5 + 3 * 0.01)


def test_unknown_model_fails_loudly():
    with pytest.raises(KeyError):
        costs.claude_usd("claude-made-up", {"input_tokens": 1})


def test_image_tokens_come_from_pixels_not_base64_length():
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (750, 100), "white").save(buf, format="PNG")
    data = base64.b64encode(buf.getvalue()).decode()
    block = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}
    assert costs.image_tokens(block) == 101
    params = {"model": H, "max_tokens": 0, "messages": [{"role": "user", "content": [block]}]}
    # the estimate counts about 101 image tokens plus a few characters of structure, not the base64 text
    assert costs.estimate_claude(params) < 200 * 0.10 / 1e6 * 2


def test_thinking_tokens_read_from_details():
    u = {"output_tokens": 300, "output_tokens_details": {"thinking_tokens": 120}}
    assert costs.thinking_tokens(u) == 120
