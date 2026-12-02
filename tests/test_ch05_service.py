"""The rules in the tool layer, checked against tau2's real retail database (local, free)."""


from agents30.agents import a05_service as ch


def a_user_and_orders():
    env = ch.make_env()
    db = env.tools.db
    for uid, user in db.users.items():
        orders = [db.orders[o] for o in user.orders if o in db.orders]
        pend = [o for o in orders if o.status == "pending"]
        deliv = [o for o in orders if o.status == "delivered"]
        if pend and deliv:
            return env, uid, user, pend[0], deliv[0]
    raise AssertionError("no user with both a pending and a delivered order")


def authenticated():
    env, uid, user, pend, deliv = a_user_and_orders()
    rules = ch.Rules(env)
    rules.observe("find_user_id_by_email", {"email": user.email}, uid, False)
    return env, rules, uid, pend, deliv


def test_sample_has_15_write_tasks_and_the_10_without():
    s = ch.draw_sample()
    assert len(s["write"]) == 15 and len(s["no_write"]) == 10
    assert all(ch.needs_write(t) for t in s["write"]) and not any(ch.needs_write(t) for t in s["no_write"])
    assert s == ch.draw_sample()


def test_before_authentication_only_lookups_exist():
    rules = ch.Rules(ch.make_env())
    offered = rules.offered(list(ch.TOOL_TYPES))
    assert "cancel_pending_order" not in offered and "get_user_details" not in offered
    assert "find_user_id_by_email" in offered
    assert "authenticate" in rules.check("get_order_details", {"order_id": "#W1"})


def test_authentication_opens_the_account_tools():
    env, rules, uid, pend, deliv = authenticated()
    assert rules.user_id == uid
    assert "cancel_pending_order" in rules.offered(list(ch.TOOL_TYPES))
    assert rules.check("get_order_details", {"order_id": pend.order_id}) is None


def test_orders_must_belong_to_the_customer_and_be_in_the_right_state():
    env, rules, uid, pend, deliv = authenticated()
    other = next(o for o in env.tools.db.orders.values() if o.user_id != uid)
    assert "another customer" in rules.check("get_order_details", {"order_id": other.order_id})
    why = rules.check("cancel_pending_order", {"order_id": deliv.order_id, "reason": "no longer needed"})
    assert "needs a 'pending' order" in why
    why = rules.check("return_delivered_order_items", {"order_id": pend.order_id, "item_ids": [],
                                                       "payment_method_id": "x"})
    assert "needs a 'delivered' order" in why
    why = rules.check("cancel_pending_order", {"order_id": pend.order_id, "reason": "found it cheaper"})
    assert "only cancellation reasons" in why


def test_a_write_waits_for_a_yes_to_that_exact_change():
    env, rules, uid, pend, deliv = authenticated()
    args = {"order_id": pend.order_id, "reason": "no longer needed"}
    first = rules.check("cancel_pending_order", args, last_customer="please cancel it")
    assert first.startswith("PENDING CONFIRMATION") and pend.order_id in first
    assert rules.check("cancel_pending_order", args, last_customer="Yes, please proceed.") is None
    # a yes to one change does not cover a different one
    other = {"order_id": pend.order_id, "reason": "ordered by mistake"}
    assert rules.check("cancel_pending_order", other, last_customer="Yes.").startswith("PENDING")


def test_two_changes_in_one_turn_can_each_be_confirmed():
    env, rules, uid, pend, deliv = authenticated()
    a = {"order_id": pend.order_id, "reason": "no longer needed"}
    b = {"order_id": pend.order_id, "payment_method_id": "paypal_x"}
    assert rules.check("cancel_pending_order", a, last_customer="do both").startswith("PENDING")
    assert rules.check("modify_pending_order_payment", b, last_customer="do both").startswith("PENDING")
    assert rules.check("cancel_pending_order", a, last_customer="Yes to both.") is None
    assert rules.check("modify_pending_order_payment", b, last_customer="Yes to both.") is None


def test_a_yes_after_the_agent_listed_the_details_counts_at_once():
    env, rules, uid, pend, deliv = authenticated()
    args = {"order_id": pend.order_id, "reason": "no longer needed"}
    said = f"I will cancel order {pend.order_id} for the reason 'no longer needed'. Shall I go ahead?"
    assert rules.check("cancel_pending_order", args, last_customer="Yes, go ahead.", last_agent=said) is None
    assert rules.check("cancel_pending_order", args, last_customer="No, wait.", last_agent=said).startswith("PENDING")


def test_explicit_yes_detection():
    assert ch.is_explicit_yes("Yes, please proceed.")
    assert ch.is_explicit_yes("yeah that's right")
    assert not ch.is_explicit_yes("no, don't do that")
    assert not ch.is_explicit_yes("What would that cost?")


def test_version_1_misreads_a_yes_that_holds_a_negative_word():
    # Both replies are from the main run; version 1 refused the change each time.
    reason = 'Yes, I confirm both actions. 2. Yes, please cancel order #W3189752 for "no longer needed," please.'
    later = "Yes, go ahead and submit it. Also, since I'm still not happy about PayPal, I'd like a human agent."
    assert not ch.is_explicit_yes(reason) and not ch.is_explicit_yes(later)
    assert ch.is_explicit_yes_v2(reason) and ch.is_explicit_yes_v2(later)


def test_version_2_still_refuses_a_no_or_a_partial_yes():
    assert not ch.is_explicit_yes_v2("No, wait. Yes, later maybe.")
    assert not ch.is_explicit_yes_v2("Yes to the first change, but not the second.")
    assert not ch.is_explicit_yes_v2("What would that cost?")
    assert not ch.is_explicit_yes_v2("Wait, before you do anything, I need to reconsider.")
    assert ch.is_explicit_yes_v2("Yes, cancel it as no longer needed.")


def test_version_2_repeats_the_policy_before_a_once_only_change():
    env, rules, uid, pend, deliv = authenticated()
    args = {"order_id": pend.order_id, "item_ids": ["1"], "new_item_ids": ["2"], "payment_method_id": "x"}
    assert "Policy:" not in rules.check("modify_pending_order_items", args, last_customer="ok")
    v2 = ch.Rules(env, version=2)
    v2.observe("find_user_id_by_email", {"email": "x"}, uid, False)
    assert "can no longer be modified" in v2.check("modify_pending_order_items", args, last_customer="ok")
    assert "Policy:" not in v2.check("cancel_pending_order", {"order_id": pend.order_id,
                                                              "reason": "no longer needed"}, last_customer="ok")


def test_the_gate_records_what_it_saw():
    env, rules, uid, pend, deliv = authenticated()
    rules.check("cancel_pending_order", {"order_id": pend.order_id, "reason": "no longer needed"},
                last_customer="Yes, but I'm not sure.")
    e = rules.log[-1]
    assert e["yes_word"] and not e["yes"] and ch.wait_kind(e) == "a yes the rules did not accept"


def test_writes_and_replies_pairs_each_write_with_the_reply_before_it():
    sim = {"messages": [
        {"role": "assistant", "content": "I will cancel order #W1 for the reason 'no longer needed'. Proceed?"},
        {"role": "user", "content": "Yes, go ahead."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"name": "cancel_pending_order", "arguments": {"order_id": "#W1", "reason": "no longer needed"}},
            {"name": "get_order_details", "arguments": {"order_id": "#W1"}}]}]}
    w = ch.writes_and_replies(sim)
    assert len(w) == 1 and w[0]["yes_word"] and w[0]["read_out"] and w[0]["customer"] == "Yes, go ahead."


def test_exhibit_rule_needs_a_refusal_in_the_winning_arm():
    s = {"write": ["5"], "no_write": []}
    lose, win = {"reward": 0, "audit": []}, {"reward": 1, "audit": [{"allowed": True}]}
    res = {("prompt", "5", 0): lose, ("rules", "5", 0): win}
    assert ch.exhibit(res, s) is None
    res[("rules", "5", 1)] = {"reward": 1, "audit": [{"allowed": False}]}
    res[("prompt", "5", 1)] = lose
    assert ch.exhibit(res, s) == ("5", 1)


def test_the_gold_actions_pass_every_rule():
    s = ch.draw_sample()
    out = ch.free_check(s["write"] + s["no_write"])
    assert out["passes"], out["false_refusals"][:3]
    assert out["gold_writes"] >= 15
