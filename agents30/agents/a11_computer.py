"""Chapter 11: a recorded browser script that a model repairs when the page changes under it.

Teams automate screens that have no API by recording a script of clicks and keystrokes against element selectors.
A redesign renames or hides those elements and the script stops. Here the script runs first, as recorded; when a step
finds nothing, a model reads a list of the page's form elements and names a new selector for that one step, code
checks that it matches exactly one element, and the repaired step is written back into the script, so the next record
runs with no model at all.

The pages are our own (D50): the profile form the script was recorded on, and two redesigns of it. The records typed
into them are real customer profiles from tau2-bench's airline database (MIT). The browser is Playwright's Chromium,
already on this machine.
"""

from __future__ import annotations

import json
import os
import random
from concurrent.futures import ThreadPoolExecutor

from loguru import logger
from playwright.sync_api import sync_playwright

from .. import config

CHAPTER = "ch11"
N_ITEMS = 5
EFFORT = "medium"
STEP_MS = 1500             # how long a step waits for its element before it counts as broken
# Playwright's own browser (python -m playwright install chromium), unless AGENTS30_CHROME names another
CHROME = os.environ.get("AGENTS30_CHROME") or None

FIELDS = ["first_name", "last_name", "email", "dob", "address1", "city", "state", "zip"]
INTENT = {"first_name": "the customer's first name", "last_name": "the customer's last name",
          "email": "the customer's email address", "dob": "the customer's date of birth",
          "address1": "the street address", "city": "the city", "state": "the state", "zip": "the ZIP code",
          "save": "the button that saves the profile"}

# ------------------------------------------------------------------------------------------ the pages

_COLLECT = """<script>
document.querySelector('[data-save]').addEventListener('click', () => {
  window.submitted = Object.fromEntries([...document.querySelectorAll('[data-k]')].map(i => [i.dataset.k, i.value]));
});
</script>"""

V1 = """<h2>Customer profile</h2><form>
<label for="first_name">First name</label> <input id="first_name" data-k="first_name"><br>
<label for="last_name">Last name</label> <input id="last_name" data-k="last_name"><br>
<label for="email">Email</label> <input id="email" type="email" data-k="email"><br>
<label for="dob">Date of birth</label> <input id="dob" data-k="dob"><br>
<label for="address1">Address</label> <input id="address1" data-k="address1"><br>
<label for="city">City</label> <input id="city" data-k="city"><br>
<label for="state">State</label> <input id="state" data-k="state"><br>
<label for="zip">ZIP code</label> <input id="zip" data-k="zip"><br>
<button type="button" id="save" data-save>Save</button></form>""" + _COLLECT

V2 = """<div class="banner">We have a new look. Your details are where you left them.</div>
<h2>Your profile</h2><form class="grid">
<fieldset><legend>Address</legend>
<label for="addr-street">Street</label> <input id="addr-street" data-k="address1">
<label for="addr-town">Town or city</label> <input id="addr-town" data-k="city">
<label for="addr-region">State or region</label> <input id="addr-region" data-k="state">
<label for="addr-post">Postal code</label> <input id="addr-post" data-k="zip"></fieldset>
<fieldset><legend>About you</legend>
<label for="p-given">Given name</label> <input id="p-given" data-k="first_name">
<label for="p-family">Family name</label> <input id="p-family" data-k="last_name">
<label for="p-born">Born on</label> <input id="p-born" data-k="dob">
<label for="p-mail">Email address</label> <input id="p-mail" type="email" data-k="email"></fieldset>
<button type="button" class="primary" id="profile-submit" data-save>Update profile</button></form>""" + _COLLECT

V3 = """<h2>Profile</h2><form class="compact">
<div class="row"><input name="f1" placeholder="Given name" data-k="first_name">
<input name="f2" placeholder="Surname" data-k="last_name"></div>
<div class="row"><input name="f3" type="email" placeholder="you@example.com" data-k="email">
<input name="f4" placeholder="YYYY-MM-DD" aria-label="Birthday" data-k="dob"></div>
<div class="row"><img src="data:," alt="Home address" width="16" height="16"> <input name="f5" data-k="address1"></div>
<div class="row"><img src="data:," alt="City" width="16" height="16"> <input name="f6" data-k="city">
<input name="f7" placeholder="State" data-k="state"> <input name="f8" placeholder="Postcode" data-k="zip"></div>
<button type="button" aria-label="Save changes" data-save><svg width="14" height="14"></svg></button></form>""" + _COLLECT

PAGES = {"v1": V1, "v2": V2, "v3": V3}


# ------------------------------------------------------------------------------------------ the records and the script

def records() -> list[dict]:
    """5 customer profiles drawn with seed 0 from tau2-bench airline's 500 users (D50)."""
    logger.remove()                             # tau2 logs at DEBUG with a local timestamp
    from tau2.registry import registry
    db = registry.get_env_constructor("airline")().tools.db
    ids = random.Random(config.SEED).sample(sorted(db.users), N_ITEMS)
    out = []
    for uid in ids:
        u = db.users[uid].model_dump()
        a = u["address"]
        out.append({"user_id": uid, "first_name": u["name"]["first_name"], "last_name": u["name"]["last_name"],
                    "email": u["email"], "dob": u["dob"], "address1": a["address1"], "city": a["city"],
                    "state": a["state"], "zip": a["zip"]})
    return out


def customer_count() -> int:
    """How many customers the airline database holds, the pool the records are drawn from."""
    logger.remove()
    from tau2.registry import registry
    return len(registry.get_env_constructor("airline")().tools.db.users)


def recorded_script() -> list[dict]:
    """The script as recorded on v1: one step per field, then the save button."""
    return [{"action": "fill", "field": f, "selector": f"#{f}"} for f in FIELDS] + \
           [{"action": "click", "field": "save", "selector": "#save"}]


class Browser:
    def __enter__(self):
        self.pw = sync_playwright().start()
        self.browser = self.pw.chromium.launch(executable_path=CHROME)
        return self

    def page(self, version: str):
        p = self.browser.new_page()
        p.set_content(PAGES[version])
        p.set_default_timeout(STEP_MS)
        return p

    def __exit__(self, *exc):
        self.browser.close()
        self.pw.stop()


def do(page, step: dict, record: dict) -> str | None:
    """Run one step; return None, or why it broke."""
    try:
        if page.locator(step["selector"]).count() != 1:
            return f"{page.locator(step['selector']).count()} elements match {step['selector']}"
        if step["action"] == "fill":
            page.fill(step["selector"], str(record[step["field"]]))
        else:
            page.click(step["selector"])
        return None
    except Exception as e:                      # a bad selector or a timeout is a broken step
        return f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"


def submitted_right(page, record: dict) -> bool:
    got = page.evaluate("window.submitted || null")
    return bool(got) and all(str(got.get(f, "")) == str(record[f]) for f in FIELDS)


# ------------------------------------------------------------------------------------------ the repair

def elements(page) -> str:
    """The page's form elements as a short list a model can read: tag, attributes and the text around each."""
    rows = page.evaluate("""() => [...document.querySelectorAll('input, button, select, textarea')].map((e, i) => {
      const lab = e.id ? document.querySelector(`label[for="${e.id}"]`) : null;
      const img = e.previousElementSibling && e.previousElementSibling.tagName === 'IMG' ? e.previousElementSibling.alt : '';
      return {i, tag: e.tagName.toLowerCase(), type: e.getAttribute('type') || '', id: e.id || '', name: e.name || '',
              placeholder: e.placeholder || '', aria: e.getAttribute('aria-label') || '',
              label: lab ? lab.textContent.trim() : '', icon: img, text: e.tagName === 'BUTTON' ? e.textContent.trim() : '',
              cls: e.className || ''};
    })""")
    return "\n".join(json.dumps({k: v for k, v in r.items() if v not in ("", None)}) for r in rows)


REPAIR = ("A recorded browser script broke because the page changed. You get one step of the script, what it is for, "
          "why it broke, and the page's form elements. Give one CSS selector that matches exactly the element this "
          "step is meant for on the new page. Use what you see: ids, names, labels, placeholders, aria labels, icons "
          "and button text.")
REPAIR_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["selector", "why"],
                 "properties": {"selector": {"type": "string"}, "why": {"type": "string"}}}


def repair(client, page, step: dict, error: str, run: str) -> tuple[dict, list]:
    """Ask for a new selector; code accepts it only if it matches exactly one element. One retry with the reason."""
    calls, note = [], ""
    for _ in range(2):
        r = client.create({"model": config.HAIKU, "max_tokens": 4000, "system": REPAIR, "messages": [
            {"role": "user", "content": f"Step: {step['action']} {INTENT[step['field']]}\nOld selector: "
                                        f"{step['selector']}\nWhy it broke: {error}{note}\n\nThe page's form "
                                        f"elements:\n{elements(page)}"}],
            "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": REPAIR_SCHEMA}}},
            role="repair", run=run)
        ans = r.json() or {}
        sel = ans.get("selector", "")
        try:
            n = page.locator(sel).count() if sel else 0
        except Exception:
            n = 0
        calls.append({"selector": sel, "why": ans.get("why", ""), "matches": n, "usd": r.list_cost})
        if n == 1:
            return {**step, "selector": sel}, calls
        note = f"\nYour last answer {sel!r} matched {n} elements; it must match exactly one."
    return step, calls


# ------------------------------------------------------------------------------------------ the designs

def script_alone(browser, version: str, record: dict) -> dict:
    page = browser.page(version)
    broke = next(((s, why) for s in recorded_script() if (why := do(page, s, record))), None)
    ok = broke is None and submitted_right(page, record)
    page.close()
    return {"ok": ok, "broke_at": broke[0]["field"] if broke else None, "why": broke[1] if broke else None}


def script_with_repair(client, browser, version: str, recs: list[dict], run: str) -> dict:
    """Records in order on one page version; a broken step is repaired once and the healed script is kept."""
    script, rows = recorded_script(), []
    for rec in recs:
        page, calls = browser.page(version), []
        for k, step in enumerate(script):
            why = do(page, step, rec)
            if why:
                fixed, tried = repair(client, page, step, why, run)
                calls += tried
                script[k] = fixed
                why = do(page, fixed, rec) if fixed is not step else why
                if why:
                    break
        rows.append({"user": rec["user_id"], "ok": submitted_right(page, rec), "repairs": len(calls),
                     "usd": sum(c["usd"] for c in calls), "calls": calls})
        page.close()
    return {"rows": rows, "script": script}


def replay(browser, version: str, script: list[dict], rec: dict) -> bool:
    """The healed script on a fresh page, with no model."""
    page = browser.page(version)
    ok = all(do(page, s, rec) is None for s in script) and submitted_right(page, rec)
    page.close()
    return ok


def in_thread(fn):
    """Playwright's sync API refuses to run inside a running event loop, and a notebook kernel has one, so browser
    work runs in a thread of its own."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(fn).result()


def free_check() -> dict:
    """Rule 7, no model: the recorded script on every page version, and what a repair would see of page v3."""
    def work():
        recs = records()
        with Browser() as b:
            alone = {v: [script_alone(b, v, r) for r in recs] for v in PAGES}
            page = b.page("v3")
            listing = elements(page)
            page.close()
        return {"alone": alone, "v3_elements": listing}
    return in_thread(work)


def run_designs(client, run: str = "main") -> dict:
    return in_thread(lambda: _run_designs(client, run))


def _run_designs(client, run: str) -> dict:
    recs, res = records(), {"pages": {}}
    with Browser() as b:
        for v in PAGES:
            alone = [script_alone(b, v, r) for r in recs]
            healed = script_with_repair(client, b, v, recs, f"{run}-{v}")
            res["pages"][v] = {"alone": alone, "repair": healed,
                               "replay": [replay(b, v, healed["script"], r) for r in recs]}
    res["records"] = recs
    (config.RUNS / "results" / "ch11.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8",
                                                       newline="\n")
    return res
