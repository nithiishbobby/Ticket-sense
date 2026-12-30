"""TicketSense: Kartly's AI customer support service.

Converted from the capstone notebook, with the flaws from the audit fixed. Run it with:

    uvicorn main:app

Use one worker: the rate limiter counts requests per process.

GROQ_API_KEY must be set in the environment or in a .env file next to this file.
"""

import asyncio
import copy
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from contextvars import ContextVar
from copy import deepcopy
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from openai import (OpenAI, AsyncOpenAI, APIError, RateLimitError, APITimeoutError, APIConnectionError,
                    InternalServerError, AuthenticationError, BadRequestError)
from starlette.exceptions import HTTPException as StarletteHTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

load_dotenv()

# Some Windows encodings cannot print "₹" or "↻". Without this, one log line could fail a request.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="backslashreplace")


# ======================================================================
# Part 0: Groq key and clients
# ======================================================================

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
SMALL = "openai/gpt-oss-20b"
LARGE = "openai/gpt-oss-120b"


def find_groq_key():
    return os.environ.get("GROQ_API_KEY") or None


_groq_key = find_groq_key()
if _groq_key is None:
    raise RuntimeError("No Groq API key found. Set GROQ_API_KEY in the environment or in a .env file.")

HTTP_TIMEOUT_S = 30
MAX_TOKENS = 800


def make_clients():
    return (OpenAI(base_url=GROQ_BASE_URL, api_key=_groq_key, max_retries=0, timeout=HTTP_TIMEOUT_S),
            AsyncOpenAI(base_url=GROQ_BASE_URL, api_key=_groq_key, max_retries=0, timeout=HTTP_TIMEOUT_S))


# "client" and "aclient" always mean the Groq clients. llm() and allm() look these names up on
# every call, so never reuse them for anything else (for example a FastAPI TestClient).
client, aclient = make_clients()

try:
    _available = {m.id for m in client.models.list().data}
    for _m in (SMALL, LARGE):
        print(f"{_m}: {'available' if _m in _available else 'NOT AVAILABLE to this key'}")
except AuthenticationError:
    raise RuntimeError("Groq rejected the key (401). Check GROQ_API_KEY.") from None
except APIError as _err:
    print(f"Could not check the Groq models at startup ({type(_err).__name__}); starting anyway.")


# ======================================================================
# Part 0: answer cache, pacing and the model helpers
# ======================================================================

def pick_cache_dir():
    if os.environ.get("TS_CACHE_DIR"):
        return os.environ["TS_CACHE_DIR"]
    return os.path.join(tempfile.gettempdir(), "ticketsense_cache")


CACHE_DIR = pick_cache_dir()
CACHE_PATH = os.path.join(CACHE_DIR, "llm_cache.json")
MAX_CACHE_ENTRIES = 5000   # the oldest answers are dropped first


def _load_cache():
    """The saved answers. A missing, damaged or unreadable cache only means starting empty."""
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(CACHE_PATH, encoding="utf8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
        print("cache ignored: unexpected format")
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as err:
        print(f"cache ignored: {type(err).__name__}")
    return {}


CACHE = _load_cache()
CACHE_LOCK = threading.Lock()   # the API classifies tickets in several threads at once


def _usable(content, json_mode):
    """True if an answer is worth keeping: not empty and, in JSON mode, a JSON object."""
    if not isinstance(content, str) or not content:
        return False
    if not json_mode:
        return True
    try:
        return isinstance(json.loads(content), dict)
    except ValueError:
        return False


def _cached(key, json_mode):
    """The saved answer for this key, or None."""
    hit = CACHE.get(key)
    if (isinstance(hit, dict) and _usable(hit.get("content"), json_mode)
            and all(k in hit for k in ("prompt_tokens", "completion_tokens", "latency_ms"))):
        return hit
    return None


def _save_cache():
    tmp = f"{CACHE_PATH}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf8") as f:
            json.dump(CACHE, f, ensure_ascii=False)
        os.replace(tmp, CACHE_PATH)
    except (OSError, ValueError) as err:      # the answer is still good: only saving it failed
        print(f"cache not saved: {type(err).__name__}")


def _request(model, messages, json_mode, max_tokens):
    kwargs = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if model.startswith("openai/gpt-oss"):
        kwargs["extra_body"] = {"reasoning_effort": "low"}   # think briefly; extra_body works with any SDK version
    return kwargs


def _cache_key(model, messages, json_mode, max_tokens):
    blob = json.dumps({"model": model, "messages": messages, "json_mode": json_mode, "max_tokens": max_tokens,
                       "temperature": 0, "reasoning_effort": "low"}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf8")).hexdigest()


USAGE = deque(maxlen=10_000)   # one dict per call: call_id, model, prompt_tokens, completion_tokens, latency_ms, cached

# --- free-tier pacing: a rolling 60-second window per model ---
TPM_BUDGET = 6500    # tokens per minute we allow ourselves per model (free plan: 8,000; Groq counts a margin)
RPM_BUDGET = 25      # requests per minute (free plan: 30)
_WINDOW = {}         # model -> list of {"t": time, "tokens": n, "settled": bool}
_DAILY_WARNED = []
_PACE_LOCK = threading.Lock()


def _estimate_tokens(messages):
    return int(sum(len(str(m["content"])) for m in messages) / 4) + 200   # ~4 characters per token + the answer


def _try_reserve(model, est):
    with _PACE_LOCK:
        now = time.time()
        window = [e for e in _WINDOW.get(model, []) if now - e["t"] < 60]
        _WINDOW[model] = window
        used = sum(e["tokens"] for e in window)
        if not window or (used + est <= TPM_BUDGET and len(window) < RPM_BUDGET):
            entry = {"t": now, "tokens": est, "settled": False}
            window.append(entry)
            return 0.0, entry
        return window[0]["t"] + 60.05 - now, None


def _settle(model, tokens):
    with _PACE_LOCK:
        for e in _WINDOW.get(model, []):
            if not e["settled"]:
                e["tokens"], e["settled"] = tokens, True
                return
        _WINDOW.setdefault(model, []).append({"t": time.time(), "tokens": tokens, "settled": True})


TICKET_TIME_LIMIT_S = 120   # after this, a ticket goes to a human instead of waiting for Groq
_DEADLINE = ContextVar("deadline", default=None)   # set per ticket by the API; None means no limit


class TicketTimeout(Exception):
    """Waiting any longer would take this ticket past its time limit."""


def _sleep_within_deadline(seconds):
    deadline = _DEADLINE.get()
    if deadline is not None and time.time() + seconds > deadline:
        raise TicketTimeout()
    time.sleep(seconds)


def _wait_for_room(model, messages):
    est = _estimate_tokens(messages)
    _sleep_within_deadline(0)
    while True:
        wait, entry = _try_reserve(model, est)
        if entry:
            return
        _sleep_within_deadline(wait)


async def pace(model, messages):
    """Async pacing (live only). Call it right before each attempt, OUTSIDE your timeout.
    No wait when the answer is already in the cache (default JSON mode and max_tokens)."""
    if _cached(_cache_key(model, messages, True, MAX_TOKENS), True):
        return
    est = _estimate_tokens(messages)
    while True:
        wait, entry = _try_reserve(model, est)
        if entry:
            return
        await asyncio.sleep(wait)


RETRYABLE = (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)
MAX_TRIES = 3


def retry_after_of(err):
    """The retry-after header (seconds) of a 429, or None."""
    response = getattr(err, "response", None)
    value = response.headers.get("retry-after") if response is not None else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def _backoff(attempt, retry_after=None):
    if retry_after is not None:
        return min(retry_after, 60.0) + random.uniform(0, 1)
    return min(20, 2 ** attempt) + random.uniform(0, 1)


def _note_daily_limit(err):
    if "per day" in str(err).lower() and not _DAILY_WARNED:
        _DAILY_WARNED.append(1)
        print("⚠️  Groq says the DAILY token limit (TPD) is used up for this model. Calls will fall back until it "
              "resets. Re-runs of finished cells are free thanks to the cache.")


def _finish(model, messages, response, t0, call_id, key, use_cache, json_mode=True):
    content = response.choices[0].message.content or ""
    usage = getattr(response, "usage", None)
    reply = {"content": content, "model": model,
             "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
             "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
             "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "cached": False}
    reply["tokens"] = reply["prompt_tokens"] + reply["completion_tokens"]
    if use_cache:
        _settle(model, reply["tokens"])
        if _usable(content, json_mode):   # never cache an empty or cut-off answer
            with CACHE_LOCK:
                CACHE[key] = {k: reply[k] for k in ("content", "prompt_tokens", "completion_tokens", "latency_ms")}
                while len(CACHE) > MAX_CACHE_ENTRIES:
                    del CACHE[next(iter(CACHE))]
                _save_cache()
    USAGE.append({"call_id": call_id, "model": model, "prompt_tokens": reply["prompt_tokens"],
                  "completion_tokens": reply["completion_tokens"], "latency_ms": reply["latency_ms"],
                  "cached": False, "live": use_cache})
    return reply


def _from_cache(model, hit, call_id):
    reply = {**hit, "model": model, "cached": True, "tokens": hit["prompt_tokens"] + hit["completion_tokens"]}
    USAGE.append({"call_id": call_id, "model": model, "prompt_tokens": hit["prompt_tokens"],
                  "completion_tokens": hit["completion_tokens"], "latency_ms": hit["latency_ms"],
                  "cached": True, "live": True})
    return reply


def llm(messages, model, json_mode=True, max_tokens=MAX_TOKENS, call_id=None, use=None):
    """Sync model call: cache -> pacing -> request -> retry on 429/timeout/5xx (honours retry-after).
    Returns {"content", "model", "prompt_tokens", "completion_tokens", "tokens", "latency_ms", "cached"}.
    `use` swaps the client. Errors that are not worth retrying, and the last failure, are raised."""
    use = use or client
    live = use is client
    key = _cache_key(model, messages, json_mode, max_tokens)
    hit = _cached(key, json_mode) if live else None
    if hit:
        return _from_cache(model, hit, call_id)
    for attempt in range(1, MAX_TRIES + 1):
        if live:
            _wait_for_room(model, messages)
        t0 = time.perf_counter()
        try:
            response = use.chat.completions.create(**_request(model, messages, json_mode, max_tokens))
        except RETRYABLE as err:
            _note_daily_limit(err)
            if attempt == MAX_TRIES:
                raise
            wait = _backoff(attempt, retry_after_of(err))
            print(f"  ↻ {type(err).__name__} on {model}; retrying in {wait:.0f}s")
            _sleep_within_deadline(wait)
            continue
        return _finish(model, messages, response, t0, call_id, key, live, json_mode)


async def allm(messages, model, json_mode=True, max_tokens=MAX_TOKENS, call_id=None, use=None):
    """Async model call: ONE attempt, no retries, no pacing (you add both in Part 5). Same return dict as llm()."""
    use = use or aclient
    live = use is aclient
    key = _cache_key(model, messages, json_mode, max_tokens)
    hit = _cached(key, json_mode) if live else None
    if hit:
        return _from_cache(model, hit, call_id)
    t0 = time.perf_counter()
    try:
        response = await use.chat.completions.create(**_request(model, messages, json_mode, max_tokens))
    except RETRYABLE as err:
        _note_daily_limit(err)
        raise
    return _finish(model, messages, response, t0, call_id, key, live, json_mode)


LOG_LINES = deque(maxlen=1_000)
SHOW_LOGS = True


def log_json(**fields):
    """One structured JSON log line. Kept in LOG_LINES; printed when SHOW_LOGS is True.
    Never put ticket text, names or keys in a log line."""
    line = json.dumps(fields, ensure_ascii=False)
    LOG_LINES.append(line)
    if SHOW_LOGS:
        print(line)


# ======================================================================
# Part 0: Kartly's policy and mock order database
# ======================================================================

TODAY = "2026-12-08"
ACTIONS = ["SHARE_STATUS", "CANCEL_ORDER", "OFFER_RETURN", "START_REFUND", "ESCALATE", "ASK_ORDER_ID"]
HOLDING_REPLY = "Thanks for writing to Kartly. A colleague is looking at your request and will reply within 24 hours."
ASK_ID_REPLY = "Thanks for writing to Kartly. Please reply with your order id (it starts with KRT-) so we can help."

POLICY = {
    "cancel": "Orders that are placed or packed can be cancelled free of charge. Shipped or delivered orders "
              "cannot be cancelled; offer a return instead.",
    "return": "Items can be returned within 7 days of delivery.",
    "refund": "A refund can be started for a delivered order within 7 days of delivery if the order amount is "
              "Rs 5000 or less and no refund exists yet. Anything else needs a human.",
    "cancelled_refund": "Cancelled orders are refunded automatically to the original payment method in 5-7 days.",
    "delivery": "Standard delivery takes 3-6 days after the order is placed.",
}


def _make_orders():
    """~150 seeded orders covering every state the policy cares about, including the 7-day and Rs 5,000 edges."""
    rng = random.Random(7)
    today = date.fromisoformat(TODAY)
    cheap = [("Wireless earbuds", 1299), ("Cotton kurta", 899), ("Steel water bottle", 449),
             ("Running shoes", 2799), ("Bedsheet set", 1599), ("Backpack", 1899), ("Desk lamp", 749),
             ("Pressure cooker", 2399), ("Yoga mat", 699), ("Bluetooth speaker", 3499), ("Saree", 2499),
             ("Ceiling fan", 2199), ("School bag", 999), ("Non-stick tawa", 649), ("Phone cover", 299),
             ("Wall clock", 549), ("Trimmer", 1499), ("Cricket bat", 1799), ("Power bank", 1199),
             ("Electric kettle", 1099), ("Office chair", 4999), ("Study table", 4499)]
    costly = [("Smartphone", 14999), ("Mixer grinder", 6499), ("Smartwatch", 8999), ("Air fryer", 7499),
              ("Microwave oven", 9999), ("Water purifier", 11999), ("Tablet", 18999), ("Bicycle", 6999)]
    names = ["Aarav Sharma", "Diya Patel", "Rohan Iyer", "Ananya Reddy", "Kabir Singh", "Meera Nair",
             "Arjun Mehta", "Isha Gupta", "Vivaan Rao", "Saanvi Joshi", "Aditya Kulkarni", "Priya Menon",
             "Farhan Qureshi", "Gurpreet Kaur", "Nikhil Das", "Tanvi Bose", "Siddharth Pillai", "Zoya Khan",
             "Rahul Verma", "Kavya Hegde", "Manish Yadav", "Sneha Chatterjee", "Varun Malhotra", "Lakshmi Krishnan"]
    cities = ["Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad", "Kolkata", "Pune", "Jaipur", "Kochi",
              "Lucknow", "Indore", "Bhubaneswar", "Coimbatore", "Guwahati", "Chandigarh", "Nagpur", "Surat", "Patna"]
    payments = ["UPI", "UPI", "Card", "COD", "Net banking"]
    couriers = ["Kartly Express", "SwiftShip", "Dakiya Logistics"]
    # (status, (min, max) days since delivery or None, costly?, refund state, how many)
    # Delivered "recent" = 0-7 days ago (inside the refund/return window); "old" = 8-40 days ago.
    plan = [("placed", None, False, None, 18), ("placed", None, True, None, 4),
            ("packed", None, False, None, 14), ("packed", None, True, None, 4),
            ("shipped", None, False, None, 20), ("shipped", None, True, None, 4),
            ("delivered", (0, 7), False, None, 20), ("delivered", (0, 7), True, None, 8),
            ("delivered", (7, 7), False, None, 2), ("delivered", (8, 8), False, None, 2),   # window edges
            ("delivered", (1, 6), False, "processing", 8),
            ("delivered", (8, 40), False, None, 10), ("delivered", (8, 40), True, None, 4),
            ("delivered", (10, 40), False, "credited", 10),
            ("cancelled", None, False, "processing", 10), ("cancelled", None, False, "credited", 8),
            ("cancelled", None, True, "credited", 2)]
    orders, used, rows = {}, set(), []
    for status, deliv_range, is_costly, refund, how_many in plan:
        rows += [(status, deliv_range, is_costly, refund)] * how_many
    rng.shuffle(rows)                       # mix the states so ids and positions carry no pattern
    for status, deliv_range, is_costly, refund in rows:
        oid = f"KRT-{rng.randint(100000, 999999)}"
        while oid in used:
            oid = f"KRT-{rng.randint(100000, 999999)}"
        used.add(oid)
        item, price = rng.choice(costly if is_costly else cheap)
        quantity = rng.choice([1, 1, 1, 2]) if price * 2 <= 5000 else 1
        amount = price * quantity
        if status in ("placed", "packed"):
            order_date = today - timedelta(days=rng.randint(0, 2) + (status == "packed"))
            ship_date = delivery_date = None
        elif status == "shipped":
            ship_date = today - timedelta(days=rng.randint(1, 3))
            order_date = ship_date - timedelta(days=rng.randint(1, 2))
            delivery_date = None
        elif status == "delivered":
            delivery_date = today - timedelta(days=rng.randint(*deliv_range))
            ship_date = delivery_date - timedelta(days=rng.randint(2, 4))
            order_date = ship_date - timedelta(days=rng.randint(1, 2))
        else:                               # cancelled before it shipped
            order_date = today - timedelta(days=rng.randint(3, 25))
            ship_date = delivery_date = None
        if status == "delivered":
            eta = delivery_date
        elif status == "shipped":
            eta = ship_date + timedelta(days=rng.randint(2, 4))
        elif status in ("placed", "packed"):
            eta = order_date + timedelta(days=rng.randint(4, 6))
        else:
            eta = None
        shipped = status in ("shipped", "delivered")
        refund_rec = None
        if refund:
            started = (delivery_date + timedelta(days=1)) if delivery_date else (order_date + timedelta(days=1))
            refund_rec = {"status": refund, "amount_inr": amount, "initiated_on": started.isoformat()}
        orders[oid] = {"customer": rng.choice(names), "city": rng.choice(cities), "item": item,
                       "quantity": quantity, "amount_inr": amount, "payment_method": rng.choice(payments),
                       "status": status, "order_date": order_date.isoformat(),
                       "ship_date": ship_date.isoformat() if ship_date else None,
                       "delivery_date": delivery_date.isoformat() if delivery_date else None,
                       "eta": eta.isoformat() if eta else None,
                       "courier": rng.choice(couriers) if shipped else None,
                       "tracking_id": f"TRK{rng.randint(10**8, 10**9 - 1)}" if shipped else None,
                       "refund": refund_rec}
    return orders


ORDERS = _make_orders()
DB = copy.deepcopy(ORDERS)
_TICKET_DB = ContextVar("ticket_db", default=None)


def current_db():
    """The orders the tools work on: this ticket's own copy inside the API, otherwise DB."""
    ticket_db = _TICKET_DB.get()
    return DB if ticket_db is None else ticket_db


def reset_db():
    """Put DB back to the original ORDERS (call it before each agent ticket in an evaluation)."""
    DB.clear()
    DB.update(copy.deepcopy(ORDERS))


AMOUNT_RE = r"(?:₹|\bRs\.?|\bINR)\s?(\d[\d,]*)"     # ₹1,299 · Rs 1299 · Rs.1299 · INR 1299


# ======================================================================
# Part 0 and Task 1: intent labels
# ======================================================================

IN_SCOPE = ["cancel_order", "change_order", "place_order", "track_order",
            "check_refund_policy", "get_refund", "track_refund",
            "change_shipping_address", "set_up_shipping_address",
            "delivery_options", "delivery_period", "check_cancellation_fee"]
LABELS = IN_SCOPE + ["OTHER"]

LABEL_GUIDE = """
cancel_order: Request to cancel an existing order, not ask about fees.
change_order: Modify items, quantities, or details of an existing order, excluding shipping address.
place_order: Create a new order or request help purchasing.
track_order: Check an existing order's status, location, or shipment progress.
check_refund_policy: Ask about refund eligibility, rules, or deadlines without requesting a refund.
get_refund: Request a new refund, not check its existing status.
track_refund: Check progress or payment status of a refund already requested.
change_shipping_address: Modify the delivery address of an existing order.
set_up_shipping_address: Add or configure a shipping address for an account or new purchase.
delivery_options: Ask about available shipping methods or delivery services.
delivery_period: Ask about delivery duration or expected arrival time.
check_cancellation_fee: Ask about cancellation charges, penalties, or deductions.
OTHER: Unsupported, unrelated, or unclear request.
"""


# ======================================================================
# Task 3: output contract
# ======================================================================

class TicketLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent: Literal[
        "cancel_order",
        "change_order",
        "place_order",
        "track_order",
        "check_refund_policy",
        "get_refund",
        "track_refund",
        "change_shipping_address",
        "set_up_shipping_address",
        "delivery_options",
        "delivery_period",
        "check_cancellation_fee",
        "OTHER"
    ]
    confidence: Literal["high", "low"]
    summary: str = Field(max_length=120)


def parse_label(raw: str) -> TicketLabel | None:
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            data.pop("reasoning", None)
        return TicketLabel.model_validate(data)
    except (json.JSONDecodeError, ValidationError, TypeError):
        return None


# ======================================================================
# Tasks 4 and 5: prompts and classifier
# ======================================================================

# The 15 examples the notebook draws from POOL (Tasks 2 and 4), one "text // intent" per line.
FEWSHOT_EXAMPLES = """\
I have a problem with cancelling purchase KRT-586592 // cancel_order
I am trying to swap some goddamn items of purchase KRT-601253 // change_order
I want assistance earning several of your item // place_order
status of order KRT-951673 // track_order
I try to see in what cases can I request a refund // check_refund_policy
how do I obtain a rebate of money? // get_refund
need help to see the status of my refund // track_refund
i want supports changing my address // change_shipping_address
i have got to set the new deliver address up how do i do it // set_up_shipping_address
i dont know how i can check what delivery methods i have // delivery_options
need help to see when my parcel is going to arrive // delivery_period
I need to see the goddamn cancellation fee // check_cancellation_fee
where do I check what hours I can reach customer service? // OTHER
i dont know what i need to do to cancel a pro account // OTHER
where can I subscribe to your newsletter? // OTHER"""

BASE_PROMPT = f"""
Role:
You are a customer support intent classifier for Kartly.

Content:
Identify the primary intent of the customer's message.

Supported intents and definitions:

{LABEL_GUIDE}

Classification rules:
- Choose exactly one supported intent.
- Understand the customer's actual request.
- Respect negations.
- Distinguish policy questions from action requests.
- Distinguish new requests from status enquiries.
- If multiple intents appear, choose the primary request.
- Use OTHER when unclear or unsupported.
- Never invent intent labels.

Confidence:
Use "high" when the intent is clear.
Use "low" when uncertain.

Summary:
Summarize the customer request in at most 15 words and under 120 characters.
"""

OUTPUT_LABEL = """
Output:
Return ONLY valid JSON with these keys:

{"intent": "LABEL", "confidence": "high", "summary": "Short summary"}

Use "high" or "low" for confidence as appropriate.
No Markdown, explanations, or additional fields.
"""

OUTPUT_REASONING = """
Output:
First write one short sentence in "reasoning" that explains your choice, then the label keys.
Return ONLY valid JSON with these keys, in this order:

{"reasoning": "One short sentence", "intent": "LABEL", "confidence": "high", "summary": "Short summary"}

Use "high" or "low" for confidence as appropriate.
No Markdown or additional fields.
"""

PROMPTS = {
    "v1-zero": BASE_PROMPT + OUTPUT_LABEL,

    "v2-fewshot": BASE_PROMPT + f"""
Examples:
Each line is: customer message // intent

{FEWSHOT_EXAMPLES}
""" + OUTPUT_LABEL,

    "v3-cot": BASE_PROMPT + OUTPUT_REASONING,
}

WINNER = "v2-fewshot"   # Task 5: highest DEV accuracy (0.967)


def build_messages(text, version):

    if version not in PROMPTS:
        raise ValueError(
            f"Unknown prompt version: {version}"
        )

    return [
        {
            "role": "system",
            "content": PROMPTS[version]
        },
        {
            "role": "user",
            "content": text
        }
    ]


def classify(
    text,
    version,
    model,
    call=llm,
    call_id=None
):

    # Validate prompt version before calling the model
    messages = build_messages(text, version)

    start = time.perf_counter()

    result = {
        "intent": "OTHER",
        "confidence": "low",
        "summary": "",
        "valid": False,
        "needs_human": True,
        "decided_by": "fallback: invalid AI answer",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "latency_ms": 0
    }

    try:
        response = call(
            messages,
            model,
            call_id=call_id
        )

        # Support direct or nested token usage
        usage = response.get("usage", response)

        result["prompt_tokens"] = usage.get(
            "prompt_tokens", 0
        )

        result["completion_tokens"] = usage.get(
            "completion_tokens", 0
        )

        parsed = parse_label(response["content"])

        if parsed is not None:

            result.update({
                "intent": parsed.intent,
                "confidence": parsed.confidence,
                "summary": parsed.summary,
                "valid": True,
                "needs_human": (
                    parsed.intent == "OTHER"
                    or parsed.confidence == "low"
                ),
                "decided_by": "ai"
            })

    except Exception as err:

        result.update({
            "intent": "OTHER",
            "confidence": "low",
            "summary": "",
            "valid": False,
            "needs_human": True,
            "decided_by": (
                f"fallback: {type(err).__name__}"
            ),
            "prompt_tokens": 0,
            "completion_tokens": 0
        })

    result["latency_ms"] = round(
        (time.perf_counter() - start) * 1000,
        2
    )

    return result


# ======================================================================
# Task 6: order tools
# ======================================================================

def parse_order_date(value):
    """
    Convert an ISO date string or date/datetime
    object into a Python date.
    """

    if isinstance(value, datetime):
        return value.date()

    if isinstance(value, date):
        return value

    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            return None

    return None


def normalize_order_id(order_id):
    """Order ids are stored in capitals; customers and the model may not write them that way."""
    return order_id.strip().upper() if isinstance(order_id, str) else order_id


def get_order(order_id):

    order_id = normalize_order_id(order_id)
    order = current_db().get(order_id)

    if order is None:
        return {"error": "order not found"}

    result = deepcopy(order)

    days_since_delivery = None

    if order.get("status") == "delivered":

        today = parse_order_date(TODAY)
        delivered = parse_order_date(
            order.get("delivery_date")
        )

        if today and delivered and delivered <= today:
            days_since_delivery = (today - delivered).days

    result.update({
        "order_id": order_id,
        "days_since_delivery": days_since_delivery
    })

    return result


def track_shipment(order_id):

    order_id = normalize_order_id(order_id)
    order = current_db().get(order_id)

    if order is None:
        return {"error": "order not found"}

    fields = (
        "status",
        "courier",
        "tracking_id",
        "ship_date",
        "eta",
        "delivery_date"
    )

    return {
        "order_id": order_id,
        **{
            field: deepcopy(order.get(field))
            for field in fields
        }
    }


def get_refund_status(order_id):

    order_id = normalize_order_id(order_id)
    order = current_db().get(order_id)

    if order is None:
        return {"error": "order not found"}

    return {
        "order_id": order_id,
        "refund": deepcopy(order.get("refund"))
    }


def get_policy(topic):

    if topic not in POLICY:
        return {
            "error": (
                "unknown policy topic; valid topics: "
                + ", ".join(sorted(POLICY))
            )
        }

    return {
        "topic": topic,
        "policy": deepcopy(POLICY[topic])
    }


def cancel_order(order_id):

    order_id = normalize_order_id(order_id)
    order = current_db().get(order_id)

    if order is None:
        return {
            "ok": False,
            "error": "order not found"
        }

    status = order.get("status")

    # Only placed and packed orders can be cancelled
    if status not in {"placed", "packed"}:
        return {
            "ok": False,
            "error": f"cannot cancel an order that is {status}"
        }

    # Prevent overwriting an existing refund
    if order.get("refund") is not None:
        return {
            "ok": False,
            "error": "refund already exists"
        }

    # Validate amount before modifying DB
    amount = order.get("amount_inr")

    if amount is None:
        return {
            "ok": False,
            "error": "order amount missing"
        }

    # Modify only the permitted fields
    order["status"] = "cancelled"

    order["refund"] = {
        "status": "processing",
        "amount_inr": amount,
        "initiated_on": TODAY
    }

    return {
        "ok": True,
        "order_id": order_id,
        "status": "cancelled",
        "refund_amount_inr": amount
    }


def handoff_to_human(reason):

    return {
        "ok": True,
        "queue": "human",
        "reason": reason
    }


TOOLS = {
    "get_order": get_order,
    "track_shipment": track_shipment,
    "get_refund_status": get_refund_status,
    "get_policy": get_policy,
    "cancel_order": cancel_order,
    "handoff_to_human": handoff_to_human
}


# ======================================================================
# Task 7: the agent
# ======================================================================

ORDER_ID_RE = re.compile(r"\bKRT-\d{6}\b", re.I)

VALID_TOOLS = ", ".join(TOOLS)
VALID_ACTIONS = ", ".join(ACTIONS)

ActionLiteral = Literal[tuple(ACTIONS)]

AGENT_RULES = f"""
Role:
You are TicketSense, Kartly's customer support
resolution controller.

Today: {TODAY}

Content:
You may only learn about orders through observations
returned by the Kartly program.

You write JSON commands. Python executes them and
returns the result as an observation.

These are program commands, NOT native function calls.

Available commands:

get_order:
  {{"order_id": "KRT-123456"}}

track_shipment:
  {{"order_id": "KRT-123456"}}

get_refund_status:
  {{"order_id": "KRT-123456"}}

get_policy:
  {{"topic": "refund"}}

cancel_order:
  {{"order_id": "KRT-123456"}}

handoff_to_human:
  {{"reason": "Reason for escalation"}}

Policies:
{json.dumps(POLICY, ensure_ascii=False, default=str)}

Decision procedure:
1. If no order ID is supplied, return ASK_ORDER_ID.
2. If an order ID exists, first call get_order.
3. For tracking, retrieve shipment information.
4. For cancellation, check status and existing refunds.
5. Cancel only placed or packed orders.
6. Do not cancel shipped, delivered, or cancelled orders.
7. Follow the seven-day refund window and INR 5,000 limit.
8. Never claim an action succeeded without tool confirmation.
9. Escalate unsupported, uncertain, or unverifiable requests.
10. Keep customer replies polite and under 60 words.

Final actions:
{VALID_ACTIONS}

Which final action to use, after get_order:
- No order ID in the ticket, or get_order says "order not found": ASK_ORDER_ID.
- Customer wants to track an order: SHARE_STATUS, whatever its state.
- Customer wants to cancel:
  placed or packed: run cancel_order, then CANCEL_ORDER.
  shipped, or delivered 7 days ago or less: OFFER_RETURN.
  already cancelled: SHARE_STATUS.
  delivered more than 7 days ago: ESCALATE.
- Customer wants a refund:
  a refund already exists: SHARE_STATUS.
  no refund yet, delivered 7 days ago or less, amount INR 5,000 or less: START_REFUND.
  anything else: ESCALATE.
- Customer asks about the status of a refund: SHARE_STATUS, even if no refund exists.
START_REFUND and OFFER_RETURN need no command after get_order.

Output:
Return exactly one JSON object.

For a program command:
{{"thought": "Brief reason",
  "action": "get_order",
  "arguments": {{"order_id": "KRT-123456"}}}}

For a final response:
{{"final": {{
  "action": "ACTION_NAME",
  "reply": "Customer-facing response"
}}}}

Use only order IDs, INR amounts, and dates from observations.
Dates must use YYYY-MM-DD.
Do not invent order information.
For ESCALATE, promise a colleague will respond within 24 hours.
JSON only. No Markdown.
"""

FIRST_STEP = (
    "Return exactly one JSON object. "
    "If an order ID is present, first call get_order. "
    "Otherwise return final ASK_ORDER_ID."
)

NEXT_STEP = (
    "Return exactly one JSON object: "
    "a program command or a final response "
    'wrapped in "final".'
)


class AgentResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: ActionLiteral
    reply: str

    steps: list[dict] = Field(default_factory=list)
    observations: list[dict] = Field(default_factory=list)

    needs_human: bool = False
    decided_by: str = "ai"


# Tools that act on one order, and order fields the model never needs to see.
ORDER_TOOLS = {"get_order", "track_shipment", "get_refund_status", "cancel_order"}
PRIVATE_FIELDS = {"customer", "city"}


def tool_refusal(name, arguments, ticket_order_ids, intent):
    """Why this command must not run, or None. Checked before the tool runs, so nothing changes."""
    if name in ORDER_TOOLS and isinstance(arguments.get("order_id"), str):
        if normalize_order_id(arguments["order_id"]) not in ticket_order_ids:
            return "this order id is not in the customer's ticket"
    if name == "cancel_order" and intent is not None and intent != "cancel_order":
        return "the customer did not ask to cancel"
    return None


def escalate(reason, steps, observations):
    return AgentResult(
        action="ESCALATE",
        reply=HOLDING_REPLY,
        steps=steps,
        observations=observations,
        needs_human=True,
        decided_by=reason
    )


def validate_final(final):

    if not isinstance(final, dict):
        return None

    action = final.get("action")
    reply = final.get("reply")

    if not isinstance(action, str):
        return None

    if action not in ACTIONS:
        return None

    if action == "ASK_ORDER_ID":
        return action, ASK_ID_REPLY

    if action == "ESCALATE":
        return action, HOLDING_REPLY

    if not isinstance(reply, str) or not reply.strip():
        return None

    if len(reply.split()) > 60:
        return None

    return action, reply


def run_agent(
    ticket_text,
    model,
    max_steps=6,
    call=llm,
    intent=None
) -> AgentResult:

    steps = []
    observations = []

    messages = [
        {"role": "system", "content": AGENT_RULES},
        {
            "role": "user",
            "content": (
                "Customer ticket:\n"
                + ticket_text
                + "\n\n"
                + FIRST_STEP
            )
        }
    ]

    ticket_order_ids = {
        order_id.upper()
        for order_id in ORDER_ID_RE.findall(ticket_text)
    }

    verified_order_ids = set()
    missing_order_ids = set()

    # "Cancel A but keep B": code cannot tell which order is meant, so a person decides.
    if intent == "cancel_order" and len(ticket_order_ids) > 1:
        return escalate(
            "code: cancel request names more than one order",
            steps,
            observations
        )

    for _ in range(max_steps):

        observation = None

        # --------------------------------------
        # CALL MODEL
        # --------------------------------------

        try:
            response = call(
                messages,
                model,
                max_tokens=1000,
                call_id="p4"
            )

        except BadRequestError:
            observation = {
                "error": "reply was not valid JSON"
            }

        except Exception as err:
            return escalate(
                f"fallback: {type(err).__name__}",
                steps,
                observations
            )

        # --------------------------------------
        # PROCESS RESPONSE
        # --------------------------------------

        if observation is None:

            content = response.get("content", "")

            if isinstance(content, str) and content.strip():
                messages.append({
                    "role": "assistant",
                    "content": content
                })

            try:
                decision = json.loads(content)

            except (json.JSONDecodeError, TypeError):
                decision = None

            if not isinstance(decision, dict):
                observation = {
                    "error": "reply was not valid JSON"
                }

            else:

                # ----------------------------------
                # FINAL RESPONSE
                # ----------------------------------

                if "final" in decision:
                    final = decision["final"]

                elif (
                    "action" in decision
                    and "reply" in decision
                ):
                    final = decision

                else:
                    final = None

                if final is not None:

                    validated = validate_final(final)

                    if validated is None:
                        observation = {
                            "error": (
                                "final.action must be one of "
                                + VALID_ACTIONS
                                + " with a valid reply"
                            )
                        }

                    else:
                        action, reply = validated

                        # Require verified order lookup
                        if (
                            ticket_order_ids
                            and action != "ESCALATE"
                            and not ticket_order_ids.issubset(
                                verified_order_ids
                            )
                        ):
                            observation = {
                                "error": (
                                    "You must call get_order "
                                    "for the requested order "
                                    "before giving a final answer."
                                )
                            }

                        # Prevent unconfirmed cancellation
                        elif action == "CANCEL_ORDER" and not any(
                            step["action"] == "cancel_order"
                            and step["observation"].get("ok") is True
                            for step in steps
                        ):
                            observation = {
                                "error": (
                                    "Cancellation was not "
                                    "confirmed by a tool."
                                )
                            }

                        else:
                            return AgentResult(
                                action=action,
                                reply=reply,
                                steps=steps,
                                observations=observations,
                                needs_human=(
                                    action == "ESCALATE"
                                    or any(
                                        step["action"] == "handoff_to_human"
                                        and "error" not in step["observation"]
                                        for step in steps
                                    )
                                ),
                                decided_by="ai"
                            )

                # ----------------------------------
                # TOOL COMMAND
                # ----------------------------------

                else:

                    name = decision.get("action")
                    arguments = decision.get(
                        "arguments", {}
                    )

                    if (
                        not isinstance(name, str)
                        or name not in TOOLS
                    ):
                        observation = {
                            "error": (
                                "unknown tool; use "
                                + VALID_TOOLS
                            )
                        }

                    elif not isinstance(arguments, dict):
                        observation = {
                            "error": (
                                "bad arguments: expected object"
                            )
                        }

                    else:

                        try:
                            refusal = tool_refusal(
                                name,
                                arguments,
                                ticket_order_ids,
                                intent
                            )

                            if refusal:
                                observation = {
                                    "ok": False,
                                    "error": refusal
                                }

                            else:
                                # Explicit tool execution
                                tool_function = TOOLS.get(name)
                                observation = {
                                    key: value
                                    for key, value
                                    in tool_function(**arguments).items()
                                    if key not in PRIVATE_FIELDS
                                }

                        except (TypeError, ValueError) as err:
                            observation = {
                                "error": (
                                    "bad arguments: "
                                    + str(err)
                                )
                            }

                        steps.append({
                            "action": name,
                            "arguments": arguments,
                            "observation": observation
                        })

                        # Record successful order lookup
                        if (
                            name == "get_order"
                            and isinstance(observation, dict)
                            and "error" not in observation
                        ):
                            verified_order_ids.add(
                                observation["order_id"]
                            )

                        # Unknown order id: ask for it, as the rule table says
                        if (
                            name == "get_order"
                            and observation.get("error") == "order not found"
                        ):
                            missing_order_ids.add(
                                normalize_order_id(arguments["order_id"])
                            )

                            if missing_order_ids == ticket_order_ids:
                                return AgentResult(
                                    action="ASK_ORDER_ID",
                                    reply=ASK_ID_REPLY,
                                    steps=steps,
                                    observations=observations + [observation],
                                    decided_by="code: order not found"
                                )

                        # Every order looked up, but only some exist: a person decides
                        if (
                            missing_order_ids
                            and missing_order_ids | verified_order_ids == ticket_order_ids
                        ):
                            return escalate(
                                "code: one of the order ids was not found",
                                steps,
                                observations + [observation]
                            )

        # --------------------------------------
        # SEND OBSERVATION TO MODEL
        # --------------------------------------

        observations.append(observation)

        messages.append({
            "role": "user",
            "content": (
                "Observation: "
                + json.dumps(
                    observation,
                    ensure_ascii=False,
                    default=str
                )
                + "\n\n"
                + NEXT_STEP
            )
        })

    return escalate(
        "fallback: step limit",
        steps,
        observations
    )


# ======================================================================
# Task 8: verify every reply before it is sent
# ======================================================================

ORDER_RE = re.compile(r"\bKRT-\d{6}\b", re.I)
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
TRACK_RE = re.compile(r"\bTRK\d{9}\b", re.I)

PLACEHOLDER_RE = re.compile(
    r"\{\{[^{}]+\}\}"
    r"|\{[a-zA-Z_][a-zA-Z0-9_]*\}"
    r"|\[(?:amount|order_id|tracking_id|date|refund_amount)\]",
    re.I
)

ORDER_ACTIONS = {
    "SHARE_STATUS",
    "CANCEL_ORDER",
    "OFFER_RETURN",
    "START_REFUND"
}


def normalize_amount(value):

    if isinstance(value, bool):
        return None

    try:
        if isinstance(value, str):
            value = value.replace(",", "").strip()

        amount = Decimal(str(value))

        return amount if amount.is_finite() else None

    except (InvalidOperation, TypeError, ValueError):
        return None


_NUMBER = r"\d[\d,]*(?:\.\d+)?"

# Wider than AMOUNT_RE: any capitals, decimals, and the currency after the number.
CURRENCY_RE = re.compile(
    rf"(?:₹|\b(?:rs\.?|inr|rupees?))\s*({_NUMBER})"
    rf"|(?<![\w.,-])({_NUMBER})\s*(?:₹|(?:rs|inr|rupees?)\b)(?!\.?\s*\d)",
    re.I
)


def extract_currency_amounts(text):

    amounts = set()

    for match in CURRENCY_RE.finditer(str(text)):

        amount = normalize_amount(
            match.group(1) or match.group(2)
        )

        if amount is not None:
            amounts.add(amount)

    return amounts


def verified_amounts(observations):

    amounts = set()

    def collect(value):

        if isinstance(value, dict):

            for key, item in value.items():

                if key in {
                    "amount_inr",
                    "refund_amount_inr"
                }:

                    amount = normalize_amount(item)

                    if amount is not None:
                        amounts.add(amount)

                elif isinstance(item, (dict, list)):
                    collect(item)

        elif isinstance(value, list):

            for item in value:
                collect(item)

    for observation in observations:

        if not isinstance(observation, dict):
            continue

        collect(observation)

        if "policy" in observation:

            policy_text = json.dumps(
                observation["policy"],
                ensure_ascii=False,
                default=str
            )

            amounts.update(
                extract_currency_amounts(policy_text)
            )

    return amounts


def successful_steps(result, tool_name):

    return [
        step
        for step in result.steps

        if (
            step.get("action") == tool_name
            and isinstance(
                step.get("observation"),
                dict
            )
            and "error" not in step["observation"]
        )
    ]


def successful_order_lookups(result):

    orders = {}

    for step in successful_steps(
        result,
        "get_order"
    ):

        observation = step["observation"]

        order_id = observation.get("order_id")

        if order_id is not None:

            orders[str(order_id).upper()] = observation

    return orders


def successful_cancellations(result):

    cancelled_ids = set()

    for step in successful_steps(
        result,
        "cancel_order"
    ):

        observation = step["observation"]

        if observation.get("ok") is True:

            order_id = observation.get("order_id")

            if order_id is not None:

                cancelled_ids.add(
                    str(order_id).upper()
                )

    return cancelled_ids


_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_MONTH = (r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
          r"|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b\.?")
_DAY = r"\b(\d{1,2})(?:st|nd|rd|th)?"
_YEAR = r"(?:,?\s+(\d{4})\b)?"
DAY_MONTH_RE = re.compile(rf"{_DAY}\s+(?:of\s+)?{_MONTH}{_YEAR}", re.I)
MONTH_DAY_RE = re.compile(rf"\b{_MONTH}\s+{_DAY}\b{_YEAR}", re.I)
NUMERIC_DATE_RE = re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b")


def unverified_other_dates(reply, seen_dates):
    """Dates written any way other than YYYY-MM-DD that match no date the tools returned."""

    written = [(m.group(0), m.group(1), m.group(2), m.group(3)) for m in DAY_MONTH_RE.finditer(reply)]
    written += [(m.group(0), m.group(2), m.group(1), m.group(3)) for m in MONTH_DAY_RE.finditer(reply)]

    problems = []

    for text, day, month, year in written:
        ending = f"-{_MONTHS.index(month[:3].lower()) + 1:02d}-{int(day):02d}"
        if not any(d.endswith(ending) and (year is None or d.startswith(year)) for d in seen_dates):
            problems.append(text)

    for m in NUMERIC_DATE_RE.finditer(reply):
        first, second, year = int(m.group(1)), int(m.group(2)), m.group(3)
        if not {f"{year}-{second:02d}-{first:02d}", f"{year}-{first:02d}-{second:02d}"} & seen_dates:
            problems.append(m.group(0))

    return problems


def evidence(result):
    """What Kartly's tools really returned. Errors and the handoff reason are left out, because
    they can repeat text that the model wrote itself."""

    return [
        step["observation"]
        for step in result.steps
        if (
            step.get("action") != "handoff_to_human"
            and isinstance(step.get("observation"), dict)
            and "error" not in step["observation"]
        )
    ]


def rule_table_action(intent, order):
    """The final action Kartly's rule table gives for this request and order, where `order` is
    what get_order returned before anything was changed."""

    status = order.get("status")
    days = order.get("days_since_delivery")
    recent = status == "delivered" and type(days) is int and 0 <= days <= 7

    if intent in ("track_order", "track_refund"):
        return "SHARE_STATUS"

    if intent == "cancel_order":
        if status in ("placed", "packed"):
            return "CANCEL_ORDER"
        if status == "shipped" or recent:
            return "OFFER_RETURN"
        return "SHARE_STATUS" if status == "cancelled" else "ESCALATE"

    if intent == "get_refund":
        if order.get("refund") is not None:
            return "SHARE_STATUS"
        return "START_REFUND" if recent and order["amount_inr"] <= 5000 else "ESCALATE"

    return "ESCALATE"


def verify(result, intent=None) -> list[str]:

    problems = []

    facts = evidence(result)

    seen = json.dumps(
        facts,
        ensure_ascii=False,
        default=str
    )

    reply = result.reply

    # ------------------------------------------
    # A. VERIFY ORDER IDS
    # ------------------------------------------

    reply_order_ids = {
        value.upper()
        for value in ORDER_RE.findall(reply)
    }

    for order_id in sorted(reply_order_ids):

        if order_id not in seen.upper():

            problems.append(
                f"unverified order id: {order_id}"
            )

    # ------------------------------------------
    # B. VERIFY AMOUNTS
    # ------------------------------------------

    allowed_amounts = verified_amounts(
        facts
    )

    for amount in sorted(
        extract_currency_amounts(reply)
    ):

        if amount not in allowed_amounts:

            problems.append(
                f"unverified amount: INR {amount}"
            )

    # ------------------------------------------
    # C. VERIFY DATES
    # ------------------------------------------

    for value in sorted(
        set(DATE_RE.findall(reply))
    ):

        if value not in seen:

            problems.append(
                f"unverified date: {value}"
            )

    for value in unverified_other_dates(
        reply,
        set(DATE_RE.findall(seen))
    ):

        problems.append(
            f"unverified date: {value}"
        )

    # ------------------------------------------
    # D. VERIFY TRACKING IDS
    # ------------------------------------------

    for value in sorted(
        set(TRACK_RE.findall(reply))
    ):

        if value.upper() not in seen.upper():

            problems.append(
                f"unverified tracking id: {value}"
            )

    # ------------------------------------------
    # E. DETECT PLACEHOLDERS
    # ------------------------------------------

    if PLACEHOLDER_RE.search(reply):

        problems.append(
            "unresolved placeholder"
        )

    # ------------------------------------------
    # F. RETRIEVE VERIFIED OPERATIONS
    # ------------------------------------------

    orders = successful_order_lookups(result)

    cancellations = successful_cancellations(result)

    # ------------------------------------------
    # G. CANCELLATION CONSISTENCY
    # ------------------------------------------

    if (
        cancellations
        and result.action != "CANCEL_ORDER"
    ):

        problems.append(
            "successful cancellation reported incorrectly"
        )

    # ------------------------------------------
    # H. ACTIONS REQUIRING ORDER LOOKUP
    # ------------------------------------------

    if (
        result.action in ORDER_ACTIONS
        and not orders
    ):

        problems.append(
            "action requires successful get_order"
        )

    # ------------------------------------------
    # I. IDENTIFY RELEVANT ORDER
    # ------------------------------------------

    if reply_order_ids:

        relevant_ids = reply_order_ids

    elif len(orders) == 1:

        relevant_ids = set(orders)

    else:

        relevant_ids = set()

    # ------------------------------------------
    # J. VERIFY CANCELLATION
    # ------------------------------------------

    if result.action == "CANCEL_ORDER":

        if not cancellations:

            problems.append(
                "CANCEL_ORDER without successful cancellation"
            )

        if (
            intent is not None
            and intent != "cancel_order"
        ):

            problems.append(
                "cancellation not requested"
            )

        if not relevant_ids:

            problems.append(
                "cannot identify cancelled order"
            )

        elif not relevant_ids.issubset(cancellations):

            problems.append(
                "cancellation belongs to another order"
            )

        if not cancellations.issubset(set(orders)):

            problems.append(
                "cancelled order was not verified"
            )

    # ------------------------------------------
    # K. VERIFY REFUND ELIGIBILITY
    # ------------------------------------------

    if result.action == "START_REFUND":

        if (
            intent is not None
            and intent != "get_refund"
        ):

            problems.append(
                "refund not requested"
            )

        if len(relevant_ids) != 1:

            problems.append(
                "cannot identify refund order"
            )

        else:

            order_id = next(iter(relevant_ids))

            order = orders.get(order_id)

            if order is None:

                problems.append(
                    "refund order was not verified"
                )

            else:

                amount = normalize_amount(
                    order.get("amount_inr")
                )

                days = order.get(
                    "days_since_delivery"
                )

                eligible = (
                    order.get("status") == "delivered"
                    and order.get("refund") is None
                    and amount is not None
                    and amount <= Decimal("5000")
                    and type(days) is int
                    and 0 <= days <= 7
                )

                if not eligible:

                    problems.append(
                        "refund eligibility failed"
                    )

    # ------------------------------------------
    # L. VERIFY RETURN ELIGIBILITY
    # ------------------------------------------

    if result.action == "OFFER_RETURN":

        if not relevant_ids:

            problems.append(
                "cannot identify return order"
            )

        for order_id in sorted(relevant_ids):

            order = orders.get(order_id, {})
            days = order.get("days_since_delivery")

            eligible = (
                order.get("status") == "shipped"
                or (
                    order.get("status") == "delivered"
                    and type(days) is int
                    and 0 <= days <= 7
                )
            )

            if not eligible:

                problems.append(
                    "return eligibility failed"
                )

    # ------------------------------------------
    # M. VERIFY THE ACTION AGAINST THE RULE TABLE
    # ------------------------------------------

    if intent is not None and result.action != "ESCALATE":

        first_lookup = {}

        for step in successful_steps(result, "get_order"):
            order = step["observation"]
            first_lookup.setdefault(order["order_id"], order)

        for order_id, order in sorted(first_lookup.items()):

            expected = (
                "CANCEL_ORDER" if order_id in cancellations
                else rule_table_action(intent, order)
            )

            if result.action != expected:

                problems.append(
                    f"rule table says {expected}, not {result.action}"
                )

    return problems


def describe_order(order):
    """One order's status in words, using only what the tools returned."""

    text = f"Order {order['order_id']} is {order['status']}."

    if order["status"] == "delivered":
        text = f"Order {order['order_id']} was delivered on {order['delivery_date']}."

    elif order["status"] == "shipped":
        text = (f"Order {order['order_id']} was shipped on {order['ship_date']} with {order['courier']}, "
                f"tracking id {order['tracking_id']}. Estimated delivery: {order['eta']}.")

    elif order["status"] in ("placed", "packed"):
        text += f" Estimated delivery: {order['eta']}."

    refund = order.get("refund")

    if refund:
        text += (f" Refund of ₹{refund['amount_inr']:,}: {refund['status']}, "
                 f"started on {refund['initiated_on']}.")

    return text


def build_reply(result, intent=None):
    """The customer's reply, written by code from tool data. The model picks the action; its own
    wording is checked by verify() but never sent, so it cannot promise something untrue."""

    orders = successful_order_lookups(result)
    named = {value.upper() for value in ORDER_RE.findall(result.reply)}
    chosen = [orders[order_id] for order_id in sorted(orders) if order_id in named] or list(orders.values())

    if result.action == "SHARE_STATUS":
        parts = []
        for order in orders.values():
            parts.append(describe_order(order))
            if intent in ("track_refund", "get_refund") and not order.get("refund"):
                parts.append("No refund is recorded for this order.")
        return " ".join(parts)

    if result.action == "CANCEL_ORDER":
        parts = [
            f"Order {step['observation']['order_id']} has been cancelled. "
            f"Refund amount: ₹{step['observation']['refund_amount_inr']:,}."
            for step in successful_steps(result, "cancel_order")
        ]
        return " ".join(parts + [POLICY["cancelled_refund"]])

    if result.action == "OFFER_RETURN":
        parts = [describe_order(order) for order in chosen]
        return " ".join(parts + ["It can no longer be cancelled." if len(chosen) == 1
                                 else "They can no longer be cancelled.", POLICY["return"]])

    if result.action == "START_REFUND":
        order = chosen[0]
        return f"{describe_order(order)} It qualifies for a refund of ₹{order['amount_inr']:,}."

    return result.reply


def gate(result, intent=None) -> AgentResult:

    problems = verify(result, intent)

    if not problems:
        return result.model_copy(
            update={"reply": build_reply(result, intent)}
        )

    return result.model_copy(
        update={
            "action": "ESCALATE",
            "reply": HOLDING_REPLY,
            "needs_human": True,
            "decided_by": (
                "fallback: verify failed: "
                + problems[0]
            )
        }
    )


def guarded_agent(
    ticket_text,
    model,
    intent=None,
    call=llm
) -> AgentResult:

    raw_result = run_agent(
        ticket_text,
        model,
        call=call,
        intent=intent
    )

    return gate(
        raw_result,
        intent
    )


# ======================================================================
# Tasks 10 and 11: the API
# ======================================================================

CHOSEN_MODEL = SMALL   # Task 10: labels tickets (0.967 on TEST, same as LARGE, half the cost)
AGENT_MODEL = LARGE    # Task 8: resolves tickets

AGENT_INTENTS = {
    "track_order",
    "cancel_order",
    "get_refund",
    "track_refund"
}


def json_safe(value):
    """Validation errors repeat the bad input. Replace whatever JSON cannot carry."""
    if isinstance(value, str):
        return value.encode("utf8", "replace").decode("utf8")
    if isinstance(value, float) and value not in (float("inf"), float("-inf")) and value == value:
        return value
    if isinstance(value, float):
        return str(value)
    if isinstance(value, dict):
        return {json_safe(str(k)): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    return value


class TicketIn(BaseModel):

    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(max_length=100)

    text: str = Field(
        min_length=1,
        max_length=2000
    )

    @field_validator("text")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("text must not be blank")
        return value


class TicketOut(BaseModel):

    request_id: str
    intent: str
    action: str
    reply: str
    needs_human: bool


def make_app(call=llm) -> FastAPI:

    app = FastAPI(
        title="TicketSense",
        version="1.0.0"
    )

    # ------------------------------------------
    # A. VALIDATION ERROR HANDLER
    # ------------------------------------------

    @app.exception_handler(RequestValidationError)
    async def rejected(
        request: Request,
        err: RequestValidationError
    ):

        request_id = uuid.uuid4().hex[:8]

        log_json(
            event="ticket_rejected",
            request_id=request_id,
            path=request.url.path,
            errors=len(err.errors())
        )

        return JSONResponse(
            status_code=422,
            headers={
                "X-Request-ID": request_id
            },
            content={
                "request_id": request_id,
                "detail": json_safe(jsonable_encoder(
                    err.errors(),
                    custom_encoder={
                        bytes: lambda b: b.decode("utf8", "replace")
                    }
                ))
            }
        )

    @app.exception_handler(StarletteHTTPException)
    async def refused(
        request: Request,
        err: StarletteHTTPException
    ):

        # A body too broken to parse never reaches the handler above.
        request_id = uuid.uuid4().hex[:8]

        log_json(
            event="request_refused",
            request_id=request_id,
            path=request.url.path,
            status=err.status_code
        )

        return JSONResponse(
            status_code=err.status_code,
            headers={
                **(err.headers or {}),
                "X-Request-ID": request_id
            },
            content={
                "request_id": request_id,
                "detail": err.detail
            }
        )

    # The main address has no page of its own, so open the docs page.
    @app.get("/", include_in_schema=False)
    async def home():
        return RedirectResponse("/docs")

    # ------------------------------------------
    # B. HEALTH ENDPOINT
    # ------------------------------------------

    @app.get("/healthz")
    async def healthz():   # async, so it answers even when every worker thread is busy

        return {
            "status": "ok"
        }

    # ------------------------------------------
    # C. POST /tickets
    # ------------------------------------------

    @app.post(
        "/tickets",
        response_model=TicketOut
    )
    def process_ticket(
        ticket: TicketIn,
        response: Response
    ):

        start = time.perf_counter()

        request_id = uuid.uuid4().hex[:8]

        response.headers["X-Request-ID"] = request_id

        # Safe default response
        intent = "OTHER"
        action = "ESCALATE"
        reply = HOLDING_REPLY
        needs_human = True
        error = None
        decided_by = ""

        # Runs in its own copied context, so this limit applies to this ticket only.
        _DEADLINE.set(time.time() + TICKET_TIME_LIMIT_S)

        try:

            # ----------------------------------
            # STEP 1: CLASSIFY TICKET
            # ----------------------------------

            classification = classify(
                ticket.text,
                WINNER,
                CHOSEN_MODEL,
                call=call,
                call_id="p6"
            )

            intent = classification["intent"]
            decided_by = classification["decided_by"]

            # ----------------------------------
            # STEP 2: ROUTE TO AGENT
            # ----------------------------------

            if (
                intent in AGENT_INTENTS
                and classification["valid"]
                and not classification["needs_human"]
            ):

                # Each ticket works on its own copy of the orders, so tickets need not wait
                # for each other and one ticket's changes never reach another.
                token = _TICKET_DB.set(copy.deepcopy(ORDERS))

                try:

                    result = guarded_agent(
                        ticket_text=ticket.text,
                        model=AGENT_MODEL,
                        intent=intent,
                        call=call
                    )

                    action = result.action
                    reply = result.reply
                    needs_human = result.needs_human
                    decided_by = result.decided_by

                finally:
                    _TICKET_DB.reset(token)

            # ----------------------------------
            # STEP 3: SAFE ESCALATION
            # ----------------------------------

            else:

                action = "ESCALATE"
                reply = HOLDING_REPLY
                needs_human = True

        # --------------------------------------
        # STEP 4: HANDLE AI FAILURES
        # --------------------------------------

        except Exception as err:

            error = type(err).__name__
            decided_by = f"fallback: {error}"

            action = "ESCALATE"
            reply = HOLDING_REPLY
            needs_human = True

        # --------------------------------------
        # STEP 5: LOG EXACTLY ONCE
        # --------------------------------------

        finally:

            duration_ms = round(
                (time.perf_counter() - start) * 1000,
                2
            )

            log_json(
                event="ticket_done",
                request_id=request_id,
                ticket_id=ticket.ticket_id,
                intent=intent,
                action=action,
                needs_human=needs_human,
                duration_ms=duration_ms,
                error=error,
                decided_by=decided_by
            )

        # --------------------------------------
        # STEP 6: RETURN RESPONSE
        # --------------------------------------

        return TicketOut(
            request_id=request_id,
            intent=intent,
            action=action,
            reply=reply,
            needs_human=needs_human
        )

    return app


app = make_app()
