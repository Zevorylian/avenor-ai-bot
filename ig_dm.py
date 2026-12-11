#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Deepak Danodia (https://github.com/Zevorylian)
"""Avenor AI — Instagram Direct channel (separate file).

Reads the operator's own Instagram Direct threads and answers the ones that are waiting,
using a username + password login (the `instagrapi` library).

READ THIS BEFORE TURNING IT ON
------------------------------
This is Instagram's PRIVATE API, not the official Graph API. instagrapi is a well-kept MIT
library (3.2.26, 4 Dec 2026), but the endpoint it talks to is unofficial, so three things are
true and none of them can be engineered away:

  1. It breaks Instagram's terms of use for automated access.
  2. The account can be challenged, rate-limited or disabled. A brand-new account that starts
     sending DMs from a datacenter IP is the single most likely account to get banned.
  3. It breaks when Instagram changes the private API. When it breaks, this module goes quiet
     instead of retrying - a retry storm is what turns a temporary challenge into a ban.

So: OFF by default (`IG_ENABLED=false`), one login attempt per process, no login retry, a
hard daily cap, and every message answered at most once. Use the official Instagram Graph API
(business account + access token) if the account matters.

What it will NOT do: post to the feed, follow, like, read other people's threads, answer
comments, or touch anything the operator did not receive as a Direct message.
"""

import asyncio
import json
import logging
import os
import re
import threading
import time

_log = logging.getLogger("avenor")

_HERE = os.path.dirname(os.path.abspath(__file__))


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None or not v.strip():
        return default
    return v.strip().lower() not in ("0", "false", "no", "off", "")


def _env_int(name: str, default: int, lo: int = 0, hi: int = 10 ** 6) -> int:
    try:
        return max(lo, min(hi, int(os.environ.get(name, "") or default)))
    except (TypeError, ValueError):
        return default


# ---- switches ---------------------------------------------------------------------------
ENABLED = _env_bool("IG_ENABLED", False)
AUTOREPLY = _env_bool("IG_AUTOREPLY", False)
USERNAME = (os.environ.get("IG_USERNAME") or "").strip().lstrip("@")
PASSWORD = os.environ.get("IG_PASSWORD") or ""
# A TOTP seed lets a 2FA account log in unattended. Optional; without it a 2FA account simply
# reports "needs a code" instead of looping.
TOTP_SEED = (os.environ.get("IG_TOTP_SEED") or "").strip()
# The session file holds cookies and device ids: treat it as a secret, keep it off git.
SESSION_FILE = (os.environ.get("IG_SESSION_FILE") or
                os.path.join(_HERE, "avenor_ig_session.json"))
STATE_FILE = (os.environ.get("IG_STATE_FILE") or
              os.path.join(_HERE, "avenor_ig_state.json"))

POLL_S = _env_int("IG_POLL_S", 600, 120, 86400)
THREADS_SCAN = _env_int("IG_THREADS_SCAN", 10, 1, 40)
MAX_PER_CYCLE = _env_int("IG_MAX_PER_CYCLE", 2, 1, 10)
DAILY_CAP = _env_int("IG_DAILY_CAP", 20, 0, 200)
PER_THREAD_DAY = _env_int("IG_PER_THREAD_DAY", 3, 0, 20)
# A DM shorter than this is a reaction/emoji, not a question worth a model call.
MIN_CHARS = _env_int("IG_MIN_CHARS", 2, 1, 50)
STATE_KEEP_DAYS = _env_int("IG_STATE_KEEP_DAYS", 30, 1, 365)

_LOCK = threading.RLock()
_STATE = None
_CLIENT = None
_LOGIN_ERROR = ""
_LOGIN_TRIED = False
_LAST_ERROR = ""
_OWN_ID = 0


# ============================ readiness ============================
def library_available() -> bool:
    """Is instagrapi installed? Checked without importing it: importing the package pulls
    curl_cffi and pydantic into the process, and this answer is needed on every boot."""
    try:
        import importlib.util
        return importlib.util.find_spec("instagrapi") is not None
    except Exception:  # noqa: BLE001
        return False


def ready() -> bool:
    """Configured AND usable. A failed login is not "ready": the process will never retry it,
    so every caller and /ig must see off + the reason instead of a channel that looks fine."""
    if _LOGIN_ERROR:
        return False
    return bool(ENABLED and USERNAME and PASSWORD and library_available())


def status() -> dict:
    why = ""
    if not ENABLED:
        why = "IG_ENABLED is off"
    elif not USERNAME or not PASSWORD:
        why = "IG_USERNAME / IG_PASSWORD is not set"
    elif not library_available():
        why = "instagrapi is not installed"
    elif _LOGIN_ERROR:
        why = "login failed: " + _LOGIN_ERROR
    st = _load_state()
    return {
        "enabled": ENABLED,
        "ready": ready(),
        "autoreply": AUTOREPLY,
        "username": USERNAME,
        "logged_in": bool(_CLIENT is not None),
        "replies_today": len(_today(st.get("replies") or {})),
        "replied_total": int(st.get("replied", 0) or 0),
        "daily_cap": DAILY_CAP,
        "poll_s": POLL_S,
        "why_off": why,
        "last_error": _LAST_ERROR,
        "session_file": SESSION_FILE,
    }


def status_line() -> str:
    s = status()
    bits = ["📸 Instagram DM: " + ("on" if s["ready"] else "off")
            + (" (auto-reply ON)" if s["autoreply"] and s["ready"] else "")]
    if s["username"]:
        bits.append("@" + s["username"])
    bits.append("replies today " + str(s["replies_today"]) + "/" + str(s["daily_cap"]))
    if s["why_off"]:
        bits.append("off: " + s["why_off"])
    if s["last_error"]:
        bits.append("last error: " + s["last_error"][:120])
    return " · ".join(bits)


# ============================ state ============================
def _load_state() -> dict:
    global _STATE
    with _LOCK:
        if _STATE is not None:
            return _STATE
        st = {"seen": {}, "replies": {}, "replied": 0, "updated": 0}
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f) or {}
            if isinstance(raw, dict):
                st.update({k: raw[k] for k in st if k in raw})
        except FileNotFoundError:
            pass
        except Exception as e:  # noqa: BLE001
            _log.warning("instagram: state unreadable (%s) - starting fresh", str(e)[:100])
        _STATE = st
        return _STATE


def _save_state() -> None:
    with _LOCK:
        st = _load_state()
        cutoff = int(time.time()) - STATE_KEEP_DAYS * 86400
        st["seen"] = {k: v for k, v in (st.get("seen") or {}).items()
                      if isinstance(v, int) and v >= cutoff}
        st["replies"] = {k: [t for t in v if isinstance(t, int)]
                         for k, v in (st.get("replies") or {}).items()}
        st["replies"] = {k: v for k, v in st["replies"].items() if v}
        st["updated"] = int(time.time())
        tmp = STATE_FILE + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(st, f, ensure_ascii=False)
            os.replace(tmp, STATE_FILE)
        except Exception as e:  # noqa: BLE001
            _log.warning("instagram: could not write state (%s)", str(e)[:100])


def _today(replies: dict) -> list:
    day = time.time() - 86400
    out = []
    for thread_id, stamps in (replies or {}).items():
        out.extend([t for t in stamps if isinstance(t, int) and t >= day])
    return out


def already_seen(message_id: str) -> bool:
    return bool(message_id) and message_id in (_load_state().get("seen") or {})


def mark_seen(message_id: str) -> None:
    if not message_id:
        return
    with _LOCK:
        _load_state()["seen"][message_id] = int(time.time())


def budget_ok(thread_id: str = "") -> tuple:
    """(ok, reason). The cap that keeps one angry thread from burning the day's allowance."""
    if not AUTOREPLY:
        return False, "IG_AUTOREPLY is off"
    st = _load_state()
    today = _today(st.get("replies") or {})
    if DAILY_CAP and len(today) >= DAILY_CAP:
        return False, "daily cap reached (" + str(DAILY_CAP) + ")"
    if thread_id and PER_THREAD_DAY:
        mine = [t for t in (st.get("replies") or {}).get(str(thread_id), [])
                if t >= time.time() - 86400]
        if len(mine) >= PER_THREAD_DAY:
            return False, "per-thread daily cap reached"
    return True, ""


def note_reply(thread_id: str) -> None:
    with _LOCK:
        st = _load_state()
        st.setdefault("replies", {}).setdefault(str(thread_id), []).append(int(time.time()))
        st["replied"] = int(st.get("replied", 0) or 0) + 1
    _save_state()


# ============================ decision (pure) ============================
def normalise_thread(thread) -> dict:
    """DirectThread -> a plain dict, so the decision below is testable without the library."""
    msgs = []
    for m in (getattr(thread, "messages", None) or [])[:10]:
        msgs.append({
            "id": str(getattr(m, "id", "") or ""),
            "user_id": str(getattr(m, "user_id", "") or ""),
            "sent_by_us": bool(getattr(m, "is_sent_by_viewer", False)),
            "type": str(getattr(m, "item_type", "") or ""),
            "text": str(getattr(m, "text", "") or ""),
            "ts": int(getattr(m, "timestamp", 0) or 0),
        })
    users = []
    for u in (getattr(thread, "users", None) or [])[:10]:
        users.append({"pk": str(getattr(u, "pk", "") or ""),
                      "username": str(getattr(u, "username", "") or "")})
    return {
        "thread_id": str(getattr(thread, "id", "") or ""),
        "is_group": bool(getattr(thread, "is_group", False)),
        "title": str(getattr(thread, "thread_title", "") or ""),
        "users": users,
        "messages": msgs,
    }


def decide(thread: dict, own_id: str = "") -> dict:
    """Should this thread get a reply? -> {reply: bool, why, message, sender}

    Newest message first, which is the order Instagram returns them in. A thread is only
    answered when the LAST message is inbound: if the operator already answered by hand, the
    bot must not talk over them.
    """
    out = {"reply": False, "why": "", "message": None, "sender": ""}
    if not thread:
        out["why"] = "no thread"
        return out
    if thread.get("is_group"):
        out["why"] = "group thread"
        return out
    msgs = thread.get("messages") or []
    if not msgs:
        out["why"] = "no messages"
        return out
    last = msgs[0]
    if last.get("sent_by_us"):
        out["why"] = "operator already answered"
        return out
    if own_id and str(last.get("user_id") or "") == str(own_id):
        out["why"] = "last message is ours"
        return out
    if last.get("type") != "text":
        out["why"] = "not a text message (" + str(last.get("type") or "?") + ")"
        return out
    text = (last.get("text") or "").strip()
    if len(text) < MIN_CHARS:
        out["why"] = "too short"
        return out
    if already_seen(last.get("id", "")):
        out["why"] = "already answered"
        return out
    sender = ""
    for u in thread.get("users") or []:
        if str(u.get("pk") or "") == str(last.get("user_id") or ""):
            sender = u.get("username", "")
            break
    out.update({"reply": True, "message": last, "sender": sender or ("id:" + str(last.get("user_id")))})
    return out


# ============================ login ============================
def _login_sync():
    """One Client, one login attempt per process. Raises with a short reason."""
    global _CLIENT, _OWN_ID
    from instagrapi import Client  # imported here so a missing package never breaks boot

    cl = Client()
    # Reuse the saved session when there is one: every fresh login is a fresh chance for
    # Instagram to ask for a challenge, and repeated logins are what get accounts flagged.
    if os.path.exists(SESSION_FILE):
        try:
            cl.load_settings(SESSION_FILE)
            _log.info("instagram: session loaded from %s", os.path.basename(SESSION_FILE))
        except Exception as e:  # noqa: BLE001
            _log.warning("instagram: session file unusable (%s) - logging in fresh",
                         str(e)[:100])
    code = ""
    if TOTP_SEED:
        try:
            import pyotp  # optional
            code = pyotp.TOTP(TOTP_SEED).now()
        except Exception:  # noqa: BLE001
            _log.warning("instagram: IG_TOTP_SEED is set but pyotp is not installed - "
                         "the login will fail if the account asks for a code")
    cl.login(USERNAME, PASSWORD, verification_code=code)
    try:
        cl.dump_settings(SESSION_FILE)
        os.chmod(SESSION_FILE, 0o600)
    except Exception as e:  # noqa: BLE001
        _log.warning("instagram: could not save the session (%s)", str(e)[:100])
    try:
        _OWN_ID = str(cl.user_id)
    except Exception:  # noqa: BLE001
        _OWN_ID = ""
    _CLIENT = cl
    return cl


async def ensure_client():
    """The logged-in Client, or None with _LOGIN_ERROR set. Never retries in one process."""
    global _LOGIN_ERROR, _LOGIN_TRIED, _LAST_ERROR
    if _CLIENT is not None:
        return _CLIENT
    if not ready():
        return None
    if _LOGIN_TRIED:
        return None
    _LOGIN_TRIED = True
    try:
        return await asyncio.to_thread(_login_sync)
    except Exception as e:  # noqa: BLE001
        name = type(e).__name__
        _LOGIN_ERROR = name + ": " + str(e)[:120]
        _LAST_ERROR = _LOGIN_ERROR
        # Deliberately loud: a login failure needs a person, not a retry loop.
        _log.error("instagram: login failed (%s). Auto-reply stays OFF for this process. "
                   "Common causes: wrong password, a 2FA code needed, or Instagram asking "
                   "for a challenge in the app - open Instagram, approve the login, then "
                   "restart the service.", _LOGIN_ERROR)
        return None


# ============================ polling ============================
def _fetch_sync(cl, amount: int) -> list:
    return [normalise_thread(t) for t in (cl.direct_threads(amount=amount) or [])]


def _send_sync(cl, thread_id: str, text: str) -> bool:
    cl.direct_send(text, thread_ids=[int(thread_id)])
    return True


async def poll_once(on_message) -> int:
    """One pass. `on_message(thread, message, sender) -> str` returns the reply text ("" to
    stay silent). Returns the number of replies sent.

    Every failure is caught and logged as one line: this loop must never take the bot down.
    """
    global _LAST_ERROR
    if not ready():
        return 0
    cl = await ensure_client()
    if cl is None:
        return 0
    try:
        threads = await asyncio.to_thread(_fetch_sync, cl, THREADS_SCAN)
    except Exception as e:  # noqa: BLE001
        _LAST_ERROR = type(e).__name__ + ": " + str(e)[:140]
        _log.warning("instagram: thread read failed (%s)", _LAST_ERROR)
        return 0
    sent = 0
    for th in threads:
        if sent >= MAX_PER_CYCLE:
            break
        d = decide(th, _OWN_ID)
        if not d["reply"]:
            continue
        ok, why = budget_ok(th["thread_id"])
        if not ok:
            _log.info("instagram: not answering %s (%s)", d["sender"] or "?", why)
            continue
        try:
            text = await on_message(th, d["message"], d["sender"])
        except Exception as e:  # noqa: BLE001
            _log.warning("instagram: reply generation failed (%s)", str(e)[:140])
            continue
        text = (text or "").strip()
        if not text:
            mark_seen(d["message"].get("id", ""))
            _save_state()
            continue
        text = re.sub(r"\s+", " ", text)[:900]
        try:
            await asyncio.to_thread(_send_sync, cl, th["thread_id"], text)
        except Exception as e:  # noqa: BLE001
            _LAST_ERROR = type(e).__name__ + ": " + str(e)[:140]
            _log.warning("instagram: send failed (%s)", _LAST_ERROR)
            continue
        mark_seen(d["message"].get("id", ""))
        note_reply(th["thread_id"])
        sent += 1
        _log.info("instagram: answered @%s in thread %s (%d chars)",
                  d["sender"] or "?", th["thread_id"], len(text))
    if not sent:
        _save_state()
    return sent


async def send_dm(username: str, text: str) -> tuple:
    """Send one DM by username. -> (ok, error). Owner-triggered only."""
    global _LAST_ERROR
    if not ready():
        return False, status()["why_off"] or "instagram is off"
    cl = await ensure_client()
    if cl is None:
        return False, _LOGIN_ERROR or "not logged in"
    body = re.sub(r"\s+", " ", str(text or "")).strip()[:900]
    if not body:
        return False, "empty message"
    try:
        uid = await asyncio.to_thread(cl.user_id_from_username, username.lstrip("@"))
        await asyncio.to_thread(cl.direct_send, body, user_ids=[uid])
    except Exception as e:  # noqa: BLE001
        _LAST_ERROR = type(e).__name__ + ": " + str(e)[:140]
        return False, _LAST_ERROR
    return True, ""
