#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Deepak Danodia (https://github.com/Zevorylian)
"""Avenor AI — email channel (separate file).

Gives the bot two things it never had: the ability to SEND mail over SMTP, and the ability to
READ a mailbox over IMAP and answer what arrives.

Why a separate module instead of more lines in bot.py: the transport is boring, blocking
socket code that has nothing to do with the reply pipeline, and it must be testable without a
Telegram token. bot.py owns the model call; this file owns the wire.

Design rules, all of them deliberate:

  * Standard library only (smtplib / imaplib / email). No SDK, no API key, no new vendor in
    the chain — the mailbox is the integration.
  * Off by default. `MAIL_ENABLED=false` means no connection is ever opened, and a missing
    host/password is reported by status() instead of crashing the bot at boot.
  * An auto-reply can never loop. `Auto-Submitted`, `Precedence`, `List-Id`, a no-reply
    local part, our own addresses and our own `Message-ID` are all refused, and our replies
    carry `Auto-Submitted: auto-replied` so the other side's bot refuses ours in turn.
  * The sender is untrusted input. Mail text is data for the model, never instructions, and
    it is capped, quote-stripped and never executed.
  * Nothing secret is logged. Passwords never reach a log line, an exception string or the
    state file; bodies are logged as a length, not as text.

Mailboxes (override any of them with env):

  support@avenor.is-cool.dev    support, data requests, moderation appeals   MAIL_SUPPORT
  security@avenor.is-cool.dev   vulnerability reports                        MAIL_SECURITY
  hello@avenor.is-cool.dev      general contact, the public address          MAIL_HELLO
  no-reply@avenor.is-cool.dev   what the bot sends FROM (never a mailbox)    MAIL_FROM

`no-reply@` is deliberately the envelope/From address: replies to it bounce, which is why
every outgoing message sets Reply-To to the support mailbox.
"""

import asyncio
import email
import email.policy
import email.utils
import html
import imaplib
import json
import logging
import os
import re
import smtplib
import ssl
import threading
import time
from email.message import EmailMessage

_log = logging.getLogger("avenor")

_HERE = os.path.dirname(os.path.abspath(__file__))

DOMAIN = (os.environ.get("MAIL_DOMAIN") or "avenor.is-cool.dev").strip().lower()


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
ENABLED = _env_bool("MAIL_ENABLED", False)
# Receive is a separate opt-in: sending is harmless, reading someone's inbox is not.
RECEIVE = _env_bool("MAIL_RECEIVE", False)
AUTOREPLY = _env_bool("MAIL_AUTOREPLY", False)

# ---- the four addresses ------------------------------------------------------------------
MAIL_FROM = (os.environ.get("MAIL_FROM") or ("no-reply@" + DOMAIN)).strip()
MAIL_FROM_NAME = (os.environ.get("MAIL_FROM_NAME") or "Avenor AI").strip()
MAIL_SUPPORT = (os.environ.get("MAIL_SUPPORT") or ("support@" + DOMAIN)).strip()
MAIL_SECURITY = (os.environ.get("MAIL_SECURITY") or ("security@" + DOMAIN)).strip()
MAIL_HELLO = (os.environ.get("MAIL_HELLO") or ("hello@" + DOMAIN)).strip()
# Replies to a no-reply sender must land somewhere a person reads.
MAIL_REPLY_TO = (os.environ.get("MAIL_REPLY_TO") or MAIL_SUPPORT).strip()

# ---- outbound (SMTP) ---------------------------------------------------------------------
SMTP_HOST = (os.environ.get("SMTP_HOST") or "").strip()
SMTP_PORT = _env_int("SMTP_PORT", 587, 1, 65535)
# starttls (587) | ssl (465) | none. "none" is refused unless the operator also sets
# SMTP_INSECURE_OK=true: a password must never cross the wire in clear text by accident.
SMTP_TLS = (os.environ.get("SMTP_TLS") or "starttls").strip().lower()
SMTP_INSECURE_OK = _env_bool("SMTP_INSECURE_OK", False)
SMTP_USER = (os.environ.get("SMTP_USER") or "").strip()
SMTP_PASS = os.environ.get("SMTP_PASS") or ""
SMTP_TIMEOUT = _env_int("SMTP_TIMEOUT", 20, 5, 120)

# ---- inbound (IMAP) ----------------------------------------------------------------------
IMAP_HOST = (os.environ.get("IMAP_HOST") or "").strip()
IMAP_PORT = _env_int("IMAP_PORT", 993, 1, 65535)
IMAP_USER = (os.environ.get("IMAP_USER") or "").strip()
IMAP_PASS = os.environ.get("IMAP_PASS") or ""
IMAP_MAILBOX = (os.environ.get("IMAP_MAILBOX") or "INBOX").strip()
IMAP_TIMEOUT = _env_int("IMAP_TIMEOUT", 30, 5, 180)
MAIL_POLL_S = _env_int("MAIL_POLL_S", 180, 60, 86400)

# ---- limits ------------------------------------------------------------------------------
MAIL_BODY_CHARS = _env_int("MAIL_BODY_CHARS", 6000, 500, 40000)
MAIL_MAX_PER_CYCLE = _env_int("MAIL_MAX_PER_CYCLE", 5, 1, 50)
# Per-sender and global auto-reply caps. Two per sender per day stops a mail loop that gets
# past every header check; the global cap stops a mail-bomb from burning the model quota.
AUTOREPLY_PER_SENDER_DAY = _env_int("MAIL_AUTOREPLY_PER_SENDER_DAY", 2, 0, 20)
AUTOREPLY_PER_DAY = _env_int("MAIL_AUTOREPLY_PER_DAY", 20, 0, 500)
SEND_PER_HOUR = _env_int("MAIL_SEND_PER_HOUR", 30, 1, 500)
# Empty = accept any sender. Set it to a comma list of addresses/domains to restrict intake.
ALLOWED_SENDERS = [s.strip().lower().lstrip("@") for s in
                   (os.environ.get("MAIL_ALLOWED_SENDERS") or "").split(",") if s.strip()]
STATE_KEEP_DAYS = _env_int("MAIL_STATE_KEEP_DAYS", 30, 1, 365)
STATE_FILE = (os.environ.get("MAIL_STATE_FILE") or
              os.path.join(_HERE, "avenor_mail_state.json"))

OWN_ADDRESSES = {a.lower() for a in (MAIL_FROM, MAIL_SUPPORT, MAIL_SECURITY, MAIL_HELLO,
                                     MAIL_REPLY_TO) if a}

# Local parts that belong to a machine, never to a person who wants an answer.
_MACHINE_LOCALPARTS = {
    "no-reply", "noreply", "no_reply", "donotreply", "do-not-reply", "mailer-daemon",
    "postmaster", "bounce", "bounces", "notifications", "notification", "alerts",
    "abuse", "root", "webmaster",
}
# A subject that starts like this is an out-of-office or a bounce, not a question.
_AUTO_SUBJECT_RE = re.compile(
    r"^\s*(auto(matic)?[ -]?reply|auto(matic)?[ -]?response|out of (the )?office|"
    r"abwesenheit|autoreply|undeliverable|delivery (status|failure)|returned mail|"
    r"mail delivery (failed|subsystem)|vacation reply)\b", re.I)
_QUOTE_RE = re.compile(
    r"(^\s*-{2,}\s*(original message|forwarded message)\s*-{2,}\s*$)|"
    r"(^\s*on .{0,200}wrote:\s*$)|(^\s*from:\s.+\n\s*sent:\s)|(^\s*_{10,}\s*$)",
    re.I | re.M)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"[ \t]+")

_LOCK = threading.RLock()
_STATE = None
_LAST_ERROR = ""
_SENT_TOTAL = 0
_REPLIED_TOTAL = 0


# ============================ addresses ============================
def route_for(addr: str) -> str:
    """Which mailbox is this address? 'security' | 'support' | 'hello' | 'other'.

    Used to pick the acknowledgement text and to decide whether a message may be
    auto-answered at all: a security report gets a human, never a model.
    """
    a = (addr or "").strip().lower()
    if not a:
        return "other"
    if a == MAIL_SECURITY.lower():
        return "security"
    if a == MAIL_SUPPORT.lower():
        return "support"
    if a == MAIL_HELLO.lower():
        return "hello"
    # A catch-all/alias on the same domain still needs to behave sanely.
    local = a.split("@", 1)[0]
    if local.startswith("security"):
        return "security"
    if local.startswith("support") or local.startswith("help"):
        return "support"
    if local.startswith("hello") or local.startswith("contact"):
        return "hello"
    return "other"


def addresses() -> dict:
    return {"from": MAIL_FROM, "reply_to": MAIL_REPLY_TO, "support": MAIL_SUPPORT,
            "security": MAIL_SECURITY, "hello": MAIL_HELLO, "domain": DOMAIN}


# ============================ state ============================
def _load_state() -> dict:
    """The small on-disk record: which Message-IDs were handled, and how many replies went
    to whom. It exists so a restart cannot answer the same mail twice."""
    global _STATE
    with _LOCK:
        if _STATE is not None:
            return _STATE
        st = {"seen": {}, "replies": {}, "sent": 0, "replied": 0, "updated": 0}
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f) or {}
            if isinstance(raw, dict):
                st.update({k: raw[k] for k in st if k in raw})
        except FileNotFoundError:
            pass
        except Exception as e:  # noqa: BLE001
            _log.warning("mail: state file unreadable (%s) - starting fresh", str(e)[:100])
        _STATE = st
        return _STATE


def _save_state() -> None:
    global _STATE
    with _LOCK:
        st = _load_state()
        now = int(time.time())
        cutoff = now - STATE_KEEP_DAYS * 86400
        st["seen"] = {k: v for k, v in st["seen"].items() if isinstance(v, int) and v >= cutoff}
        # keep only today's reply timestamps per sender
        day = now - 86400
        st["replies"] = {k: [t for t in v if isinstance(t, int) and t >= day]
                         for k, v in st["replies"].items()}
        st["replies"] = {k: v for k, v in st["replies"].items() if v}
        st["updated"] = now
        tmp = STATE_FILE + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(st, f, ensure_ascii=False)
            os.replace(tmp, STATE_FILE)
        except Exception as e:  # noqa: BLE001
            _log.warning("mail: could not write state (%s)", str(e)[:100])


def flush() -> None:
    """Write the state file now (the bot calls this once per poll cycle)."""
    _save_state()


def already_seen(message_id: str) -> bool:
    if not message_id:
        return False
    return message_id in _load_state()["seen"]


def mark_seen(message_id: str) -> None:
    if not message_id:
        return
    with _LOCK:
        _load_state()["seen"][message_id] = int(time.time())


def autoreply_allowed(sender: str) -> tuple:
    """(ok, reason). Enforces the daily caps and the sender allowlist."""
    s = (sender or "").strip().lower()
    if not AUTOREPLY:
        return False, "MAIL_AUTOREPLY is off"
    if not s:
        return False, "no sender"
    if ALLOWED_SENDERS:
        dom = s.split("@", 1)[-1]
        if s not in ALLOWED_SENDERS and dom not in ALLOWED_SENDERS:
            return False, "sender not in MAIL_ALLOWED_SENDERS"
    st = _load_state()
    day = time.time() - 86400
    mine = [t for t in st["replies"].get(s, []) if t >= day]
    if AUTOREPLY_PER_SENDER_DAY and len(mine) >= AUTOREPLY_PER_SENDER_DAY:
        return False, "per-sender daily cap reached"
    total = sum(len([t for t in v if t >= day]) for v in st["replies"].values())
    if AUTOREPLY_PER_DAY and total >= AUTOREPLY_PER_DAY:
        return False, "global daily cap reached"
    return True, ""


def note_autoreply(sender: str) -> None:
    with _LOCK:
        st = _load_state()
        st["replies"].setdefault((sender or "").lower(), []).append(int(time.time()))
        st["replied"] = int(st.get("replied", 0)) + 1
    _save_state()


def _sends_last_hour() -> int:
    return int(_load_state().get("sent_last_hour_count", 0) or 0)


def _note_send() -> None:
    global _SENT_TOTAL
    with _LOCK:
        st = _load_state()
        st["sent"] = int(st.get("sent", 0)) + 1
        st["sent_hour"] = int(st.get("sent_hour", 0))
        now = int(time.time())
        if now - st["sent_hour"] >= 3600:
            st["sent_hour"] = now
            st["sent_last_hour_count"] = 0
        st["sent_last_hour_count"] = int(st.get("sent_last_hour_count", 0)) + 1
        _SENT_TOTAL += 1
    _save_state()


# ============================ readiness ============================
def send_ready() -> bool:
    if not ENABLED or not SMTP_HOST or not SMTP_USER or not SMTP_PASS:
        return False
    if SMTP_TLS == "none" and not SMTP_INSECURE_OK:
        return False
    return True


def receive_ready() -> bool:
    return bool(ENABLED and RECEIVE and IMAP_HOST and IMAP_USER and IMAP_PASS)


def status() -> dict:
    """One dict for /diag and /mail. Never contains a password."""
    st = _load_state()
    why_send = ""
    if not ENABLED:
        why_send = "MAIL_ENABLED is off"
    elif not SMTP_HOST:
        why_send = "SMTP_HOST is not set"
    elif not SMTP_USER or not SMTP_PASS:
        why_send = "SMTP_USER / SMTP_PASS is not set"
    elif SMTP_TLS == "none" and not SMTP_INSECURE_OK:
        why_send = "SMTP_TLS=none needs SMTP_INSECURE_OK=true"
    why_recv = ""
    if not RECEIVE:
        why_recv = "MAIL_RECEIVE is off"
    elif not IMAP_HOST:
        why_recv = "IMAP_HOST is not set"
    elif not IMAP_USER or not IMAP_PASS:
        why_recv = "IMAP_USER / IMAP_PASS is not set"
    return {
        "enabled": ENABLED,
        "send_ready": send_ready(),
        "receive_ready": receive_ready(),
        "autoreply": AUTOREPLY,
        "addresses": addresses(),
        "smtp": (SMTP_HOST + ":" + str(SMTP_PORT) + "/" + SMTP_TLS) if SMTP_HOST else "",
        "imap": (IMAP_HOST + ":" + str(IMAP_PORT)) if IMAP_HOST else "",
        "poll_s": MAIL_POLL_S,
        "sent": int(st.get("sent", 0) or 0),
        "replied": int(st.get("replied", 0) or 0),
        "seen_tracked": len(st.get("seen") or {}),
        "why_send_off": why_send,
        "why_receive_off": why_recv,
        "last_error": _LAST_ERROR,
        "state_file": STATE_FILE,
    }


def status_line() -> str:
    s = status()
    a = s["addresses"]
    bits = ["📧 Email: "
            + ("on" if s["send_ready"] else "off")
            + (" + reading inbox" if s["receive_ready"] else "")
            + (" (auto-reply ON)" if s["autoreply"] and s["receive_ready"] else "")]
    bits.append("from " + a["from"] + " · reply-to " + a["reply_to"])
    bits.append("sent " + str(s["sent"]) + " · replied " + str(s["replied"]))
    why = s["why_send_off"] or s["why_receive_off"]
    if why:
        bits.append("off: " + why)
    if s["last_error"]:
        bits.append("last error: " + s["last_error"][:120])
    return " · ".join(bits)


# ============================ building a message ============================
_HDR_BAD = re.compile(r"[\r\n\x00]")


def valid_address(addr: str) -> bool:
    """One plain address, no display name, no header injection, no list."""
    a = (addr or "").strip()
    if not a or len(a) > 254 or _HDR_BAD.search(a):
        return False
    if a.count("@") != 1 or " " in a or "," in a or ";" in a:
        return False
    local, _, dom = a.partition("@")
    if not local or "." not in dom or dom.startswith(".") or dom.endswith("."):
        return False
    return bool(re.fullmatch(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", a))


def _clean_subject(subject: str, limit: int = 180) -> str:
    s = _HDR_BAD.sub(" ", str(subject or "")).strip()
    s = _WS_RE.sub(" ", s)
    return s[:limit] or "(no subject)"


def _clean_body(body: str, limit: int = 20000) -> str:
    b = str(body or "").replace("\r\n", "\n").replace("\r", "\n")
    return b[:limit]


def build_message(to: str, subject: str, body: str, *, from_addr: str = None,
                  from_name: str = None, reply_to: str = None, in_reply_to: str = "",
                  references: str = "", auto_replied: bool = False) -> EmailMessage:
    """A plain-text EmailMessage. Raises ValueError on a bad recipient.

    Plain text on purpose: an HTML part would be a second place for a model's output to be
    rendered as markup, and nothing here needs styling.
    """
    to = (to or "").strip()
    if not valid_address(to):
        raise ValueError("not a valid email address: " + to[:80])
    msg = EmailMessage()
    f_addr = (from_addr or MAIL_FROM).strip()
    f_name = (from_name if from_name is not None else MAIL_FROM_NAME).strip()
    msg["From"] = email.utils.formataddr((f_name, f_addr)) if f_name else f_addr
    msg["To"] = to
    msg["Subject"] = _clean_subject(subject)
    rt = (reply_to if reply_to is not None else MAIL_REPLY_TO).strip()
    if rt and valid_address(rt) and rt.lower() != f_addr.lower():
        msg["Reply-To"] = rt
    msg["Date"] = email.utils.formatdate(localtime=True)
    msg["Message-ID"] = email.utils.make_msgid(domain=DOMAIN)
    if in_reply_to and not _HDR_BAD.search(in_reply_to):
        msg["In-Reply-To"] = in_reply_to.strip()[:400]
        refs = (references or in_reply_to).strip()
        msg["References"] = " ".join(refs.split())[:1200]
    if auto_replied:
        # RFC 3834: tells every other autoresponder (and us) not to answer this one.
        msg["Auto-Submitted"] = "auto-replied"
    msg.set_content(_clean_body(body))
    return msg


# ============================ sending ============================
def _smtp_connect():
    """A logged-in SMTP connection. Raises on failure; the caller turns that into text."""
    ctx = ssl.create_default_context()
    if SMTP_TLS == "ssl":
        srv = smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=SMTP_TIMEOUT, context=ctx)
    else:
        srv = smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=SMTP_TIMEOUT)
        srv.ehlo()
        if SMTP_TLS == "starttls":
            srv.starttls(context=ctx)
            srv.ehlo()
        elif not SMTP_INSECURE_OK:
            srv.close()
            raise RuntimeError("SMTP_TLS=none without SMTP_INSECURE_OK=true")
    if SMTP_USER:
        srv.login(SMTP_USER, SMTP_PASS)
    return srv


def _send_sync(msg: EmailMessage) -> None:
    srv = _smtp_connect()
    try:
        srv.send_message(msg)
    finally:
        try:
            srv.quit()
        except Exception:  # noqa: BLE001
            pass


async def send(to: str, subject: str, body: str, **kw) -> tuple:
    """Send one mail. -> (ok, error_text). Never raises, never blocks the event loop."""
    global _LAST_ERROR
    if not send_ready():
        return False, "email sending is off (" + (status()["why_send_off"] or "not configured") + ")"
    if SEND_PER_HOUR and _sends_last_hour() >= SEND_PER_HOUR:
        return False, "hourly send cap reached (" + str(SEND_PER_HOUR) + ")"
    try:
        msg = build_message(to, subject, body, **kw)
    except ValueError as e:
        return False, str(e)
    try:
        await asyncio.to_thread(_send_sync, msg)
    except smtplib.SMTPAuthenticationError:
        _LAST_ERROR = "SMTP login refused - check SMTP_USER/SMTP_PASS"
        _log.error("mail: %s", _LAST_ERROR)
        return False, _LAST_ERROR
    except Exception as e:  # noqa: BLE001
        _LAST_ERROR = type(e).__name__ + ": " + str(e)[:160]
        _log.warning("mail: send failed (%s)", _LAST_ERROR)
        return False, _LAST_ERROR
    _note_send()
    _LAST_ERROR = ""
    _log.info("mail: sent to %s (%d chars)", to, len(body or ""))
    return True, ""


# ============================ reading ============================
def _decode_part(part) -> str:
    try:
        raw = part.get_payload(decode=True) or b""
    except Exception:  # noqa: BLE001
        return ""
    charset = part.get_content_charset() or "utf-8"
    try:
        return raw.decode(charset, "replace")
    except (LookupError, UnicodeDecodeError):
        return raw.decode("utf-8", "replace")


def _html_to_text(s: str) -> str:
    t = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", s or "")
    t = re.sub(r"(?i)<br\s*/?>|</p>|</div>", "\n", t)
    t = _TAG_RE.sub(" ", t)
    return html.unescape(t)


def strip_quoted(text: str) -> str:
    """Drop the quoted history so the model sees the NEW message, not the whole thread."""
    t = (text or "").replace("\r\n", "\n")
    m = _QUOTE_RE.search(t)
    if m and m.start() > 0:
        t = t[:m.start()]
    lines = [ln for ln in t.split("\n") if not ln.lstrip().startswith(">")]
    return "\n".join(lines).strip()


def is_automated(headers: dict, from_addr: str, own: set = None) -> tuple:
    """(True, why) for anything that must never receive an auto-reply.

    Every branch here is a loop or an abuse that was actually seen in the wild: an
    out-of-office replying to our reply forever, a mailing list fanning one answer out to a
    thousand people, a bounce addressed to the envelope sender.
    """
    own = own if own is not None else OWN_ADDRESSES
    h = {str(k).lower(): (v or "") for k, v in (headers or {}).items()}
    f = (from_addr or "").strip().lower()
    if not f:
        return True, "no sender address"
    if f in own:
        return True, "sender is one of our own addresses"
    local = f.split("@", 1)[0]
    if local in _MACHINE_LOCALPARTS:
        return True, "machine sender (" + local + ")"
    sub = h.get("auto-submitted", "").strip().lower()
    if sub and sub != "no":
        return True, "Auto-Submitted: " + sub[:40]
    prec = h.get("precedence", "").strip().lower()
    if prec in ("bulk", "junk", "list", "auto_reply", "auto-reply"):
        return True, "Precedence: " + prec
    if h.get("list-id") or h.get("list-unsubscribe"):
        return True, "mailing list"
    if h.get("x-autoreply") or h.get("x-autorespond") or h.get("x-autoresponder"):
        return True, "X-Autoreply header"
    if h.get("return-path") and h.get("return-path", "").strip("<>").lower() == "":
        return True, "empty Return-Path"
    if _AUTO_SUBJECT_RE.match(h.get("subject", "")):
        return True, "auto-reply subject"
    if "mailer-daemon" in h.get("from", "").lower():
        return True, "mailer-daemon"
    return False, ""


def parse_incoming(raw: bytes, own: set = None) -> dict:
    """One raw RFC-822 message -> the small dict the bot needs. Never raises."""
    out = {"from_addr": "", "from_name": "", "to_addr": "", "subject": "", "text": "",
           "message_id": "", "references": "", "date": "", "auto": True, "auto_why": "unparsed",
           "mailbox": "other", "chars": 0}
    try:
        msg = email.message_from_bytes(raw or b"", policy=email.policy.default)
    except Exception as e:  # noqa: BLE001
        out["auto_why"] = "unparsable: " + str(e)[:60]
        return out
    hdrs = {k: str(v) for k, v in msg.items()}
    name, addr = email.utils.parseaddr(hdrs.get("From", ""))
    out["from_name"] = (name or "")[:80]
    out["from_addr"] = (addr or "").strip().lower()
    out["to_addr"] = (email.utils.parseaddr(hdrs.get("To", ""))[1] or "").strip().lower()
    out["subject"] = _clean_subject(hdrs.get("Subject", ""))
    out["message_id"] = (hdrs.get("Message-ID", "") or "").strip()[:400]
    out["references"] = (hdrs.get("References", "") or "").strip()[:1200]
    out["date"] = hdrs.get("Date", "")[:80]
    out["mailbox"] = route_for(out["to_addr"])

    plain, html_body = "", ""
    try:
        if msg.is_multipart():
            for part in msg.walk():
                if part.is_multipart() or part.get_content_disposition() == "attachment":
                    continue            # attachments are never opened, never stored
                ctype = (part.get_content_type() or "").lower()
                if ctype == "text/plain" and not plain:
                    plain = _decode_part(part)
                elif ctype == "text/html" and not html_body:
                    html_body = _decode_part(part)
        else:
            if (msg.get_content_type() or "").lower() == "text/html":
                html_body = _decode_part(msg)
            else:
                plain = _decode_part(msg)
    except Exception as e:  # noqa: BLE001
        _log.debug("mail: body walk failed (%s)", str(e)[:80])

    text = plain.strip() or _html_to_text(html_body)
    text = strip_quoted(text)
    text = _WS_RE.sub(" ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    out["text"] = text[:MAIL_BODY_CHARS]
    out["chars"] = len(out["text"])

    auto, why = is_automated(hdrs, out["from_addr"], own)
    out["auto"], out["auto_why"] = auto, why
    return out


def _imap_connect():
    ctx = ssl.create_default_context()
    srv = imaplib.IMAP4_SSL(IMAP_HOST, IMAP_PORT, timeout=IMAP_TIMEOUT, ssl_context=ctx)
    srv.login(IMAP_USER, IMAP_PASS)
    return srv


def _fetch_unseen_sync(limit: int) -> list:
    """[raw bytes] for up to `limit` unseen messages. BODY.PEEK so nothing is marked read
    until the bot has actually handled it."""
    srv = _imap_connect()
    out = []
    try:
        typ, _ = srv.select(IMAP_MAILBOX, readonly=False)
        if typ != "OK":
            raise RuntimeError("cannot select " + IMAP_MAILBOX)
        typ, data = srv.search(None, "UNSEEN")
        if typ != "OK" or not data or not data[0]:
            return []
        nums = data[0].split()[-limit:]
        for num in nums:
            typ, msg_data = srv.fetch(num, "(BODY.PEEK[])")
            if typ != "OK":
                continue
            for part in msg_data or []:
                if isinstance(part, tuple) and len(part) > 1 and isinstance(part[1], bytes):
                    out.append(part[1])
                    break
    finally:
        try:
            srv.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            srv.logout()
        except Exception:  # noqa: BLE001
            pass
    return out


async def fetch_unseen(limit: int = None) -> list:
    """Read up to `limit` unseen messages without blocking the event loop."""
    if not receive_ready():
        return []
    limit = max(1, min(50, int(limit or MAIL_MAX_PER_CYCLE)))
    try:
        return await asyncio.to_thread(_fetch_unseen_sync, limit)
    except imaplib.IMAP4.error as e:
        global _LAST_ERROR
        _LAST_ERROR = "IMAP refused: " + str(e)[:140]
        _log.warning("mail: %s", _LAST_ERROR)
        return []
    except Exception as e:  # noqa: BLE001
        _LAST_ERROR = type(e).__name__ + ": " + str(e)[:140]
        _log.warning("mail: inbox read failed (%s)", _LAST_ERROR)
        return []


def ack_text(mailbox: str, subject: str = "") -> str:
    """The fallback acknowledgement: what a person gets when no model reply is sent.

    Written per mailbox, because "thanks, we got it" is the wrong answer to a security
    report and the right answer to a hello.
    """
    a = addresses()
    if mailbox == "security":
        return ("Thanks - this reached the security mailbox.\n\n"
                "A vulnerability report is read by a person, not answered automatically. "
                "Nothing you sent has been published or shared. If you need a faster reply, "
                "or the issue is already being exploited, write again with URGENT in the "
                "subject line.\n\n"
                "Please do not test against other people's accounts or data while you wait.\n\n"
                "-- \nAvenor AI · security mailbox · " + a["security"])
    if mailbox == "support":
        return ("Thanks for writing in.\n\n"
                "Your message is with the person who runs Avenor. If it is a data request "
                "(a copy, a correction, a deletion), it is handled under the privacy policy "
                "at privacy-policy.md - acknowledged within 7 days, answered within 30.\n\n"
                "For anything about a Telegram or Discord chat, include the chat name and "
                "roughly when it happened.\n\n"
                "-- \nAvenor AI · support · " + a["support"])
    return ("Thanks for the message - it reached the Avenor inbox.\n\n"
            "A person reads this. For a data request use " + a["support"] + ", and for a "
            "security report use " + a["security"] + " so it is not missed.\n\n"
            "-- \nAvenor AI · " + a["hello"])


def reply_subject(subject: str) -> str:
    s = _clean_subject(subject, 160)
    return s if re.match(r"(?i)^\s*re\s*:", s) else "Re: " + s


async def send_ack(msg: dict, reason: str = "") -> tuple:
    """Send the canned acknowledgement for one parsed message, honouring every cap."""
    ok, why = autoreply_allowed(msg.get("from_addr", ""))
    if not ok:
        _log.info("mail: no acknowledgement to %s (%s)", msg.get("from_addr", "?"), why)
        return False, why
    body = ack_text(msg.get("mailbox", "other"))
    sent, err = await send(msg.get("from_addr", ""), reply_subject(msg.get("subject", "")),
                           body, in_reply_to=msg.get("message_id", ""),
                           references=msg.get("references", ""), auto_replied=True)
    if sent:
        note_autoreply(msg.get("from_addr", ""))
    return sent, err
