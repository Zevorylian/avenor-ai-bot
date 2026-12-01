#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Deepak Danodia (https://github.com/bydenvik)
"""Avenor channel routing: Lab is the source, Feed is the noticeboard, Club is the room.

The three chats have one job each, and mixing them up is the whole bug this file prevents:

    Avenor Lab   (channel)  the owner's own uploads: an Android app, a PC app, a build.
                            The bot posts almost nothing here and never answers here.
    Avenor Feed  (channel)  information and updates. One notice per Lab upload, written
                            from what was actually uploaded.
    Avenor Club  (group)    a normal chat room. People talk, the bot talks, a join
                            welcome lands here and nowhere else.

Two facts about the Telegram Bot API decide the design:

  * A bot CANNOT see channel subscribers joining - there is no per-subscriber join event
    for channels - so a per-join message in a channel is impossible, not unimplemented.
  * A bot DOES receive `channel_post`, which is what makes Lab -> Feed possible at all.

The uploads are files, not store listings. Nothing here guesses a Play Store link: the
file lives in the Lab post, and the Feed notice points back at it with a Download button,
so there is exactly one copy of the binary and it can never go stale.

This module is pure: config, text, parsing. No network, no telegram objects, no import
from bot.py - so it is unit-testable on its own. bot.py owns the model call and the sends.
"""

from __future__ import annotations

import os
import re
import urllib.parse

__all__ = [
    "LAB", "FEED", "CLUB",
    "REDISTRIBUTE_ON", "POST_CLUB", "NUDGE_ON", "NUDGE_EVERY", "NUDGE_JITTER",
    "NUDGE_TTL", "NUDGE_FIRST", "NUDGE_MIN_GAP", "next_interval", "next_wait",
    "stable_rand",
    "JOIN_NUDGE_ON", "JOIN_NUDGE_COOLDOWN", "JOIN_TTL", "is_join_transition", "MAX_CHARS",
    "norm_handle", "chat_url", "is_lab", "is_feed", "is_club",
    "extract_links", "pick_primary_link", "auto_button_label", "lab_post_url",
    "file_facts", "file_line", "download_button",
    "nudge_text", "nudge_buttons", "feed_prompt", "club_prompt",
    "parse_rewrite", "clean_rewrite", "one_line", "details",
    "is_boilerplate", "strip_boilerplate", "quality_problem",
]


def _env(name: str, default: str) -> str:
    return (os.environ.get(name, default) or default).strip()


def _flag(name: str, default: bool) -> bool:
    v = (os.environ.get(name, "") or "").strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    return default


LAB = _env("LAB_CHANNEL", "AvenorLab")
FEED = _env("FEED_CHANNEL", "AvenorFeed")
CLUB = _env("CLUB_CHAT", "AvenorClub")

REDISTRIBUTE_ON = _flag("CHANNEL_REDISTRIBUTE_ON", True)
# Feed is the noticeboard. Club is a conversation, and an announcement dropped into a
# group interrupts it, so the copy is off unless someone asks for it.
POST_CLUB = _flag("CHANNEL_POST_CLUB", False)

# Lab gets one small self-deleting nudge and nothing else. The owner asked for a gap of
# 48-56 hours, so the base is 52h with a symmetric +/-4h jitter - inside his window, and not
# clockwork, which is what makes a channel feel automated.
NUDGE_ON = _flag("CHANNEL_NUDGE_ON", True)
NUDGE_EVERY = max(600.0, float(_env("CHANNEL_NUDGE_EVERY", "187200") or "187200"))
NUDGE_JITTER = max(0.0, float(_env("CHANNEL_NUDGE_JITTER", "14400") or "14400"))
NUDGE_TTL = max(60.0, float(_env("CHANNEL_NUDGE_TTL", "600") or "600"))
# How long after a start the FIRST nudge goes out. It used to be three minutes, which meant
# a deploy looked broken for three minutes and the owner had no way to tell.
NUDGE_FIRST = max(5.0, float(_env("CHANNEL_NUDGE_FIRST", "20") or "20"))
# A hard floor between ANY two nudges in the same channel, kept on disk. Without it the
# nudge was triggered by process start, so every restart (a redeploy, or a free-plan
# spin-down waking up) posted another one - which is why it kept appearing with nobody
# joining. Six hours never blocks the 48-56h schedule, but it makes a restart storm
# structurally unable to repost.
NUDGE_MIN_GAP = max(600.0, float(_env("CHANNEL_NUDGE_MIN_GAP", "21600") or "21600"))

# A person joining the channel gets the same nudge, immediately, then it deletes itself.
# This IS available for channels: `new_chat_members` never fires there, but the
# `chat_member` update (ChatMemberUpdated) does, as long as the bot is an administrator and
# `chat_member` is in allowed_updates. The cooldown is what stops a join wave turning the
# channel into a bot feed.
JOIN_NUDGE_ON = _flag("CHANNEL_JOIN_NUDGE", True)
JOIN_NUDGE_COOLDOWN = max(0.0, float(_env("CHANNEL_JOIN_COOLDOWN", "600") or "600"))
# The owner asked for 5 minutes on the join message, and 10 on the scheduled one. They are
# separate on purpose: a join message is seen by one person's arrival, the scheduled one is
# the channel's own housekeeping.
JOIN_TTL = max(60.0, float(_env("CHANNEL_JOIN_TTL", "300") or "300"))

MAX_CHARS = max(200, min(3000, int(_env("CHANNEL_MAX_CHARS", "900") or "900")))


# --------------------------------------------------------------------------- identity
def norm_handle(value) -> str:
    """`@AvenorLab`, `https://t.me/AvenorLab`, `avenorlab` -> `avenorlab`. Pure."""
    v = str(value or "").strip().lower()
    v = re.sub(r"^https?://", "", v)
    v = re.sub(r"^(?:www\.)?t(?:elegram)?\.me/", "", v)
    v = v.lstrip("@/").strip("/")
    return v.split("?")[0].split("/")[0]


def chat_url(value) -> str:
    """The public https link for a configured chat, or '' when it is a numeric id."""
    h = norm_handle(value)
    if not h or h.isdigit() or re.fullmatch(r"-?\d+", str(value or "").strip()):
        return ""
    return "https://t.me/" + h


def lab_post_url(message_id) -> str:
    """The permalink of one Lab post - the single place the uploaded file lives."""
    base = chat_url(LAB)
    if not base or message_id is None:
        return ""
    return base + "/" + str(int(message_id))


def _matches(chat, target) -> bool:
    """Does this telegram Chat belong to the configured chat? Tolerant of id or username."""
    if chat is None or not target:
        return False
    raw = str(target).strip()
    if re.fullmatch(r"-?\d+", raw):
        return str(getattr(chat, "id", "")) == raw
    want = norm_handle(raw)
    if not want:
        return False
    have_user = norm_handle(getattr(chat, "username", "") or "")
    if have_user and have_user == want:
        return True
    title = re.sub(r"[^a-z0-9]", "", (getattr(chat, "title", "") or "").lower())
    return bool(title) and title == want


def is_lab(chat) -> bool:
    return _matches(chat, LAB)


def is_feed(chat) -> bool:
    return _matches(chat, FEED)


def is_club(chat) -> bool:
    return _matches(chat, CLUB)


# --------------------------------------------------------------------------- links
_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+", re.I)
_SKIP_HOSTS = ("t.me", "telegram.me", "telegram.dog")


def extract_links(text: str, extra=()) -> list[str]:
    """Every usable URL in the post: entity links first, then plain text. Deduped, in order."""
    out: list[str] = []
    for u in list(extra or []) + _URL_RE.findall(text or ""):
        u = (u or "").strip().rstrip(".,;:!?)")
        if not u.lower().startswith(("http://", "https://")):
            continue
        if u not in out:
            out.append(u)
    return out


def pick_primary_link(links) -> str:
    """The one link worth a button, if the post carries any. Pure and total.

    Deliberately has no app-store preference: these uploads are files in Lab, not store
    listings, so a store host would only ever be a coincidence.
    """
    links = [u for u in (links or []) if u]
    if not links:
        return ""
    for u in links:
        host = (urllib.parse.urlparse(u).hostname or "").lower()
        if host and host not in _SKIP_HOSTS:
            return u
    return ""


_LABELS = (
    ("github.com", "💻 GitHub"),
    ("youtube.com", "▶️ Video"),
    ("youtu.be", "▶️ Video"),
    ("instagram.com", "📸 Instagram"),
    ("x.com", "🐦 Post"),
    ("twitter.com", "🐦 Post"),
    ("t.me", "Telegram"),
)


def auto_button_label(url: str) -> str:
    """A button label that says what the link actually opens. Pure."""
    host = (urllib.parse.urlparse(url or "").hostname or "").lower()
    for needle, label in _LABELS:
        if host == needle or host.endswith("." + needle):
            return label
    if host:
        base = host[4:] if host.startswith("www.") else host
        return "🔗 " + base[:24]
    return "🔗 Link kholo"


# --------------------------------------------------------------------------- uploads
_APP_KINDS = {
    "apk": "Android app",
    "aab": "Android app bundle",
    "xapk": "Android app",
    "ipa": "iOS app",
    "exe": "Windows app",
    "msi": "Windows installer",
    "dmg": "macOS app",
    "pkg": "macOS installer",
    "deb": "Linux package",
    "rpm": "Linux package",
    "appimage": "Linux app",
    "zip": "Archive",
    "rar": "Archive",
    "7z": "Archive",
}


def file_facts(document) -> dict:
    """What was actually uploaded. Reads attributes only, so it needs no telegram import."""
    if document is None:
        return {}
    name = (getattr(document, "file_name", "") or "").strip()
    try:
        size = int(getattr(document, "file_size", 0) or 0)
    except (TypeError, ValueError):
        size = 0
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    return {
        "name": name or "file",
        "size_mb": round(size / (1024.0 * 1024.0), 1) if size else 0.0,
        "ext": ext,
        "kind": _APP_KINDS.get(ext, "File"),
    }


def file_line(facts) -> str:
    """`Android app · 24.5 MB` - the one line a reader needs before downloading."""
    if not facts:
        return ""
    bits = [facts.get("kind") or "File"]
    if facts.get("size_mb"):
        bits.append("%s MB" % facts["size_mb"])
    return " · ".join(bits)


def download_button(message_id, label: str = "📥 Download"):
    """(label, url) for the Lab post that holds the file, or None when there is no link."""
    url = lab_post_url(message_id)
    if not url:
        return None
    return (label, url)


# --------------------------------------------------------------------------- nudge
def nudge_text() -> str:
    """The one small post Lab gets. It says what each place is for and stops.

    No "join karo", no pitch, no exclamation marks: a person who wanted to be sold to
    would be reading a landing page, not a release channel. This is the version a person
    who ships software would actually write.
    """
    return ("Har build aur release sabse pehle yahin aata hai.\n"
            "Sawaal aur feedback Club me, sirf release updates Feed me.")


_MEMBER_STATES = ("member", "administrator", "creator", "restricted")


def is_join_transition(old_status, new_status) -> bool:
    """Did this ChatMemberUpdated mean "somebody just joined"? Pure and total.

    A channel reports a subscriber as `member`; a group can report `restricted` too. Leaving
    and rejoining must count, because the person is seeing the channel for the first time
    again.
    """
    old = str(old_status or "").lower()
    new = str(new_status or "").lower()
    return old in ("left", "kicked") and new in _MEMBER_STATES


def stable_rand(seed) -> float:
    """A repeatable 0..1 number from a seed, so one schedule cycle keeps one gap.

    Using random.random() every wake-up would let the gap drift each time the loop
    re-checked; seeding it from the last post time keeps a cycle's jitter fixed.
    """
    try:
        n = int(float(seed))
    except (TypeError, ValueError):
        n = 0
    return (abs(n) % 997) / 997.0


def next_wait(last, now, rand: float, first) -> float:
    """Seconds until the next SCHEDULED nudge. Pure.

    Derived from the last post time, not from process start: a restart in between must not
    reset the schedule, which is exactly how a nudge ended up being posted again minutes
    after every wake-up.
    """
    if not last:
        return max(0.0, float(first))
    return max(0.0, (float(last) + next_interval(rand)) - float(now))


def next_interval(rand: float) -> float:
    """Seconds until the next nudge: NUDGE_EVERY +/- NUDGE_JITTER. Pure, so it can be tested.

    `rand` is a 0..1 number from the caller; 0 gives the shortest gap, 1 the longest.
    """
    r = min(1.0, max(0.0, float(rand)))
    return max(60.0, NUDGE_EVERY + (r * 2.0 - 1.0) * NUDGE_JITTER)


def nudge_buttons() -> list:
    """[(label, url)] - Club and Feed, two short labels for one row of two half buttons."""
    out = []
    if chat_url(CLUB):
        out.append(("Club", chat_url(CLUB)))
    if chat_url(FEED):
        out.append(("Feed", chat_url(FEED)))
    return out


# --------------------------------------------------------------------------- rewrite
_HEADER_RE = re.compile(r"^\s*(?:#{1,6}\s*|===\s*|\*\*)", re.M)
_TAG_RE = re.compile(r"\[\/?(?:file|book|search|react|remember|quote|skip|image|remind|"
                     r"calc|convert|date|time|voice)\b[^\]]*\]", re.I)


# Release-template noise. A Lab post often carries a version table, a "Platform:" row, a
# credit line and a "NEW RELEASE" banner. Those are decoration, not information, and a model
# told to "use only the source" faithfully copies them - which is how a Feed notice ended up
# reading like a form instead of a release note.
_BOILERPLATE_RES = (
    re.compile(r"^\s*platform\s*:", re.I),
    re.compile(r"^\s*\[?\s*credit\b", re.I),
    re.compile(r"^\s*new\s*release\s*$", re.I),
    re.compile(r"^\s*(?:version|ver)\s*:", re.I),
    re.compile(r"^\s*[\w .]{0,24}[·•]\s*v?\d[\w.]*\s*[·•]\s*\d+\s*$", re.I),
    re.compile(r"^[\s\"'\u201c\u201d\u00b7\u2022\-\u2014_]+$"),
)

_HYPE_RE = re.compile(
    r"\b(?:powerful|amazing|awesome|must[- ]have|best[- ]in[- ]class|revolutionary|"
    r"cutting[- ]edge|seamless|game[- ]changer|ultimate|unleash\w*)\b", re.I)


def _norm_line(line: str) -> str:
    """Strip the decorative quotes Telegram posts are full of before matching."""
    return (line or "").strip().strip("\"'\u201c\u201d\u00ab\u00bb").strip()


def is_boilerplate(line: str) -> bool:
    """A release-template line that carries no information. Pure."""
    raw = (line or "").strip()
    if not raw:
        return False                 # a blank line is structure, not decoration
    t = _norm_line(raw)
    if not t:
        return True                  # the line was nothing but quotes/punctuation
    return any(r.search(t) for r in _BOILERPLATE_RES)


def strip_boilerplate(text: str) -> str:
    """Drop the template rows from a source post before anything is written from it."""
    keep = []
    for line in (text or "").splitlines():
        if is_boilerplate(line):
            continue
        keep.append(line.rstrip())
    while keep and not keep[-1].strip():
        keep.pop()
    while keep and not keep[0].strip():
        keep.pop(0)
    return "\n".join(keep).strip()


_WORD_RE = re.compile(r"[A-Za-z\u0900-\u097F][A-Za-z0-9\u0900-\u097F._+-]{4,}")
_STOP = {
    "about", "after", "again", "their", "there", "these", "those", "which", "while",
    "where", "would", "could", "should", "every", "other", "under", "still", "being",
    "version", "android", "windows", "download", "release", "update", "available",
}


def distinctive_words(text: str) -> set:
    """The words that carry a concrete fact. Pure.

    Used to tell a rewrite that says something from one that says nothing: a notice that
    reuses none of the source's real words is generic, however well formed it looks.
    """
    return {w.lower() for w in _WORD_RE.findall(text or "") if w.lower() not in _STOP}


def quality_problem(text: str, source: str = "") -> str:
    """Why this rewritten post is not good enough to publish. '' means it is fine.

    A gate, not an opinion: the owner's complaint was that Feed notices read generic, and a
    generic notice is worse than the plain caption it replaced.
    """
    t = (text or "").strip()
    if len(t) < 60:
        return "too short to be a release note"
    if any(is_boilerplate(line) for line in t.splitlines()):
        return "template leftovers"
    if _HYPE_RE.search(t):
        return "hype words instead of facts"
    if t.count("\n") == 0 and len(t) > 320:
        return "one long unbroken line"
    if source:
        want = distinctive_words(source)
        if len(want) >= 4 and len(want & distinctive_words(t)) < 2:
            # Well formed, but it carries none of the source's facts - the definition of
            # a generic post, and the reason the owner saw one twice.
            return "reuses none of the source's concrete facts"
    return ""


def clean_rewrite(text: str) -> str:
    """Make model output safe to post: no headings, no action tags, no wall of newlines."""
    t = _TAG_RE.sub("", text or "")
    t = _HEADER_RE.sub("", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t.strip()


def parse_rewrite(raw: str) -> tuple:
    """Split the model's two-block answer into (feed_text, club_text).

    Returns ('', '') when the shape is not there - the caller then posts the source text
    unchanged rather than half a rewrite.
    """
    t = (raw or "").strip()
    if not t:
        return "", ""
    m = re.search(r"(?is)\bFEED\s*:\s*(.*?)\s*\bCLUB\s*:\s*(.*)$", t)
    if not m:
        return "", ""
    feed, club = clean_rewrite(m.group(1)), clean_rewrite(m.group(2))
    if not feed or not club:
        return "", ""
    return feed[:MAX_CHARS], club[:MAX_CHARS]


_REWRITE_RULES = (
    "Rules for both versions: write in Hinglish in Roman letters unless the source is "
    "clearly English, then use English. No headings, no bullet lists, no markdown, no "
    "hashtags, no emoji unless the source already had one. Never invent a feature, a "
    "version, a price, a rating or a company that is not in the material. Never guess what "
    "the app does beyond what the source or the file facts say. Keep it under {max_chars} "
    "characters. Do not add a link - the system attaches the button. Do not write the word "
    "FEED or CLUB inside a version."
)


def _prompt(source: str, context: str, link: str, facts) -> str:
    parts = [
        "Rewrite one Telegram post for two different chats. Reply in exactly this shape "
        "and nothing else:\nFEED:\n<the channel version>\nCLUB:\n<the group version>\n",
        "FEED is a broadcast channel of information and updates. Line one is the name and "
        "version, then one clause saying what it is. Then two or three lines: what it "
        "actually does, and who it is for. Use only what the source or the file facts "
        "establish - never pad.",
        "Never write, in either version: a version table, a 'Platform:' row, a credit line, "
        "a 'NEW RELEASE' banner, a line of only punctuation or quotes, or hype adjectives "
        "(powerful, amazing, must-have, seamless, ultimate, revolutionary). Those are not "
        "information and a reader skips them.",
        "If the source does not say what the app does, write what is certain and stop. A "
        "short true post beats a long vague one.",
        "CLUB is a discussion group: two or three lines, conversational, and end with one "
        "real question a member could answer in a sentence.",
        _REWRITE_RULES.format(max_chars=MAX_CHARS),
    ]
    if facts:
        parts.append("WHAT WAS UPLOADED (certain, use it): " + facts.get("name", "file") +
                     " - " + file_line(facts))
    body = strip_boilerplate(source) or (source or "").strip()
    parts.append("SOURCE POST:\n" + (body or "(no text - only a file)")[:2000])
    if link:
        parts.append("LINK IN THE POST: " + link)
    if context:
        parts.append("WHAT THE LINK ACTUALLY SAYS (use only these facts):\n"
                     + context.strip()[:1500])
    return "\n\n".join(parts)


def feed_prompt(source: str, context: str = "", link: str = "", facts=None) -> str:
    return _prompt(source, context, link, facts)


def club_prompt(source: str, context: str = "", link: str = "", facts=None) -> str:
    """Kept separate so a caller can ask for one version only."""
    return _prompt(source, context, link, facts)


REWRITE_SYS = (
    "You rewrite one upload announcement into two short Telegram posts. You are precise "
    "and plain: you never add a fact that is not in the material you were given, you never "
    "invent what a file does, and you never write a heading. If the material is too thin "
    "to describe, you say only what is certain."
)


# --------------------------------------------------------------------------- self description
def one_line() -> str:
    """One line for the live context, so the bot can answer questions about our chats."""
    return ("Our chats: Club group " + (chat_url(CLUB) or CLUB) +
            " is a normal chat room where members and you both talk, and a join welcome "
            "is sent only there. Lab channel " + (chat_url(LAB) or LAB) +
            " is where the owner uploads his own apps and builds. Feed channel " +
            (chat_url(FEED) or FEED) + " carries the information and updates about those "
            "uploads. A channel is never answered as chat.")


def details() -> list:
    """The three chats as (role, kind, link, what happens there) for /channels."""
    return [
        ("Club", "group", chat_url(CLUB) or CLUB,
         "normal chat room; join welcome, polls, answers"),
        ("Lab", "channel", chat_url(LAB) or LAB,
         "the owner's app uploads; no bot chat, one self-deleting nudge"),
        ("Feed", "channel", chat_url(FEED) or FEED,
         "one notice per Lab upload, with a download button"),
    ]
