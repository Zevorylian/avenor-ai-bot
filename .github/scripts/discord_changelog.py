#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Deepak Danodia (https://github.com/Zevorylian)
"""Post ONE changelog message to the Discord #changelog webhook.

Called by .github/workflows/changelog.yml. Stdlib only, so the job needs no install step.

WHAT IT POSTS
  push to main        one message per push, up to 8 commit subjects, +N more
  release published   one message per release, with the release notes

WHAT IT DOES NOT POST (and why)
  push to any other branch   every dev branch would post; main is what users run
  docs-only push             "typo in README" is not a changelog entry
  pull_request / merge       the push that follows already says it; two messages per change
  issues, comments, stars, forks, watches, wiki, projects, packages, members, deployments,
  workflow runs, statuses, branch/tag creation
                             none of these changed anything a user can feel

    python3 .github/scripts/discord_changelog.py --dry-run    # print the payload, post nothing
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request

MAX_COMMITS = 8
SUBJECT_CHARS = 92
DESC_CHARS = 3800
# A commit that only touches these is documentation, not a change a user can feel.
DOC_SUFFIXES = (".md", ".txt", ".rst")
DOC_NAMES = {"license", "licence", "copying", "changelog"}
GREEN = 0x2ECC71
PURPLE = 0x9B59B6


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def _subject(message: str) -> str:
    """First line of a commit message, trimmed. Never empty."""
    first = (message or "").strip().splitlines()[0] if (message or "").strip() else ""
    first = " ".join(first.split())
    if len(first) > SUBJECT_CHARS:
        first = first[:SUBJECT_CHARS - 1].rstrip() + "…"
    return first or "(no message)"


def _notes(body: str) -> str:
    """Release notes with their line structure kept (a changelog reads as a list)."""
    t = (body or "").replace("\r\n", "\n").replace("\r", "\n")
    t = "\n".join(line.rstrip() for line in t.splitlines())
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    return t[:DESC_CHARS]


def is_docs_only(files) -> bool:
    """True when every changed path is documentation. Pure."""
    files = [f for f in (files or []) if f]
    if not files:
        return False                       # no file list at all: do not assume it was docs
    for f in files:
        low = f.lower()
        base = low.rsplit("/", 1)[-1]
        if low.startswith("docs/"):
            continue
        if low.endswith(DOC_SUFFIXES) or base in DOC_NAMES:
            continue
        return False
    return True


def _changed_files(commits) -> list:
    out = []
    for c in commits or []:
        for key in ("added", "removed", "modified"):
            out.extend(c.get(key) or [])
    return out


def build_push(payload: dict, repo: str) -> dict | None:
    """The embed for a push event, or None when this push should not be posted."""
    # The workflow already filters to main, but a branch filter is one edit away from being
    # widened by accident. The rule lives here too.
    want = "refs/heads/" + _env("CHANGELOG_BRANCH", "main")
    if (payload.get("ref") or want) != want:
        return None
    commits = payload.get("commits") or []
    if not commits:
        return None                        # branch delete / empty push
    if is_docs_only(_changed_files(commits)):
        return None                        # documentation only
    lines = []
    for c in commits[:MAX_COMMITS]:
        lines.append("• " + _subject(c.get("message", "")))
    if len(commits) > MAX_COMMITS:
        lines.append(f"• …and {len(commits) - MAX_COMMITS} more")
    n = len(commits)
    who = (payload.get("pusher") or {}).get("name") or (payload.get("sender") or {}).get("login")
    return {
        "title": f"📦 {n} commit{'s' if n != 1 else ''} to main",
        "url": payload.get("compare") or "",
        "description": "\n".join(lines)[:DESC_CHARS],
        "color": GREEN,
        "footer": {"text": (repo + (" · by " + who if who else ""))[:200]},
    }


def build_release(payload: dict, repo: str) -> dict | None:
    """The embed for a published release, or None for a draft."""
    rel = payload.get("release") or {}
    if not rel or rel.get("draft"):
        return None
    tag = rel.get("tag_name") or rel.get("name") or "release"
    notes = _notes(rel.get("body") or "") or (rel.get("name") or "No notes.")
    title = ("🧪 " if rel.get("prerelease") else "🚀 ") + tag
    return {
        "title": title[:240],
        "url": rel.get("html_url") or "",
        "description": notes,
        "color": PURPLE,
        "footer": {"text": repo[:200]},
    }


def build(event: str, payload: dict, repo: str, note: str = "") -> dict | None:
    """The Discord payload for this event, or None when nothing should be posted."""
    if event == "release":
        embed = build_release(payload, repo)
    elif event == "push":
        embed = build_push(payload, repo)
    elif event == "workflow_dispatch":
        embed = {"title": "🔧 changelog test", "description": note or "Manual test message.",
                 "color": GREEN, "footer": {"text": repo[:200]}}
    else:
        return None
    if not embed:
        return None
    embed = {k: v for k, v in embed.items() if v not in (None, "", [])}
    return {"username": "Avenor Changelog", "allowed_mentions": {"parse": []},
            "embeds": [embed]}


def post(hook: str, body: dict, timeout: int = 15) -> tuple:
    """(ok, detail). Never raises."""
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(hook, data=data, method="POST",
                                 headers={"Content-Type": "application/json",
                                          "User-Agent": "avenor-changelog/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return (200 <= r.status < 300), f"HTTP {r.status}"
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "ignore")[:200]
        except Exception:  # noqa: BLE001
            pass
        return False, f"HTTP {e.code} {detail}".strip()
    except Exception as e:  # noqa: BLE001
        return False, str(e)[:200]


def main(argv=None) -> int:
    argv = list(argv if argv is not None else sys.argv[1:])
    dry = "--dry-run" in argv
    event = _env("GITHUB_EVENT_NAME")
    repo = _env("GITHUB_REPOSITORY", "local/repo")
    note = _env("INPUT_NOTE")
    raw = ""
    path = _env("GITHUB_EVENT_PATH")
    if path and os.path.exists(path):
        try:
            raw = open(path, encoding="utf-8").read()
        except Exception as e:  # noqa: BLE001
            print(f"could not read the event payload: {e}")
    try:
        payload = json.loads(raw) if raw else {}
    except Exception:  # noqa: BLE001
        payload = {}

    body = build(event, payload, repo, note)
    if not body:
        print(f"nothing to post for event {event!r} (filtered by design)")
        return 0
    if dry:
        print(json.dumps(body, ensure_ascii=False, indent=2))
        return 0

    hook = _env("DISCORD_CHANGELOG_WEBHOOK")
    if not hook:
        # A missing secret must not turn every push red: warn where a human will see it.
        print("::warning::DISCORD_CHANGELOG_WEBHOOK is not set - nothing was posted")
        return 0
    ok, detail = post(hook, body)
    print(("posted: " if ok else "FAILED: ") + detail)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
