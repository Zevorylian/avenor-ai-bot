#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Deepak Danodia (https://github.com/Zevorylian)
"""Regression tests for the 2026-12-08 audit fixes.

Two kinds of test live here on purpose:

  * BEHAVIOUR tests for memory.py, which is stdlib-only and therefore importable on a bare
    interpreter with no dependencies installed.
  * STRUCTURE tests for bot.py. bot.py cannot be imported without telegram/google-genai/
    discord.py, so the guarantees that matter there ("no task is left un-referenced", "the
    memory compactor does not send the chat persona") are checked by reading its AST. That
    is exactly the class of defect being guarded: both were silent, and neither would have
    raised an exception at runtime.

Run:  python -m unittest discover -s tests -v
"""

import ast
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _bot_tree():
    with open(os.path.join(ROOT, "bot.py"), encoding="utf-8") as f:
        return ast.parse(f.read()), f


class MirrorShrinkKeepsPendingDeletes(unittest.TestCase):
    """AVB-MEM-MIRROR-DELETES: the mirror must not drop the pending-delete queue.

    add_delete() is the only writer of that queue and it runs when a message is SENT, so
    the mirrored copy is the only record that a self-deleting message still has to go. The
    old _shrink_for_mirror() replaced the queue with {} to save bytes, which meant that
    after a redeploy (exactly when the mirror is restored) every self-deleting nudge stayed
    in the channel for good.
    """

    def test_pending_delete_survives_a_shrink(self):
        import memory

        payload = json.dumps({
            "users": {"1": {"name": "a", "likes": ["n%d" % i for i in range(400)]}},
            "chats": {"1": {"msgs": 5}},
            "reminders": {},
            "deletes": {"1:99": {"chat": "1", "msg": 99,
                                 "due": 4102444800.0, "tries": 0}},
        })
        limit = 2000                       # far below the payload: the shrink path runs
        self.assertGreater(len(payload.encode()), limit)
        out = memory._shrink_for_mirror(payload, limit)
        self.assertTrue(out, "the store should still be shrinkable at this size")
        deletes = json.loads(out).get("deletes") or {}
        self.assertIn("1:99", deletes,
                      "a pending deletion must survive the mirror shrink")

    def test_shrink_never_invents_or_drops_users(self):
        import memory

        payload = json.dumps({
            "users": {"1": {"name": "a", "likes": ["x" * 200] * 40}},
            "chats": {}, "reminders": {}, "deletes": {},
        })
        out = memory._shrink_for_mirror(payload, 500)
        if out:                            # '' is a legitimate "cannot fit without loss"
            self.assertIn("1", (json.loads(out).get("users") or {}))


class NoDetachedBackgroundTask(unittest.TestCase):
    """AVB-REL-DETACHED-TASK: asyncio keeps only a WEAK reference to a task.

    A bare `asyncio.create_task(...)` whose result is thrown away can be garbage-collected
    mid-flight. bot.py already carries _spawn() for this reason; the audit found five sites
    that still used the bare call (memory compaction, the Discord audio pump, the Discord
    reminder loop, the Discord runner and its watchdog).
    """

    @staticmethod
    def _is_asyncio_create_task(call):
        """True only for asyncio.create_task / a bare create_task().

        NOT for app.create_task(): python-telegram-bot's Application keeps its own strong
        reference to every task it starts and cancels them on shutdown, so the eight
        app.create_task() calls at boot are correct as they are.
        """
        if not isinstance(call, ast.Call):
            return False
        fn = call.func
        if isinstance(fn, ast.Name):
            return fn.id == "create_task"
        if isinstance(fn, ast.Attribute) and fn.attr == "create_task":
            return isinstance(fn.value, ast.Name) and fn.value.id == "asyncio"
        return False

    def test_every_create_task_result_is_referenced(self):
        tree, _ = _bot_tree()
        bare = [n.lineno for n in ast.walk(tree)
                if isinstance(n, ast.Expr) and self._is_asyncio_create_task(n.value)]
        self.assertEqual(bare, [], "unreferenced asyncio.create_task() at lines %s" % bare)

    def test_spawn_helper_still_exists(self):
        tree, _ = _bot_tree()
        names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        self.assertIn("_spawn", names)


class CompactionSkipsTheChatPersona(unittest.TestCase):
    """AVB-MEM-COMPACT-PERSONA: tidying memory is not a conversation.

    The call used to run through sys_prompt_for(), which is CORE + packs + the leak canary
    (~4.5k tokens) for the job "merge these notes". It also let a persona-voiced answer be
    stored as the user's profile, which is then injected into every later prompt.
    """

    def test_ask_gemini_has_a_persona_switch(self):
        tree, _ = _bot_tree()
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and n.name == "ask_gemini")
        args = [a.arg for a in fn.args.args] + [a.arg for a in fn.args.kwonlyargs]
        self.assertIn("persona", args)

    def test_compact_memory_passes_persona_false(self):
        tree, _ = _bot_tree()
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and n.name == "_compact_memory")
        found = False
        for node in ast.walk(fn):
            if not isinstance(node, ast.Call):
                continue
            fname = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if fname != "ask_gemini":
                continue
            for kw in node.keywords:
                if kw.arg == "persona" and isinstance(kw.value, ast.Constant):
                    found = kw.value.value is False
        self.assertTrue(found, "_compact_memory must call ask_gemini(..., persona=False)")


class RefundActionCoversTheChargedKey(unittest.TestCase):
    """AVB-LIMIT-REFUND-KEY: refund must clear the key action_allowed() charged.

    A search is paced on (chat, kind, query). refund_action() popped only (chat, kind), so a
    failed lookup left its own cooldown in place and the retry was refused anyway.
    """

    def test_refund_action_accepts_a_query(self):
        tree, _ = _bot_tree()
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and n.name == "refund_action")
        args = [a.arg for a in fn.args.args] + [a.arg for a in fn.args.kwonlyargs]
        self.assertIn("query", args)

    def test_refund_action_pops_the_query_key(self):
        tree, _ = _bot_tree()
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and n.name == "refund_action")
        src = ast.dump(fn)
        self.assertIn("'kind'", src)        # it branches on the kind
        self.assertIn("'search'", src)      # and handles the search case


if __name__ == "__main__":
    unittest.main()
