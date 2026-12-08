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


class WatermarkFallbackInkReadsOnTheArtwork(unittest.TestCase):
    """AVB-WM-FALLBACK-INK: the wordmark fallback drew invisible text.

    dfbfc53 picked the ink with `not light_bg`, so a light corner got white text and a dark
    corner got near-black text. It only shows when assets/avenor_mark.png is missing or
    unreadable - the deployment where nobody is looking at the corner closely - so the
    polarity is asserted directly on the pure helper.
    """

    @staticmethod
    def _mean(rgb):
        return sum(rgb) / 3.0

    def test_ink_contrasts_with_the_background(self):
        import watermark

        light_ink, _light_shadow = watermark._stamp_colours(True)
        dark_ink, _dark_shadow = watermark._stamp_colours(False)
        self.assertLess(self._mean(light_ink), 96.0,
                        "on a LIGHT corner the ink must be dark, not white")
        self.assertGreater(self._mean(dark_ink), 160.0,
                           "on a DARK corner the ink must be light, not near-black")

    def test_every_colour_is_an_rgb_triple(self):
        import watermark

        for light in (True, False):
            ink, shadow = watermark._stamp_colours(light)
            for colour in (ink, shadow):
                self.assertEqual(len(colour), 3)
                self.assertTrue(all(isinstance(c, int) and 0 <= c <= 255
                                    for c in colour), colour)

    def test_the_removed_reink_helper_is_gone(self):
        """AVB-WM-DEAD-CODE: re-inking was dropped in 6ec338c; the helper outlived it."""
        import watermark

        self.assertFalse(hasattr(watermark, "_is_monochrome"),
                         "_is_monochrome is unreferenced since re-inking was removed")


class StampUsesTheColourHelper(unittest.TestCase):
    """AVB-WM-FALLBACK-INK: _stamp must not go back to picking the ink itself."""

    def test_stamp_calls_stamp_colours(self):
        import ast as _ast

        with open(os.path.join(ROOT, "watermark.py"), encoding="utf-8") as f:
            tree = _ast.parse(f.read())
        fn = next(n for n in _ast.walk(tree)
                  if isinstance(n, _ast.FunctionDef) and n.name == "_stamp")
        called = {getattr(n.func, "id", None) or getattr(n.func, "attr", None)
                  for n in _ast.walk(fn) if isinstance(n, _ast.Call)}
        self.assertIn("_stamp_colours", called)


class EnvExampleMatchesTheCodeDefaults(unittest.TestCase):
    """AVB-CFG-IMAGE-DEFAULTS: .env.example described values the code does not use.

    A reader who trusted it set IMAGE_COOLDOWN=45 and IMAGE_GEN_TIMEOUT=100 against code
    defaults of 15 and 120, and was told 768 was the keyless ceiling when the code ships
    with no clamp at all (IMAGE_FREE_MAX_SIDE=0).
    """

    def _env(self):
        with open(os.path.join(ROOT, ".env.example"), encoding="utf-8") as f:
            return f.read()

    def _documented(self, name):
        import re

        m = re.search(r"^\s*#\s*" + name + r"=(\S*)", self._env(), re.M)
        return m.group(1) if m else None

    def _code_default(self, name):
        import re

        with open(os.path.join(ROOT, "bot.py"), encoding="utf-8") as f:
            body = f.read()
        m = re.search(r'"' + name + r'"\s*,\s*"([^"]*)"', body)
        return m.group(1) if m else None

    def test_image_tunables_match(self):
        for name in ("IMAGE_COOLDOWN", "IMAGE_GEN_TIMEOUT", "IMAGE_FREE_MAX_SIDE"):
            documented, default = self._documented(name), self._code_default(name)
            self.assertIsNotNone(documented, "%s is not documented in .env.example" % name)
            self.assertIsNotNone(default, "%s has no literal default in bot.py" % name)
            self.assertEqual(documented, default,
                             "%s: .env.example says %r, the code uses %r"
                             % (name, documented, default))

    def test_watermark_section_does_not_promise_reinking(self):
        # 6ec338c removed re-inking; the doc kept promising it. Check the promise, not the
        # word: the corrected line says the logo is "never re-inked", which is accurate.
        env = self._env()
        self.assertFalse("single-colour one is re-inked" in env,
                         ".env.example still promises re-inking that watermark.py dropped")
        self.assertFalse("single-colour logo is re-inked" in env,
                         ".env.example still promises re-inking that watermark.py dropped")


class ReadmeMatchesTheCode(unittest.TestCase):
    """AVB-DOC-README-DRIFT: README.md described a bot that no longer exists.

    Four claims were independently false, and each one is the kind a reader acts on: the
    Quick start clone URL pointed at the OLD repository name (a copy-paste 404), the Stack
    table said `discord.py 2.4` when requirements.txt pins `>=2.7.1` because voice fails
    SILENTLY below it, `assets/` was described as a bundled Devanagari font when the only
    file in it is the image badge, and the self-improvement allowlist listed 4 of the 6
    files a proposal may edit. These tests read both sides and compare them.
    """

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
            cls.readme = f.read()

    def test_quickstart_does_not_use_the_old_repository_name(self):
        self.assertFalse("avenor-ai-telegram-bot" in self.readme,
                         "README still names the pre-rename repository")

    def test_quickstart_clone_matches_the_cd(self):
        import re

        m = re.search(r"git clone https://github\.com/[^/]+/([\w.-]+)\.git\ncd ([\w.-]+)",
                      self.readme)
        self.assertIsNotNone(m, "Quick start no longer has a clone-then-cd pair")
        self.assertEqual(m.group(1), m.group(2),
                         "the clone URL and the cd directory disagree: %r vs %r"
                         % (m.group(1), m.group(2)))

    def test_discord_version_is_not_below_the_requirements_floor(self):
        import re

        with open(os.path.join(ROOT, "requirements.txt"), encoding="utf-8") as f:
            reqs = f.read()
        floor = re.search(r"discord\.py\[voice\]>=\s*(\d+)\.(\d+)", reqs)
        self.assertIsNotNone(floor, "requirements.txt no longer declares a discord.py floor")
        floor_t = (int(floor.group(1)), int(floor.group(2)))
        said = re.search(r"\|\s*Discord\s*\|\s*discord\.py\s*(\d+)\.(\d+)", self.readme)
        self.assertIsNotNone(said, "the Stack table no longer states a discord.py version")
        said_t = (int(said.group(1)), int(said.group(2)))
        self.assertGreaterEqual(said_t, floor_t,
                                "README says discord.py %d.%d but the floor is %d.%d - voice "
                                "fails silently below it" % (said_t + floor_t))

    def test_every_bundled_asset_is_named(self):
        asset_dir = os.path.join(ROOT, "assets")
        if not os.path.isdir(asset_dir):
            self.skipTest("no assets/ directory in this checkout")
        for name in os.listdir(asset_dir):
            if name.startswith("."):
                continue
            self.assertIn(name, self.readme,
                          "assets/%s ships but README never mentions it" % name)

    def test_readme_does_not_promise_a_bundled_font(self):
        # The only file in assets/ is the badge; _devanagari_font() looks for a system font.
        self.assertFalse("bundled Noto Devanagari font" in self.readme,
                         "README claims a font is bundled; assets/ holds only the badge")

    def test_self_improvement_allowlist_lists_every_editable_file(self):
        import ast as _ast

        with open(os.path.join(ROOT, "bot.py"), encoding="utf-8") as f:
            tree = _ast.parse(f.read())
        allowed = None
        for node in tree.body:
            if not isinstance(node, _ast.Assign):
                continue
            if any(getattr(t, "id", None) == "IMPROVE_FILES" for t in node.targets):
                allowed = [e.value for e in node.value.elts]
                break
        self.assertIsNotNone(allowed, "IMPROVE_FILES is no longer a module-level tuple")
        section = self.readme.split("## Self-improvement", 1)
        self.assertEqual(len(section), 2, "the Self-improvement section is gone")
        body = section[1].split("\n## ", 1)[0]
        for name in allowed:
            self.assertIn(name, body,
                          "README's self-improvement allowlist omits %r, which a proposal "
                          "may edit" % name)

    def test_stated_bot_py_size_is_close_to_the_real_one(self):
        import re

        with open(os.path.join(ROOT, "bot.py"), encoding="utf-8") as f:
            real_lines = sum(1 for _ in f)
        m = re.search(r"\|\s*`bot\.py`\s*\|\s*([\d,]+) lines", self.readme)
        self.assertIsNotNone(m, "the Project layout table no longer states a line count")
        stated = int(m.group(1).replace(",", ""))
        drift = abs(stated - real_lines) / float(real_lines)
        self.assertLess(drift, 0.02,
                        "README says %d lines, bot.py is %d (%.1f%% off) - the layout table "
                        "has gone stale again" % (stated, real_lines, drift * 100))


if __name__ == "__main__":
    unittest.main()
