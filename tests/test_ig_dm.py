#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Deepak Danodia (https://github.com/Zevorylian)
"""Tests for ig_dm.py — the Instagram Direct channel.

No Instagram account, no network, no instagrapi login. What is tested is the decision that
decides whether a stranger gets an answer: which thread, which message, how often.

Run: python3 -m unittest discover -s tests -t .
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ig_dm  # noqa: E402


class _User:
    def __init__(self, pk, username):
        self.pk = pk
        self.username = username


class _Msg:
    def __init__(self, id, user_id, text, item_type="text", mine=False, ts=0):
        self.id = id
        self.user_id = user_id
        self.text = text
        self.item_type = item_type
        self.is_sent_by_viewer = mine
        self.timestamp = ts


class _Thread:
    def __init__(self, id, users, messages, is_group=False, title=""):
        self.id = id
        self.users = users
        self.messages = messages
        self.is_group = is_group
        self.thread_title = title


def _thread(last_mine=False, is_group=False, item_type="text", text="hello there"):
    msgs = [_Msg("m2", "999" if last_mine else "111", text, item_type, mine=last_mine),
            _Msg("m1", "111", "older question")]
    return ig_dm.normalise_thread(
        _Thread("T1", [_User("111", "asha"), _User("999", "avenor_ai")], msgs, is_group))


class DecideTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self._old = (ig_dm.STATE_FILE, ig_dm._STATE, ig_dm.MIN_CHARS)
        ig_dm.STATE_FILE = os.path.join(self.tmp, "ig.json")
        ig_dm._STATE = None
        ig_dm.MIN_CHARS = 2

    def tearDown(self):
        ig_dm.STATE_FILE, ig_dm._STATE, ig_dm.MIN_CHARS = self._old

    def test_inbound_last_message_gets_a_reply(self):
        d = ig_dm.decide(_thread(), "999")
        self.assertTrue(d["reply"])
        self.assertEqual(d["sender"], "asha")
        self.assertEqual(d["message"]["id"], "m2")

    def test_operator_already_answered_by_hand(self):
        d = ig_dm.decide(_thread(last_mine=True), "999")
        self.assertFalse(d["reply"])
        self.assertIn("already answered", d["why"])

    def test_group_thread_is_never_answered(self):
        d = ig_dm.decide(_thread(is_group=True), "999")
        self.assertFalse(d["reply"])
        self.assertIn("group", d["why"])

    def test_non_text_message_is_skipped(self):
        d = ig_dm.decide(_thread(item_type="media"), "999")
        self.assertFalse(d["reply"])
        self.assertIn("not a text", d["why"])

    def test_too_short_is_skipped(self):
        ig_dm.MIN_CHARS = 5
        d = ig_dm.decide(_thread(text="ok"), "999")
        self.assertFalse(d["reply"])

    def test_empty_thread_is_skipped(self):
        self.assertFalse(ig_dm.decide({}, "999")["reply"])
        self.assertFalse(ig_dm.decide({"messages": [], "is_group": False}, "999")["reply"])

    def test_a_handled_message_is_not_answered_twice(self):
        ig_dm.mark_seen("m2")
        ig_dm._save_state()
        ig_dm._STATE = None
        d = ig_dm.decide(_thread(), "999")
        self.assertFalse(d["reply"])
        self.assertIn("already answered", d["why"])

    def test_sender_falls_back_to_the_id_when_the_handle_is_missing(self):
        th = _thread()
        th["users"] = []
        d = ig_dm.decide(th, "999")
        self.assertTrue(d["reply"])
        self.assertTrue(d["sender"].startswith("id:"))


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self._old = (ig_dm.STATE_FILE, ig_dm._STATE, ig_dm.AUTOREPLY, ig_dm.DAILY_CAP,
                     ig_dm.PER_THREAD_DAY)
        ig_dm.STATE_FILE = os.path.join(self.tmp, "ig.json")
        ig_dm._STATE = None
        ig_dm.AUTOREPLY = True
        ig_dm.DAILY_CAP = 2
        ig_dm.PER_THREAD_DAY = 2

    def tearDown(self):
        (ig_dm.STATE_FILE, ig_dm._STATE, ig_dm.AUTOREPLY, ig_dm.DAILY_CAP,
         ig_dm.PER_THREAD_DAY) = self._old

    def test_autoreply_off_refuses(self):
        ig_dm.AUTOREPLY = False
        self.assertFalse(ig_dm.budget_ok("T1")[0])

    def test_daily_cap(self):
        ig_dm.note_reply("T1")
        ig_dm.note_reply("T2")
        ok, why = ig_dm.budget_ok("T3")
        self.assertFalse(ok)
        self.assertIn("daily cap", why)

    def test_per_thread_cap(self):
        ig_dm.DAILY_CAP = 99
        ig_dm.note_reply("T1")
        ig_dm.note_reply("T1")
        ok, why = ig_dm.budget_ok("T1")
        self.assertFalse(ok)
        self.assertIn("per-thread", why)
        self.assertTrue(ig_dm.budget_ok("T2")[0])

    def test_state_file_has_no_password(self):
        ig_dm.note_reply("T1")
        with open(ig_dm.STATE_FILE, encoding="utf-8") as f:
            blob = f.read()
        json.loads(blob)
        if ig_dm.PASSWORD:
            self.assertNotIn(ig_dm.PASSWORD, blob)


class StatusTests(unittest.TestCase):
    def test_status_reports_why_it_is_off(self):
        s = ig_dm.status()
        self.assertIn("ready", s)
        self.assertIn("why_off", s)
        if not ig_dm.ENABLED:
            self.assertFalse(s["ready"])
            self.assertIn("IG_ENABLED", s["why_off"])
        blob = json.dumps(s)
        if ig_dm.PASSWORD:
            self.assertNotIn(ig_dm.PASSWORD, blob)

    def test_a_failed_login_is_not_ready(self):
        old = (ig_dm._LOGIN_ERROR, ig_dm.ENABLED, ig_dm.USERNAME, ig_dm.PASSWORD,
               ig_dm.library_available)
        try:
            ig_dm.ENABLED, ig_dm.USERNAME, ig_dm.PASSWORD = True, "avenor.ai", "pw"
            ig_dm.library_available = lambda: True
            ig_dm._LOGIN_ERROR = "ChallengeRequired: challenge_required"
            # configured, but this process already spent its one login attempt
            self.assertFalse(ig_dm.ready())
            self.assertIn("login failed", ig_dm.status()["why_off"])
        finally:
            (ig_dm._LOGIN_ERROR, ig_dm.ENABLED, ig_dm.USERNAME, ig_dm.PASSWORD,
             ig_dm.library_available) = old

    def test_library_probe_never_raises(self):
        self.assertIsInstance(ig_dm.library_available(), bool)

    def test_normalise_thread_shapes_the_dict(self):
        th = _thread()
        for k in ("thread_id", "is_group", "users", "messages"):
            self.assertIn(k, th)
        self.assertEqual(th["messages"][0]["sent_by_us"], False)
        self.assertIsInstance(th["messages"][0]["ts"], int)


if __name__ == "__main__":
    unittest.main()
