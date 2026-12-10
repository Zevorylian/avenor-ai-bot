#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Deepak Danodia (https://github.com/Zevorylian)
"""Tests for mailer.py — the email channel.

Standard library only, no network, no SMTP server, no IMAP server. Everything here runs
against the pure functions and the on-disk state, which is where the loop-protection and the
header-injection defence actually live.

Run: python3 -m unittest discover -s tests -t .
"""

import email
import email.policy
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mailer  # noqa: E402


def _raw(headers: dict, body: str = "", html: str = "", attachment: bool = False) -> bytes:
    """Build a raw message the way a real mail server would deliver it."""
    if not html and not attachment:
        msg = email.message.EmailMessage()
        for k, v in headers.items():
            msg[k] = v
        msg.set_content(body)
        return msg.as_bytes()
    msg = email.message.EmailMessage()
    for k, v in headers.items():
        msg[k] = v
    if html and not body:
        # html-ONLY mail: what a phone mail client actually sends when you format nothing
        msg.set_content(html, subtype="html")
    else:
        msg.set_content(body or "plain part")
    if html and body:
        msg.add_alternative(html, subtype="html")
    if attachment:
        msg.add_attachment(b"%PDF-1.4 fake", maintype="application", subtype="pdf",
                           filename="invoice.pdf")
    return msg.as_bytes()


class AddressTests(unittest.TestCase):
    def test_valid_address_accepts_a_plain_address(self):
        for a in ("support@avenor.is-cool.dev", "a.b+c@sub.example.co.in"):
            self.assertTrue(mailer.valid_address(a), a)

    def test_valid_address_rejects_header_injection(self):
        # The whole point: a newline in a recipient is a second header.
        self.assertFalse(mailer.valid_address("a@b.com\nBcc: victim@evil.com"))
        self.assertFalse(mailer.valid_address("a@b.com\r\nX-Evil: 1"))

    def test_valid_address_rejects_lists_and_junk(self):
        for a in ("", "a@b", "a b@c.com", "a@b.com,c@d.com", "not-an-address", "@b.com",
                  "a@b.com;c@d.com", "a@@b.com"):
            self.assertFalse(mailer.valid_address(a), a)

    def test_route_for_picks_the_right_mailbox(self):
        self.assertEqual(mailer.route_for(mailer.MAIL_SECURITY), "security")
        self.assertEqual(mailer.route_for(mailer.MAIL_SUPPORT), "support")
        self.assertEqual(mailer.route_for(mailer.MAIL_HELLO), "hello")
        self.assertEqual(mailer.route_for("support-aps@avenor.is-cool.dev"), "support")
        self.assertEqual(mailer.route_for("random@elsewhere.com"), "other")
        self.assertEqual(mailer.route_for(""), "other")


class BuildMessageTests(unittest.TestCase):
    def test_headers_are_set_and_reply_to_is_the_monitored_mailbox(self):
        m = mailer.build_message("user@example.com", "Re: hi", "body text",
                                 in_reply_to="<abc@x>", references="<abc@x>",
                                 auto_replied=True)
        self.assertIn("no-reply@", m["From"])
        self.assertEqual(m["To"], "user@example.com")
        self.assertEqual(m["Subject"], "Re: hi")
        self.assertEqual(m["Reply-To"], mailer.MAIL_SUPPORT)
        self.assertEqual(m["Auto-Submitted"], "auto-replied")
        self.assertEqual(m["In-Reply-To"], "<abc@x>")
        self.assertEqual(m["References"], "<abc@x>")

    def test_a_manual_send_has_no_auto_submitted_header(self):
        m = mailer.build_message("user@example.com", "hello", "body")
        self.assertIsNone(m["Auto-Submitted"])

    def test_subject_cannot_inject_a_header(self):
        m = mailer.build_message("user@example.com", "hi\nBcc: victim@evil.com", "body")
        self.assertNotIn("\n", m["Subject"])
        self.assertIsNone(m["Bcc"])

    def test_a_bad_recipient_raises(self):
        with self.assertRaises(ValueError):
            mailer.build_message("not an address", "s", "b")

    def test_reply_subject_does_not_double_the_prefix(self):
        self.assertEqual(mailer.reply_subject("Hello"), "Re: Hello")
        self.assertEqual(mailer.reply_subject("Re: Hello"), "Re: Hello")
        self.assertEqual(mailer.reply_subject("RE: Hello"), "RE: Hello")


class LoopProtectionTests(unittest.TestCase):
    """Every one of these is a way a mail bot answers itself forever."""

    def test_auto_submitted_is_refused(self):
        auto, why = mailer.is_automated({"Auto-Submitted": "auto-replied"}, "a@b.com")
        self.assertTrue(auto)
        self.assertIn("Auto-Submitted", why)

    def test_auto_submitted_no_is_fine(self):
        auto, _ = mailer.is_automated({"Auto-Submitted": "no"}, "a@b.com")
        self.assertFalse(auto)

    def test_precedence_bulk_is_refused(self):
        for p in ("bulk", "junk", "list", "auto_reply"):
            auto, why = mailer.is_automated({"Precedence": p}, "a@b.com")
            self.assertTrue(auto, p)

    def test_mailing_list_headers_are_refused(self):
        self.assertTrue(mailer.is_automated({"List-Id": "<x.lists.example.com>"}, "a@b.com")[0])
        self.assertTrue(mailer.is_automated({"List-Unsubscribe": "<mailto:u@x>"}, "a@b.com")[0])

    def test_machine_senders_are_refused(self):
        for f in ("no-reply@shop.com", "mailer-daemon@example.com", "postmaster@x.com",
                  "noreply@x.com"):
            self.assertTrue(mailer.is_automated({}, f)[0], f)

    def test_our_own_address_is_refused(self):
        for f in (mailer.MAIL_FROM, mailer.MAIL_SUPPORT, mailer.MAIL_SECURITY, mailer.MAIL_HELLO):
            auto, why = mailer.is_automated({}, f)
            self.assertTrue(auto, f)
            self.assertIn("our own", why)

    def test_out_of_office_subject_is_refused(self):
        auto, _ = mailer.is_automated({"Subject": "Automatic reply: your mail"}, "a@b.com")
        self.assertTrue(auto)

    def test_a_normal_person_is_not_refused(self):
        auto, why = mailer.is_automated({"Subject": "Question about the bot"}, "asha@gmail.com")
        self.assertFalse(auto, why)


class ParseIncomingTests(unittest.TestCase):
    def test_plain_mail_is_parsed(self):
        raw = _raw({"From": "Asha Rao <asha@gmail.com>", "To": mailer.MAIL_SUPPORT,
                    "Subject": "Reminder not working", "Message-ID": "<m1@mail>",
                    "Date": "Wed, 10 Dec 2026 10:00:00 +0530"},
                   body="My reminder never fired. What now?\n\nOn Tue, 9 Dec 2026, Avenor wrote:\n> old text\n")
        m = mailer.parse_incoming(raw)
        self.assertEqual(m["from_addr"], "asha@gmail.com")
        self.assertEqual(m["from_name"], "Asha Rao")
        self.assertEqual(m["mailbox"], "support")
        self.assertEqual(m["message_id"], "<m1@mail>")
        self.assertIn("never fired", m["text"])
        # the quoted history must be gone, so the model answers the NEW question
        self.assertNotIn("old text", m["text"])
        self.assertFalse(m["auto"])

    def test_html_only_mail_is_converted_to_text(self):
        raw = _raw({"From": "asha@gmail.com", "To": mailer.MAIL_HELLO, "Subject": "hi",
                    "Message-ID": "<m2@mail>"},
                   body="", html="<html><body><p>Hello <b>there</b></p>"
                                 "<script>alert(1)</script></body></html>")
        m = mailer.parse_incoming(raw)
        self.assertIn("Hello", m["text"])
        self.assertNotIn("<", m["text"])
        self.assertNotIn("alert(1)", m["text"])
        self.assertEqual(m["mailbox"], "hello")

    def test_attachment_is_ignored(self):
        raw = _raw({"From": "asha@gmail.com", "To": mailer.MAIL_SUPPORT, "Subject": "f",
                    "Message-ID": "<m3@mail>"}, body="see attached", attachment=True)
        m = mailer.parse_incoming(raw)
        self.assertIn("see attached", m["text"])
        self.assertNotIn("PDF", m["text"])

    def test_our_own_auto_reply_parses_as_automated(self):
        m = mailer.build_message("asha@gmail.com", "Re: hi", "thanks",
                                 auto_replied=True)
        parsed = mailer.parse_incoming(m.as_bytes())
        self.assertTrue(parsed["auto"])
        self.assertTrue(parsed["auto_why"])
        # our own From is caught first, which is the stronger check of the two
        self.assertIn("our own", parsed["auto_why"])

    def test_a_foreign_auto_reply_is_refused_for_its_header(self):
        raw = _raw({"From": "someone@other.com", "To": mailer.MAIL_SUPPORT,
                    "Subject": "Re: hi", "Auto-Submitted": "auto-replied",
                    "Message-ID": "<m4@mail>"}, body="I am away")
        parsed = mailer.parse_incoming(raw)
        self.assertTrue(parsed["auto"])
        self.assertIn("Auto-Submitted", parsed["auto_why"])

    def test_garbage_never_raises(self):
        m = mailer.parse_incoming(b"\x00\x01 not a mail at all")
        self.assertEqual(m["from_addr"], "")
        self.assertTrue(m["auto"])

    def test_body_is_capped(self):
        old = mailer.MAIL_BODY_CHARS
        mailer.MAIL_BODY_CHARS = 100
        try:
            raw = _raw({"From": "a@b.com", "To": mailer.MAIL_SUPPORT, "Subject": "s"},
                       body="x" * 5000)
            self.assertLessEqual(mailer.parse_incoming(raw)["chars"], 100)
        finally:
            mailer.MAIL_BODY_CHARS = old


class StateAndCapTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self._old = (mailer.STATE_FILE, mailer._STATE, mailer.AUTOREPLY,
                     mailer.AUTOREPLY_PER_SENDER_DAY, mailer.AUTOREPLY_PER_DAY,
                     mailer.ALLOWED_SENDERS)
        mailer.STATE_FILE = os.path.join(self.tmp, "state.json")
        mailer._STATE = None
        mailer.AUTOREPLY = True
        mailer.AUTOREPLY_PER_SENDER_DAY = 2
        mailer.AUTOREPLY_PER_DAY = 3
        mailer.ALLOWED_SENDERS = []

    def tearDown(self):
        (mailer.STATE_FILE, mailer._STATE, mailer.AUTOREPLY,
         mailer.AUTOREPLY_PER_SENDER_DAY, mailer.AUTOREPLY_PER_DAY,
         mailer.ALLOWED_SENDERS) = self._old

    def test_autoreply_off_refuses(self):
        mailer.AUTOREPLY = False
        ok, why = mailer.autoreply_allowed("a@b.com")
        self.assertFalse(ok)
        self.assertIn("MAIL_AUTOREPLY", why)

    def test_per_sender_cap_stops_the_third_reply(self):
        for _ in range(2):
            ok, _ = mailer.autoreply_allowed("spammer@x.com")
            self.assertTrue(ok)
            mailer.note_autoreply("spammer@x.com")
        ok, why = mailer.autoreply_allowed("spammer@x.com")
        self.assertFalse(ok)
        self.assertIn("per-sender", why)

    def test_global_cap_stops_a_mail_bomb(self):
        mailer.AUTOREPLY_PER_SENDER_DAY = 10
        for i in range(3):
            ok, _ = mailer.autoreply_allowed("u%d@x.com" % i)
            self.assertTrue(ok)
            mailer.note_autoreply("u%d@x.com" % i)
        ok, why = mailer.autoreply_allowed("new@x.com")
        self.assertFalse(ok)
        self.assertIn("global", why)

    def test_allowlist_restricts_intake(self):
        mailer.ALLOWED_SENDERS = ["good.com"]
        self.assertTrue(mailer.autoreply_allowed("a@good.com")[0])
        self.assertFalse(mailer.autoreply_allowed("a@bad.com")[0])

    def test_seen_ids_survive_a_reload(self):
        mailer.mark_seen("<abc@x>")
        mailer.flush()
        mailer._STATE = None                      # simulate a restart
        self.assertTrue(mailer.already_seen("<abc@x>"))
        self.assertFalse(mailer.already_seen("<other@x>"))

    def test_state_file_never_holds_a_password(self):
        mailer.mark_seen("<abc@x>")
        mailer.flush()
        with open(mailer.STATE_FILE, encoding="utf-8") as f:
            blob = f.read()
        self.assertNotIn("SMTP_PASS", blob)
        self.assertNotIn(mailer.SMTP_PASS or "\x00", blob)
        json.loads(blob)                          # and it is valid JSON


class StatusTests(unittest.TestCase):
    def test_status_has_no_secret(self):
        s = mailer.status()
        for key in ("send_ready", "receive_ready", "addresses", "why_send_off"):
            self.assertIn(key, s)
        blob = json.dumps(s)
        if mailer.SMTP_PASS:
            self.assertNotIn(mailer.SMTP_PASS, blob)
        if mailer.IMAP_PASS:
            self.assertNotIn(mailer.IMAP_PASS, blob)

    def test_the_four_addresses_are_the_domain_ones(self):
        a = mailer.addresses()
        for k in ("support", "security", "hello"):
            self.assertTrue(a[k].endswith("@avenor.is-cool.dev"), a[k])
        self.assertTrue(a["from"].startswith("no-reply@"), a["from"])

    def test_ack_text_is_specific_per_mailbox(self):
        sec = mailer.ack_text("security")
        sup = mailer.ack_text("support")
        self.assertNotEqual(sec, sup)
        self.assertIn("security", sec.lower())
        self.assertIn("person", sec.lower())


if __name__ == "__main__":
    unittest.main()
