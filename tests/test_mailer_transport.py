#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Deepak Danodia (https://github.com/Zevorylian)
"""Transport tests for mailer.py — a real SMTP conversation on localhost, and the IMAP
response shapes that are easy to get wrong.

The SMTP test runs a tiny in-process server on 127.0.0.1 so the actual socket code, the
header serialisation and the counter all run for real. No external service, no credentials.

Run: python3 -m unittest discover -s tests -t .
"""

import asyncio
import base64
import os
import socket
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mailer  # noqa: E402


class _FakeSMTPServer(threading.Thread):
    """Just enough SMTP to accept one message over a plain socket."""

    def __init__(self, idle: int = 2):
        super().__init__(daemon=True)
        self.idle = idle
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(4)
        self.sock.settimeout(self.idle)
        self.port = self.sock.getsockname()[1]
        self.data = b""          # every message body, concatenated
        self.messages = []       # one entry per accepted connection
        self.error = None
        self.halted = False

    def run(self):
        while not self.halted:
            try:
                conn, _ = self.sock.accept()
            except (socket.timeout, OSError):
                break
            try:
                self._serve(conn)
            except Exception as e:  # noqa: BLE001
                self.error = e
        try:
            self.sock.close()
        except Exception:  # noqa: BLE001
            pass

    def _serve(self, conn):
        try:
            conn.settimeout(10)
            f = conn.makefile("rwb")
            f.write(b"220 fake ESMTP\r\n")
            f.flush()
            in_data = False
            while True:
                line = f.readline()
                if not line:
                    break
                if in_data:
                    if line.strip() == b".":
                        in_data = False
                        f.write(b"250 OK queued\r\n")
                        f.flush()
                    else:
                        self.data += line
                    continue
                up = line.strip().upper()
                if up.startswith(b"EHLO") or up.startswith(b"HELO"):
                    f.write(b"250-fake\r\n250-AUTH PLAIN LOGIN\r\n250 8BITMIME\r\n")
                elif up.startswith(b"AUTH"):
                    f.write(b"235 2.7.0 Authentication successful\r\n")
                elif up.startswith(b"MAIL FROM") or up.startswith(b"RCPT TO"):
                    f.write(b"250 OK\r\n")
                elif up == b"DATA":
                    f.write(b"354 End data with <CR><LF>.<CR><LF>\r\n")
                    in_data = True
                elif up == b"QUIT":
                    f.write(b"221 Bye\r\n")
                    f.flush()
                    break
                else:
                    f.write(b"250 OK\r\n")
                f.flush()
            self.messages.append(self.data)
            conn.close()
        except Exception as e:  # noqa: BLE001
            self.error = e
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass


class SmtpSendTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self._old = (mailer.ENABLED, mailer.SMTP_HOST, mailer.SMTP_PORT, mailer.SMTP_TLS,
                     mailer.SMTP_INSECURE_OK, mailer.SMTP_USER, mailer.SMTP_PASS,
                     mailer.STATE_FILE, mailer._STATE, mailer.SEND_PER_HOUR)
        mailer.STATE_FILE = os.path.join(self.tmp, "state.json")
        mailer._STATE = None
        mailer.ENABLED = True
        mailer.SMTP_TLS = "none"
        mailer.SMTP_INSECURE_OK = True
        mailer.SMTP_USER = "bot@avenor.is-cool.dev"
        mailer.SMTP_PASS = "not-a-real-password"
        mailer.SEND_PER_HOUR = 30

    def tearDown(self):
        (mailer.ENABLED, mailer.SMTP_HOST, mailer.SMTP_PORT, mailer.SMTP_TLS,
         mailer.SMTP_INSECURE_OK, mailer.SMTP_USER, mailer.SMTP_PASS,
         mailer.STATE_FILE, mailer._STATE, mailer.SEND_PER_HOUR) = self._old

    def test_a_message_really_goes_over_the_wire(self):
        srv = _FakeSMTPServer()
        srv.start()
        mailer.SMTP_HOST = "127.0.0.1"
        mailer.SMTP_PORT = srv.port
        ok, err = asyncio.run(mailer.send("asha@example.com", "Re: reminder",
                                         "Hello Asha,\n\nIt works.\n\n— Avenor AI",
                                         in_reply_to="<m1@mail>", auto_replied=True))
        srv.join(timeout=6)
        self.assertTrue(ok, err)
        self.assertIsNone(srv.error)
        wire = srv.data.decode("utf-8", "replace")
        self.assertIn("To: asha@example.com", wire)
        self.assertIn("Subject: Re: reminder", wire)
        self.assertIn("Reply-To: " + mailer.MAIL_SUPPORT, wire)
        self.assertIn("Auto-Submitted: auto-replied", wire)
        self.assertIn("In-Reply-To: <m1@mail>", wire)
        self.assertIn("It works.", wire)
        # the password must never appear in the message itself
        self.assertNotIn("not-a-real-password", wire)
        self.assertEqual(mailer.status()["sent"], 1)

    def test_a_bad_recipient_is_refused_before_any_connection(self):
        mailer.SMTP_HOST = "127.0.0.1"
        mailer.SMTP_PORT = 1                    # nothing listens here
        ok, err = asyncio.run(mailer.send("not an address", "s", "b"))
        self.assertFalse(ok)
        self.assertIn("valid email", err)

    def test_hourly_cap_stops_a_runaway_sender(self):
        mailer.SEND_PER_HOUR = 1
        srv = _FakeSMTPServer()
        srv.start()
        mailer.SMTP_HOST = "127.0.0.1"
        mailer.SMTP_PORT = srv.port
        ok, _ = asyncio.run(mailer.send("asha@example.com", "one", "b"))
        srv.join(timeout=6)
        self.assertTrue(ok)
        ok2, err2 = asyncio.run(mailer.send("asha@example.com", "two", "b"))
        self.assertFalse(ok2)
        self.assertIn("cap", err2)

    def test_insecure_plaintext_needs_an_explicit_opt_in(self):
        mailer.SMTP_HOST = "smtp.example.com"
        mailer.SMTP_INSECURE_OK = False
        self.assertFalse(mailer.send_ready())
        self.assertIn("SMTP_INSECURE_OK", mailer.status()["why_send_off"])


class _FakeImap:
    """The response shapes imaplib returns, without a server."""

    def __init__(self, raws):
        self.raws = raws
        self.stored = []

    def login(self, user, pw):
        return ("OK", [b"logged in"])

    def select(self, mailbox, readonly=False):
        return ("OK", [b"1"])

    def search(self, charset, *criteria):
        return ("OK", [b" ".join(str(i + 1).encode() for i in range(len(self.raws)))])

    def fetch(self, num, spec):
        idx = int(num) - 1
        return ("OK", [(b"1 (BODY[] {%d}" % len(self.raws[idx]), self.raws[idx]), b")"])

    def store(self, num, flag, value):
        self.stored.append((num, value))
        return ("OK", [b"1"])

    def close(self):
        return ("OK", [])

    def logout(self):
        return ("BYE", [])


class ImapFetchTests(unittest.TestCase):
    def setUp(self):
        self._old = (mailer.ENABLED, mailer.RECEIVE, mailer.IMAP_HOST, mailer.IMAP_USER,
                     mailer.IMAP_PASS, mailer._LAST_ERROR)
        mailer.ENABLED = True
        mailer.RECEIVE = True
        mailer.IMAP_HOST = "imap.example.com"
        mailer.IMAP_USER = "bot@avenor.is-cool.dev"
        mailer.IMAP_PASS = "secret"

    def tearDown(self):
        (mailer.ENABLED, mailer.RECEIVE, mailer.IMAP_HOST, mailer.IMAP_USER,
         mailer.IMAP_PASS, mailer._LAST_ERROR) = self._old

    def test_unseen_messages_are_read_without_marking_them_seen(self):
        raw = mailer.build_message("asha@example.com", "hi", "body").as_bytes()
        fake = _FakeImap([raw])
        old = mailer._imap_connect
        mailer._imap_connect = lambda: fake
        try:
            got = mailer._fetch_unseen_sync(5)
        finally:
            mailer._imap_connect = old
        self.assertEqual(len(got), 1)
        self.assertIn(b"Subject: hi", got[0])
        # BODY.PEEK[] means the server, not the bot, decides: nothing is marked read here
        self.assertEqual(fake.stored, [])

    def test_receive_ready_needs_a_host_and_a_password(self):
        self.assertTrue(mailer.receive_ready())
        mailer.IMAP_PASS = ""
        self.assertFalse(mailer.receive_ready())
        self.assertIn("IMAP_USER", mailer.status()["why_receive_off"])

    def test_fetch_failure_is_reported_not_raised(self):
        def boom():
            raise OSError("no route to host")
        old = mailer._imap_connect
        mailer._imap_connect = boom
        try:
            self.assertEqual(asyncio.run(mailer.fetch_unseen(3)), [])
        finally:
            mailer._imap_connect = old
        self.assertIn("no route to host", mailer.status()["last_error"])


if __name__ == "__main__":
    unittest.main()
