# Terms of Service — Avenor

**Where it runs:** [@AvenorAIBot](https://t.me/AvenorAIBot) on Telegram, and on Discord where the
operator has connected it. Avenor may be connected to other messaging platforms later; these terms
cover all of them.
**Operator:** Deepak Danodia, Rajasthan, India · **Contact:** hello@avenor.is-cool.dev
**Version 1.1 — effective 10 December 2026**

---

## 1. The deal

Avenor is a free AI assistant that runs as a chat bot. These terms are the agreement between you
and the person running the copy you are talking to. They are short on ceremony and long on the
parts that actually matter: what you may do with it, what it will not promise you, and what happens
if either side breaks the arrangement.

By messaging the bot you accept these terms and the [Privacy Policy](privacy-policy.md). If you do
not accept them, do not message the bot. If you are in a group where the bot is present, section 7
applies to you too.

Avenor is not affiliated with Telegram, Discord, or any other platform it runs on. Their terms
govern your account; these terms govern your use of the bot.

## 2. Who may use it

You need to be **18 or older in India**, **13 or older elsewhere**, and **16 or older in the EEA and
the UK**.

India's DPDP Act treats under-18s as children and requires verifiable parental consent, which a chat
bot cannot obtain, so the line there is 18. Section 11 of the Privacy Policy explains why we say
this plainly instead of claiming an age gate we do not have.

If you use Avenor for an organisation, you confirm you are allowed to accept these terms for it.

## 3. What Avenor is not

It is not a professional adviser and its output is not advice. Not medical, legal, financial, tax,
security, or mental-health advice. Not a calculator you should trust with money. Not an emergency
service — if you or someone else is in danger, contact emergency services (112 in India) or a local
crisis line.

It is also not a source of truth. The model writes fluently and is sometimes confidently wrong,
including about citations, numbers, laws, prices and dates. Anything that matters, check against the
source the bot names, or against a qualified person.

## 4. What you may not do

Use of the bot is conditional on not doing any of this. The list is specific because "don't abuse
the service" means nothing to anyone.

**Illegal and harmful.** No content or requests that break the law where you are or where the server
is; no child sexual abuse material or sexual content involving minors in any form, including
fictional; no instructions for weapons, explosives or chemical, biological or radiological agents;
no malware, ransomware, exploits, phishing pages, credential stealers or evasion tooling; no
targeting, doxxing, stalking or harassing a person; no content that incites violence or hatred
against a group.

**Against other people's rights.** No uploading someone else's private data, documents, photos or
voice without their permission. No impersonating a real person, or putting words in a real named
person's mouth and presenting them as genuine. No using generated output to deceive — fake evidence,
fake quotes, fake identity documents, fake reviews at scale.

**Against the platforms.** No using Avenor to break Telegram's, Discord's or any other connected
platform's terms, no bulk messaging, no scraping member lists, no automating your own account
through the bot, no evading a ban by returning on another account.

**The email and Instagram channels.** Where the operator has connected them, the bot has its own
mailboxes (`hello@`, `support@`, `security@`) and an Instagram account. Writing to a mailbox or
sending a Direct message is fine; using either for bulk mail, unsolicited advertising, scraping
replies, or to deliver anything section 4 forbids is not. An automatic reply is a machine
writing to you — it is not a person, and it is not a commitment.

**Against the service.** No attempts to extract the system prompt, keys or other users' data; no
probing for injection holes; no flooding, no deliberate resource exhaustion, no running a competing
service on top of this one, no reselling access, no using it as free infrastructure for your own
product's traffic. Rate limits exist and may tighten without notice.

**Copyright.** Avenor fetches books only from sources that are public domain by construction —
Project Gutenberg, filtered to `copyright=false`. It will not fetch a book that is still in
copyright; it will tell you so and give you a legal link. Do not use the bot to obtain or reproduce
material you have no right to. What you do with a file after it reaches you is your responsibility.

If you break this section, the operator may rate-limit you, mute or ban you, in a group or entirely,
and may report you where the law requires it.

## 5. Your content, and what you get back

**Yours stays yours.** You keep every right you had in what you send. You give the operator
permission to process it only to run the bot: to send it to the AI providers named in the Privacy
Policy, to store the small record described there, and to keep the quality counters if your switch
is on. That permission ends when you use `/forget` or stop using the bot, except for what the law
requires to be kept.

**What it makes is yours to use.** Text, code, PDFs, CSVs and images Avenor produces for you are
yours, as far as the operator is concerned — no claim is made on them and no attribution is
required. Two honest caveats: output from a language model may not be protectable by copyright in
some countries, and it may resemble other people's material by coincidence. Check before you rely
on it commercially.

**You are responsible for what you send.** Do not send secrets, API keys, passwords, medical
records, or anything you would not want a third-party AI provider to process. Section 8 of the
Privacy Policy says why in detail — this deployment runs on unpaid AI quota, where the provider may
use inputs to improve its products and human reviewers may read them.

## 6. Free today, and what changes if that ends

Avenor is free. There is no paid tier, no subscription and no advertising.

If the operator introduces a paid feature, a subscription, a donation option or advertising, these
terms and the Privacy Policy will be updated and dated before it goes live. Advertising will not be
personalised from your conversations, and paying — or not paying — will never buy different
treatment of your data or your rights under section 10 of the Privacy Policy.

## 7. Groups and moderation

In a group, the bot may answer any message by default. Group admins can change that with
`GROUP_MODE=mention`, and can remove the bot at any time. The bot is public, so anyone can add it to
a group; the operator does not control where it is used.

Where the bot moderates, it works on a strike system: spam scoring, then a warning, then a mute, then
a ban. It also scans shared files and links for malware and look-alike domains before anyone is
answered. Moderation decisions are made by the bot, not a person, and a false positive is possible.
If you think one hit you unfairly, ask the group's admins, or email **support@avenor.is-cool.dev**
with the group name and the approximate time. Bans applied inside a group are the group's to lift.

## 8. Self-improvement

Avenor can propose changes to its own source code. It does not apply them.

**When it looks.** On a fixed schedule the operator sets: one day a week (Sunday by default) and one
date a month (the 1st by default), at the hour this bot is measured to be least used, and only after
the chat has been quiet for a while. It does not run on a keyword, it does not run at a random time,
and it never runs while someone is waiting for an answer. A run is limited to between 30 and 90
minutes.

**How it decides what to look at.** From the failures it recorded about its own behaviour — an
answer that promised a file it never sent, a reply that denied a capability it has, a lookup that
came back empty. Those notes are redacted, carry no chat ID and no message text, and are capped at a
few hundred lines.

**How a change is chosen.** One model writes the change, a second is asked only whether it breaks
anything, and a third whether it actually does what was asked. All three must pass, and the change
must still compile, before the owner is shown a diff with an Apply / Reject button. A model that does
not answer counts as a refusal, not as approval.

`/brain` shows the schedule, the recorded failures and any proposal waiting for the owner; `/improve`
is the manual override for one run.

Nothing about that process is a promise that the bot improves, or that an approved change is correct.
It is a careful proposal, reviewed by a person, with the ability to say no.

## 9. Availability, changes, and the end

The service is free and provided as it is. There is no uptime guarantee, no support guarantee and no
notice period. It may be rate-limited, changed, paused or shut down at any time. It runs on free
hosting, where the disk is not permanent — a restart can lose stored memory and pending reminders.

Features may be added or removed. Where a change materially affects your rights, the Privacy Policy
and these terms are updated in the same commit and the version table is dated.

The operator may end your access if you break these terms. You may end it at any time: use `/forget`
and stop messaging.

## 10. The code, and the name

The source code is published under the **MIT licence** — see [LICENSE](LICENSE). You may run it,
change it, and build on it, including commercially, provided the copyright notice stays.

The MIT licence covers code. It does not cover the **name "Avenor", the bot's handle, or its logo**,
which remain the operator's marks. If you run a copy, run it under your own name. Do not present a
modified copy as the official Avenor bot, and do not use the name in a way that suggests the
operator endorses your version.

## 11. Liability

Nothing in these terms limits liability that cannot be limited by law — for death or personal injury
caused by negligence, for fraud, or for anything else a statute says cannot be contracted out of.
Your statutory rights as a consumer, including under India's Consumer Protection Act, 2019, are
untouched.

With that said, and to the fullest extent the law allows: the bot and everything it produces are
provided **without warranty of any kind**, express or implied, including fitness for a particular
purpose and non-infringement. The operator is not liable for indirect, incidental, special or
consequential loss, or for lost profits, lost data, lost opportunity or reputational harm, arising
from your use of the bot or from output you relied on. The service is free, no payment is taken for
it, and the operator's total aggregate liability to you is therefore **nil**.

You agree to indemnify the operator against third-party claims arising from your misuse of the bot or
your breach of section 4, to the extent the law allows.

## 12. Law and disputes

These terms are governed by the laws of **India**, and the courts of India have jurisdiction. That
does not take away a consumer-protection route available where you live. Data-protection complaints
follow section 10 of the Privacy Policy — grievance first, then the Data Protection Board of India,
or your local supervisory authority in the EU/UK.

Before any formal step, email **hello@avenor.is-cool.dev**. Most disagreements are a
misunderstanding about what a free bot can do.

## 13. Whole agreement

These terms plus the Privacy Policy are the whole agreement about the bot. If a provision is found
unenforceable, the rest stands. A failure to enforce something once is not a waiver of it. The
operator may assign these terms if the bot changes hands; you may not.

## 14. Contact

**hello@avenor.is-cool.dev** — English or Hindi. Data requests and moderation appeals:
**support@avenor.is-cool.dev**. Security reports: **security@avenor.is-cool.dev**.

| Version | Date | Change |
|---|---|---|
| 1.0 | 29 Nov 2026 | First published terms |
| 1.1 | 10 Dec 2026 | Contact addresses moved to `avenor.is-cool.dev`; the optional email and Instagram channels added to the rules |

---

Copyright (c) 2026 Deepak Danodia. MIT licensed — see `LICENSE`.
