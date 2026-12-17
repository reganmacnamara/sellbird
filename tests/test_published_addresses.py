"""compliance.published_addresses_only: cold email only to addresses a company
printed on its own website.

Australia's Spam Act 2003 rests inferred consent for business email on
"conspicuous publication": the address is published, with no notice refusing
unsolicited commercial messages beside it, and the email is relevant to the
recipient's role. Sellbird builds most addresses from a learned pattern, which
were never published. So each prospect records where its address came from
(Prospect.email_source), and with the setting on, the gate holds cold email to
any address that isn't published, the Writer doesn't draft for one, and
Precleared is told the addresses it checks were published.
"""

import os
import sqlite3
import tempfile
from types import SimpleNamespace

import pytest
import pytest_asyncio

import sellbird.agents.scout as scout_mod
from sellbird import importer
from sellbird.agents.scout import Scout
from sellbird.agents.writer import Writer
from sellbird.collectors.people import refuses_commercial_email
from sellbird.config import ComplianceConfig, PreclearedConfig
from sellbird.gate import pre_send_check, unpublished_reason
from sellbird.integrations.precleared import PreclearedClient
from sellbird.main import PROSPECT_BACKLOG, decide_next_action, unusable_backlog_notice
from sellbird.models.prospect import (
    EMAIL_SOURCE_IMPORT, EMAIL_SOURCE_LOOKUP, EMAIL_SOURCE_PATTERN, EMAIL_SOURCE_PUBLISHED,
    EMAIL_SOURCE_REFUSED, Prospect,
)
from sellbird.state import MIGRATIONS, StateManager
from tests.test_outbox_native import Cfg, FakeProvider, _now_iso, make_sender
from tests.test_scout_decision_maker import WHITLOCK, no_network, site_scout  # noqa: F401
from tests.test_writer_min_score import config as writer_config
from tests.test_writer_retry import GOOD, FakeBrain, status


@pytest_asyncio.fixture
async def state():
    with tempfile.TemporaryDirectory() as tmpdir:
        sm = StateManager(os.path.join(tmpdir, "test.db"))
        await sm.init_db()
        yield sm


def person(source, **kw):
    base = dict(first_name="Jo", last_name="Bloggs", title="Owner", company="Example Plumbing",
                email="jo@example.com", email_status="verified", email_source=source)
    return Prospect(**{**base, **kw})


# ── "no unsolicited email" notices ──

@pytest.mark.parametrize("html", [
    "<p>Email info@example.com. No unsolicited emails please.</p>",
    "<footer>We do not accept unsolicited sales emails.</footer>",
    "<p>Please don't send us marketing emails.</p>",
    "<p>This address is not to be used for marketing purposes.</p>",
    "<p>Unsolicited commercial emails are not welcome.</p>",
    "<p>No sales enquiries.</p>",
    "<p>No soliciting</p>",
    "<p>We don&rsquo;t consent to receiving unsolicited commercial electronic messages.</p>",
    "<p>No<br>unsolicited<br>messages</p>",
])
def test_a_notice_refusing_commercial_email_is_seen(html):
    assert refuses_commercial_email(html)


@pytest.mark.parametrize("html", [
    "<p>Email info@example.com for a free quote.</p>",
    "<p>We reply to every enquiry within a day.</p>",
    "<p>Sales and service across the region.</p>",
    "<p>Our marketing team: marketing@example.com</p>",
    # A script's text is not the page's.
    '<script>var noUnsolicited = "no unsolicited emails";</script><p>Call us.</p>',
    "",
])
def test_an_ordinary_page_refuses_nothing(html):
    assert not refuses_commercial_email(html)


# ── where an address came from (Scout) ──

def test_an_address_the_site_prints_is_published():
    scout = Scout.__new__(Scout)
    scout._note_published("www.example.com", ["jo@example.com"], "<p>jo@example.com</p>")
    assert scout._address_source("Jo@Example.com", "example.com") == EMAIL_SOURCE_PUBLISHED


def test_an_address_the_site_does_not_print_is_a_pattern_or_a_lookup():
    scout = Scout.__new__(Scout)
    scout._note_published("example.com", ["info@example.com"], "<p>info@example.com</p>")
    assert scout._address_source("jo.bloggs@example.com", "example.com") == EMAIL_SOURCE_PATTERN
    assert scout._address_source("jo.bloggs@example.com", "example.com",
                                 otherwise=EMAIL_SOURCE_LOOKUP) == EMAIL_SOURCE_LOOKUP
    assert scout._address_source("", "example.com") == ""


def test_a_site_read_on_another_host_says_nothing_about_this_one():
    scout = Scout.__new__(Scout)
    scout._note_published("example.net", ["jo@example.com"], "<p>jo@example.com</p>")
    assert scout._address_source("jo@example.com", "example.com") == EMAIL_SOURCE_PATTERN


def test_a_refusing_page_wins_over_a_plain_one():
    scout = Scout.__new__(Scout)
    scout._note_published("example.com", ["info@example.com"], "<p>info@example.com</p>")
    scout._note_published("example.com", ["info@example.com"],
                          "<p>info@example.com. No unsolicited emails.</p>")
    assert scout._address_source("info@example.com", "example.com") == EMAIL_SOURCE_REFUSED


def inbox_scout(pages):
    scout = Scout.__new__(Scout)
    scout.env = None
    scout._seen_prospect_keys = set()

    async def resolve(domain, retries=1):
        return "https://acme.example", SimpleNamespace(text=pages["https://acme.example"])

    async def fetch(url, **kw):
        text = pages.get(url)
        return SimpleNamespace(text=text) if text is not None else None

    async def not_dup(prospect):
        return False

    scout._resolve_base_url = resolve
    scout._fetch = fetch
    scout._is_duplicate_prospect = not_dup
    return scout


@pytest.fixture
def verified(monkeypatch):
    async def graded(email, env=None):
        return "verified"
    monkeypatch.setattr(scout_mod, "verify_published_address", graded)


@pytest.mark.asyncio
async def test_a_company_inbox_is_published(verified):
    scout = inbox_scout({"https://acme.example": '<a href="mailto:office@acme.example">Email us</a>'})
    p = await scout._company_inbox_prospect("c1", "acme.example", "Example Plumbing", "Plumbing")
    assert p.email == "office@acme.example" and p.email_source == EMAIL_SOURCE_PUBLISHED


@pytest.mark.asyncio
async def test_a_company_inbox_beside_a_refusal_is_marked(verified):
    scout = inbox_scout({"https://acme.example": "<p>office@acme.example</p>",
                         "https://acme.example/contact": "<p>office@acme.example</p>"
                                                         "<p>No unsolicited sales emails.</p>"})
    p = await scout._company_inbox_prospect("c1", "acme.example", "Example Plumbing", "Plumbing")
    assert p.email == "office@acme.example" and p.email_source == EMAIL_SOURCE_REFUSED


# ── storage ──

@pytest.mark.asyncio
async def test_the_source_is_stored_and_read_back(state):
    pid = await state.add_prospect(person(EMAIL_SOURCE_PUBLISHED))
    assert (await state.get_prospect(pid)).email_source == EMAIL_SOURCE_PUBLISHED


@pytest.mark.asyncio
async def test_a_status_change_keeps_the_source_and_a_new_address_sets_it(state):
    pid = await state.add_prospect(person(EMAIL_SOURCE_PUBLISHED))
    await state.update_prospect_email(pid, "jo@example.com", "invalid")   # a bounce
    assert (await state.get_prospect(pid)).email_source == EMAIL_SOURCE_PUBLISHED
    await state.update_prospect_email(pid, "jbloggs@example.com", "verified", EMAIL_SOURCE_PATTERN)
    assert (await state.get_prospect(pid)).email_source == EMAIL_SOURCE_PATTERN


@pytest.mark.asyncio
async def test_people_found_before_the_column_existed_read_as_unknown():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "old.db")
        with sqlite3.connect(path) as conn:
            for script in MIGRATIONS[:-1]:
                conn.executescript(script)
            conn.execute(f"PRAGMA user_version = {len(MIGRATIONS) - 1}")
            conn.execute("INSERT INTO prospects (id, first_name, last_name, title, email, email_status)"
                         " VALUES ('p1', 'Jo', 'Bloggs', 'Owner', 'jo@example.com', 'verified')")
        sm = StateManager(path)
        await sm.init_db()
        old = await sm.get_prospect("p1")
        assert old.email_source == ""
        assert unpublished_reason(old)


@pytest.mark.asyncio
async def test_an_import_is_marked_as_one(state):
    async def check(email):
        return "verified"
    await importer.import_people(state, [{"email": "jo@example.com", "first_name": "Jo",
                                          "last_name": "Bloggs", "title": "Owner",
                                          "company": "Example Plumbing", "phone": "",
                                          "linkedin_url": ""}], check=check)
    assert (await state.get_prospect_by_email("jo@example.com")).email_source == EMAIL_SOURCE_IMPORT


# ── the gate ──

def check(prospect, **kw):
    return pre_send_check("jo@example.com", "A quick question", "Hi Jo, a short note. Worth a look?",
                          prospect=prospect, **kw)


def test_a_published_address_passes():
    assert check(person(EMAIL_SOURCE_PUBLISHED), published_only=True)


@pytest.mark.parametrize("source, words", [
    (EMAIL_SOURCE_PATTERN, "built from a pattern"),
    (EMAIL_SOURCE_LOOKUP, "from a lookup"),
    (EMAIL_SOURCE_IMPORT, "imported"),
    (EMAIL_SOURCE_REFUSED, "aren't for unsolicited commercial email"),
    ("", "wasn't recorded"),
])
def test_anything_else_is_held_with_the_reason(source, words):
    result = check(person(source), published_only=True)
    assert not result
    reason = next(r for r in result.reasons if r.startswith("not a published address"))
    assert words in reason and "compliance.published_addresses_only" in reason


def test_off_by_default_and_never_for_replies():
    assert ComplianceConfig().published_addresses_only is False
    assert check(person(EMAIL_SOURCE_PATTERN))
    assert check(person(EMAIL_SOURCE_PATTERN), published_only=True, kind="reply")


def published_only_config():
    class On(Cfg):
        compliance = ComplianceConfig(published_addresses_only=True)
    return On()


@pytest.mark.asyncio
@pytest.mark.parametrize("source, sent", [(EMAIL_SOURCE_PUBLISHED, True), (EMAIL_SOURCE_PATTERN, False)])
async def test_the_sender_holds_an_approved_email_to_an_unpublished_address(state, source, sent):
    pid = await state.add_prospect(person(source))
    await state.add_outbox_item(
        prospect_id=pid, to_email="jo@example.com", subject="hello",
        body="Fine body. Question?", send_at=_now_iso(), status="approved",
        campaign_id="c1", step=1,
    )
    provider = FakeProvider()
    sender = make_sender(state, provider)
    sender.config = published_only_config()
    await sender._drain_due()
    if sent:
        assert len(provider.sent) == 1
    else:
        assert provider.sent == []
        (failed,) = await state.get_outbox(status="failed")
        assert "built from a pattern" in failed["error"]


# ── the Writer ──

@pytest.mark.asyncio
async def test_the_writer_drafts_only_for_published_addresses(state):
    published = await state.add_prospect(person(EMAIL_SOURCE_PUBLISHED))
    guessed = await state.add_prospect(person(EMAIL_SOURCE_PATTERN, first_name="Sam",
                                              email="sam@example.org", company="Example Electrical"))
    cfg = writer_config()
    cfg.compliance = ComplianceConfig(published_addresses_only=True)
    await Writer(FakeBrain(reply=GOOD), state, cfg, None).run()
    assert await status(state, published) == "queued"
    assert await status(state, guessed) == "new"


@pytest.mark.asyncio
async def test_with_the_setting_off_the_writer_drafts_for_everyone(state):
    guessed = await state.add_prospect(person(EMAIL_SOURCE_PATTERN))
    await Writer(FakeBrain(reply=GOOD), state, writer_config(), None).run()
    assert await status(state, guessed) == "queued"


# ── the heartbeat ──
# The Writer skips unpublished addresses, so the counts that choose each
# cycle's work must skip them too. Counted, a pattern-built address left 'new'
# made the heartbeat choose write_campaign every cycle while the Writer wrote
# nothing, and Scout never prospected again.

def heartbeat_config(published_only):
    return SimpleNamespace(
        compliance=ComplianceConfig(published_addresses_only=published_only),
        channels=SimpleNamespace(email=SimpleNamespace(provider="gmail", require_approval=True)),
    )


async def add_people(state, n, source, email_status="verified"):
    for i in range(n):
        await state.add_prospect(person(
            source, first_name=f"P{i}", company=f"Co {source or 'unknown'} {email_status} {i}",
            email=f"p{i}@{source or 'unknown'}-{email_status}-{i}.example", email_status=email_status))


@pytest.mark.asyncio
async def test_only_published_addresses_count_as_ready_to_write(state):
    await add_people(state, 2, EMAIL_SOURCE_PUBLISHED)
    await add_people(state, 1, EMAIL_SOURCE_PUBLISHED, "risky")
    await add_people(state, 1, EMAIL_SOURCE_PUBLISHED, "guess")
    for source in (EMAIL_SOURCE_PATTERN, EMAIL_SOURCE_LOOKUP, EMAIL_SOURCE_IMPORT,
                   EMAIL_SOURCE_REFUSED, ""):
        await add_people(state, 2, source)
    assert (await state.get_state_summary(published_only=True))["writable_prospects"] == 3
    assert (await state.get_state_summary())["writable_prospects"] == 13


@pytest.mark.asyncio
async def test_unpublished_addresses_alone_lead_back_to_prospecting(state):
    await add_people(state, 3, EMAIL_SOURCE_PATTERN)
    assert await decide_next_action(None, state, heartbeat_config(True)) == "prospect"
    assert await decide_next_action(None, state, heartbeat_config(False)) == "write_campaign"


@pytest.mark.asyncio
async def test_a_published_address_is_still_written_for(state):
    await add_people(state, 3, EMAIL_SOURCE_PATTERN)
    await add_people(state, 1, EMAIL_SOURCE_PUBLISHED)
    assert await decide_next_action(None, state, heartbeat_config(True)) == "write_campaign"


@pytest.mark.asyncio
async def test_once_the_writer_is_done_sellbird_goes_back_to_prospecting(state):
    await add_people(state, 1, EMAIL_SOURCE_PUBLISHED)
    await add_people(state, 4, EMAIL_SOURCE_PATTERN)
    cfg = writer_config()
    cfg.compliance = ComplianceConfig(published_addresses_only=True)
    await Writer(FakeBrain(reply=GOOD), state, cfg, None).run()
    summary = await state.get_state_summary(published_only=True)
    assert summary["prospects"]["new"] == 4 and summary["writable_prospects"] == 0
    # The draft goes out first, as it always does...
    assert await decide_next_action(None, state, heartbeat_config(True), summary=summary) == "send_campaign"
    for campaign in await state.get_campaigns_by_status("draft"):
        await state.update_campaign(campaign.id, status="active")  # what the Sender does
    # ...then the four pattern-built addresses don't hold the Writer's turn.
    assert await decide_next_action(None, state, heartbeat_config(True)) == "prospect"


@pytest.mark.asyncio
async def test_a_day_of_unpublished_addresses_pauses_prospecting_and_says_why(state):
    # Without the pause, Scout would spend search and verifier credits every
    # cycle on people the setting never lets Sellbird email.
    await add_people(state, PROSPECT_BACKLOG, EMAIL_SOURCE_PATTERN)
    summary = await state.get_state_summary(published_only=True)
    assert await decide_next_action(None, state, heartbeat_config(True), summary=summary) == "idle"
    notice = unusable_backlog_notice(summary)
    assert "published_addresses_only" in notice and "about a day" in notice
    assert "Add an email verifier key" not in notice
    # With the setting off the same people are writable, and nothing pauses.
    assert unusable_backlog_notice(await state.get_state_summary()) == ""


# ── Precleared ──

def precleared_config(published_only):
    return SimpleNamespace(
        compliance=ComplianceConfig(
            published_addresses_only=published_only,
            precleared=PreclearedConfig(enabled=True, sender_country="AU"),
        ),
        product=SimpleNamespace(description="Business software"),
        icp=SimpleNamespace(geography=[]),
    )


def test_precleared_is_told_the_addresses_were_published_only_when_they_must_be():
    env = SimpleNamespace(precleared_api_key="")
    assert PreclearedClient.from_config(precleared_config(True), env).address_source == "published"
    assert PreclearedClient.from_config(precleared_config(False), env).address_source == "unknown"


# ── a named owner, end to end through the site read ──


@pytest.mark.asyncio
async def test_an_owner_whose_card_prints_the_address_is_published(no_network):
    pages = {
        "https://ashbykerr.test": '<a href="/team/">Attorneys</a>',
        "https://ashbykerr.test/team/": """
          <h2>Renata D. Ashby</h2><p>Attorney</p>
          <a class="tmf-email" data-front="rashby" data-back="ashbykerr.test"></a>
          <p>Renata founded Ashby &amp; Kerr with longtime colleague Hugo Kerr.</p>""",
    }
    scout = site_scout(pages, titles=["Owner", "Partner"])
    contacts = await scout._contacts_from_company("c1", "ashbykerr.test", "Ashby & Kerr", "Law")
    (owner,) = [p for p in contacts if not p.is_company_inbox]
    assert (owner.email, owner.email_source) == ("rashby@ashbykerr.test", EMAIL_SOURCE_PUBLISHED)


@pytest.mark.asyncio
async def test_an_owner_whose_address_was_built_is_a_pattern(no_network):
    pages = {
        "https://whitlockheating.test": '<a href="/about-us/">About</a>',
        "https://whitlockheating.test/about-us/": WHITLOCK + '<a href="mailto:office@whitlockheating.test">Email</a>',
    }
    scout = site_scout(pages)
    owner, inbox = await scout._contacts_from_company("c1", "whitlockheating.test", "Whitlock", "HVAC")
    assert owner.email and owner.email_source == EMAIL_SOURCE_PATTERN
    assert (inbox.email, inbox.email_source) == ("office@whitlockheating.test", EMAIL_SOURCE_PUBLISHED)
