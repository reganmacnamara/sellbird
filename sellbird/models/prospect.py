"""Contact data model — a person at a company."""

from datetime import datetime, timezone

from pydantic import BaseModel, Field, field_validator


# Source tag for a prospect that is a company's general inbox, not a person.
COMPANY_INBOX_SOURCE = "company_inbox"

# Where a prospect's address came from (Prospect.email_source). Only
# "published" is an address the company printed on its own site, which is
# what inferred consent rests on under Australia's Spam Act (and what
# compliance.published_addresses_only sends to). "" is unknown: found before
# Sellbird recorded it.
EMAIL_SOURCE_PUBLISHED = "published"
# Printed on the company's own site, but on a page saying its addresses are
# not for unsolicited commercial email.
EMAIL_SOURCE_REFUSED = "published_refused"
EMAIL_SOURCE_PATTERN = "pattern"   # built from the domain's address pattern
EMAIL_SOURCE_LOOKUP = "lookup"     # from a third-party lookup (Hunter)
EMAIL_SOURCE_IMPORT = "import"     # from the user's own list (sellbird import)


def _utcnow() -> datetime:
    """Naive UTC now (consistent with DB storage; avoids deprecated utcnow)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Prospect(BaseModel):
    id: str = ""
    company_id: str = ""       # FK to companies table
    first_name: str = ""       # required for a valid contact
    last_name: str = ""        # required for a valid contact
    email: str = ""
    email_verified: bool = False
    # verified / risky (catch-all) / guess (never auto-sent) / invalid / ""
    email_status: str = ""
    # Where the address came from: one of the EMAIL_SOURCE_* values, or "".
    email_source: str = ""
    phone: str = ""
    phone_verified: bool = False
    linkedin_url: str = ""
    title: str = ""            # required for a valid contact
    seniority: str = ""        # c_suite, vp, director, manager, individual
    department: str = ""
    source: str = ""           # how we found them
    source_url: str = ""       # where we found the info
    status: str = "new"        # new/contacted/replied/meeting/closed/lost
    score: int = 0
    personalization_notes: str = ""
    # IANA time zone for the send window ("Europe/Oslo"), once known.
    timezone: str = ""
    # legacy fields kept for backwards compat with existing code
    company: str = ""
    industry: str = ""
    company_size: str = ""
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)

    @field_validator("email")
    @classmethod
    def _normalize_email(cls, v: str) -> str:
        """Emails are dedup keys — normalize so 'Jane@X.com' == 'jane@x.com'."""
        return (v or "").strip().lower()

    @field_validator("linkedin_url")
    @classmethod
    def _strip_linkedin(cls, v: str) -> str:
        return (v or "").strip()

    @property
    def is_company_inbox(self) -> bool:
        """A company's published general address (info@, office@) with no named person."""
        return self.source == COMPANY_INBOX_SOURCE

    def full_name(self) -> str:
        name = f"{self.first_name} {self.last_name}".strip()
        if not name and self.is_company_inbox:
            return f"{self.company} team" if self.company else "the team"
        return name

    def is_valid(self) -> bool:
        """A contact must have a name and title — or be a company inbox with an address."""
        if self.is_company_inbox:
            return bool(self.email and self.title)
        return bool(self.first_name and self.last_name and self.title)
