"""Conservative rewrites of common regulatory phrases for a second search."""

import re


_PHRASES = (
    (r"\bdiscrepanc(?:y|ies)\b", "doubt about authenticity or adequacy"),
    (r"\bmismatches?\b", "doubt about authenticity or adequacy"),
    (r"\bofficially valid documents?\b", "OVD"),
    (r"\bcustomer due diligence\b", "CDD"),
    (r"\bknow your customer\b", "KYC"),
    (r"\bcentral KYC records registry\b", "CKYCR"),
)


def rewrite_query(question: str) -> str:
    """Replace known phrases without dropping the rest of the question."""
    rewritten = question
    for pattern, replacement in _PHRASES:
        rewritten = re.sub(pattern, replacement, rewritten, flags=re.I)
    return rewritten
