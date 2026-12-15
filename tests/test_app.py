"""End-to-end tests of the Streamlit screens using Streamlit's own AppTest.

These exercise the real UI code paths: loading the corpus, running the
pipeline, rendering citations, and refusing a question that belongs to a
different document.
"""

from __future__ import annotations

from pathlib import Path

import pytest

st = pytest.importorskip("streamlit.testing.v1", reason="streamlit not installed")

ROOT = Path(__file__).resolve().parent.parent

ANSWERABLE = (
    "What does the Customer Acceptance Policy require regarding accounts "
    "opened in anonymous or fictitious names?"
)
# Belongs to rbi_rbc, not to the default document (rbi_kyc).
OTHER_DOCUMENT = (
    "What is the maximum liability of a customer for an unauthorised "
    "transaction reported within four to seven working days?"
)


@pytest.fixture(scope="module")
def app():
    at = st.AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception, f"app failed to start: {[str(e.value) for e in at.exception]}"
    return at


def _ask(at, question: str):
    at.text_area[0].set_value(question)
    at.button[0].click()
    at.run(timeout=300)
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def test_app_renders_without_exceptions(app):
    assert app.get("text_area"), "question box missing"


def test_app_answers_from_selected_document(app):
    _ask(app, ANSWERABLE)
    assert app.get("success"), (
        "expected an answer for a question the selected document contains; "
        f"got errors={[e.value[:80] for e in app.get('error')]}"
    )
    cited = [s.value for s in app.get("subheader") if "Citations" in s.value]
    assert cited, "answered but no Citations section was rendered"


def test_app_refuses_other_document(app):
    """Document isolation: a question about another PDF must be refused."""
    _ask(app, OTHER_DOCUMENT)
    assert app.get("error"), "question belongs to another document; must refuse"
    assert not app.get("success"), "must not answer from the wrong document"


@pytest.mark.parametrize(
    "page",
    [
        "pages/1_Document_Explorer.py",
        "pages/2_Evaluation_Dashboard.py",
        "pages/3_Model_Card.py",
    ],
)
def test_pages_render_without_exceptions(page):
    at = st.AppTest.from_file(str(ROOT / page), default_timeout=300)
    at.run()
    assert not at.exception, (
        f"{page} raised: {[str(e.value) for e in at.exception]}"
    )
