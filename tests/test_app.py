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


def test_example_question_fills_box_without_crashing(app):
    """Regression: picking an example used to kill the app.

    ``st.session_state['ask_box']`` was written in the script body, i.e.
    *after* the text-area widget with that key had been instantiated, which
    raises ``StreamlitAPIException: ... cannot be modified after the widget
    ... is instantiated``.  The fix moves the write into the selectbox's
    ``on_change`` callback, which runs before the script body.
    """
    marker = "Basic Savings Bank Deposit Account"
    boxes = [
        sb for sb in app.selectbox
        if any(marker in str(opt) for opt in sb.options)
    ]
    assert boxes, "example-question selector not found"
    example = next(
        str(opt) for opt in boxes[0].options if marker in str(opt)
    )

    boxes[0].select(example)
    app.run(timeout=300)

    assert not app.exception, [str(e.value) for e in app.exception]
    assert app.text_area[0].value == example, (
        "the picked example must appear in the question box"
    )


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
