"""Policy Pal — ask a question about one of the five official PDFs.

Run with::

    streamlit run app.py

The sidebar selects the document (strict isolation: only that PDF can ever
enter the candidate set) and the retrieval system, so the two baselines and
the final hybrid system can be compared live on the same question.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Streamlit adds the script directory to sys.path; make it explicit so the
# package imports work regardless of how the app is launched.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

from src import config
from src.generation.llm_provider import get_provider
from src.ui import (
    VARIANT_LABELS,
    cached_pipeline,
    document_choices,
    hero,
    load_manifest,
    render_answer,
)

st.set_page_config(
    page_title="Policy Pal",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

EXAMPLES = {
    "rbi_kyc": [
        "What does the Customer Acceptance Policy require regarding accounts "
        "opened in anonymous or fictitious names?",
        "For opening an account of a juridical person such as a society or "
        "university, which certified documents must the bank obtain?",
        "How many free withdrawals, including ATM transactions, must a Basic "
        "Savings Bank Deposit Account provide in a month?",
    ],
    "rbi_rbc": [
        "What is the maximum liability of a customer for an unauthorised "
        "transaction reported within four to seven working days?",
        "What must a bank do with its approved customers' liability policy at "
        "the time of opening accounts?",
        "Which amounts are shown in the summary of customer's liability table?",
    ],
    "rbi_cards": [
        "After how many days of being past due may a card-issuer report a "
        "credit card account to credit information companies?",
        "What is the interest-free credit period on a credit card?",
        "How must a card-issuer calculate the minimum amount due?",
    ],
    "sebi_ia": [
        "What deposit must an investment adviser maintain for up to 150 clients?",
        "What is the maximum fee an investment adviser may charge a client "
        "with net worth up to ₹10 lakh?",
        "Where can a client lodge a grievance against an investment adviser?",
    ],
    "sebi_lodr": [
        "Within what timeline must quarterly and annual audited financial "
        "results be filed?",
        "To which listed entities does applicability of BRSR Core apply?",
        "What must a listed entity do when it receives board meeting intimation?",
    ],
}


def _ask() -> None:
    st.session_state["pending_question"] = st.session_state.get("ask_box", "").strip()


def _hero_stats() -> list:
    """Real counts for the hero stats band (manifest + gold set on disk)."""
    docs = load_manifest().get("documents", [])
    pages = sum(d.get("pdf_page_count", 0) for d in docs)
    gold = 0
    if config.GOLD_PATH.exists():
        with open(config.GOLD_PATH, encoding="utf-8") as fh:
            gold = sum(1 for line in fh if line.strip())
    return [
        (str(len(docs)), "Official PDFs"),
        (f"{pages:,}", "PDF pages"),
        (str(gold), "Gold questions"),
        (str(len(VARIANT_LABELS)), "Systems compared"),
    ]


def _use_example() -> None:
    """Fill the question box when an example is picked.

    Widget callbacks run *before* the script body, so ``ask_box`` is written
    here, before the text area widget exists in this run.  Writing it in the
    body instead raised ``StreamlitAPIException: st.session_state.ask_box
    cannot be modified after the widget with key ask_box is instantiated``.
    """
    example = st.session_state.get("example_pick", "")
    if not example:
        return
    st.session_state["ask_box"] = example
    st.session_state["pending_question"] = example


def main() -> None:
    choices = document_choices()

    with st.sidebar:
        st.markdown("## Settings")
        doc_id = st.selectbox(
            "Document",
            options=list(choices),
            format_func=lambda k: choices[k],
            help="Questions are answered only from this PDF. Other documents "
            "can never enter the candidate set.",
        )
        variant = st.selectbox(
            "Retrieval system",
            options=["hybrid", "bm25", "dense"],
            format_func=lambda v: VARIANT_LABELS[v],
            help="bm25 and dense are the two baselines; hybrid is the final "
            "system. Generation and citation policy are identical for all three.",
        )
        st.divider()
        spec = config.DOC_BY_ID[doc_id]
        st.markdown(f"**{spec.title}**")
        st.caption(f"{spec.publisher} · {spec.version_label}")
        st.caption(f"[Official landing page]({spec.landing_page})")
        st.divider()
        st.caption(
            "Answers are restricted to the selected document. If the document "
            "does not contain the answer, the system refuses rather than "
            "guessing."
        )

    hero(
        stats=_hero_stats(),
        eyebrow="Nexora AI Lab · Round 1",
        title=(
            'Ask the <span class="pp-accent">regulation.</span> '
            "Get the <span class=\"pp-accent\">citation.</span>"
        ),
        subtitle=(
            "Policy Pal answers questions about five official RBI and SEBI PDFs "
            "— and only from those PDFs. Every sentence in an answer is quoted "
            "verbatim from a retrieved passage and carries a verified page "
            "number. If the document does not contain the answer, the system "
            "refuses instead of guessing."
        ),
    )

    pipe = cached_pipeline(variant)
    if not pipe.ready:
        st.error(
            "The pipeline could not be built:\n\n"
            f"`{pipe.error}`\n\n"
            "Run the three setup commands from the README:\n\n"
            "```\n"
            "python -m pip install -r requirements.txt\n"
            "python -m scripts.setup_data\n"
            "streamlit run app.py\n"
            "```"
        )
        st.stop()

    st.caption(
        f"Corpus: {len(pipe.chunks):,} chunks ({pipe.chunk_method}) · "
        f"embedding `{config.EMBEDDING_MODEL}` · "
        f"provider `{get_provider().name}`"
    )

    st.text_area(
        "Your question",
        key="ask_box",
        height=110,
        placeholder="e.g. What is the maximum liability of a customer for an "
        "unauthorised transaction reported within four to seven working days?",
    )
    cols = st.columns([1, 5])
    with cols[0]:
        st.button("Ask", on_click=_ask, type="primary", width="stretch")
    with cols[1]:
        st.caption("Example questions for this document:")
        st.selectbox(
            "examples",
            options=[""] + EXAMPLES.get(doc_id, []),
            label_visibility="collapsed",
            index=0,
            key="example_pick",
            on_change=_use_example,
        )

    question = st.session_state.get("pending_question", "").strip()
    if not question:
        st.info("Type a question and press **Ask**.")
        st.stop()

    st.divider()
    st.markdown(f"### {question}")

    with st.spinner("Retrieving and verifying…"):
        result = pipe.answer(question, doc_id)
    render_answer(result, spec)


if __name__ == "__main__":
    main()
