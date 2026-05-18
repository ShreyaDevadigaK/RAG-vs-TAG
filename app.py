from __future__ import annotations

import pandas as pd
import streamlit as st

from database import ensure_database, run_select_query, table_counts
from rag import DOCX_PATH, RetrievedDocument, load_documents, retrieve_documents
from router import route_query
from tag import TagResult, run_tag_pipeline
from utils import generate_final_answer


st.set_page_config(
    page_title="RAG vs TAG - CRM Product Docs Assistant",
    page_icon="AI",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
    :root {
        --panel: #ffffff;
        --ink: #172033;
        --muted: #657187;
        --line: #d9e1ee;
        --rag: #0f766e;
        --tag: #7c3aed;
        --hybrid: #b45309;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 3rem;
    }
    .hero {
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 1.25rem 1.4rem;
        background: linear-gradient(135deg, #f8fafc 0%, #eef6ff 48%, #fff7ed 100%);
        margin-bottom: 1rem;
    }
    .hero h1 {
        margin: 0;
        color: var(--ink);
        font-size: 2.15rem;
        line-height: 1.05;
        letter-spacing: 0;
    }
    .hero p {
        color: var(--muted);
        margin: .55rem 0 0;
        font-size: 1rem;
    }
    .concept-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: .75rem;
        margin: .8rem 0 1rem;
    }
    .concept-card {
        border: 1px solid var(--line);
        border-radius: 8px;
        background: var(--panel);
        padding: .95rem;
        min-height: 118px;
        box-shadow: 0 8px 24px rgba(15, 23, 42, .05);
    }
    .concept-card h3 {
        margin: 0 0 .35rem;
        font-size: 1rem;
        letter-spacing: 0;
    }
    .concept-card p {
        margin: 0;
        color: var(--muted);
        font-size: .92rem;
    }
    .rag-border { border-top: 4px solid var(--rag); }
    .tag-border { border-top: 4px solid var(--tag); }
    .hybrid-border { border-top: 4px solid var(--hybrid); }
    .pipeline {
        display: grid;
        grid-template-columns: 1fr auto 1fr auto 1fr auto 1fr;
        gap: .55rem;
        align-items: center;
        margin: .6rem 0 1rem;
    }
    .flow-box {
        border: 1px solid var(--line);
        border-radius: 8px;
        background: #ffffff;
        padding: .75rem;
        text-align: center;
        min-height: 74px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .flow-title {
        color: var(--ink);
        font-weight: 700;
        font-size: .95rem;
    }
    .flow-caption {
        color: var(--muted);
        font-size: .78rem;
        margin-top: .18rem;
    }
    .arrow {
        color: #64748b;
        font-size: 1.4rem;
        text-align: center;
    }
.section-label {
    color: white;
    font-weight: 750;
    font-size: 1.02rem;
    margin: .2rem 0 .5rem;
}
    .route-pill {
        display: inline-block;
        border-radius: 999px;
        padding: .22rem .65rem;
        color: white;
        font-weight: 750;
        font-size: .82rem;
        letter-spacing: .03em;
    }
    .route-rag { background: var(--rag); }
    .route-tag { background: var(--tag); }
    .route-hybrid { background: var(--hybrid); }
.doc-card {
    border: 1px solid #2b3547;
    border-radius: 10px;
    padding: 1rem;
    margin-bottom: .8rem;
    background: #111827;
    box-shadow: 0 4px 14px rgba(0,0,0,.25);
    transition: 0.2s ease;
}

.doc-card:hover {
    border-color: #3b82f6;
    transform: translateY(-2px);
}

.doc-card strong {
    color: #ffffff;
    font-size: 1rem;
}

.doc-card p {
    color: #d1d5db;
    line-height: 1.6;
}

.doc-meta {
    color: #9ca3af;
    font-size: .78rem;
    margin-bottom: .45rem;
    text-transform: uppercase;
    letter-spacing: .03em;
}
    .doc-meta {
        color: var(--muted);
        font-size: .78rem;
        margin-bottom: .25rem;
    }
    .answer-box {
        border-left: 5px solid #2563eb;
        border-radius: 8px;
        padding: 1rem 1.1rem;
        background: #eff6ff;
        color: #172033;
        font-size: 1.02rem;
        line-height: 1.55;
    }
    .result-note {
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: .85rem 1rem;
        background: #f8fafc;
        color: var(--ink);
        margin: 1rem 0;
    }
    .result-note strong {
        color: #0f172a;
    }
    @media (max-width: 900px) {
        .concept-grid, .pipeline {
            grid-template-columns: 1fr;
        }
        .arrow {
            transform: rotate(90deg);
        }
    }
</style>
"""


SAMPLE_QUERIES = [
    "What does the EV Charger warranty cover?",
    "What troubleshooting steps are in the EV Charger installation guide?",
    "Summarize Shreya's overall customer activity including purchases, complaints, and warranty status.",
    "Which customers may require follow-up based on recent complaints and expiring warranties?",
    "Shreya's charger stopped working. Based on her warranty status and company replacement policy, is she eligible for replacement?",
    "Ananya requested a refund. Based on her order details and company refund policy, should the refund be approved?",
]


def render_header() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hero">
            <h1>RAG vs TAG - CRM Product Docs Assistant</h1>
            <p>Policy document retrieval meets exact CRM table retrieval in a presentation-ready enterprise AI demo.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_workflow() -> None:
    st.markdown(
        """
        <div class="pipeline">
            <div class="flow-box"><div class="flow-title">User Query</div><div class="flow-caption">Natural language shopping need</div></div>
            <div class="arrow">-></div>
            <div class="flow-box"><div class="flow-title">Query Router</div><div class="flow-caption">RAG, TAG, or Hybrid</div></div>
            <div class="arrow">-></div>
            <div class="flow-box"><div class="flow-title">RAG / TAG Pipelines</div><div class="flow-caption">Documents and SQL database</div></div>
            <div class="arrow">-></div>
            <div class="flow-box"><div class="flow-title">Grounded Answer</div><div class="flow-caption">Human-ready response with evidence</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def schema_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Table": "customers",
                "Columns": "customer_id, name, city",
                "Purpose": "Customer master data",
            },
            {
                "Table": "orders",
                "Columns": "order_id, customer_id, product, purchase_date, amount",
                "Purpose": "Purchase history and order amount",
            },
            {
                "Table": "support_tickets",
                "Columns": "ticket_id, customer_id, issue, status",
                "Purpose": "Customer complaints and ticket status",
            },
            {
                "Table": "warranty",
                "Columns": "product, warranty_months",
                "Purpose": "Warranty duration by product",
            },
        ]
    )


def render_data_sources() -> None:
    left, right = st.columns(2, gap="large")

    with left:
        st.markdown('<div class="section-label">TAG Database Tables</div>', unsafe_allow_html=True)
        st.caption("Structured CRM data used for SQL/table reasoning.")
        st.dataframe(schema_dataframe(), hide_index=True, use_container_width=True)

        customers_tab, orders_tab, tickets_tab, warranty_tab = st.tabs(
            ["customers", "orders", "support_tickets", "warranty"]
        )
        with customers_tab:
            st.dataframe(run_select_query("SELECT * FROM customers ORDER BY customer_id"), hide_index=True, use_container_width=True)
        with orders_tab:
            st.dataframe(run_select_query("SELECT * FROM orders ORDER BY order_id"), hide_index=True, use_container_width=True)
        with tickets_tab:
            st.dataframe(run_select_query("SELECT * FROM support_tickets ORDER BY ticket_id"), hide_index=True, use_container_width=True)
        with warranty_tab:
            st.dataframe(run_select_query("SELECT * FROM warranty ORDER BY product"), hide_index=True, use_container_width=True)

    with right:
        st.markdown('<div class="section-label">RAG Policy Documents</div>', unsafe_allow_html=True)
        st.caption("Unstructured policy and guide documents used for document retrieval.")
        st.caption(f"Document store: `{DOCX_PATH}`")
        docs = load_documents()
        for doc in docs:
            st.markdown(
                f"""
                <div class="doc-card">
                    <div class="doc-meta">{doc['source']} - {doc['document_type']}</div>
                    <strong>{doc['title']}</strong>
                     <p>{doc['text']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_sidebar() -> str:
    with st.sidebar:
        st.header("Demo Controls")
        st.caption("Pick a sample query or type your own. The app will visibly route it through RAG, TAG, or both.")
        for index, query in enumerate(SAMPLE_QUERIES):
            if st.button(query, key=f"sample_{index}", use_container_width=True):
                st.session_state["query"] = query

        st.divider()
        counts = table_counts()
        docs_count = len(load_documents())
        st.metric("Customers", counts["customers"])
        st.metric("Orders", counts["orders"])
        st.metric("Policy Docs", docs_count)

        st.divider()
        st.caption("OpenAI is optional. Without `OPENAI_API_KEY`, the demo uses deterministic local generation.")

    return st.session_state.get("query", SAMPLE_QUERIES[-1])


def render_route(decision) -> None:
    route_class = {
        "RAG": "route-rag",
        "TAG": "route-tag",
        "HYBRID": "route-hybrid",
    }[decision.route]
    st.markdown('<div class="section-label">2. Query Router Decision</div>', unsafe_allow_html=True)
    st.markdown(f'<span class="route-pill {route_class}">{decision.route}</span>', unsafe_allow_html=True)
    st.write(decision.explanation)
    score_df = pd.DataFrame(
        [{"Signal Type": "RAG semantic signals", "Score": decision.rag_score}, {"Signal Type": "TAG structured signals", "Score": decision.tag_score}]
    )
    st.dataframe(score_df, hide_index=True, use_container_width=True)


def render_result_overview(route: str) -> None:
    if route == "HYBRID":
        text = "This query needs both RAG document evidence and TAG database facts."
    elif route == "TAG":
        text = "This query needs TAG because it asks for exact database facts."
    else:
        text = "This query needs RAG because it asks for product knowledge from documents."

    st.markdown(
        f"""
        <div class="result-note">
            <strong>Answer Path:</strong> {route}<br>
            {text}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_documents(documents: list[RetrievedDocument], show_heading: bool = True) -> None:
    if not documents:
        st.info("No RAG documents were needed for this query.")
        return
    if show_heading:
        st.markdown('<div class="section-label">RAG Evidence: Retrieved Documents</div>', unsafe_allow_html=True)
        st.caption("These are the unstructured document snippets used to support the answer.")
    for doc in documents:
        st.markdown(
            f"""
            <div class="doc-card">
                <div class="doc-meta">{doc.source} - {doc.product_name} - relevance score {doc.score}</div>
                <strong>{doc.title}</strong><br>
                {doc.text}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_tag(tag_result: TagResult | None, show_heading: bool = True) -> None:
    if tag_result is None:
        st.info("No TAG SQL query was needed for this query.")
        return
    if show_heading:
        st.markdown('<div class="section-label">TAG Step 1: Generated SQL</div>', unsafe_allow_html=True)
        st.caption("Natural language was converted into this SQL query.")
    st.code(tag_result.sql, language="sql")


def render_database_result(tag_result: TagResult | None) -> None:
    if tag_result is None:
        st.info("No database execution was needed for this query.")
        return
    st.caption("These are the exact rows returned from the SQLite database.")
    if tag_result.dataframe.empty:
        st.warning("The SQL query ran successfully, but no matching rows were found.")
    else:
        st.dataframe(tag_result.dataframe, hide_index=True, use_container_width=True)


def render_method_tabs(query: str, route: str, tag_result: TagResult | None, documents: list[RetrievedDocument], final_answer: str) -> None:
    st.markdown('<div class="section-label">How This Answer Was Generated</div>', unsafe_allow_html=True)
    step1, step2, step3 = st.tabs(["1. Query Synthesis", "2. Query Execution", "3. Answer Generation"])

    with step1:
        st.markdown("**User query**")
        st.info(query)
        st.markdown("**Selected method**")
        st.write(route)
        if tag_result is not None:
            st.markdown("**Generated SQL**")
            render_tag(tag_result, show_heading=False)
        if documents:
            st.markdown("**RAG retrieval target**")
            st.write("Search the document knowledge file for product suitability, reviews, and policy notes.")

    with step2:
        if tag_result is not None:
            st.markdown("**TAG database execution result**")
            render_database_result(tag_result)
        if documents:
            st.markdown("**RAG retrieved document chunks**")
            render_documents(documents, show_heading=False)

    with step3:
        st.markdown("**Answer generation input**")
        if tag_result is not None and not tag_result.dataframe.empty:
            st.write("Structured database rows were combined with the user question.")
        if documents:
            st.write("Retrieved RAG document snippets were added as evidence.")
        st.markdown("**Generated answer**")
        st.markdown(f'<div class="answer-box">{final_answer}</div>', unsafe_allow_html=True)


def main() -> None:
    ensure_database()

    render_header()

    # Sidebar
    default_query = render_sidebar()

    # Tabs
    assistant_tab, data_tab = st.tabs(
        ["AI Assistant", "Data Sources"]
    )

    # =================================
    # AI Assistant Tab
    # =================================
    with assistant_tab:

        st.divider()

        st.markdown(
            '<div class="section-label">1. User Query</div>',
            unsafe_allow_html=True,
        )

        query = st.text_area(
            "Ask the CRM Product Docs Assistant",
            value=default_query,
            height=90,
            label_visibility="collapsed",
            key="query",
        )

        run_clicked = st.button(
            "Run AI Assistant",
            type="primary",
            use_container_width=True,
        )

        if run_clicked:
            st.session_state["last_run_query"] = query

        # Only continue if query was run
        if st.session_state.get("last_run_query") == query:

            decision = route_query(query)

            rag_docs: list[RetrievedDocument] = []
            tag_result: TagResult | None = None

            # RAG
            if decision.route in {"RAG", "HYBRID"}:
                rag_docs = retrieve_documents(query)

            # TAG
            if decision.route in {"TAG", "HYBRID"}:
                tag_result = run_tag_pipeline(query)

            final_answer, _, _ = generate_final_answer(
                query=query,
                docs=rag_docs,
                tag_df=tag_result.dataframe if tag_result else None,
            )

            # Final Answer
            st.markdown(
                '<div class="section-label">Final AI Response</div>',
                unsafe_allow_html=True,
            )

            st.markdown(
                f'<div class="answer-box">{final_answer}</div>',
                unsafe_allow_html=True,
            )

            # Detailed Method Tabs
            render_method_tabs(
                query,
                decision.route,
                tag_result,
                rag_docs,
                final_answer,
            )

    # =================================
    # Data Sources Tab
    # =================================
    with data_tab:

        st.markdown(
            '<div class="section-label">Enterprise Knowledge Sources</div>',
            unsafe_allow_html=True,
        )

        st.caption(
            "Structured SQL tables for TAG and policy documents for RAG."
        )

        render_data_sources()


if __name__ == "__main__":
    main()