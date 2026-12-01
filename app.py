"""
Streamlit interface for the RAG-Based Medical Report Summarization
system with Clinical Decision Support and Test Recommendations.

Run with: streamlit run app.py
"""

import streamlit as st
from src.pipeline import MedicalRAGPipeline
from src.document_reader import extract_text

st.set_page_config(page_title="Medical Report RAG Assistant", layout="wide")


@st.cache_resource
def load_pipeline():
    return MedicalRAGPipeline()


def render_validation_badge(validation, is_test=False):
    grounded = validation.get("grounded", False)
    score = validation.get("entailment_score", 0.0)
    badge = "🟢 Grounded" if grounded else "🟠 Unverified"
    text = f"{badge} (entailment: {score})"
    if is_test and "rule_verified" in validation:
        rule_badge = "✅ KB-verified" if validation["rule_verified"] else "⚠️ Not in KB"
        text += f" · {rule_badge}"
    return text


def get_report_input():
    """
    Lets the user either paste report text directly or upload a PDF/.docx
    file. Returns (report_text, tables) -- tables is a list of extracted
    table structures (empty list if pasting text, or if the uploaded file
    had no tables), used for lab-value analysis in the pipeline.
    """
    input_mode = st.radio(
        "How do you want to provide the report?",
        ["Paste text", "Upload file (PDF or Word)"],
        horizontal=True,
    )

    if input_mode == "Paste text":
        text = st.text_area(
            "Paste or type the patient report below:",
            height=200,
            placeholder="45-year-old male presents with intermittent chest pain radiating to the left arm...",
        )
        return text, []

    uploaded_file = st.file_uploader(
        "Upload a patient report (.pdf or .docx)",
        type=["pdf", "docx"],
    )
    if uploaded_file is None:
        return "", []

    with st.spinner("Extracting text and tables from file..."):
        text, tables, error = extract_text(uploaded_file)

    if error:
        st.error(error)
        return "", []

    with st.expander("Preview extracted text"):
        st.text(text[:2000] + ("..." if len(text) > 2000 else ""))

    if tables:
        with st.expander(f"Preview extracted tables ({len(tables)} found)"):
            for i, table in enumerate(tables):
                st.caption(f"Table {i + 1}")
                st.table(table)

    return text, tables


def main():
    st.title("🩺 RAG-Based Medical Report Summarization")
    st.caption(
        "Clinical Decision Support and Test Recommendations — "
        "assistive tool only, not a diagnostic system."
    )
    st.warning(
        "⚠️ This system provides decision-support suggestions for clinician review. "
        "It is not a substitute for professional medical judgment."
    )

    with st.spinner("Loading pipeline (first run builds the retrieval index)..."):
        pipeline = load_pipeline()

    st.subheader("Patient Report")
    report_text, tables = get_report_input()

    if st.button("Analyze Report", type="primary") and report_text.strip():
        with st.spinner("Extracting entities, retrieving guidelines, generating output..."):
            result = pipeline.run(report_text, tables=tables)

        st.divider()

        st.subheader("Extracted Clinical Entities")
        st.write(", ".join(result["entities"]) if result["entities"] else "None detected")
        if result.get("lab_derived_entities"):
            st.caption(
                f"↳ From lab values: {', '.join(result['lab_derived_entities'])}"
            )

        tab_summary, tab_precautions, tab_tests = st.tabs(
            ["📄 Summary", "⚠️ Precautions", "🧪 Recommended Tests"]
        )

        with tab_summary:
            st.write(result["summary"])
            with st.expander("Retrieved guideline sources used"):
                for source_id in result["retrieved_sources"]:
                    st.code(source_id)

        with tab_precautions:
            if not result["precautions"]:
                st.info("No precautions generated.")
            for p in result["precautions"]:
                st.markdown(f"**{p.get('precaution', '')}**")
                st.caption(f"Source: {p.get('source', 'n/a')} · {p.get('rationale', '')}")
                st.write(render_validation_badge(p.get("validation", {})))
                st.divider()

        with tab_tests:
            if not result["tests"]:
                st.info("No tests recommended.")
            for t in result["tests"]:
                st.markdown(f"**{t.get('test', '')}**")
                st.caption(f"Source: {t.get('source', 'n/a')} · {t.get('rationale', '')}")
                st.write(render_validation_badge(t.get("validation", {}), is_test=True))
                st.divider()


if __name__ == "__main__":
    main()