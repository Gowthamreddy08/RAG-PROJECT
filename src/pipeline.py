"""
End-to-end pipeline orchestrator.
"""

import re

from src.ner import ClinicalEntityExtractor
from src.knowledge_base import StructuredKnowledgeBase
from src.retrieval import HybridRetriever
from src.lab_analysis import LabValueAnalyzer
from src.llm_pipeline import summarize_report, generate_decision_support, recommend_tests
from src.safety_validation import validate_items

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are",
    "should", "must", "be", "until", "that", "with", "as", "by", "this", "if",
    "it", "at", "from", "has", "have", "been", "than", "may", "can", "not",
}


def _keywords(text):
    words = set()
    for w in text.split():
        w = w.lower().strip(".,;:()")
        if len(w) > 3 and w.endswith("s"):
            w = w[:-1]
        words.add(w)
    return words - _STOPWORDS


def _filter_relevant_chunks(report_text, retrieved_chunks, min_overlap=2):
    report_words = _keywords(report_text)
    filtered = []
    for cid, chunk in retrieved_chunks:
        overlap = len(report_words & _keywords(chunk))
        if overlap >= min_overlap:
            filtered.append((cid, chunk))
    return filtered if filtered else retrieved_chunks


def _build_kb_premise(field_value, rationale, is_precaution=False):
    """
    Builds a full-sentence groundedness premise for a KB-sourced item.

    Test-name fields (e.g. "CBC") are noun phrases, so appending
    "... is recommended" produces grammatical text. Precaution fields
    are ALREADY full imperative sentences (e.g. "Rule out anemia as a
    cause"), so they are appended as their own sentence instead.
    """
    if not isinstance(rationale, str) or not rationale.strip():
        return field_value

    clean_rationale = rationale.strip().rstrip(".")
    clean_field = field_value.strip().rstrip(".")

    if is_precaution:
        return f"{clean_rationale}. {clean_field}."

    return f"{clean_rationale}. Therefore, {clean_field[0].lower() + clean_field[1:]} is recommended."


def _attach_kb_source_ids(kb_matches):
    """
    Gives each structured-KB row TWO real, resolvable source IDs --
    one for its precaution text, one for its recommended-test text.
    """
    kb_matches_with_ids = []
    kb_chunk_lookup = {}
    for i, m in enumerate(kb_matches):
        slug = re.sub(r"\s+", "_", m["condition_or_symptom"].strip().lower())
        precaution_id = f"kb::precaution::{slug}::{i}"
        test_id = f"kb::test::{slug}::{i}"
        kb_chunk_lookup[precaution_id] = _build_kb_premise(m["precaution"], m["rationale"], is_precaution=True)
        kb_chunk_lookup[test_id] = _build_kb_premise(m["recommended_test"], m["rationale"], is_precaution=False)
        kb_matches_with_ids.append({
            **m,
            "precaution_source_id": precaution_id,
            "test_source_id": test_id,
        })
    return kb_matches_with_ids, kb_chunk_lookup


_ACRONYM_PATTERN = re.compile(r"\(([A-Z0-9/&-]{2,10})\)\s*$")


def _normalize_for_dedup(text, item_key):
    """
    For TESTS: if the name ends in a parenthetical acronym, e.g.
    "Complete Blood Count (CBC)", the acronym ("cbc") is the dedup key,
    so it matches a bare "CBC" from another source.
    Different-specificity names are deliberately NOT merged, e.g.
    "Renal function test" and "Renal function test (serum creatinine
    and eGFR)" stay separate (the parenthetical is not an acronym).
    """
    text = text.strip()
    if item_key == "test":
        match = _ACRONYM_PATTERN.search(text)
        if match:
            return match.group(1).lower()
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _dedupe_items(items, item_key):
    """
    Drops duplicate recommendations that mean the same thing even if
    they came from different sources or use acronym/full-name wording.
    Keeps the first occurrence.
    """
    seen = set()
    deduped = []
    for item in items:
        normalized = _normalize_for_dedup(item.get(item_key, ""), item_key)
        if normalized and normalized not in seen:
            seen.add(normalized)
            deduped.append(item)
    return deduped


def _is_redundant_test(test_name, tested_labs):
    """
    True if this suggested test corresponds to a lab already measured
    AND already normal in this report.
    """
    test_lower = test_name.lower()
    for lab_name, status in tested_labs.items():
        if status == "normal" and (lab_name in test_lower or test_lower in lab_name):
            return True
    return False


class MedicalRAGPipeline:
    def __init__(self):
        print("[pipeline] Loading NER extractor...")
        self.ner = ClinicalEntityExtractor()
        print("[pipeline] Loading structured knowledge base...")
        self.kb = StructuredKnowledgeBase()
        print("[pipeline] Loading lab value analyzer...")
        self.lab_analyzer = LabValueAnalyzer()
        print("[pipeline] Loading hybrid retriever (this builds the index on first run)...")
        self.retriever = HybridRetriever()
        print("[pipeline] Ready.")

    def run(self, report_text, tables=None, top_k=None):
        entities = set(self.ner.extract(report_text))
        lab_entities = self.lab_analyzer.analyze(report_text, tables=tables)
        entities |= lab_entities
        entities = sorted(entities)

        tested_labs = self.lab_analyzer.get_tested_labs(report_text, tables=tables)

        query = report_text if not entities else " ".join(entities)
        if top_k is None:
            top_k = max(3, min(len(entities), 8))
        retrieved_chunks = self.retriever.retrieve(query, top_k=top_k)
        chunk_lookup = {cid: chunk for cid, chunk in retrieved_chunks}

        relevant_chunks = _filter_relevant_chunks(report_text, retrieved_chunks)

        kb_matches = self.kb.lookup(entities)
        kb_matches_with_ids, kb_chunk_lookup = _attach_kb_source_ids(kb_matches)
        valid_tests_set = self.kb.valid_tests_for_entities(entities)

        full_chunk_lookup = {**chunk_lookup, **kb_chunk_lookup}

        summary = summarize_report(report_text, relevant_chunks)
        precautions = generate_decision_support(report_text, entities, relevant_chunks, kb_matches_with_ids)
        tests = recommend_tests(report_text, entities, relevant_chunks, kb_matches_with_ids)
        print(f"[pipeline] RAW precautions ({len(precautions)}): {precautions}")
        print(f"[pipeline] RAW tests ({len(tests)}): {tests}")

        precautions = _dedupe_items(precautions, "precaution")
        tests = _dedupe_items(tests, "test")
        tests = [t for t in tests if not _is_redundant_test(t.get("test", ""), tested_labs)]

        validated_precautions = validate_items(
            precautions, full_chunk_lookup, item_key="precaution"
        )
        validated_tests = validate_items(
            tests, full_chunk_lookup, valid_tests_set=valid_tests_set, item_key="test"
        )

        return {
            "entities": entities,
            "lab_derived_entities": sorted(lab_entities),
            "summary": summary,
            "precautions": validated_precautions,
            "tests": validated_tests,
            "retrieved_sources": [cid for cid, _ in relevant_chunks],
        }


if __name__ == "__main__":
    pipeline = MedicalRAGPipeline()
    sample_report = (
        "45-year-old male presents with intermittent chest pain radiating to the left arm, "
        "mild shortness of breath, and low-grade fever for two days. No prior cardiac history."
    )
    result = pipeline.run(sample_report)
    import json
    print(json.dumps(result, indent=2))