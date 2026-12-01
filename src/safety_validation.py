"""
Safety-Validation Layer.

Two independent checks are applied to every LLM-generated claim
(precaution or test recommendation) before it is shown to the user:

1. Groundedness check (NLI): does the cited source actually entail
   the claim?
2. Rule-based cross-check: for tests, verify the suggestion appears
   in the structured KB's valid-test set.

Items with no resolvable source, or with entailment below
REJECT_ENTAILMENT_THRESHOLD, are dropped entirely.

Premise selection for GUIDELINE-FILE sources (e.g. "respiratory_
guideline.txt::0") does two additional things beyond plain
keyword-overlap sentence selection, neither of which applies to
KB-sourced premises (kb::...):

  1. Weak-candidate filtering: title lines ("Guideline: ..."),
     filename-like text, and very short fragments are excluded from
     consideration before scoring, so they can never be selected as
     the premise.

  2. Context window for multi-clause claims: when the LLM's claim
     combines multiple guideline points into one longer, compound
     recommendation (detected heuristically: contains " and ", or has
     more than 10 keyword-bearing words), the premise includes the
     best-matching sentence PLUS its immediate neighbor, instead of a
     single isolated sentence.

check_groundedness now returns the actual premise text it scored
against (as a 3rd return value), purely for diagnostic logging in
validate_items -- this does not change scoring, thresholds, or which
items pass/fail, only what gets printed when an item is dropped.

KNOWN LIMITATION (confirmed by direct testing, not fixed by the above):
when two different sentences in a guideline BOTH mention the claim's
key terms, but one is topically about a different stage of care,
keyword-overlap counting -- raw or normalized -- cannot reliably tell
them apart. Fixing this would require semantic (embedding-based)
similarity instead of keyword counting, which is a larger change than
this fix's scope.
"""

from transformers import pipeline as hf_pipeline
import re

NLI_MODEL = "roberta-large-mnli"
_nli_pipeline = None

REJECT_ENTAILMENT_THRESHOLD = 0.10

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are",
    "should", "must", "be", "until", "that", "with", "as", "by", "this", "if",
    "it", "at", "from", "has", "have", "been", "than", "may", "can",
}

_WEAK_CANDIDATE_PREFIXES = ("guideline:", "source:", "title:")
_FILENAME_PATTERN = re.compile(r"\.(txt|pdf|docx)\b", re.IGNORECASE)
_MIN_CANDIDATE_WORDS = 6
_MULTI_CLAUSE_WORD_THRESHOLD = 10


def _get_nli_pipeline():
    global _nli_pipeline
    if _nli_pipeline is None:
        _nli_pipeline = hf_pipeline("text-classification", model=NLI_MODEL, top_k=None)
    return _nli_pipeline


def _split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n\s*\n+", text) if s.strip()]


def _keywords(text):
    words = set()
    for w in text.split():
        w = w.lower().strip(".,;:()")
        if len(w) > 3 and w.endswith("s"):
            w = w[:-1]
        words.add(w)
    return words - _STOPWORDS


def _is_weak_candidate(sentence):
    text = sentence.strip()
    if not text:
        return True
    lowered = text.lower()
    if lowered.startswith(_WEAK_CANDIDATE_PREFIXES):
        return True
    if _FILENAME_PATTERN.search(lowered):
        return True
    if len(text.split()) < _MIN_CANDIDATE_WORDS:
        return True
    return False


def _is_multi_clause_claim(claim_text, hyp_words):
    return (" and " in claim_text.lower()) or (len(hyp_words) > _MULTI_CLAUSE_WORD_THRESHOLD)


def _select_best_premise_sentence(source_chunk_text, claim_text, filter_weak=False, allow_window=False):
    sentences = _split_sentences(source_chunk_text)

    if filter_weak:
        strong = [s for s in sentences if not _is_weak_candidate(s)]
        if strong:
            sentences = strong

    if len(sentences) <= 1:
        return sentences[0] if sentences else source_chunk_text

    hyp_words = _keywords(claim_text)
    if not hyp_words:
        return sentences[0]

    best_idx, best_overlap = 0, -1
    for i, sentence in enumerate(sentences):
        overlap = len(hyp_words & _keywords(sentence))
        if overlap > best_overlap:
            best_overlap = overlap
            best_idx = i

    premise = sentences[best_idx]

    if allow_window and _is_multi_clause_claim(claim_text, hyp_words) and best_idx + 1 < len(sentences):
        premise = f"{premise} {sentences[best_idx + 1]}"

    return premise


def _to_declarative(claim_text, item_key):
    text = claim_text.strip().rstrip(".")
    if not text:
        return claim_text
    if item_key == "precaution":
        return f"The patient should {text[0].lower() + text[1:]}."
    if item_key == "test":
        return f"The patient should undergo {text}."
    return claim_text


def _normalize_slug(text):
    return re.sub(r"[\s\-]+", "_", text.strip().lower())


def _resolve_source_text(source_id, chunk_lookup):
    if source_id in chunk_lookup:
        return chunk_lookup[source_id]

    base_id = source_id.split("::")[0]
    for key, text in chunk_lookup.items():
        if key.split("::")[0] == base_id:
            return text

    if source_id.startswith("kb::"):
        parts = source_id.split("::")
        if len(parts) >= 2:
            target_slug = _normalize_slug(parts[1])
            for key, text in chunk_lookup.items():
                if key.startswith("kb::"):
                    key_parts = key.split("::")
                    if len(key_parts) >= 2 and _normalize_slug(key_parts[1]) == target_slug:
                        return text

    return ""


def check_groundedness(claim_text, source_chunk_text, item_key="precaution", source_id=""):
    """
    Returns (is_grounded: bool, entailment_score: float, premise_used: str).
    premise_used is returned purely for diagnostic logging -- callers
    that don't need it can ignore the third value.
    """
    if not source_chunk_text:
        return False, 0.0, ""

    is_kb_source = source_id.startswith("kb::")
    premise = _select_best_premise_sentence(
        source_chunk_text,
        claim_text,
        filter_weak=not is_kb_source,
        allow_window=not is_kb_source,
    )
    hypothesis = _to_declarative(claim_text, item_key)

    nli = _get_nli_pipeline()
    input_pair = f"{premise[:512]}</s></s>{hypothesis}"
    try:
        results = nli(input_pair)[0]
        scores = {r["label"].upper(): r["score"] for r in results}
        entailment_score = scores.get("ENTAILMENT", 0.0)
        is_grounded = entailment_score >= 0.5
        return is_grounded, entailment_score, premise
    except Exception as e:
        print(f"[safety_validation] NLI check failed: {e}")
        return False, 0.0, premise


def rule_check_test(test_name, valid_tests_set):
    return test_name.strip().lower() in valid_tests_set


def validate_items(items, chunk_lookup, valid_tests_set=None, item_key="precaution"):
    validated = []
    for item in items:
        claim_text = item.get(item_key, "")
        source_id = item.get("source", "")
        source_text = _resolve_source_text(source_id, chunk_lookup)

        if not source_text:
            print(f"[safety_validation] UNRESOLVED SOURCE | claim={claim_text!r} | source_id={source_id!r}")
            continue

        is_grounded, score, premise_used = check_groundedness(claim_text, source_text, item_key=item_key, source_id=source_id)

        if score < REJECT_ENTAILMENT_THRESHOLD:
            print(f"[safety_validation] DROPPED | score={score:.3f} | claim={claim_text!r} | source_id={source_id!r} | premise_used={premise_used!r}")
            continue

        validation = {
            "grounded": is_grounded,
            "entailment_score": round(score, 3),
        }

        if item_key == "test" and valid_tests_set is not None:
            validation["rule_verified"] = rule_check_test(claim_text, valid_tests_set)

        item["validation"] = validation
        validated.append(item)

    return validated