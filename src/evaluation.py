"""
Evaluation module.

Two evaluation tracks, matching the abstract's claims:

1. Summarization quality: ROUGE-1/2/L and BLEU against reference
   (gold-standard) summaries.

2. Decision-support accuracy: precision/recall/F1 of recommended
   tests against expert-annotated "correct" tests for each report.
"""

import re

from rouge_score import rouge_scorer
import sacrebleu

_ACRONYM_PATTERN = re.compile(r"\(([A-Z0-9/&-]{2,10})\)\s*$")


def _normalize_test_name(text):
    """
    "Complete Blood Count (CBC)" and "CBC" are the same test. If a name
    ends in a parenthetical acronym, the acronym is used for comparison.
    """
    text = text.strip()
    match = _ACRONYM_PATTERN.search(text)
    if match:
        return match.group(1).lower()
    return text.lower()


def evaluate_summary(generated_summary, reference_summary):
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge_scores = scorer.score(reference_summary, generated_summary)

    bleu = sacrebleu.sentence_bleu(generated_summary, [reference_summary])

    return {
        "rouge1_f": round(rouge_scores["rouge1"].fmeasure, 4),
        "rouge2_f": round(rouge_scores["rouge2"].fmeasure, 4),
        "rougeL_f": round(rouge_scores["rougeL"].fmeasure, 4),
        "bleu": round(bleu.score, 2),
    }


def evaluate_test_recommendations(recommended_tests, gold_standard_tests):
    """
    recommended_tests: list[str] -- tests the system suggested
    gold_standard_tests: list[str] -- expert-annotated correct tests

    Returns precision, recall, F1 (set-based, acronym-aware matching).
    """
    recommended_set = set(_normalize_test_name(t) for t in recommended_tests)
    gold_set = set(_normalize_test_name(t) for t in gold_standard_tests)

    if not recommended_set and not gold_set:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not recommended_set:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    if not gold_set:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    true_positives = len(recommended_set & gold_set)
    precision = true_positives / len(recommended_set)
    recall = true_positives / len(gold_set)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
    }


def evaluate_groundedness_rate(validated_items):
    """
    validated_items: list of items that have gone through
    safety_validation.validate_items (each has an item['validation']['grounded'] bool).
    Returns the fraction of items that were grounded.
    """
    if not validated_items:
        return 0.0
    grounded_count = sum(1 for item in validated_items if item["validation"]["grounded"])
    return round(grounded_count / len(validated_items), 3)


if __name__ == "__main__":
    gen = "Patient shows signs of chest pain and possible cardiac involvement, ECG recommended."
    ref = "The patient has chest pain suggestive of cardiac origin; an ECG should be performed."
    print(evaluate_summary(gen, ref))
    print(evaluate_test_recommendations(["ECG", "Troponin blood test"], ["ECG", "Chest X-ray"]))