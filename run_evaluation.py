"""
Run this once you've built data/eval/eval_set.csv with columns:
    report_text, reference_summary, gold_tests (semicolon-separated)

It runs every report through the full pipeline and reports:
  - average ROUGE-1/2/L and BLEU (summarization quality)
  - average precision/recall/F1 for test recommendations
  - overall groundedness rate (hallucination check)

Usage: python run_evaluation.py
"""

import time
import pandas as pd
from src.pipeline import MedicalRAGPipeline
from src.evaluation import evaluate_summary, evaluate_test_recommendations, evaluate_groundedness_rate

EVAL_SET_PATH = "data/eval/eval_set.csv"


def main():
    df = pd.read_csv(EVAL_SET_PATH)
    pipeline = MedicalRAGPipeline()

    summary_scores, test_scores, all_validated_items = [], [], []

    for i, row in df.iterrows():
        result = pipeline.run(row["report_text"])
        time.sleep(20)  # stay under Groq's 8000 tokens-per-minute limit

        summary_scores.append(evaluate_summary(result["summary"], row["reference_summary"]))

        recommended_tests = [t["test"] for t in result["tests"]]
        print(f"  Report {i+1} recommended: {recommended_tests}")
        print(f"  Report {i+1} gold:        {[] if pd.isna(row['gold_tests']) else str(row['gold_tests']).split(';')}")
        gold_tests = [] if pd.isna(row["gold_tests"]) else str(row["gold_tests"]).split(";")
        test_scores.append(evaluate_test_recommendations(recommended_tests, gold_tests))

        all_validated_items.extend(result["precautions"])
        all_validated_items.extend(result["tests"])

    summary_df = pd.DataFrame(summary_scores)
    test_df = pd.DataFrame(test_scores)

    print("\n=== Summarization Quality (avg) ===")
    print(summary_df.mean(numeric_only=True))

    print("\n=== Test Recommendation Accuracy (avg) ===")
    print(test_df.mean(numeric_only=True))

    print("\n=== Groundedness Rate (all precautions + tests) ===")
    print(evaluate_groundedness_rate(all_validated_items))


if __name__ == "__main__":
    main()