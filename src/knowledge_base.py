"""
Structured Knowledge Base module.

This is the rule-based counterpart to the free-text guideline retrieval.
It stores explicit symptom -> recommended test / precaution / rationale
mappings, and is used both to enrich generation and to validate the
LLM's output in the safety layer (rule-based cross-check).
"""

import pandas as pd


class StructuredKnowledgeBase:
    def __init__(self, kb_path="data/structured_kb/symptom_test_map.csv"):
        self.df = pd.read_csv(kb_path)

    def lookup(self, entities):
        """
        Given a list of extracted entities, return all matching rows
        (recommended tests, precautions, rationale) from the structured KB.
        """
        entities_lower = [e.lower() for e in entities]
        matches = self.df[self.df["condition_or_symptom"].str.lower().isin(entities_lower)]
        return matches.to_dict(orient="records")

    def valid_tests_for_entities(self, entities):
        """
        Returns the set of tests that are considered clinically
        justified for the given entities, per the structured KB.
        Used by the safety-validation layer to flag LLM-suggested
        tests that have no basis in the structured data.
        """
        matches = self.lookup(entities)
        return set(m["recommended_test"].lower() for m in matches)


if __name__ == "__main__":
    kb = StructuredKnowledgeBase()
    print(kb.lookup(["chest pain", "fever"]))
    print(kb.valid_tests_for_entities(["chest pain", "fever"]))
