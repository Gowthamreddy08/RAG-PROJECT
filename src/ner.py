"""
Clinical Named-Entity Recognition module.

Uses scispaCy's biomedical NER model when installed, otherwise falls
back to keyword matching against the structured knowledge base.

Rules applied on top of plain keyword matching:
1. Negation: "no chest pain" does NOT extract "chest pain".
2. Hedging: "possible hypertension" / "suspected anemia" does NOT
   extract the condition (a suspected finding is not a confirmed one).
   Hedge scope is deliberately NARROW (last few words before the term,
   same sentence only), unlike negation which can span a list.
3. Blood pressure staging (deterministic):
     Stage 3 (>=180 or >=120)  -> always fires
     Stage 2 (>=140 or >=90)   -> fires on its own
     Stage 1 (>=130 or >=80)   -> BORDERLINE: fires only if the report
                                  also positively mentions hypertension
                                  or says the reading was persistent /
                                  repeated / confirmed.
"""

import re
import pandas as pd

SCISPACY_MODEL = "en_core_sci_md"

_BP_PATTERN = re.compile(r"\b(\d{2,3})\s*/\s*(\d{2,3})\b")

_NEGATION_CUES = [
    "no", "denies", "denied", "without", "negative for",
    "not", "absent", "ruled out", "rules out", "free of",
]

_HEDGE_CUES = [
    "possible", "possibly", "suspected", "suspect", "likely", "probable",
    "probably", "may have", "might have", "cannot rule out", "cannot exclude",
]

_HYPERTENSION_TERMS = ["hypertension", "high blood pressure"]

_CORROBORATION_WORDS = [
    "persistent", "persistently", "repeated", "repeat", "confirmed",
    "sustained", "consistently",
]

_STAGE1 = (130, 80)
_STAGE2 = (140, 90)
_STAGE3 = (180, 120)


class ClinicalEntityExtractor:
    def __init__(self, kb_path="data/structured_kb/symptom_test_map.csv"):
        self.kb_df = pd.read_csv(kb_path)
        self.known_terms = sorted(
            set(self.kb_df["condition_or_symptom"].str.lower().tolist()),
            key=len,
            reverse=True,
        )
        self.nlp = self._try_load_scispacy()

    def _try_load_scispacy(self):
        try:
            import spacy
            return spacy.load(SCISPACY_MODEL)
        except Exception:
            print(
                f"[ner] scispaCy model '{SCISPACY_MODEL}' not available -- "
                "falling back to keyword matching against the structured KB. "
                "See README to install the real model."
            )
            return None

    def _is_negated(self, report_lower, match_start, window=60):
        start = max(0, match_start - window)
        preceding = report_lower[start:match_start]
        segments = re.split(r"[.;]|\bbut\b|\bhowever\b", preceding)
        current_clause = segments[-1] if segments else preceding
        return any(
            re.search(r"\b" + re.escape(cue) + r"\b", current_clause)
            for cue in _NEGATION_CUES
        )

    def _is_hedged(self, report_lower, match_start):
        """
        True if a hedge cue sits IMMEDIATELY before the term (within the
        same sentence). Window is tiny on purpose: 2 words for normal
        cues ("possible hypertension", "suspected early hypertension",
        "may have hypertension"), 3 words for "cannot rule out". This
        stops "possible anemia with fatigue and chest pain" from
        hedging every term in the list.
        """
        same_sentence = re.split(r"[.;]", report_lower[:match_start])[-1]
        words = same_sentence.split()
        for cue in _HEDGE_CUES:
            n = max(2, len(cue.split()))
            window = " ".join(words[-n:])
            if re.search(r"\b" + re.escape(cue) + r"\b", window):
                return True
        return False

    def _hypertension_explicitly_negated(self, report_lower):
        for term in _HYPERTENSION_TERMS:
            idx = report_lower.find(term)
            while idx != -1:
                if self._is_negated(report_lower, idx):
                    return True
                idx = report_lower.find(term, idx + 1)
        return False

    def _hypertension_positively_mentioned(self, report_lower):
        for term in _HYPERTENSION_TERMS:
            idx = report_lower.find(term)
            while idx != -1:
                if not self._is_negated(report_lower, idx) and not self._is_hedged(report_lower, idx):
                    return True
                idx = report_lower.find(term, idx + 1)
        return False

    def _has_corroboration_words(self, report_lower):
        return any(re.search(r"\b" + w + r"\b", report_lower) for w in _CORROBORATION_WORDS)

    @staticmethod
    def _bp_stage(systolic, diastolic):
        if systolic >= _STAGE3[0] or diastolic >= _STAGE3[1]:
            return 3
        if systolic >= _STAGE2[0] or diastolic >= _STAGE2[1]:
            return 2
        if systolic >= _STAGE1[0] or diastolic >= _STAGE1[1]:
            return 1
        return 0

    def _detect_bp_entity(self, report_text, report_lower):
        best_stage = 0
        for match in _BP_PATTERN.finditer(report_text):
            systolic, diastolic = int(match.group(1)), int(match.group(2))
            if not (60 <= systolic <= 260 and 30 <= diastolic <= 160):
                continue
            best_stage = max(best_stage, self._bp_stage(systolic, diastolic))

        if best_stage == 0:
            return None
        if best_stage >= 2:
            return "elevated blood pressure"

        # Stage 1 = borderline. Needs corroboration.
        if self._hypertension_positively_mentioned(report_lower) or self._has_corroboration_words(report_lower):
            return "elevated blood pressure"
        return None

    def extract(self, report_text: str):
        report_lower = report_text.lower()
        entities = set()

        if self.nlp is not None:
            doc = self.nlp(report_text)
            for ent in doc.ents:
                entities.add(ent.text.lower().strip())

        for term in self.known_terms:
            for m in re.finditer(r"\b" + re.escape(term) + r"\b", report_lower):
                if not self._is_negated(report_lower, m.start()) and not self._is_hedged(report_lower, m.start()):
                    entities.add(term)
                    break

        bp_entity = self._detect_bp_entity(report_text, report_lower)
        if bp_entity:
            entities.add(bp_entity)

        return sorted(entities)