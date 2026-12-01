"""
Lab Value Analysis module.

Real hospital reports present lab results as tables (or table-like text
lines): "Glucose  210  mg/dL  (70-100)". A plain keyword/NER matcher has
no way to know that "210" is clinically abnormal -- it can only match
words it already recognizes. This module bridges that gap: it looks up
each detected lab test name against a reference-range table, compares
the reported value, and converts any out-of-range result into an entity
string ("elevated blood glucose", "low hemoglobin", etc.).

Also tracks NORMAL results via get_tested_labs(), so the pipeline can
avoid recommending a repeat test for something already measured and
already normal in this report.
"""

import re
import pandas as pd

_NUMBER_PATTERN = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?")


def _to_float(number_str):
    return float(number_str.replace(",", ""))


class LabValueAnalyzer:
    def __init__(self, reference_path="data/structured_kb/lab_reference_ranges.csv"):
        self.ref_df = pd.read_csv(reference_path)
        self.ref_df["lab_name"] = self.ref_df["lab_name"].str.lower().str.strip()
        self.lab_names_by_length = sorted(
            self.ref_df["lab_name"].unique(), key=len, reverse=True
        )

    def _lookup_reference(self, lab_name):
        row = self.ref_df[self.ref_df["lab_name"] == lab_name.lower().strip()]
        if row.empty:
            return None
        return row.iloc[0]

    def _classify_value(self, lab_name, value):
        ref = self._lookup_reference(lab_name)
        if ref is None:
            return None
        low, high = float(ref["low_normal"]), float(ref["high_normal"])
        if value < low and isinstance(ref["low_entity"], str) and ref["low_entity"].strip():
            return ref["low_entity"].strip()
        if value > high and isinstance(ref["high_entity"], str) and ref["high_entity"].strip():
            return ref["high_entity"].strip()
        return None

    def analyze_table_rows(self, table_rows):
        entities = set()
        for lab_name, value in self._table_row_lab_values(table_rows):
            entity = self._classify_value(lab_name, value)
            if entity:
                entities.add(entity)
        return entities

    def analyze_text_lines(self, report_text):
        entities = set()
        for lab_name, value in self._text_line_lab_values(report_text):
            entity = self._classify_value(lab_name, value)
            if entity:
                entities.add(entity)
        return entities

    def analyze(self, report_text, tables=None):
        entities = set()
        if tables:
            for table in tables:
                entities |= self.analyze_table_rows(table)
        entities |= self.analyze_text_lines(report_text)
        return entities

    def _table_row_lab_values(self, table_rows):
        found = []
        for row in table_rows:
            if not row:
                continue
            cells = [str(c).strip().lower() for c in row if c is not None]
            row_text = " ".join(cells)
            for lab_name in self.lab_names_by_length:
                if lab_name in row_text:
                    numbers = _NUMBER_PATTERN.findall(row_text.replace(lab_name, ""))
                    if not numbers:
                        continue
                    try:
                        value = _to_float(numbers[0])
                    except ValueError:
                        continue
                    found.append((lab_name, value))
                    break
        return found

    def _text_line_lab_values(self, report_text):
        found = []
        for line in report_text.split("\n"):
            line_lower = line.lower()
            for lab_name in self.lab_names_by_length:
                if lab_name in line_lower:
                    match = re.search(
                        re.escape(lab_name) + r"[:\s]+(" + _NUMBER_PATTERN.pattern + r")",
                        line_lower,
                    )
                    if not match:
                        continue
                    try:
                        value = _to_float(match.group(1))
                    except ValueError:
                        continue
                    found.append((lab_name, value))
                    break
        return found

    def get_tested_labs(self, report_text, tables=None):
        """
        Returns {lab_name: 'normal' | abnormal_entity_string} for every
        lab test actually found in the report (table or text), whether
        the result was normal or abnormal. Used by the pipeline to
        suppress recommending a repeat test for something already
        measured and already normal in this report.
        """
        statuses = {}
        pairs = []
        if tables:
            for table in tables:
                pairs.extend(self._table_row_lab_values(table))
        pairs.extend(self._text_line_lab_values(report_text))

        for lab_name, value in pairs:
            entity = self._classify_value(lab_name, value)
            statuses[lab_name] = entity if entity else "normal"
        return statuses