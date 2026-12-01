"""
Agentic generation pipeline.

Three LLM-driven stages, each with a narrow responsibility:
  1. Summarizer  -> faithful summary of the report ONLY (no advice)
  2. CDS agent   -> precaution recommendations, grounded in retrieved
                    guidelines + structured KB matches
  3. Test agent  -> diagnostic test suggestions, each with a rationale
                    citing the specific source it came from

Runs on Groq's cloud API. Requires GROQ_API_KEY in a .env file.

Design rule: recommendations (precautions/tests) are the ONLY place
advice is allowed, because only those pass through source, groundedness
and safety validation. The summary therefore sees the report text only
-- no guideline chunks -- and is forbidden from giving advice, so it
cannot become an unvalidated recommendation channel.
"""

import os
import json
import re
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.environ.get("GROQ_API_KEY"),timeout=120.0,
    max_retries=2)

MODEL_NAME = "openai/gpt-oss-120b"


def call_llm(system_prompt, user_prompt, max_tokens=2000):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=0.2,
        reasoning_effort="low",
    )
    return response.choices[0].message.content


def summarize_report(report_text, retrieved_chunks=None):
    """
    retrieved_chunks is accepted for backward compatibility but is
    deliberately IGNORED: guideline text must not reach the summarizer,
    because the model was writing guideline advice into the summary
    (unvalidated recommendations, invented findings).
    """
    system_prompt = (
        "You are a clinical summarization assistant writing for physicians. "
        "Summarize ONLY what is written in the patient report.\n\n"
        "STRICT RULES:\n"
        "1. Use only facts stated in the report. Do NOT add symptoms, exam "
        "findings, history, risk factors, medications or diagnoses that are "
        "not in the report.\n"
        "2. Do NOT give advice of any kind: no recommendations, no treatment, "
        "no screening, no follow-up timing, no suggested tests, no lifestyle "
        "counselling. A separate validated system produces those.\n"
        "3. Do NOT label a value as normal, abnormal, high or low unless the "
        "report itself says so. Quote values with their units, and the "
        "reference range only if the report gives one.\n"
        "4. Keep the report's certainty: confirmed findings as confirmed, "
        "'suspected'/'possible' findings as suspected, and negated findings "
        "as negated (e.g. 'no chest pain').\n"
        "5. Be concise: 3 to 6 short bullet points.\n"
        "6. Finish with ONE line starting 'Not documented:' listing up to 4 "
        "clinically relevant items absent from the report (for example vital "
        "signs, laboratory results, current medications, symptom duration). "
        "If nothing important is missing, omit that line."
    )
    user_prompt = (
        f"Patient report:\n{report_text}\n\n"
        "Write the summary now, following the rules exactly."
    )
    return call_llm(system_prompt, user_prompt)


def _format_kb_context(kb_matches_with_ids, field, id_field):
    return "\n".join(
        f"- [{m[id_field]}] {m['condition_or_symptom']}: {field} = {m[field]} "
        f"(rationale: {m['rationale']})"
        for m in kb_matches_with_ids
    )


def generate_decision_support(report_text, entities, retrieved_chunks, kb_matches_with_ids):
    context = "\n\n".join(f"[Source: {cid}]\n{chunk}" for cid, chunk in retrieved_chunks)
    kb_context = _format_kb_context(kb_matches_with_ids, "precaution", "precaution_source_id")
    system_prompt = (
        "You are a clinical decision support assistant. Generate precaution "
        "recommendations based ONLY on retrieved guideline context and structured KB "
        "matches that are DIRECTLY RELEVANT to the patient's extracted entities listed "
        "below. If a retrieved passage or KB row does not pertain to the patient's "
        "actual symptoms or entities, ignore it completely. Be selective, not "
        "exhaustive: only include recommendations clearly tied to this specific "
        "patient's presentation.\n\n"
        "CRITICAL: the 'source' field MUST be copied EXACTLY from one of the bracketed "
        "IDs shown below (e.g. 'chest_pain_guideline.txt::0' or 'kb::precaution::hypertension::0'). "
        "Never invent, paraphrase, or generalize a source label. If you cannot find a "
        "matching bracketed ID for a recommendation, do not include that recommendation "
        "at all.\n\n"
        "Respond ONLY in JSON: a list of objects with keys 'precaution', 'source', "
        "'rationale'. No markdown, no preamble, no explanation outside the JSON."
    )
    user_prompt = (
        f"Patient report:\n{report_text}\n\n"
        f"Extracted clinical entities: {', '.join(entities)}\n\n"
        f"Retrieved guideline context:\n{context}\n\n"
        f"Structured KB matches:\n{kb_context}\n\n"
        "Generate the precaution recommendations JSON now."
    )
    raw = call_llm(system_prompt, user_prompt, max_tokens=1200)
    return _safe_json_parse(raw)


def recommend_tests(report_text, entities, retrieved_chunks, kb_matches_with_ids):
    context = "\n\n".join(f"[Source: {cid}]\n{chunk}" for cid, chunk in retrieved_chunks)
    kb_context = _format_kb_context(kb_matches_with_ids, "recommended_test", "test_source_id")
    system_prompt = (
        "You are a diagnostic test recommendation assistant. Suggest appropriate "
        "follow-up tests based ONLY on retrieved guideline context and structured KB "
        "matches that are DIRECTLY RELEVANT to the patient's extracted entities listed "
        "below. If a retrieved passage or KB row does not pertain to the patient's "
        "actual symptoms or entities, ignore it completely. Be selective, not "
        "exhaustive: only include tests clearly tied to this specific patient's "
        "presentation.\n\n"
        "CRITICAL: the 'source' field MUST be copied EXACTLY from one of the bracketed "
        "IDs shown below (e.g. 'respiratory_guideline.txt::0' or 'kb::test::fatigue::1'). "
        "Never invent, paraphrase, or generalize a source label. If you cannot find a "
        "matching bracketed ID for a suggestion, do not include that suggestion at all.\n\n"
        "Respond ONLY in JSON: a list of objects with keys 'test', 'source', 'rationale'. "
        "No markdown, no preamble, no explanation outside the JSON."
    )
    user_prompt = (
        f"Patient report:\n{report_text}\n\n"
        f"Extracted clinical entities: {', '.join(entities)}\n\n"
        f"Retrieved guideline context:\n{context}\n\n"
        f"Structured KB matches:\n{kb_context}\n\n"
        "Generate the recommended tests JSON now."
    )
    raw = call_llm(system_prompt, user_prompt, max_tokens=1200)
    return _safe_json_parse(raw)


def _safe_json_parse(raw_text):
    cleaned = raw_text.strip().strip("```json").strip("```").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\[.*\]", raw_text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    print("[llm_pipeline] Warning: LLM output was not valid JSON even after repair attempt. Raw output:")
    print(raw_text)
    return []