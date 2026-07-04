from __future__ import annotations

from filingrag.prompts import (
    EVIDENCE_REFLECTOR_PROMPT,
    FILING_RETRIEVER_PROMPT,
    TABLE_FACTS_PROMPT,
)

FILING_RETRIEVER_SUBAGENT = {
    "name": "filing_retriever",
    "description": (
        "Finds narrow evidence chunks from indexed SEC filings using metadata "
        "filters before broader search."
    ),
    "system_prompt": FILING_RETRIEVER_PROMPT,
}

TABLE_FACTS_SUBAGENT = {
    "name": "table_facts",
    "description": (
        "Extracts and checks numeric financial values, dates, units, and periods "
        "from filing tables and structured evidence."
    ),
    "system_prompt": TABLE_FACTS_PROMPT,
}

EVIDENCE_REFLECTOR_SUBAGENT = {
    "name": "evidence_reflector",
    "description": (
        "Reviews draft answers for citation coverage, missing evidence, conflicts, "
        "and unsupported memory-based claims."
    ),
    "system_prompt": EVIDENCE_REFLECTOR_PROMPT,
}

FILING_COMPARISON_SUBAGENT = {
    "name": "filing_comparison",
    "description": (
        "Compares evidence across filings, periods, companies, sections, or "
        "versions while preserving citation-level support."
    ),
    "system_prompt": (
        FILING_RETRIEVER_PROMPT
        + "\n\nWhen comparing filings, keep each source separate, cite every "
        "material comparison point, and call out missing or conflicting evidence."
    ),
}

FILING_SUBAGENTS = [
    FILING_RETRIEVER_SUBAGENT,
    TABLE_FACTS_SUBAGENT,
    EVIDENCE_REFLECTOR_SUBAGENT,
    FILING_COMPARISON_SUBAGENT,
]
