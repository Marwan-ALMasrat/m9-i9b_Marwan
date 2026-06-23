"""GraphCypherQAChain-style helper for the live-LLM Tier 3 path.

Triple-stated Tier 3 scoring methodology (verbatim in
integration-task-spec.md, the published Integration Guide Tier 3
section, and this docstring):

- The 15 canonical eval questions in data/eval_questions.jsonl are scored by
  exact-result-set equivalence against the deterministic mapper's output on
  the same fixture graph (the deterministic mapper is the gold).
- A Tier 3 answer is correct iff the executed Cypher returns exactly the
  same set of result rows as the deterministic mapper for that question;
  row order matters only for the two ranked questions (#9, #12) where
  ORDER BY is in the canonical shape.
- A Tier 3 answer that raises UnsupportedCypherError (allowlist rejection)
  counts as incorrect for that question but is REPORTED SEPARATELY in the autograder summary so learners can distinguish "LLM emitted unsafe Cypher"
  from "LLM emitted safe-but-wrong Cypher".
- Aggregation: report per-question correctness plus an overall accuracy
  (correct / 15). No partial credit on rows.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .allowlist import UnsupportedCypherError, validate_query_shape
from .few_shots import EXAMPLE_PAIRS, SCHEMA_PREAMBLE


# Graceful import â€” langchain_neo4j is optional (not installed in CI).
try:
    from langchain_neo4j import GraphCypherQAChain  # type: ignore
    LANGCHAIN_AVAILABLE = True
except ImportError:
    GraphCypherQAChain = None  # type: ignore
    LANGCHAIN_AVAILABLE = False


def build_prompt(question: str) -> str:
    """Compose the LLM prompt: schema preamble + few-shots + question."""
    parts = [SCHEMA_PREAMBLE, ""]

    for pair in EXAMPLE_PAIRS:
        parts.append(f"Q: {pair['q']}")
        parts.append(f"Cypher: {pair['cypher']}")
        if "params" in pair:
            parts.append(f"Params: {json.dumps(pair['params'])}")
        parts.append("")

    parts.append(f"Q: {question}")
    parts.append("Cypher:")

    return "\n".join(parts)


def _parse_llm_response(response: str) -> tuple[str, dict]:
    """Extract Cypher string and params dict from LLM response.

    Expects format:
        Cypher: <cypher string>
        Params: {"key": "value"}
    """
    cypher = ""
    params: dict = {}

    # Extract Cypher â€” everything between "Cypher:" and "Params:" (or end)
    cypher_match = re.search(r"Cypher:\s*(.*?)(?:\nParams:|\Z)", response, re.DOTALL)
    if cypher_match:
        cypher = cypher_match.group(1).strip()

    # Extract params dict
    params_match = re.search(r"Params:\s*(\{.*?\})", response, re.DOTALL)
    if params_match:
        try:
            params = json.loads(params_match.group(1))
        except json.JSONDecodeError:
            params = {}

    return cypher, params


def run_chain(driver, llm_client, question: str) -> dict[str, Any]:
    """Run one question through the chain end-to-end."""
    prompt = build_prompt(question)

    # Invoke LLM
    response = llm_client.invoke(prompt)
    raw = response.content if hasattr(response, "content") else str(response)

    # Parse Cypher + params
    cypher, params = _parse_llm_response(raw)

    # Allowlist validation â€” must happen BEFORE execution
    try:
        validate_query_shape(cypher)
    except UnsupportedCypherError as exc:
        return {
            "question": question,
            "cypher": cypher,
            "params": params,
            "rows": [],
            "rejected": True,
            "rejection_reason": str(exc),
        }

    # Execute
    with driver.session() as session:
        result = session.run(cypher, **params)
        rows = [row.data() for row in result]

    return {
        "question": question,
        "cypher": cypher,
        "params": params,
        "rows": rows,
        "rejected": False,
        "rejection_reason": None,
    }


