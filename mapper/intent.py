"""Intent classifier — map NL question to a canonical ShapeId.

Rules are applied in strict priority order: more-specific shapes fire
before less-specific ones to avoid false positives.

Priority order (highest → lowest):
  Q14 — negation        ("but not" / "without")
  Q8  — author+ingr     ("by ... that use")
  Q12 — authors of      ("authors of")
  Q11 — ingredients in  ("ingredients used in")
  Q10 — prep time       ("under N minutes")
  Q9  — ranked          ("ranked by popularity" / "most popular")
  Q15 — optional tech   ("optionally tagged")
  Q13 — ingr subtype    ("or any subtype" / "or any kind")
  Q7  — technique       ("require <technique>")
  Q2  — author only     ("by author" / "by <Name>", no ingredient cue)
  Q6  — hier+ingr       (hierarchical cuisine + ingredient)
  Q5  — direct+ingr     (direct cuisine + ingredient)
  Q4  — hier cuisine    (hierarchical cuisine, no ingredient)
  Q3  — direct cuisine  (direct cuisine, no ingredient)
  Q1  — ingredient only (ingredient cue, no cuisine/author)
"""

from __future__ import annotations

import re

from .shapes import ShapeId

# ---------------------------------------------------------------------------
# Vocabulary sets — canonical forms, lowercased for matching
# ---------------------------------------------------------------------------

# Cuisines that require hierarchical traversal (have descendants in KG)
_HIERARCHICAL_CUISINES: set[str] = {
    "asian", "chinese", "world", "middle eastern",
}

# All known cuisine names (lowercase)
_ALL_CUISINES: set[str] = {
    "italian", "chinese", "japanese", "mexican", "indian", "french",
    "thai", "mediterranean", "american", "spanish", "greek", "korean",
    "sichuan", "asian", "world", "middle eastern",
}

# All known ingredient names (lowercase), sorted long-first to avoid substring traps
_ALL_INGREDIENTS: list[str] = sorted([
    "ginger", "garlic", "basil", "tomato", "onion", "olive oil", "salt",
    "pepper", "lemon", "lime", "cumin", "coriander", "turmeric", "chili",
    "peppercorn", "soy sauce", "sesame oil", "rice", "pasta", "flour",
    "butter", "cream", "egg", "chicken", "beef", "pork", "fish", "shrimp",
    "mushroom", "spinach", "carrot", "potato", "zucchini", "eggplant",
    "cheese", "yogurt", "honey", "vinegar", "thyme", "rosemary",
], key=len, reverse=True)

# All known technique names (lowercase)
_ALL_TECHNIQUES: set[str] = {
    "wok", "baking", "grilling", "steaming", "frying", "roasting",
    "braising", "sauteing", "poaching", "blanching",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _has_cuisine(q: str) -> bool:
    return any(c in q for c in _ALL_CUISINES)


def _is_hierarchical_cuisine(q: str) -> bool:
    return any(c in q for c in _HIERARCHICAL_CUISINES)


def _has_ingredient_cue(q: str) -> bool:
    """True if question has 'use <ingr>' or 'with <ingr>' pattern."""
    # Must have an explicit cue word AND a known ingredient name
    has_cue = bool(re.search(r"\b(use|uses|using|with)\b", q))
    has_ingr = any(ing in q for ing in _ALL_INGREDIENTS)
    return has_cue and has_ingr


def _has_technique(q: str) -> bool:
    return any(t in q for t in _ALL_TECHNIQUES)


def _has_author_cue(q: str) -> bool:
    """True if question contains 'by author' or 'by <CapName>'."""
    if "by author" in q:
        return True
    # 'by' followed by a capitalised word (person name)
    if re.search(r"\bby\s+[A-Z][a-z]+", q):
        return True
    return False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_shape(question: str) -> ShapeId | None:
    """Classify the question into one of the 15 ShapeId values, or None.

    Returns None when the question is off-template — the orchestrator
    raises UnsupportedQueryError in that case.
    """
    q = question.strip().lower()

    # ------------------------------------------------------------------
    # Q14 — negation ("but not" / "without")  ← must beat Q1
    # ------------------------------------------------------------------
    if "but not" in q or re.search(r"\bwithout\b", q):
        if _has_ingredient_cue(q) or any(ing in q for ing in _ALL_INGREDIENTS):
            return ShapeId.Q14

    # ------------------------------------------------------------------
    # Q8 — author + ingredient  ← must beat Q2 and Q1
    # ------------------------------------------------------------------
    if _has_author_cue(question) and _has_ingredient_cue(q):
        return ShapeId.Q8

    # ------------------------------------------------------------------
    # Q12 — "authors of <cuisine>"
    # ------------------------------------------------------------------
    if "authors of" in q and _has_cuisine(q):
        return ShapeId.Q12

    # ------------------------------------------------------------------
    # Q11 — "ingredients used in <cuisine> recipes"
    # ------------------------------------------------------------------
    if "ingredients used in" in q and _has_cuisine(q):
        return ShapeId.Q11

    # ------------------------------------------------------------------
    # Q10 — "under N minutes"
    # ------------------------------------------------------------------
    if re.search(r"under\s+\d+\s*minutes", q):
        return ShapeId.Q10

    # ------------------------------------------------------------------
    # Q9 — ranked by popularity
    # ------------------------------------------------------------------
    if "ranked by popularity" in q or "most popular" in q:
        if _has_cuisine(q):
            return ShapeId.Q9

    # ------------------------------------------------------------------
    # Q15 — "optionally tagged"
    # ------------------------------------------------------------------
    if "optionally tagged" in q:
        return ShapeId.Q15

    # ------------------------------------------------------------------
    # Q13 — ingredient + "or any subtype / or any kind"
    # ------------------------------------------------------------------
    if ("or any subtype" in q or "or any kind" in q):
        if any(ing in q for ing in _ALL_INGREDIENTS):
            return ShapeId.Q13

    # ------------------------------------------------------------------
    # Q7 — "require <technique>"
    # ------------------------------------------------------------------
    if re.search(r"\brequire[sd]?\b", q) and _has_technique(q):
        return ShapeId.Q7

    # ------------------------------------------------------------------
    # Q2 — author only (no ingredient cue)
    # ------------------------------------------------------------------
    if _has_author_cue(question) and not _has_ingredient_cue(q):
        return ShapeId.Q2

    # ------------------------------------------------------------------
    # Conjunction shapes — cuisine + ingredient
    # Q6 (hierarchical) must beat Q5 (direct)
    # ------------------------------------------------------------------
    if _has_cuisine(q) and _has_ingredient_cue(q):
        if _is_hierarchical_cuisine(q):
            return ShapeId.Q6
        return ShapeId.Q5

    # ------------------------------------------------------------------
    # Single-cuisine shapes
    # Q4 (hierarchical) must beat Q3 (direct)
    # ------------------------------------------------------------------
    if _has_cuisine(q) and not _has_ingredient_cue(q):
        if _is_hierarchical_cuisine(q):
            return ShapeId.Q4
        return ShapeId.Q3

    # ------------------------------------------------------------------
    # Q1 — ingredient only (explicit cue required — no bare ingredient name)
    # ------------------------------------------------------------------
    if _has_ingredient_cue(q) and not _has_cuisine(q) and not _has_author_cue(question):
        return ShapeId.Q1

    # Off-template
    return None