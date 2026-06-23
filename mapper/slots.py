"""Slot extraction — fill the named slots a shape's Cypher template needs.

Each shape in `shapes.CANONICAL_CYPHER` carries `$param` placeholders.
`extract_slots(question, shape)` returns a dict whose keys are the
parameter names the template expects, e.g.:

  ShapeId.Q1  → {"ingredient": "ginger"}
  ShapeId.Q5  → {"cuisine": "Sichuan", "ingredient": "ginger"}
  ShapeId.Q9  → {"cuisine": "Italian"}
  ShapeId.Q10 → {"max_minutes": 30}
  ShapeId.Q14 → {"ingredient": "ginger", "exclude_ingredient": "garlic"}
"""

from __future__ import annotations

import re

import spacy

from .shapes import ShapeId

# ---------------------------------------------------------------------------
# Schema vocabulary — canonical forms exactly as stored in the KG
# ---------------------------------------------------------------------------

CUISINES: list[str] = [
    "Italian", "Chinese", "Japanese", "Mexican", "Indian", "French",
    "Thai", "Mediterranean", "American", "Spanish", "Greek", "Korean",
    "Sichuan", "Asian", "World", "Middle Eastern",
]

INGREDIENTS: list[str] = [
    "ginger", "garlic", "basil", "tomato", "onion", "olive oil", "salt",
    "pepper", "lemon", "lime", "cumin", "coriander", "turmeric", "chili",
    "peppercorn", "soy sauce", "sesame oil", "rice", "pasta", "flour",
    "butter", "cream", "egg", "chicken", "beef", "pork", "fish", "shrimp",
    "mushroom", "spinach", "carrot", "potato", "zucchini", "eggplant",
    "cheese", "yogurt", "honey", "vinegar", "thyme", "rosemary",
]

TECHNIQUES: list[str] = [
    "wok", "baking", "grilling", "steaming", "frying", "roasting",
    "braising", "sauteing", "poaching", "blanching",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_nlp = None  # lazy-load spaCy


def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


def _find_cuisine(text: str) -> str | None:
    """Return the first cuisine name found in text (canonical form)."""
    lower = text.lower()
    for cuisine in CUISINES:
        if cuisine.lower() in lower:
            return cuisine
    return None


def _find_ingredient(text: str) -> str | None:
    """Return the first ingredient name found in text (canonical form)."""
    lower = text.lower()
    # Sort by length descending so multi-word ingredients match before substrings
    for ingredient in sorted(INGREDIENTS, key=len, reverse=True):
        if ingredient.lower() in lower:
            return ingredient
    return None


def _find_technique(text: str) -> str | None:
    """Return the first technique name found in text (canonical form)."""
    lower = text.lower()
    for technique in TECHNIQUES:
        if technique.lower() in lower:
            return technique
    return None


def _find_author(text: str) -> str | None:
    """Use spaCy NER to extract a PERSON entity from the question."""
    nlp = _get_nlp()
    doc = nlp(text)
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            return ent.text
    return None


def _find_max_minutes(text: str) -> int | None:
    """Extract integer threshold from 'under N minutes' pattern."""
    match = re.search(r"under\s+(\d+)\s*minutes", text, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_slots(question: str, shape: ShapeId) -> dict:
    """Extract slot values for the given shape from the question text.

    Returns a dict whose keys exactly match the $param names in
    shapes.CANONICAL_CYPHER[shape].
    """
    # Q1 — single ingredient
    if shape == ShapeId.Q1:
        return {"ingredient": _find_ingredient(question)}

    # Q2 — single author
    if shape == ShapeId.Q2:
        return {"author": _find_author(question)}

    # Q3 — single cuisine (direct match)
    if shape == ShapeId.Q3:
        return {"cuisine": _find_cuisine(question)}

    # Q4 — single cuisine (hierarchical traversal)
    if shape == ShapeId.Q4:
        return {"cuisine": _find_cuisine(question)}

    # Q5 — cuisine (direct) + ingredient
    if shape == ShapeId.Q5:
        return {
            "cuisine": _find_cuisine(question),
            "ingredient": _find_ingredient(question),
        }

    # Q6 — cuisine (hierarchical) + ingredient
    if shape == ShapeId.Q6:
        return {
            "cuisine": _find_cuisine(question),
            "ingredient": _find_ingredient(question),
        }

    # Q7 — single technique
    if shape == ShapeId.Q7:
        return {"technique": _find_technique(question)}

    # Q8 — author + ingredient
    if shape == ShapeId.Q8:
        return {
            "author": _find_author(question),
            "ingredient": _find_ingredient(question),
        }

    # Q9 — cuisine ranked by popularity
    if shape == ShapeId.Q9:
        return {"cuisine": _find_cuisine(question)}

    # Q10 — prepMinutes threshold
    if shape == ShapeId.Q10:
        return {"max_minutes": _find_max_minutes(question)}

    # Q11 — ingredients used in cuisine recipes (inverse)
    if shape == ShapeId.Q11:
        return {"cuisine": _find_cuisine(question)}

    # Q12 — authors of cuisine subtree
    if shape == ShapeId.Q12:
        return {"cuisine": _find_cuisine(question)}

    # Q13 — ingredient + descendants
    if shape == ShapeId.Q13:
        return {"ingredient": _find_ingredient(question)}

    # Q14 — negation: ingredient but NOT exclude_ingredient
    if shape == ShapeId.Q14:
        # Split on "but not" or "without" to separate positive/negative parts
        lower = question.lower()
        for splitter in ("but not", "without"):
            if splitter in lower:
                idx = lower.index(splitter)
                positive_part = question[:idx]
                negative_part = question[idx + len(splitter):]
                return {
                    "ingredient": _find_ingredient(positive_part),
                    "exclude_ingredient": _find_ingredient(negative_part),
                }
        # Fallback: scan full question for two ingredients
        ingredients_found = []
        lower2 = question.lower()
        for ing in sorted(INGREDIENTS, key=len, reverse=True):
            if ing.lower() in lower2:
                ingredients_found.append(ing)
                if len(ingredients_found) == 2:
                    break
        return {
            "ingredient": ingredients_found[0] if len(ingredients_found) > 0 else None,
            "exclude_ingredient": ingredients_found[1] if len(ingredients_found) > 1 else None,
        }

    # Q15 — OPTIONAL MATCH on technique
    if shape == ShapeId.Q15:
        return {"technique": _find_technique(question)}

    return {}