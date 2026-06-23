"""Compile a (shape, slots) pair to (cypher_string, params_dict).

The cypher MUST come from `shapes.CANONICAL_CYPHER[shape]` — do not
construct a Cypher string from the slot values via string formatting.
This is the load-bearing safety beat from the Reading:

  - The query body is a static template, identical across all calls.
  - All slot values flow through the params dict only.
  - The Neo4j driver binds params at query time, never at string-build
    time, so an attacker-controlled slot value cannot inject Cypher.

The autograder's AST check inspects this file's source code: it must
NOT contain an f-string that interpolates a slot value into a string
that is passed to `session.run` as Cypher. Use the template-from-dict
pattern only.
"""

from .shapes import CANONICAL_CYPHER, ShapeId


def compile_to_cypher(shape: ShapeId, slots: dict) -> tuple[str, dict]:
    """Return (cypher_string, params_dict).

    Looks up the static template from CANONICAL_CYPHER[shape] and
    returns it unchanged alongside a shallow copy of the slots dict.
    No string formatting or f-string interpolation of slot values.
    """
    template = CANONICAL_CYPHER[shape]
    return template, dict(slots)