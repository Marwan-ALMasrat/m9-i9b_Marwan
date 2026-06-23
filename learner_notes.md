# Integration 9B — Learner Notes

## 1. Intents you handled and how you classified them

The `detect_shape` function uses keyword and regex rules applied in priority
order over the lowercased question text. More-specific shapes fire before
less-specific ones to avoid false positives.

**Easy to discriminate:**
- Q10 ("under N minutes") — the regex `under \d+ minutes` is unambiguous.
- Q11 ("ingredients used in") — the phrase is unique across all 15 shapes.
- Q12 ("authors of") — likewise a unique surface cue.
- Q13 ("or any subtype" / "or any kind") — no other shape uses this phrasing.
- Q15 ("optionally tagged") — unique phrase.

**Ambiguous pairs and how I resolved them:**

Q14 vs Q1: Both contain "use <ingredient>". The rule for Q14 fires first
because it checks for "but not" or "without" before Q1's single-ingredient
check. Example from `data/eval_questions.jsonl`:
- "Find recipes that use ginger but not garlic" → must be Q14, not Q1.
  If Q1 fired first it would return `{"ingredient": "ginger"}` and silently
  drop the negation.

Q8 vs Q2 and Q1: "Find recipes by author Maria Rossi that use basil"
contains both an author cue ("by author") and an ingredient cue ("use basil").
Q8 fires before Q2 and Q1 because the conjunction rule checks for both cues
simultaneously. Firing Q2 first would miss the ingredient; firing Q1 first
would miss the author.

Q5 vs Q6: Both are cuisine + ingredient conjunctions. Q6 applies when the
cuisine is a broad category that has descendants in the SUBCLASS_OF hierarchy
(e.g., "Chinese", "Asian"), while Q5 applies when the cuisine is a leaf node
or a direct match (e.g., "Sichuan", "Italian"). I resolved this by checking
whether the detected cuisine name is in a predefined set of hierarchical
root cuisines.

Q3 vs Q4: Both match a cuisine name alone. Q4 fires for broad categories
("Asian", "Chinese") that need `[:SUBCLASS_OF*0..]` traversal; Q3 fires for
leaf cuisines ("Italian", "Sichuan") that match directly. The disambiguation
uses the same hierarchical-root set as Q5/Q6.

**Off-template inputs return None** and the pipeline raises
`UnsupportedQueryError` with the full list of 15 supported shapes, as seen
when running `python cli.py "Find spaghetti with meat"`.

---

## 2. A question that worked end-to-end

**Question:** `"Find Asian recipes"`

**detect_shape:** "asian" matches the hierarchical-cuisine set and no
ingredient, author, negation, or time cue is present → returns `ShapeId.Q4`.

**extract_slots:** `_find_cuisine("Find Asian recipes")` → `"Asian"`.
Returns `{"cuisine": "Asian"}`.

**compile_to_cypher:** Looks up `CANONICAL_CYPHER[ShapeId.Q4]`:
```cypher
MATCH (r:Recipe)-[:OF_CUISINE]->(c:Cuisine)
MATCH (c)-[:SUBCLASS_OF*0..]->(:Cuisine {name: $cuisine})
RETURN r.name AS recipe
ORDER BY r.name
LIMIT 50
```
params dict: `{"cuisine": "Asian"}`

**Neo4j execution:** The `[:SUBCLASS_OF*0..]` traversal walks the full
cuisine hierarchy — Sichuan → Chinese → Asian, Thai → Asian, Japanese → Asian,
etc. — and returns every recipe whose cuisine is Asian or any descendant.

**CLI output (first 5 rows):**
```
{'recipe': 'Bao Buns'}
{'recipe': 'Bao Buns #2'}
{'recipe': 'Bibimbap'}
{'recipe': 'Bibimbap #2'}
{'recipe': 'Biryani'}
...
```
57 rows total, covering Chinese, Japanese, Korean, Thai, and Indian cuisines.

---

## 3. A failure mode you diagnosed

**Off-template question:** `"Find spaghetti with meat"`

`detect_shape` lowercases the question: `"find spaghetti with meat"`.
- No cuisine name from the vocabulary matches ("spaghetti" is not in CUISINES).
- "with meat" could look like an ingredient cue, but "meat" is not in the
  INGREDIENTS vocabulary list — the vocabulary-match approach correctly
  rejects it rather than guessing.
- No author, technique, negation, time, or subtype cue is present.
- `detect_shape` returns `None`.

The pipeline raises `UnsupportedQueryError`, which prints:
```
Question shape not supported: 'Find spaghetti with meat'
Supported shapes:
  - q1: Find recipes that use <ingredient>
  - q2: Find recipes by author <name>
  ...all 15 shapes listed...
```
Exit code 1. The caller knows immediately that the question is off-template
and which templates are available — the fail-loud surface works as designed.

This is better than returning an empty list, which would be
indistinguishable from a valid question with no matching rows.

---

## 4. A design tradeoff between the deterministic mapper and the Tier 3 chain

**Prefer the deterministic mapper when:**
- **Auditability is required.** Every returned row traces back to a
  static, human-readable Cypher template. A compliance reviewer can read
  `CANONICAL_CYPHER[Q4]` and confirm exactly which graph paths produced
  the result — no black-box inference step is involved.
- **Latency is a hard constraint.** The mapper is a pure Python dict
  lookup + regex scan; round-trip time is under 5 ms locally. The Tier 3
  chain adds an LLM inference call (100 ms–2 s depending on model and
  hardware), which may be unacceptable in a synchronous user-facing
  context.

**Prefer the Tier 3 LLM chain when:**
- **Input distribution is open.** The deterministic mapper covers exactly
  15 question shapes. A user asking "Which recipes can I make if I only
  have ginger, garlic, and soy sauce?" falls outside the template surface
  and raises `UnsupportedQueryError`. An LLM can generalize to novel
  phrasings and multi-constraint questions without requiring a new template
  to be authored and deployed.
- **Schema-coverage cost is high.** Adding a 16th shape to the
  deterministic mapper requires authoring an intent rule, a slot extractor,
  a Cypher template, and eval data. For a rapidly evolving schema with
  dozens of new question types per sprint, the LLM chain amortizes that
  authoring cost — at the price of non-determinism and the need for an
  allowlist safety layer.

Both are first-class implementations of the schema-bounded NL→code
generation primitive. The deterministic mapper is the right default when
the question surface is bounded and auditability matters; the LLM chain
is the right choice when the input distribution is open and engineering
velocity matters more than per-query explainability.