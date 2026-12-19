"""Constrained LLM path planning: prompts, schema and tolerant JSON parsing."""

from __future__ import annotations

import json
import re
from typing import Sequence

from .schema import ACTIONS, RELATIONS, is_valid_action


PROMPT_VERSION = "graph_profile_v2"

SYSTEM_PROMPT = (
    "You plan relation paths over a movie knowledge graph. Output valid JSON "
    "only. Never answer in natural language and never repeat the assistant role."
)

INSTRUCTIONS = """GRAPH SCHEMA. Every stored triple is (movie, relation, value).
relation+ goes movie -> value. relation- goes value -> movie.
- directed_by: movie -> director.  From a person: directed_by- gives films they directed.
- written_by: movie -> screenwriter.  From a person: written_by- gives films they wrote.
- starred_actors: movie -> actor.  From a person: starred_actors- gives films they acted in.
- has_genre: movie -> genre;  in_language: movie -> language;
- release_year: movie -> year;  has_tags: movie -> tag;
- has_imdb_rating: movie -> rating;  has_imdb_votes: movie -> votes.

HOW TO COMPOSE A PLAN. Read actions from left to right, starting at the [topic].
1. From a MOVIE topic, start with + (for example directed_by+ or written_by+).
2. From a PERSON topic, start with - to reach their films (directed_by-, written_by-,
   or starred_actors-). NEVER use + to leave a person.
3. After reaching a film, append + to read its property (has_genre+, in_language+,
   release_year+, has_tags+), or append + to reach a related person.
4. "the writer of [FILM]" means written_by+ first. "the director of [FILM]" means
   directed_by+ first. From that person use relation- to reach films again.
5. "films that share directors with [FILM]" means directed_by+ then directed_by-
   (go to all directors, then return to all of their films). Likewise sharing actors
   is starred_actors+ then starred_actors-, and sharing writers is written_by+ then
   written_by-. If the question asks for a property of those films, append its + action.

The number of actions must equal the number of hops needed; sharing patterns usually
need 3 actions, other "relation of relation" questions also need 3, direct property
and direct relation questions need 1, and two-step questions need 2.
Use only these actions: """ + ", ".join(ACTIONS) + """.
Return exactly one JSON object of the form {"plans":[["action",...],...]}.
Give 1 to 4 DIFFERENT plans ordered best first. Be concise.
"""

# Purely synthetic examples (no MetaQA entities or questions).  Earlier prompts
# gave several wrong alternatives per example; a small model copied that habit.
# We now demonstrate one verified directional plan and cover the recurring
# sharing / inverse patterns that caused errors in the pilot.
SYNTHETIC_EXAMPLES: list[tuple[str, dict]] = [
    (
        "Who directed the film [Example Film A]?",
        {"plans": [["directed_by+"]]},
    ),
    (
        "Which films were written by [Example Writer B]?",
        {"plans": [["written_by-"]]},
    ),
    (
        "Which genres are the films directed by [Example Director C] in?",
        {"plans": [["directed_by-", "has_genre+"]]},
    ),
    (
        "Who directed the films written by [Example Writer D]?",
        {"plans": [["written_by-", "directed_by+"]]},
    ),
    (
        "What genres do films that share directors with [Example Film E] have?",
        {"plans": [["directed_by+", "directed_by-", "has_genre+"]]},
    ),
    (
        "Who acted in films for the writer of [Example Film F]?",
        {"plans": [["written_by+", "written_by-", "starred_actors+"]]},
    ),
]


def format_topic_profile(topic_profile: dict[str, int] | None) -> str:
    """Render only action availability/counts from the provided topic entity.

    This is grounded structural context available before search: it resolves the
    entity *type* (movie / person / tag) without leaking any gold path or answer.
    """
    if not topic_profile:
        return ""
    items = [f"{action} ({count})" for action, count in topic_profile.items() if count > 0]
    return "TOPIC GRAPH PROFILE, executable first actions: " + ", ".join(items) + "."


LEGACY_INSTRUCTIONS = """The graph stores triples (head_entity, relation, tail_entity) about movies.
An action relation+ moves from head to tail. An action relation- moves from tail to head.

Available relations:
- directed_by: movie -> director
- written_by: movie -> screenwriter
- starred_actors: movie -> actor
- has_genre: movie -> genre
- in_language: movie -> language
- release_year: movie -> year
- has_tags: movie -> tag
- has_imdb_rating: movie -> rating
- has_imdb_votes: movie -> votes

The question marks its topic entity with [brackets]. Read the question carefully:
if the topic is a movie, "who directed [Movie]" uses directed_by+;
if the topic is a person, "movies directed by [Person]" uses directed_by-.
Compose actions left to right starting from the topic entity. Use 1 to 3 actions.
Return exactly {"plans": [["action", ...], ...]} with up to 4 DIFFERENT candidate plans,
ordered from your best guess to a plausible alternative. Each plan is an array of action strings.
Think about the expected type of the final answer and the number of hops required.
Use only these exact action strings: """ + ", ".join(ACTIONS) + "."

LEGACY_EXAMPLES: list[tuple[str, dict]] = [
    ("Who directed the movie [Inception]?", {"plans": [["directed_by+"], ["written_by+"], ["starred_actors+"]]}),
    ("Which movies were written by [Christopher Nolan]?", {"plans": [["written_by-"], ["directed_by-"], ["starred_actors-"]]}),
    ("What genres do the movies directed by [Christopher Nolan] belong to?", {"plans": [["directed_by-", "has_genre+"], ["written_by-", "has_genre+"], ["directed_by-", "has_tags+"]]}),
    ("Which actors starred in movies directed by the director of [Inception]?", {"plans": [["directed_by+", "directed_by-", "starred_actors+"], ["directed_by+", "written_by-", "starred_actors+"], ["directed_by+", "directed_by-", "written_by-"]]}),
]


def build_messages_legacy(question: str) -> list[dict[str, str]]:
    """Original concise few-shot prompt (kept as a reproducible planning arm)."""
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for i, (example_q, answer) in enumerate(LEGACY_EXAMPLES):
        user = LEGACY_INSTRUCTIONS + "\n\n" if i == 0 else ""
        user += "Question: " + example_q
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": json.dumps(answer, ensure_ascii=False, separators=(",", ":"))})
    messages.append({"role": "user", "content": "Question: " + question})
    return messages


def build_messages(
    question: str,
    *,
    topic_profile: dict[str, int] | None = None,
) -> list[dict[str, str]]:
    """Build a deterministic, graph-profile-conditioned few-shot chat prompt."""
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for i, (example_q, answer) in enumerate(SYNTHETIC_EXAMPLES):
        user = INSTRUCTIONS + "\n\n" if i == 0 else ""
        user += "Question: " + example_q
        messages.append({"role": "user", "content": user})
        messages.append(
            {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False, separators=(",", ":"))}
        )
    profile = format_topic_profile(topic_profile)
    final_user = "Question: " + question
    if profile:
        final_user += "\n" + profile + " The first plan action must be in this profile."
    messages.append({"role": "user", "content": final_user})
    return messages


def _normalize_action(item) -> str | None:
    if isinstance(item, str):
        action = item.strip().lower().replace(" ", "")
        if action.endswith(("+", "-")) and is_valid_action(action):
            return action
        return None
    if isinstance(item, dict):
        relation = str(item.get("relation", "")).strip().lower()
        direction = item.get("direction", "")
        if isinstance(direction, bool):
            direction = "+" if direction else "-"
        direction = str(direction).strip().lower()
        sign = {
            "+": "+",
            "-": "-",
            "forward": "+",
            "backward": "-",
            "inverse": "-",
            "head_to_tail": "+",
            "tail_to_head": "-",
        }.get(direction)
        if relation in RELATIONS and sign is not None:
            return relation + sign
    return None


def _recover_action_arrays(text: str, max_depth: int) -> list[list[str]]:
    """Best-effort recovery of bracketed action arrays from slightly malformed JSON."""
    recovered: list[list[str]] = []
    for group in re.findall(r"\[([^\[\]]+)\]", text):
        items = [part.strip().strip("\"'`").strip() for part in group.split(",")]
        if not items:
            continue
        actions = [_normalize_action(x) for x in items]
        if all(a is not None for a in actions) and len(actions) <= max_depth:
            recovered.append([a for a in actions if a is not None])
    return recovered


def _coerce_plan(item) -> list | None:
    """Accept strings, arrays, and common {'action(s)': ...} wrapper shapes."""
    if isinstance(item, str):
        return [item]
    if isinstance(item, (list, tuple)):
        return list(item)
    if isinstance(item, dict):
        for key in ("actions", "action", "path", "steps"):
            if key in item:
                value = item[key]
                if isinstance(value, str):
                    return [value]
                if isinstance(value, (list, tuple)):
                    return list(value)
    return None


def parse_plan_response(text: str, max_plans: int = 4, max_depth: int = 3) -> dict:
    """Parse a planner response while enforcing the action schema."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    parsed = None
    parse_error = None
    # Preferred paths: whole JSON object, then first balanced object/array.
    candidates = [cleaned]
    obj_match = re.search(r"\{.*\}", cleaned, flags=re.S)
    if obj_match:
        candidates.append(obj_match.group(0))
    arr_match = re.search(r"\[.*\]", cleaned, flags=re.S)
    if arr_match:
        candidates.append(arr_match.group(0))
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            break
        except Exception as exc:  # noqa: BLE001
            parse_error = str(exc)
    if parsed is None:
        recovered = _recover_action_arrays(cleaned, max_depth)
        actions = [[a for a in (_normalize_action(x) for x in p) if a is not None] for p in recovered]
        actions = [p for p in actions if p and len(p) <= max_depth]
        return {
            "plans": actions[:max_plans],
            "parse_ok": bool(actions),
            "parse_error": None if actions else parse_error,
            "recovered": bool(actions),
            "rejected_plans": 0,
        }
    raw_plans = None
    if isinstance(parsed, dict):
        for key in ("plans", "plan", "candidate_paths", "paths", "actions"):
            if key in parsed:
                raw_plans = parsed[key]
                break
    elif isinstance(parsed, list):
        raw_plans = parsed
    if raw_plans is None:
        return {"plans": [], "parse_ok": False, "parse_error": "missing plans key"}
    if isinstance(raw_plans, (str, dict)):
        raw_plans = [raw_plans]
    if not isinstance(raw_plans, list):
        return {"plans": [], "parse_ok": False, "parse_error": "plans is not an array"}
    # A wrapper dict {"actions": ["a+", "b+"]} can itself be one plan.
    if isinstance(parsed, dict) and raw_plans is parsed.get("actions"):
        raw_plans = [raw_plans]
    # A single flat plan ["rel+", "rel+"] versus list of plans.
    if raw_plans and all(isinstance(x, str) for x in raw_plans):
        raw_plans = [raw_plans]
    valid: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    rejected = 0
    for item in raw_plans:
        plan = _coerce_plan(item)
        if plan is None:
            rejected += 1
            continue
        actions = [_normalize_action(x) for x in plan]
        if not actions or any(a is None for a in actions) or not (1 <= len(actions) <= max_depth):
            rejected += 1
            continue
        key = tuple(actions)
        if key in seen:
            continue
        seen.add(key)
        valid.append(list(key))
    if not valid:
        # Qwen occasionally emits unbalanced braces/quotes but still writes the
        # intended action arrays. Recover only schema-valid arrays, never free text.
        for plan in _recover_action_arrays(cleaned, max_depth):
            actions = [_normalize_action(x) for x in plan]
            key = tuple(actions)
            if all(a is not None for a in actions) and key not in seen:
                seen.add(key)
                valid.append([a for a in actions if a is not None])
    return {
        "plans": valid[:max_plans],
        "parse_ok": bool(valid),
        "parse_error": None if valid else parse_error,
        "recovered": bool(valid) and parsed is None,
        "rejected_plans": rejected,
    }
