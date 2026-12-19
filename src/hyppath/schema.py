"""Relation schema, executable actions and natural-language path templates."""

from __future__ import annotations

from itertools import product
from typing import Iterable, Sequence

RELATIONS: tuple[str, ...] = (
    "directed_by",
    "written_by",
    "starred_actors",
    "has_genre",
    "in_language",
    "release_year",
    "has_tags",
    "has_imdb_rating",
    "has_imdb_votes",
)

# Each action is RELATION + "+" (head -> tail) or RELATION + "-" (tail -> head).
ACTIONS: tuple[str, ...] = tuple(r + s for r in RELATIONS for s in ("+", "-"))
ACTION_TO_ID: dict[str, int] = {a: i for i, a in enumerate(ACTIONS)}

# ({x} is the set described so far; templates are composed from left to right.)
PHRASES: dict[str, tuple[str, str]] = {
    "directed_by": ("the director of {x}", "the movies directed by {x}"),
    "written_by": ("the screenwriter of {x}", "the movies written by {x}"),
    "starred_actors": ("the actors who starred in {x}", "the movies starring {x}"),
    "has_genre": ("the genres of {x}", "the movies belonging to genre {x}"),
    "in_language": ("the language of {x}", "the movies in language {x}"),
    "release_year": ("the release year of {x}", "the movies released in {x}"),
    "has_tags": ("the tags of {x}", "the movies tagged {x}"),
    "has_imdb_rating": ("the IMDb rating of {x}", "the movies rated {x}"),
    "has_imdb_votes": ("the IMDb votes of {x}", "the movies with IMDb votes {x}"),
}

RELATION_DOC: dict[str, str] = {
    r: f"{PHRASES[r][0].format(x='X')}  [X {r} answer]"
    for r in RELATIONS
}


def split_action(action: str) -> tuple[str, int]:
    """Return (relation, direction), where +1 is head->tail and -1 tail->head."""
    if len(action) < 2 or action[-1] not in "+-":
        raise ValueError(f"Invalid action {action!r}; expected relation ending in + or -")
    relation, sign = action[:-1], action[-1]
    if relation not in RELATIONS:
        raise ValueError(f"Unknown relation in action {action!r}")
    return relation, 1 if sign == "+" else -1


def is_valid_action(action: str) -> bool:
    try:
        split_action(action)
    except ValueError:
        return False
    return True


def verbalize_path(path: Sequence[str]) -> str:
    """Turn an executable action sequence into an English descriptive phrase.

    Example: ['directed_by+', 'directed_by-', 'has_genre+'] becomes
    'the genres of the movies directed by the director of the topic entity'.
    """
    phrase = "the topic entity"
    for action in path:
        relation, direction = split_action(action)
        template = PHRASES[relation][0 if direction == 1 else 1]
        phrase = template.format(x=phrase)
    return phrase


def all_paths(max_depth: int = 3) -> list[tuple[str, ...]]:
    """Enumerate all non-empty action sequences of length at most max_depth."""
    paths: list[tuple[str, ...]] = []
    for depth in range(1, max_depth + 1):
        paths.extend(product(ACTIONS, repeat=depth))
    return paths


def path_to_jsonable(path: Sequence[str]) -> list[str]:
    return [str(a) for a in path]


def canonical_path(path: Iterable[str]) -> tuple[str, ...]:
    result = tuple(str(a).strip() for a in path)
    for action in result:
        split_action(action)
    return result

