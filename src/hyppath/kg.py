"""Compact in-memory index for a labelled multi-relational knowledge graph."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from .schema import ACTIONS, RELATIONS, split_action


@dataclass(frozen=True)
class QAExample:
    qid: str
    hop: int
    question: str
    answer: tuple[str, ...]
    topic: str

    def as_dict(self) -> dict:
        return {
            "qid": self.qid,
            "hop": self.hop,
            "question": self.question,
            "answer": list(self.answer),
            "topic": self.topic,
        }


class KnowledgeGraph:
    """MetaQA-style pipe-delimited triple store with bidirectional traversal.

    ``index[(entity, action)]`` stores the ordered tuple of neighbouring
    entities obtained by following ``action``.  Both forward (+) and inverse
    (-) edges are explicitly indexed, so executing a path is a sequence of
    set-valued dictionary lookups.  Duplicate neighbours are removed and a
    traversal never invents an entity absent from the graph.
    """

    def __init__(self, triples: Iterable[tuple[str, str, str]]):
        out: dict[tuple[str, str], set[str]] = defaultdict(set)
        inv: dict[tuple[str, str], set[str]] = defaultdict(set)
        degree: Counter[str] = Counter()
        triple_set: set[tuple[str, str, str]] = set()
        relations: Counter[str] = Counter()
        for head, relation, tail in triples:
            head, relation, tail = str(head), str(relation), str(tail)
            out[(head, relation + "+")].add(tail)
            inv[(tail, relation + "-")].add(head)
            triple_set.add((head, relation, tail))
            degree[head] += 1
            degree[tail] += 1
            relations[relation] += 1
        self.triples: tuple[tuple[str, str, str], ...] = tuple(triple_set)
        self.index: dict[tuple[str, str], tuple[str, ...]] = {
            k: tuple(sorted(v)) for k, v in out.items()
        }
        self.index.update({k: tuple(sorted(v)) for k, v in inv.items()})
        self.degree = dict(degree)
        self.relation_counts = dict(relations)
        self.entities: frozenset[str] = frozenset(degree)
        self.stats = {
            "triples": len(self.triples),
            "entities": len(self.entities),
            "relations": len(relations),
            "mean_undirected_degree": (
                sum(degree.values()) / len(degree) if degree else 0.0
            ),
        }

    @classmethod
    def from_metaqa(cls, kb_path: str | Path) -> "KnowledgeGraph":
        triples: list[tuple[str, str, str]] = []
        with open(kb_path, encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                line = line.rstrip("\n\r")
                if not line:
                    continue
                parts = line.split("|")
                if len(parts) != 3:
                    raise ValueError(f"{kb_path}:{line_no}: expected 3 pipe fields")
                triples.append((parts[0], parts[1], parts[2]))
        return cls(triples)

    def neighbours(self, entity: str, action: str) -> tuple[str, ...]:
        return self.index.get((entity, action), ())

    def execute(
        self,
        start: str,
        path: Sequence[str],
        *,
        exclude_start: bool = True,
        cache: dict[tuple[str, tuple[str, ...]], frozenset[str]] | None = None,
    ) -> frozenset[str]:
        """Return the answer set reached by executing ``path`` from ``start``.

        The topic entity is removed from the endpoint set.  MetaQA gold sets
        never contain the topic entity, and removing it also prevents a vacuous
        forward-then-backward path from being rewarded for returning the seed.
        """
        key = (start, tuple(path))
        if cache is not None and key in cache:
            return cache[key]
        frontier: frozenset[str] = frozenset((start,))
        for action in path:
            split_action(action)  # validate
            next_items: set[str] = set()
            for entity in frontier:
                next_items.update(self.index.get((entity, action), ()))
            frontier = frozenset(next_items)
            if not frontier:
                break
        if exclude_start:
            frontier = frontier - {start}
        if cache is not None:
            cache[key] = frontier
        return frontier

    def one_hop_profile(self, start: str) -> dict[str, int]:
        return {
            action: len(self.neighbours(start, action))
            for action in ACTIONS
            if self.neighbours(start, action)
        }


def read_metaqa_qa(path: str | Path, hop: int) -> list[QAExample]:
    """Read MetaQA ``question<TAB>answer1|answer2`` rows.

    The bracketed string is MetaQA's gold topic entity annotation, which is
    provided in the question as part of the benchmark input.
    """
    examples: list[QAExample] = []
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.rstrip("\n\r")
            if not line:
                continue
            fields = line.split("\t")
            if len(fields) != 2:
                raise ValueError(f"{path}:{line_no}: expected 2 tab fields")
            question, answers = fields
            left, right = question.find("["), question.find("]")
            if left < 0 or right <= left:
                raise ValueError(f"{path}:{line_no}: missing [topic entity]")
            topic = question[left + 1 : right]
            answers_tuple = tuple(a for a in answers.split("|") if a != "")
            examples.append(
                QAExample(
                    qid=f"{hop}hop-{line_no:05d}",
                    hop=hop,
                    question=question,
                    answer=answers_tuple,
                    topic=topic,
                )
            )
    return examples


def iter_batches(items: Sequence, batch_size: int) -> Iterator[Sequence]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]

