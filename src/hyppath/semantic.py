"""Dense semantic alignment between questions and executable path templates.

The encoder (BGE-small-en-v1.5) is optional at import time: the search code
only consumes a ``path -> cosine score`` mapping.  This keeps unit tests and
the lightweight demo independent of PyTorch while supporting real GPU encoding.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .schema import all_paths, verbalize_path


class TemplateBank:
    """All action sequences up to depth H, their phrases and dense embeddings."""

    def __init__(
        self,
        paths: Sequence[Sequence[str]],
        embeddings: np.ndarray | None = None,
    ):
        self.paths: list[tuple[str, ...]] = [tuple(p) for p in paths]
        self.path_to_idx: dict[tuple[str, ...], int] = {
            p: i for i, p in enumerate(self.paths)
        }
        if embeddings is not None:
            embeddings = np.asarray(embeddings, dtype=np.float32)
            if len(embeddings) != len(self.paths):
                raise ValueError("Embedding row count does not match path count")
        self.embeddings = embeddings

    def __len__(self) -> int:
        return len(self.paths)

    @classmethod
    def build(cls, max_depth: int = 3) -> "TemplateBank":
        return cls(all_paths(max_depth=max_depth))

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "paths.json", "w", encoding="utf-8") as handle:
            json.dump([list(p) for p in self.paths], handle, ensure_ascii=False)
        with open(directory / "phrases.json", "w", encoding="utf-8") as handle:
            json.dump([verbalize_path(p) for p in self.paths], handle, ensure_ascii=False, indent=1)
        if self.embeddings is not None:
            np.save(directory / "template_embs.npy", self.embeddings.astype(np.float16))

    @classmethod
    def load(cls, directory: str | Path) -> "TemplateBank":
        directory = Path(directory)
        with open(directory / "paths.json", encoding="utf-8") as handle:
            paths = json.load(handle)
        emb_path = directory / "template_embs.npy"
        embeddings = np.load(emb_path).astype(np.float32) if emb_path.exists() else None
        return cls(paths, embeddings)

    def scores_for(self, query_embedding: np.ndarray) -> np.ndarray:
        if self.embeddings is None:
            raise RuntimeError("Template embeddings are not loaded")
        q = np.asarray(query_embedding, dtype=np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        return self.embeddings @ q

    def path_scores(self, query_embedding: np.ndarray) -> dict[tuple[str, ...], float]:
        scores = self.scores_for(query_embedding)
        return {p: float(scores[i]) for i, p in enumerate(self.paths)}


class BGEEncoder:
    """Thin Transformers wrapper; BGE v1.5 uses CLS pooling + L2 normalisation."""

    def __init__(self, model_dir: str | Path, device: str = "cuda", batch_size: int = 128):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModel.from_pretrained(str(model_dir))
        self.model.eval().to(device)

    def encode(self, texts: Sequence[str], max_length: int = 128) -> np.ndarray:
        torch = self.torch
        rows: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                output = self.model(**inputs)
                cls = output.last_hidden_state[:, 0]
                cls = torch.nn.functional.normalize(cls.float(), p=2, dim=1)
            rows.append(cls.cpu().numpy().astype(np.float32))
        if not rows:
            return np.empty((0, 384), dtype=np.float32)
        return np.concatenate(rows, axis=0)


def score_map_from_embedding(
    bank: TemplateBank, query_embedding: np.ndarray
) -> Mapping[tuple[str, ...], float]:
    return bank.path_scores(query_embedding)

