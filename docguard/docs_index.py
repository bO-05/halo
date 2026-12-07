"""Lightweight, zero-dependency deterministic BM25 search over the frozen Firecrawl/Tavily docs corpus."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{2,}")


def _tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text or "")]


class FrozenDocsIndex:
    """Deterministic BM25 index over versioned Firecrawl/Tavily Markdown chunks."""

    def __init__(self, chunks: list[dict[str, str]]):
        self.chunks = list(chunks)
        self.by_id: dict[str, dict[str, str]] = {c["doc_id"]: c for c in self.chunks}
        self._doc_tokens: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()
        for c in self.chunks:
            text = f"{c.get('domain', '')} {c.get('heading', '')} {c.get('content', '')}"
            toks = _tokenize(text)
            cnt = Counter(toks)
            self._doc_tokens.append(cnt)
            self._doc_lens.append(len(toks) or 1)
            for t in cnt:
                self._df[t] += 1
        self._n = max(len(self.chunks), 1)
        self._avgdl = sum(self._doc_lens) / self._n

    @classmethod
    def from_corpus_file(cls, path: str | Path, domains: list[str] | None = None) -> "FrozenDocsIndex":
        data = json.loads(Path(path).read_text())
        chunks: list[dict[str, str]] = []
        domain_map: dict[str, Any] = data.get("domains", {})
        selected = domains if domains is not None else list(domain_map.keys())
        for d in selected:
            entry = domain_map.get(d)
            if entry:
                chunks.extend(entry.get("chunks", []))
        return cls(chunks)

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        q_tokens = _tokenize(query)
        if not q_tokens or not self.chunks:
            return []
        k1, b = 1.5, 0.75
        scored: list[tuple[float, int]] = []
        for idx, cnt in enumerate(self._doc_tokens):
            score = 0.0
            dl = self._doc_lens[idx]
            for term in q_tokens:
                tf = cnt.get(term, 0)
                if tf == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))
                score += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / self._avgdl))
            if score > 0:
                scored.append((score, idx))
        scored.sort(key=lambda x: (-x[0], self.chunks[x[1]]["doc_id"]))
        results = []
        for score, idx in scored[: max(1, min(top_k, 8))]:
            c = self.chunks[idx]
            results.append(
                {
                    "doc_id": c["doc_id"],
                    "heading": c.get("heading", ""),
                    "url": c.get("url", ""),
                    "score": round(score, 3),
                    "snippet": c.get("content", "")[:380].replace("\n", " "),
                }
            )
        return results

    def fetch(self, doc_id: str, max_chars: int = 2400) -> str:
        c = self.by_id.get(doc_id)
        if not c:
            return f"Error: unknown doc_id '{doc_id}'. Call docs_search first to list valid doc_ids."
        return f"# {c.get('heading', '')}\nSource: {c.get('url', '')}\n\n{c.get('content', '')[:max_chars]}"
