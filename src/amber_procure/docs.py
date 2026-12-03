"""Document loading and source verification.

The key anti-hallucination primitive lives here: `locate()` takes a quote the LLM
claims came from a document and finds it in the actual text (tolerant of whitespace,
markdown and punctuation differences). If it is not there, the finding is not trusted.
"""

from __future__ import annotations

import csv
import difflib
import re
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .schemas import SourceRef

_TRANSLATE = str.maketrans(
    {
        "‘": "'", "’": "'", "“": '"', "”": '"',
        "–": "-", "—": "-", "−": "-", " ": " ",
        "±": "+/-", "*": " ", "|": " ", "#": " ", "`": " ", "_": " ",
    }
)


def normalize(text: str) -> str:
    text = text.translate(_TRANSLATE).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .;:,\"'")


@dataclass
class _PageIndex:
    norm: str
    line_starts: list[int]  # offset in `norm` where each line begins


@dataclass
class Document:
    doc_id: str
    path: str
    kind: str  # text | pdf | csv
    pages: list[str]
    rows: list[dict[str, str]] = field(default_factory=list)
    _index: list[_PageIndex] = field(default_factory=list, repr=False)

    # ------------------------------------------------------------------ rendering for the LLM
    def numbered(self, max_chars: Optional[int] = None) -> str:
        """Text with [p<page> L<line>] prefixes so the model can see structure."""
        out: list[str] = []
        for p, page in enumerate(self.pages, 1):
            for n, line in enumerate(page.splitlines(), 1):
                if line.strip():
                    out.append(f"[p{p} L{n}] {line}")
        text = "\n".join(out)
        return text if max_chars is None else text[:max_chars]

    def chunks(self, max_chars: int = 12000) -> list[str]:
        """Numbered text split on line boundaries."""
        lines = self.numbered().splitlines()
        chunks, cur, size = [], [], 0
        for line in lines:
            if size + len(line) > max_chars and cur:
                chunks.append("\n".join(cur))
                cur, size = [], 0
            cur.append(line)
            size += len(line) + 1
        if cur:
            chunks.append("\n".join(cur))
        return chunks

    # ------------------------------------------------------------------ verification
    def _build_index(self) -> None:
        if self._index:
            return
        for page in self.pages:
            parts, starts, pos = [], [], 0
            for line in page.splitlines():
                n = normalize(line)
                starts.append(pos)
                parts.append(n)
                pos += len(n) + 1
            self._index.append(_PageIndex(" ".join(parts), starts))

    def locate(self, quote: str, fuzzy: float = 0.88) -> Optional[SourceRef]:
        """Find `quote` in the document. Returns a verified SourceRef or None."""
        q = normalize(quote or "")
        if len(q) < 3:
            return None
        self._build_index()
        parts = [x for x in re.split(r"\s*(?:\.\.\.|\u2026)\s*", quote or "") if len(normalize(x)) >= 3]
        if len(parts) > 1:  # elided quote "A ... B": every fragment must be on the same page, in order
            first = self.locate(parts[0], fuzzy)
            if first is None:
                return None
            norm = self._index[(first.page or 1) - 1].norm
            pos = 0
            for part in parts:
                pos = norm.find(normalize(part), pos)
                if pos < 0:
                    return None
            return first.model_copy(update={"quote": (quote or "").strip()})
        for p, idx in enumerate(self._index, 1):
            pos = idx.norm.find(q)
            if pos >= 0:
                return self._ref(p, idx, pos, quote)
        # Fuzzy fallback: the model may have changed a character or two.
        best = (0.0, 0, 0)
        for p, idx in enumerate(self._index, 1):
            m = difflib.SequenceMatcher(None, idx.norm, q, autojunk=False)
            blk = max(m.get_matching_blocks(), key=lambda b: b.size)
            if blk.size == 0:
                continue
            start = max(0, blk.a - blk.b)
            window = idx.norm[start : start + len(q)]
            ratio = difflib.SequenceMatcher(None, window, q, autojunk=False).ratio()
            if ratio > best[0]:
                best = (ratio, p, start)
        if best[0] >= fuzzy:
            p, start = best[1], best[2]
            return self._ref(p, self._index[p - 1], start, quote)
        return None

    def _ref(self, page: int, idx: _PageIndex, pos: int, quote: str) -> SourceRef:
        line = bisect_right(idx.line_starts, pos)
        if self.kind == "csv":
            row = line - 1  # line 1 is the header -> data row numbers start at 1
            return SourceRef(doc_id=self.doc_id, locator=f"row {row}", row=row, quote=quote.strip(), verified=True)
        loc = f"page {page}, line {line}" if len(self.pages) > 1 or self.kind == "pdf" else f"line {line}"
        return SourceRef(doc_id=self.doc_id, locator=loc, page=page, line=line, quote=quote.strip(), verified=True)

    def line_text(self, ref: SourceRef) -> str:
        """Original text of the line a verified ref points at (for checking numbers on table rows)."""
        if not ref.verified:
            return ""
        page = self.pages[(ref.page or 1) - 1]
        n = ref.line if ref.line else (ref.row + 1 if ref.row else 0)
        lines = page.splitlines()
        return lines[n - 1] if 0 < n <= len(lines) else ""

    def ref(self, quote: str) -> SourceRef:
        """Verified ref if found, otherwise an explicitly unverified one."""
        found = self.locate(quote)
        if found:
            return found
        return SourceRef(doc_id=self.doc_id, locator="NOT FOUND IN SOURCE", quote=(quote or "").strip(), verified=False)

    def row_ref(self, row_number: int, columns: Optional[list[str]] = None) -> SourceRef:
        row = self.rows[row_number - 1]
        cols = columns or list(row.keys())
        quote = ", ".join(f"{c}={row.get(c, '')}" for c in cols)
        return SourceRef(doc_id=self.doc_id, locator=f"row {row_number}", row=row_number, quote=quote, verified=True)


def load_document(path: str | Path, doc_id: Optional[str] = None) -> Document:
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Input document not found: {p}")
    did = doc_id or p.name
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(p))
        pages = [(pg.extract_text() or "") for pg in reader.pages]
        if not any(t.strip() for t in pages):
            raise ValueError(f"{p.name}: PDF has no extractable text (scanned?). OCR it first.")
        return Document(did, str(p), "pdf", pages)
    if suffix in (".csv", ".tsv"):
        text = p.read_text(encoding="utf-8-sig")
        dialect = "excel-tab" if suffix == ".tsv" else "excel"
        rows = [
            {(k or "").strip(): (v or "").strip() for k, v in r.items()}
            for r in csv.DictReader(text.splitlines(), dialect=dialect)
        ]
        return Document(did, str(p), "csv", [text], rows=rows)
    return Document(did, str(p), "text", [p.read_text(encoding="utf-8", errors="replace")])
