"""Load supported source files and split them into citation-friendly chunks."""

from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    file_name: str
    source_path: str
    start_line: int | None = None
    end_line: int | None = None
    section_header: str | None = None
    page_number: int | None = None

    @property
    def citation(self) -> str:
        if self.page_number is not None:
            return f"[{self.file_name}, page {self.page_number}]"
        if self.start_line is not None and self.end_line is not None:
            return f"[{self.file_name}, lines {self.start_line}-{self.end_line}]"
        return f"[{self.file_name}]"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "DocumentChunk":
        return cls(**data)


def _overlap_size(max_chars: int, overlap: float) -> int:
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be between 0 and 1")
    return max(0, min(max_chars - 1, int(max_chars * overlap)))


def _pack_segments(
    segments: list[tuple[str, int, int, str | None]],
    max_chars: int,
    overlap: float,
) -> list[tuple[str, int, int, str | None]]:
    """Pack logical segments while carrying a character overlap into the next chunk."""
    if max_chars < 100:
        raise ValueError("max_chars must be at least 100")
    overlap_chars = _overlap_size(max_chars, overlap)
    packed: list[tuple[str, int, int, str | None]] = []
    current: list[tuple[str, int, int, str | None]] = []
    current_length = 0

    def emit(items: list[tuple[str, int, int, str | None]]) -> None:
        text = "\n".join(item[0] for item in items).strip()
        if text:
            packed.append((text, items[0][1], items[-1][2], items[-1][3]))

    for segment in segments:
        text, start, end, header = segment
        if len(text) > max_chars:
            lines = text.splitlines()
            for line_number, line in enumerate(lines, start=start):
                if current and current_length + len(line) + 1 > max_chars:
                    emit(current)
                    tail = current[-1][0][-overlap_chars:] if overlap_chars else ""
                    current = [(tail, current[-1][1], current[-1][2], current[-1][3])] if tail else []
                    current_length = len(tail)
                current.append((line, line_number, line_number, header))
                current_length += len(line) + 1
            continue
        if current and current_length + len(text) + 1 > max_chars:
            emit(current)
            tail = current[-1][0][-overlap_chars:] if overlap_chars else ""
            current = [(tail, current[-1][1], current[-1][2], current[-1][3])] if tail else []
            current_length = len(tail)
        current.append(segment)
        current_length += len(text) + 1
    if current:
        emit(current)
    return packed


def _markdown_segments(text: str) -> list[tuple[str, int, int, str | None]]:
    segments: list[tuple[str, int, int, str | None]] = []
    section: str | None = None
    buffer: list[str] = []
    start = 1
    for number, line in enumerate(text.splitlines(), start=1):
        heading = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
        if heading:
            if buffer and "\n".join(buffer).strip():
                segments.append(("\n".join(buffer), start, number - 1, section))
            section = heading.group(1).strip()
            buffer = [line]
            start = number
        else:
            buffer.append(line)
    if buffer and "\n".join(buffer).strip():
        segments.append(("\n".join(buffer), start, len(text.splitlines()), section))
    return segments


def _python_segments(text: str) -> list[tuple[str, int, int, str | None]]:
    lines = text.splitlines()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return [(text, 1, len(lines), None)]
    nodes = sorted(
        (node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))),
        key=lambda node: node.lineno,
    )
    if not nodes:
        return [(text, 1, len(lines), None)]
    segments: list[tuple[str, int, int, str | None]] = []
    preamble_end = nodes[0].lineno - 1
    if preamble_end:
        segments.append(("\n".join(lines[:preamble_end]), 1, preamble_end, None))
    for index, node in enumerate(nodes):
        end = getattr(node, "end_lineno", None) or (nodes[index + 1].lineno - 1 if index + 1 < len(nodes) else len(lines))
        name = getattr(node, "name", None)
        segments.append(("\n".join(lines[node.lineno - 1 : end]), node.lineno, end, name))
    return segments


def chunk_text(
    text: str,
    file_name: str,
    source_path: str = "",
    *,
    max_chars: int = 1800,
    overlap: float = 0.10,
    section_aware: bool = True,
    page_number: int | None = None,
) -> list[DocumentChunk]:
    suffix = Path(file_name).suffix.lower()
    if suffix in {".py", ".pyw"}:
        segments = _python_segments(text)
    elif suffix in {".md", ".markdown"} and section_aware:
        segments = _markdown_segments(text)
    else:
        lines = text.splitlines()
        segments = [(text, 1, max(1, len(lines)), None)]
    packed = _pack_segments(segments, max_chars, overlap)
    return [
        DocumentChunk(
            text=chunk,
            file_name=file_name,
            source_path=source_path,
            start_line=start,
            end_line=end,
            section_header=header,
            page_number=page_number,
        )
        for chunk, start, end, header in packed
    ]


def _read_pdf(path: Path) -> list[DocumentChunk]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF ingestion requires pypdf; install requirements.txt") from exc
    chunks: list[DocumentChunk] = []
    for page_number, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = page.extract_text() or ""
        chunks.extend(chunk_text(text, path.name, str(path), page_number=page_number))
    return chunks


def ingest_file(path: str | Path, *, max_chars: int = 1800, overlap: float = 0.10) -> list[DocumentChunk]:
    file_path = Path(path)
    if file_path.suffix.lower() == ".pdf":
        return _read_pdf(file_path)
    if file_path.suffix.lower() not in {".md", ".markdown", ".py", ".pyw", ".txt"}:
        return []
    text = file_path.read_text(encoding="utf-8")
    return chunk_text(text, file_path.name, str(file_path), max_chars=max_chars, overlap=overlap)


def ingest_paths(paths: Iterable[str | Path], *, max_chars: int = 1800, overlap: float = 0.10) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for raw_path in paths:
        path = Path(raw_path)
        candidates = sorted(path.rglob("*") if path.is_dir() else [path])
        for candidate in candidates:
            if candidate.is_file():
                chunks.extend(ingest_file(candidate, max_chars=max_chars, overlap=overlap))
    return chunks
