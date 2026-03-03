from __future__ import annotations

from pathlib import Path

from .models import SessionDocument, ToolArtifact
from .parser import parse_session_file


def load_session_document(path: Path, include_related: bool = True) -> SessionDocument:
    visited: set[Path] = set()
    return _load_session_document(path, include_related=include_related, visited=visited, depth=0)


def _load_session_document(
    path: Path,
    *,
    include_related: bool,
    visited: set[Path],
    depth: int,
) -> SessionDocument:
    resolved = path.resolve()
    if resolved in visited:
        raise RuntimeError(f"Detected recursive session reference: {resolved}")
    visited.add(resolved)

    document = parse_session_file(path)
    document.depth = depth

    if include_related:
        _attach_related_files(document, include_related=include_related, visited=visited, depth=depth)

    visited.remove(resolved)
    return document


def _attach_related_files(
    document: SessionDocument,
    *,
    include_related: bool,
    visited: set[Path],
    depth: int,
) -> None:
    session_dir = document.source_path.with_suffix("")
    if not session_dir.exists() or not session_dir.is_dir():
        return

    tool_results_dir = session_dir / "tool-results"
    if tool_results_dir.exists() and tool_results_dir.is_dir():
        document.tool_artifacts.extend(_load_tool_artifacts(tool_results_dir))

    subagents_dir = session_dir / "subagents"
    if not subagents_dir.exists() or not subagents_dir.is_dir():
        return

    for sub_path in sorted(subagents_dir.glob("*.jsonl")):
        try:
            sub_doc = _load_session_document(
                sub_path,
                include_related=include_related,
                visited=visited,
                depth=depth + 1,
            )
        except Exception as exc:  # noqa: BLE001
            document.load_errors.append(f"Could not load {sub_path.name}: {exc}")
            continue

        sub_doc.title = sub_path.name
        document.subagents.append(sub_doc)


def _load_tool_artifacts(tool_results_dir: Path) -> list[ToolArtifact]:
    artifacts: list[ToolArtifact] = []
    for txt_path in sorted(tool_results_dir.glob("*.txt")):
        try:
            content = txt_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            content = f"Unable to read artifact: {exc}"

        artifacts.append(
            ToolArtifact(
                artifact_id=txt_path.stem,
                path=txt_path,
                content=content,
            )
        )

    return artifacts
