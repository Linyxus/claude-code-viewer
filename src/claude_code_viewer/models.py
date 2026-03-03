from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ContentBlock:
    block_type: str
    payload: Any
    text: str | None = None
    title: str | None = None
    origin: str = "message"
    is_foldable: bool = False


@dataclass(slots=True)
class TimelineEvent:
    index: int
    line_no: int
    source_path: Path
    event_type: str
    role: str
    timestamp: str | None
    summary: str
    content_blocks: list[ContentBlock] = field(default_factory=list)
    raw: Any = None
    parse_error: str | None = None


@dataclass(slots=True)
class SessionStats:
    event_count: int = 0
    block_count: int = 0
    tool_call_count: int = 0
    tool_result_count: int = 0
    error_count: int = 0
    event_type_counts: dict[str, int] = field(default_factory=dict)
    role_counts: dict[str, int] = field(default_factory=dict)


@dataclass(slots=True)
class ToolArtifact:
    artifact_id: str
    path: Path
    content: str


@dataclass(slots=True)
class SessionDocument:
    source_path: Path
    session_id: str
    title: str
    events: list[TimelineEvent]
    stats: SessionStats
    subagents: list[SessionDocument] = field(default_factory=list)
    tool_artifacts: list[ToolArtifact] = field(default_factory=list)
    load_errors: list[str] = field(default_factory=list)
    depth: int = 0


@dataclass(slots=True)
class SessionChoice:
    key: str
    path: Path
    label: str
    source_label: str
    summary: str | None = None
