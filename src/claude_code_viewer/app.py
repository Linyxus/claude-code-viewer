from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Sequence

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .models import ContentBlock, SessionChoice, SessionDocument, TimelineEvent
from .resolver import load_session_document

PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = PACKAGE_DIR / "templates"
STATIC_DIR = PACKAGE_DIR / "static"


def build_session_choices(session_sources: Sequence[Path]) -> tuple[list[SessionChoice], list[str]]:
    discovered: list[tuple[Path, str, str, str | None]] = []
    errors: list[str] = []
    seen_paths: set[Path] = set()

    for source in session_sources:
        source_path = source.expanduser()
        if not source_path.exists():
            errors.append(f"{source_path}: path does not exist")
            continue

        if source_path.is_file():
            if source_path.suffix != ".jsonl":
                errors.append(f"{source_path}: expected a .jsonl file")
                continue
            _append_candidate(
                discovered,
                seen_paths,
                source_path,
                label=source_path.stem,
                source_label=source_path.name,
                summary=None,
            )
            continue

        if source_path.is_dir():
            directory_choices, directory_errors = _build_choices_from_directory(source_path)
            errors.extend(directory_errors)
            for path, label, source_label, summary in directory_choices:
                _append_candidate(discovered, seen_paths, path, label, source_label, summary)
            continue

        errors.append(f"{source_path}: unsupported path type")

    choices = [
        SessionChoice(
            key=str(index),
            path=path,
            label=label,
            source_label=source_label,
            summary=summary,
        )
        for index, (path, label, source_label, summary) in enumerate(discovered)
    ]
    return choices, errors


def create_app(
    session_sources: Sequence[Path],
    *,
    title: str = "Claude Code Sessions",
    include_related: bool = True,
) -> FastAPI:
    choices, discovery_errors = build_session_choices(session_sources)

    app = FastAPI(title="Claude Code Viewer")
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    templates = Jinja2Templates(directory=TEMPLATES_DIR)
    templates.env.filters["tojson_pretty"] = _tojson_pretty
    templates.env.filters["truncate_middle"] = _truncate_middle
    templates.env.globals["display_events"] = _build_display_events
    templates.env.globals["subagent_tool_map"] = _build_subagent_tool_map

    app.state.templates = templates
    app.state.page_title = title
    app.state.include_related = include_related
    app.state.session_choices = choices
    app.state.discovery_errors = discovery_errors
    app.state.session_cache: dict[str, SessionDocument] = {}
    app.state.session_load_errors: dict[str, str] = {}

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        session_choices: list[SessionChoice] = request.app.state.session_choices
        selected_choice = _select_choice(session_choices, request.query_params.get("session"))
        technical_mode = _is_technical_mode(request.query_params.get("technical"))
        selected_session, selected_error = _get_selected_session(request.app, selected_choice)

        load_errors = list(request.app.state.discovery_errors)
        if selected_error:
            load_errors.append(selected_error)

        sessions_for_filters = [selected_session] if selected_session else []
        merged_selected_events = (
            _build_display_events(selected_session, technical_mode=technical_mode) if selected_session else []
        )
        context = {
            "request": request,
            "title": request.app.state.page_title,
            "session_choices": session_choices,
            "selected_choice": selected_choice,
            "selected_session": selected_session,
            "conversation_count": len(session_choices),
            "selected_event_count": len(merged_selected_events),
            "selected_tool_calls": selected_session.stats.tool_call_count if selected_session else 0,
            "load_errors": load_errors,
            "event_types": _collect_event_types(sessions_for_filters),
            "roles": _collect_roles(sessions_for_filters),
            "technical_mode": technical_mode,
        }
        return request.app.state.templates.TemplateResponse(request, "index.html", context)

    @app.get("/healthz", response_class=JSONResponse)
    def health() -> JSONResponse:
        return JSONResponse({"ok": True, "sessions": len(app.state.session_choices)})

    return app


def _build_choices_from_directory(
    directory: Path,
) -> tuple[list[tuple[Path, str, str, str | None]], list[str]]:
    choices: list[tuple[Path, str, str, str | None]] = []
    errors: list[str] = []
    indexed_resolved_paths: set[Path] = set()

    index_path = directory / "sessions-index.json"
    if index_path.exists() and index_path.is_file():
        try:
            data = json.loads(index_path.read_text(encoding="utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            errors.append(f"{index_path}: invalid JSON ({exc})")
        except OSError as exc:
            errors.append(f"{index_path}: unable to read ({exc})")
        else:
            entries = data.get("entries")
            if isinstance(entries, list):
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    session_id = entry.get("sessionId")
                    if not isinstance(session_id, str) or not session_id:
                        continue
                    session_file = directory / f"{session_id}.jsonl"
                    if not session_file.exists() or not session_file.is_file():
                        continue

                    summary = entry.get("summary")
                    summary_text = summary.strip() if isinstance(summary, str) and summary.strip() else None
                    label = summary_text or session_id
                    choices.append((session_file, label, session_file.name, summary_text))
                    indexed_resolved_paths.add(session_file.resolve())

    for session_file in sorted(directory.glob("*.jsonl")):
        resolved = session_file.resolve()
        if resolved in indexed_resolved_paths:
            continue
        choices.append((session_file, session_file.stem, session_file.name, None))

    if not choices:
        errors.append(f"{directory}: no top-level .jsonl conversations found")

    return choices, errors


def _append_candidate(
    discovered: list[tuple[Path, str, str, str | None]],
    seen_paths: set[Path],
    path: Path,
    label: str,
    source_label: str,
    summary: str | None,
) -> None:
    resolved = path.resolve()
    if resolved in seen_paths:
        return
    seen_paths.add(resolved)
    discovered.append((path, label, source_label, summary))


def _select_choice(choices: Sequence[SessionChoice], requested_key: str | None) -> SessionChoice | None:
    if not choices:
        return None
    if requested_key is None:
        return choices[0]
    for choice in choices:
        if choice.key == requested_key:
            return choice
    return choices[0]


def _get_selected_session(app: FastAPI, choice: SessionChoice | None) -> tuple[SessionDocument | None, str | None]:
    if choice is None:
        return None, None

    cached = app.state.session_cache.get(choice.key)
    if cached is not None:
        return cached, None

    known_error = app.state.session_load_errors.get(choice.key)
    if known_error is not None:
        return None, known_error

    try:
        loaded = load_session_document(choice.path, include_related=app.state.include_related)
    except Exception as exc:  # noqa: BLE001
        error = f"{choice.path}: {exc}"
        app.state.session_load_errors[choice.key] = error
        return None, error

    loaded.title = choice.source_label
    app.state.session_cache[choice.key] = loaded
    return loaded, None


def _tojson_pretty(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)


def _truncate_middle(value: object, left: int = 40, right: int = 20) -> str:
    text = str(value)
    if len(text) <= left + right + 3:
        return text
    return f"{text[:left]}...{text[-right:]}"


def _collect_event_types(sessions: Sequence[SessionDocument]) -> list[str]:
    event_types: set[str] = set()
    for session in sessions:
        event_types.update(session.stats.event_type_counts.keys())
    return sorted(event_types)


def _collect_roles(sessions: Sequence[SessionDocument]) -> list[str]:
    roles: set[str] = set()
    for session in sessions:
        roles.update(session.stats.role_counts.keys())
    return sorted(roles)


def _merge_consecutive_assistant_events(events: Sequence[TimelineEvent]) -> list[TimelineEvent]:
    merged: list[TimelineEvent] = []
    for event in events:
        if merged and _can_merge_assistant_events(merged[-1], event):
            previous = merged[-1]
            previous.content_blocks.extend(event.content_blocks)
            if not previous.timestamp and event.timestamp:
                previous.timestamp = event.timestamp
            if event.summary and event.summary not in previous.summary:
                previous.summary = f"{previous.summary}\n{event.summary}"
            if event.parse_error:
                if previous.parse_error:
                    previous.parse_error = f"{previous.parse_error}\n{event.parse_error}"
                else:
                    previous.parse_error = event.parse_error
            if isinstance(previous.raw, list):
                previous.raw.append(event.raw)
            else:
                previous.raw = [previous.raw, event.raw]
            continue

        cloned_raw = deepcopy(event.raw)
        merged.append(
            TimelineEvent(
                index=event.index,
                line_no=event.line_no,
                source_path=event.source_path,
                event_type=event.event_type,
                role=event.role,
                timestamp=event.timestamp,
                summary=event.summary,
                content_blocks=_clone_content_blocks(event.content_blocks),
                raw=cloned_raw,
                parse_error=event.parse_error,
            )
        )
    return merged


def _can_merge_assistant_events(previous: TimelineEvent, current: TimelineEvent) -> bool:
    if previous.role != "assistant" or current.role != "assistant":
        return False
    return _is_assistant_chat_payload(previous) and _is_assistant_chat_payload(current)


def _is_assistant_chat_payload(event: TimelineEvent) -> bool:
    if event.parse_error or not event.content_blocks:
        return False
    mergeable_types = {"text", "thinking", "tool_use", "tool_result", "meta"}
    return all(block.block_type in mergeable_types for block in event.content_blocks)


def _build_display_events(session: SessionDocument, technical_mode: bool = False) -> list[TimelineEvent]:
    events = _clone_timeline_events(session.events)
    _normalize_special_events_to_claude(events)
    subagent_tool_ids = set(_build_subagent_parent_tool_map(session).keys())
    events = _attach_tool_results_to_tool_calls(events, excluded_tool_ids=subagent_tool_ids)
    if not technical_mode:
        events = _filter_user_friendly_blocks(events)

    filtered_events: list[TimelineEvent] = []
    for event in events:
        raw = event.raw
        if isinstance(raw, dict):
            parent_tool_id = raw.get("parentToolUseID")
            if isinstance(parent_tool_id, str) and parent_tool_id in subagent_tool_ids:
                continue
        if not event.content_blocks and not event.parse_error:
            continue
        filtered_events.append(event)

    return _merge_consecutive_assistant_events(filtered_events)


def _build_subagent_tool_map(session: SessionDocument) -> dict[str, dict[str, str]]:
    parent_map = _build_subagent_parent_tool_map(session)
    if not parent_map or not session.subagents:
        return {}

    subagent_by_id: dict[str, SessionDocument] = {}
    for subagent in session.subagents:
        stem = subagent.source_path.stem
        agent_id = stem[len("agent-") :] if stem.startswith("agent-") else stem
        subagent_by_id[agent_id] = subagent

    request_by_tool = _build_subagent_request_map(session.events)
    summary_map: dict[str, dict[str, str]] = {}

    for tool_use_id, agent_id in parent_map.items():
        subagent = subagent_by_id.get(agent_id)
        if subagent is None:
            continue

        request_text = request_by_tool.get(tool_use_id, "No request captured.")
        output_text = _extract_subagent_output(subagent)
        summary_map[tool_use_id] = {
            "request": request_text,
            "output": output_text,
        }

    return summary_map


def _build_subagent_parent_tool_map(session: SessionDocument) -> dict[str, str]:
    parent_map: dict[str, str] = {}
    for event in session.events:
        raw = event.raw
        if not isinstance(raw, dict):
            continue
        parent_tool_id = raw.get("parentToolUseID")
        data = raw.get("data")
        if not isinstance(parent_tool_id, str) or not isinstance(data, dict):
            continue
        agent_id = data.get("agentId")
        if isinstance(agent_id, str) and agent_id:
            parent_map[parent_tool_id] = agent_id
    return parent_map


def _build_subagent_request_map(events: Sequence[TimelineEvent]) -> dict[str, str]:
    request_by_tool: dict[str, str] = {}
    for event in events:
        for block in event.content_blocks:
            if block.block_type != "tool_use" or not isinstance(block.payload, dict):
                continue
            tool_use_id = block.payload.get("id")
            if not isinstance(tool_use_id, str) or not tool_use_id:
                continue
            request_by_tool[tool_use_id] = _render_subagent_request(block.payload.get("input"))
    return request_by_tool


def _render_subagent_request(value: Any) -> str:
    if isinstance(value, dict):
        prompt = value.get("prompt")
        if isinstance(prompt, str) and prompt.strip():
            return prompt.strip()
        description = value.get("description")
        if isinstance(description, str) and description.strip():
            return description.strip()
        return _clamp_text(_tojson_pretty(value))
    if isinstance(value, str):
        return value.strip() or "No request captured."
    if value is None:
        return "No request captured."
    return _clamp_text(str(value))


def _extract_subagent_output(session: SessionDocument) -> str:
    merged_events = _merge_consecutive_assistant_events(session.events)
    for event in reversed(merged_events):
        if event.role != "assistant":
            continue
        text_chunks: list[str] = []
        for block in event.content_blocks:
            if block.block_type != "text" or not isinstance(block.text, str):
                continue
            cleaned = block.text.strip()
            if cleaned and cleaned != "(no content)":
                text_chunks.append(cleaned)
        if text_chunks:
            return _clamp_text("\n\n".join(text_chunks), limit=6000)

    for event in reversed(merged_events):
        if event.role == "assistant" and event.summary.strip():
            return _clamp_text(event.summary.strip(), limit=6000)

    return "No output captured."


def _clamp_text(text: str, *, limit: int = 3000) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _clone_content_blocks(blocks: Sequence[ContentBlock]) -> list[ContentBlock]:
    cloned: list[ContentBlock] = []
    for block in blocks:
        cloned.append(
            ContentBlock(
                block_type=block.block_type,
                payload=deepcopy(block.payload),
                text=block.text,
                title=block.title,
                origin=block.origin,
                is_foldable=block.is_foldable,
            )
        )
    return cloned


def _clone_timeline_events(events: Sequence[TimelineEvent]) -> list[TimelineEvent]:
    cloned_events: list[TimelineEvent] = []
    for event in events:
        cloned_events.append(
            TimelineEvent(
                index=event.index,
                line_no=event.line_no,
                source_path=event.source_path,
                event_type=event.event_type,
                role=event.role,
                timestamp=event.timestamp,
                summary=event.summary,
                content_blocks=_clone_content_blocks(event.content_blocks),
                raw=deepcopy(event.raw),
                parse_error=event.parse_error,
            )
        )
    return cloned_events


def _attach_tool_results_to_tool_calls(
    events: Sequence[TimelineEvent],
    *,
    excluded_tool_ids: set[str],
) -> list[TimelineEvent]:
    tool_call_blocks: dict[str, ContentBlock] = {}
    for event in events:
        for block in event.content_blocks:
            if block.block_type != "tool_use" or not isinstance(block.payload, dict):
                continue
            tool_use_id = block.payload.get("id")
            if isinstance(tool_use_id, str) and tool_use_id:
                tool_call_blocks[tool_use_id] = block

    for event in events:
        remaining_blocks: list[ContentBlock] = []
        for block in event.content_blocks:
            if block.block_type != "tool_result" or not isinstance(block.payload, dict):
                remaining_blocks.append(block)
                continue

            related_tool_use_id = block.payload.get("tool_use_id")
            if not isinstance(related_tool_use_id, str) or not related_tool_use_id:
                remaining_blocks.append(block)
                continue

            if related_tool_use_id in excluded_tool_ids:
                continue

            target_tool_call = tool_call_blocks.get(related_tool_use_id)
            if target_tool_call is None or not isinstance(target_tool_call.payload, dict):
                remaining_blocks.append(block)
                continue

            attached_results = target_tool_call.payload.setdefault("attached_results", [])
            if isinstance(attached_results, list):
                rendered_result = block.text if isinstance(block.text, str) and block.text else _tojson_pretty(block.payload)
                attached_results.append(rendered_result)
            continue

        event.content_blocks = remaining_blocks

    return list(events)


def _normalize_special_events_to_claude(events: Sequence[TimelineEvent]) -> None:
    for event in events:
        normalized_role = (event.role or "").strip().lower()
        normalized_type = (event.event_type or "").strip().lower()
        if normalized_role in {"external", "summary"} or normalized_type in {
            "summary",
            "file-history-snapshot",
        }:
            event.role = "assistant"
            if normalized_type == "file-history-snapshot":
                snapshot_text = "File history snapshot"
                event.content_blocks = [
                    ContentBlock(
                        block_type="text",
                        payload={"text": snapshot_text},
                        text=snapshot_text,
                        title="text",
                        origin="record",
                        is_foldable=False,
                    )
                ]
                continue

            for block in event.content_blocks:
                if block.block_type in {"meta", "raw", "unknown"} and isinstance(block.text, str) and block.text:
                    block.block_type = "text"
                    block.title = "text"
                    block.is_foldable = False


def _filter_user_friendly_blocks(events: Sequence[TimelineEvent]) -> list[TimelineEvent]:
    filtered_events: list[TimelineEvent] = []
    for event in events:
        remaining_blocks: list[ContentBlock] = []
        for block in event.content_blocks:
            if block.block_type == "tool_use":
                remaining_blocks.append(block)
                continue
            if block.block_type == "thinking":
                remaining_blocks.append(block)
                continue
            if block.block_type == "text" and event.role in {"assistant", "user"}:
                remaining_blocks.append(block)
                continue
        event.content_blocks = remaining_blocks
        filtered_events.append(event)
    return filtered_events


def _is_technical_mode(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}
