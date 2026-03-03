from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import ContentBlock, SessionDocument, SessionStats, TimelineEvent


def parse_session_file(path: Path) -> SessionDocument:
    events: list[TimelineEvent] = []
    event_type_counts: dict[str, int] = {}
    role_counts: dict[str, int] = {}
    load_errors: list[str] = []

    session_id = path.stem

    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise RuntimeError(f"Unable to read {path}: {exc}") from exc

    for index, line in enumerate(lines):
        line_no = index + 1
        if not line.strip():
            continue

        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            event = TimelineEvent(
                index=len(events),
                line_no=line_no,
                source_path=path,
                event_type="parse-error",
                role="parser",
                timestamp=None,
                summary="Invalid JSON line",
                parse_error=str(exc),
                raw=line,
            )
            events.append(event)
            load_errors.append(f"Line {line_no}: {exc}")
            event_type_counts[event.event_type] = event_type_counts.get(event.event_type, 0) + 1
            role_counts[event.role] = role_counts.get(event.role, 0) + 1
            continue

        if isinstance(record, dict):
            record_session_id = record.get("sessionId")
            if isinstance(record_session_id, str) and record_session_id:
                session_id = record_session_id
        event = _normalize_record(record, len(events), line_no, path)
        events.append(event)

        event_type_counts[event.event_type] = event_type_counts.get(event.event_type, 0) + 1
        role_counts[event.role] = role_counts.get(event.role, 0) + 1

    stats = _build_stats(events, event_type_counts, role_counts)
    return SessionDocument(
        source_path=path,
        session_id=session_id,
        title=path.name,
        events=events,
        stats=stats,
        load_errors=load_errors,
    )


def _build_stats(
    events: list[TimelineEvent], event_type_counts: dict[str, int], role_counts: dict[str, int]
) -> SessionStats:
    block_count = 0
    tool_call_count = 0
    tool_result_count = 0
    error_count = 0

    for event in events:
        block_count += len(event.content_blocks)
        if event.parse_error:
            error_count += 1

        for block in event.content_blocks:
            if block.block_type == "tool_use":
                tool_call_count += 1
            elif block.block_type == "tool_result":
                tool_result_count += 1

    return SessionStats(
        event_count=len(events),
        block_count=block_count,
        tool_call_count=tool_call_count,
        tool_result_count=tool_result_count,
        error_count=error_count,
        event_type_counts=event_type_counts,
        role_counts=role_counts,
    )


def _normalize_record(record: Any, index: int, line_no: int, source_path: Path) -> TimelineEvent:
    if not isinstance(record, dict):
        return TimelineEvent(
            index=index,
            line_no=line_no,
            source_path=source_path,
            event_type="unknown",
            role="unknown",
            timestamp=None,
            summary="Non-object JSON record",
            raw=record,
        )

    blocks = _extract_content_blocks(record)
    event_type = _extract_event_type(record)
    role = _extract_role(record)
    timestamp = _extract_timestamp(record)
    summary = _summarize_event(event_type, blocks, record)

    return TimelineEvent(
        index=index,
        line_no=line_no,
        source_path=source_path,
        event_type=event_type,
        role=role,
        timestamp=timestamp,
        summary=summary,
        content_blocks=blocks,
        raw=record,
    )


def _extract_event_type(record: dict[str, Any]) -> str:
    event_type = record.get("type")
    if isinstance(event_type, str) and event_type:
        return event_type

    message = record.get("message")
    if isinstance(message, dict):
        msg_type = message.get("type")
        if isinstance(msg_type, str) and msg_type:
            return msg_type

    return "unknown"


def _extract_role(record: dict[str, Any]) -> str:
    message = record.get("message")
    if isinstance(message, dict):
        role = message.get("role")
        if isinstance(role, str) and role:
            return role

    if record.get("type") == "progress":
        nested = _progress_message_object(record)
        if isinstance(nested, dict):
            role = nested.get("role")
            if isinstance(role, str) and role:
                return role

    user_type = record.get("userType")
    if isinstance(user_type, str) and user_type:
        return user_type

    event_type = record.get("type")
    if isinstance(event_type, str) and event_type:
        return event_type

    return "unknown"


def _extract_timestamp(record: dict[str, Any]) -> str | None:
    timestamp = record.get("timestamp")
    if isinstance(timestamp, str) and timestamp:
        return timestamp

    if record.get("type") == "progress":
        nested = record.get("data")
        if isinstance(nested, dict):
            message = nested.get("message")
            if isinstance(message, dict):
                ts = message.get("timestamp")
                if isinstance(ts, str) and ts:
                    return ts

    return None


def _extract_content_blocks(record: dict[str, Any]) -> list[ContentBlock]:
    blocks: list[ContentBlock] = []

    top_level_message = record.get("message")
    if isinstance(top_level_message, dict):
        blocks.extend(_extract_from_message_dict(top_level_message, origin="message"))

    if record.get("type") == "progress":
        progress_blocks = _extract_progress_blocks(record)
        blocks.extend(progress_blocks)

    if not blocks:
        inferred = _infer_plain_summary(record)
        if inferred:
            blocks.append(
                ContentBlock(
                    block_type="meta",
                    payload={"text": inferred},
                    text=inferred,
                    title="metadata",
                    origin="record",
                    is_foldable=False,
                )
            )

    return blocks


def _extract_progress_blocks(record: dict[str, Any]) -> list[ContentBlock]:
    blocks: list[ContentBlock] = []
    data = record.get("data")
    if not isinstance(data, dict):
        return blocks

    nested_message = _progress_message_object(record)
    if isinstance(nested_message, dict):
        blocks.extend(_extract_from_message_dict(nested_message, origin="progress"))

    normalized = data.get("normalizedMessages")
    if isinstance(normalized, list):
        for entry in normalized:
            if isinstance(entry, dict):
                blocks.extend(_extract_from_message_dict(entry, origin="progress"))

    prompt = data.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        blocks.append(
            ContentBlock(
                block_type="text",
                payload={"text": prompt},
                text=prompt,
                title="prompt",
                origin="progress",
                is_foldable=False,
            )
        )

    return blocks


def _progress_message_object(record: dict[str, Any]) -> dict[str, Any] | None:
    data = record.get("data")
    if not isinstance(data, dict):
        return None
    wrapped = data.get("message")
    if not isinstance(wrapped, dict):
        return None
    message = wrapped.get("message")
    if isinstance(message, dict):
        return message
    return None


def _extract_from_message_dict(message: dict[str, Any], origin: str) -> list[ContentBlock]:
    content = message.get("content")
    if isinstance(content, str):
        text = content.strip()
        if not text:
            return []
        return [
            ContentBlock(
                block_type="text",
                payload={"text": text},
                text=text,
                title="text",
                origin=origin,
                is_foldable=False,
            )
        ]

    if not isinstance(content, list):
        return []

    blocks: list[ContentBlock] = []
    for item in content:
        if isinstance(item, dict):
            block_type = str(item.get("type", "unknown"))
            text = _extract_block_text(block_type, item)
            title = _extract_block_title(block_type, item)
            blocks.append(
                ContentBlock(
                    block_type=block_type,
                    payload=item,
                    text=text,
                    title=title,
                    origin=origin,
                    is_foldable=block_type in {"tool_use", "tool_result", "thinking"},
                )
            )
        else:
            rendered = str(item)
            blocks.append(
                ContentBlock(
                    block_type="raw",
                    payload=item,
                    text=rendered,
                    title="raw",
                    origin=origin,
                    is_foldable=True,
                )
            )
    return blocks


def _extract_block_title(block_type: str, payload: dict[str, Any]) -> str | None:
    if block_type == "tool_use":
        name = payload.get("name")
        return f"tool call: {name}" if isinstance(name, str) else "tool call"
    if block_type == "tool_result":
        tool_use_id = payload.get("tool_use_id")
        if isinstance(tool_use_id, str) and tool_use_id:
            return f"tool result: {tool_use_id}"
        return "tool result"
    if block_type == "thinking":
        return "thinking"
    if block_type == "text":
        return "text"
    return block_type


def _extract_block_text(block_type: str, payload: dict[str, Any]) -> str | None:
    if block_type == "text":
        text = payload.get("text")
        return text if isinstance(text, str) else None

    if block_type == "thinking":
        text = payload.get("thinking")
        return text if isinstance(text, str) else None

    if block_type == "tool_result":
        content = payload.get("content")
        return _render_tool_result_content(content)

    if block_type == "tool_use":
        name = payload.get("name")
        if isinstance(name, str):
            return f"{name}"
        return None

    return None


def _render_tool_result_content(content: Any) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        chunks: list[str] = []
        for entry in content:
            if isinstance(entry, dict):
                entry_type = entry.get("type")
                if entry_type == "text" and isinstance(entry.get("text"), str):
                    chunks.append(entry["text"])
                else:
                    chunks.append(json.dumps(entry, ensure_ascii=False, indent=2))
            else:
                chunks.append(str(entry))
        return "\n\n".join(chunks)

    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False, indent=2)

    return str(content)


def _infer_plain_summary(record: dict[str, Any]) -> str | None:
    fields = ["summary", "firstPrompt", "slug", "requestId", "messageId"]
    for field_name in fields:
        value = record.get(field_name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _summarize_event(event_type: str, blocks: list[ContentBlock], record: dict[str, Any]) -> str:
    for block in blocks:
        if block.block_type == "tool_use":
            name = None
            if isinstance(block.payload, dict):
                name_value = block.payload.get("name")
                if isinstance(name_value, str):
                    name = name_value
            return f"Tool call: {name}" if name else "Tool call"

    for block in blocks:
        if block.block_type == "tool_result":
            tool_use_id = None
            if isinstance(block.payload, dict):
                value = block.payload.get("tool_use_id")
                if isinstance(value, str):
                    tool_use_id = value
            return f"Tool result: {tool_use_id}" if tool_use_id else "Tool result"

    for block in blocks:
        if block.text:
            text = block.text.strip().replace("\n", " ")
            if text:
                if len(text) > 140:
                    return text[:137] + "..."
                return text

    if event_type == "file-history-snapshot":
        return "File history snapshot"

    if event_type == "progress":
        data = record.get("data")
        if isinstance(data, dict):
            kind = data.get("type")
            if isinstance(kind, str):
                return f"Progress: {kind}"
        return "Progress update"

    if event_type and event_type != "unknown":
        return event_type.replace("-", " ").replace("_", " ").title()

    return "Event"
