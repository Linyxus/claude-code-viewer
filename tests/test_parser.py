from __future__ import annotations

from pathlib import Path

from claude_code_viewer.parser import parse_session_file


def write_session(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_parse_session_file_mixed_records(tmp_path: Path) -> None:
    session_path = tmp_path / "session.jsonl"
    write_session(
        session_path,
        [
            (
                '{"type":"user","sessionId":"sess-1","timestamp":"2026-01-01T00:00:00Z",'
                '"message":{"role":"user","content":"hello"}}'
            ),
            (
                '{"type":"assistant","timestamp":"2026-01-01T00:00:01Z","message":{"role":"assistant",'
                '"content":[{"type":"tool_use","id":"toolu_1","name":"Bash","input":{"command":"ls"}}]}}'
            ),
            (
                '{"type":"progress","data":{"type":"agent_progress","message":{"message":{"role":"assistant",'
                '"content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"ok"}]}}}}'
            ),
            "{not-json",
        ],
    )

    doc = parse_session_file(session_path)

    assert doc.session_id == "sess-1"
    assert doc.stats.event_count == 4
    assert doc.stats.tool_call_count == 1
    assert doc.stats.tool_result_count == 1
    assert doc.stats.error_count == 1
    assert doc.stats.event_type_counts["parse-error"] == 1
    assert doc.stats.role_counts["parser"] == 1
    assert doc.events[2].summary.startswith("Tool result")
    assert doc.events[3].parse_error is not None
