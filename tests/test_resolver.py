from __future__ import annotations

from pathlib import Path

from claude_code_viewer.resolver import load_session_document


def test_resolver_loads_related_files(tmp_path: Path) -> None:
    session_path = tmp_path / "root-session.jsonl"
    session_path.write_text(
        '{"type":"user","sessionId":"root","message":{"role":"user","content":"hi"}}\n',
        encoding="utf-8",
    )

    session_dir = tmp_path / "root-session"
    tool_results_dir = session_dir / "tool-results"
    subagents_dir = session_dir / "subagents"
    tool_results_dir.mkdir(parents=True)
    subagents_dir.mkdir(parents=True)

    (tool_results_dir / "toolu_1.txt").write_text("command output", encoding="utf-8")
    (subagents_dir / "agent-a.jsonl").write_text(
        '{"type":"assistant","sessionId":"sub","message":{"role":"assistant","content":"done"}}\n',
        encoding="utf-8",
    )

    doc = load_session_document(session_path, include_related=True)
    assert doc.session_id == "root"
    assert len(doc.tool_artifacts) == 1
    assert doc.tool_artifacts[0].artifact_id == "toolu_1"
    assert "command output" in doc.tool_artifacts[0].content
    assert len(doc.subagents) == 1
    assert doc.subagents[0].depth == 1
    assert doc.subagents[0].session_id == "sub"


def test_resolver_can_skip_related_files(tmp_path: Path) -> None:
    session_path = tmp_path / "solo.jsonl"
    session_path.write_text(
        '{"type":"user","sessionId":"solo","message":{"role":"user","content":"hi"}}\n',
        encoding="utf-8",
    )

    session_dir = tmp_path / "solo"
    (session_dir / "tool-results").mkdir(parents=True)
    (session_dir / "tool-results" / "toolu_1.txt").write_text("ignored", encoding="utf-8")

    doc = load_session_document(session_path, include_related=False)
    assert len(doc.tool_artifacts) == 0
    assert len(doc.subagents) == 0
