from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from claude_code_viewer.app import create_app


def test_web_routes_render_sessions(tmp_path: Path) -> None:
    session_path = tmp_path / "web.jsonl"
    session_path.write_text(
        (
            '{"type":"assistant","sessionId":"web-1","timestamp":"2026-01-01T00:00:00Z",'
            '"message":{"role":"assistant","content":[{"type":"text","text":"pong"}]}}\n'
        ),
        encoding="utf-8",
    )

    app = create_app([session_path], title="Web Test Sessions", include_related=False)
    client = TestClient(app)

    index_response = client.get("/")
    assert index_response.status_code == 200
    assert "Web Test Sessions" in index_response.text
    assert "pong" in index_response.text
    assert "assistant" in index_response.text

    health_response = client.get("/healthz")
    assert health_response.status_code == 200
    assert health_response.json() == {"ok": True, "sessions": 1}


def test_web_directory_mode_lists_and_switches_sessions(tmp_path: Path) -> None:
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()

    (sessions_dir / "s1.jsonl").write_text(
        (
            '{"type":"assistant","sessionId":"s1","timestamp":"2026-01-01T00:00:00Z",'
            '"message":{"role":"assistant","content":[{"type":"text","text":"from first"}]}}\n'
        ),
        encoding="utf-8",
    )
    (sessions_dir / "s2.jsonl").write_text(
        (
            '{"type":"assistant","sessionId":"s2","timestamp":"2026-01-01T00:00:00Z",'
            '"message":{"role":"assistant","content":[{"type":"text","text":"from second"}]}}\n'
        ),
        encoding="utf-8",
    )

    (sessions_dir / "sessions-index.json").write_text(
        (
            '{"version":1,"entries":['
            '{"sessionId":"s2","summary":"Second conversation"},'
            '{"sessionId":"s1","summary":"First conversation"}'
            "]}\n"
        ),
        encoding="utf-8",
    )

    app = create_app([sessions_dir], title="Directory Mode", include_related=False)
    client = TestClient(app)

    index_response = client.get("/")
    assert index_response.status_code == 200
    assert "Second conversation" in index_response.text
    assert "First conversation" in index_response.text
    assert "from second" in index_response.text

    switch_response = client.get("/?session=1")
    assert switch_response.status_code == 200
    assert "from first" in switch_response.text


def test_subagent_is_folded_into_parent_tool_call(tmp_path: Path) -> None:
    session_path = tmp_path / "root.jsonl"
    session_path.write_text(
        (
            '{"type":"assistant","sessionId":"root","timestamp":"2026-01-01T00:00:00Z",'
            '"message":{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"Task",'
            '"input":{"prompt":"Investigate X"}}]}}\n'
            '{"type":"progress","parentToolUseID":"toolu_1","data":{"type":"agent_progress","agentId":"a1","prompt":"hidden progress prompt"}}\n'
            '{"type":"assistant","timestamp":"2026-01-01T00:00:03Z","message":{"role":"assistant","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"raw parent result"}]}}\n'
        ),
        encoding="utf-8",
    )

    subagents_dir = tmp_path / "root" / "subagents"
    subagents_dir.mkdir(parents=True)
    (subagents_dir / "agent-a1.jsonl").write_text(
        (
            '{"type":"assistant","sessionId":"sub","timestamp":"2026-01-01T00:00:01Z",'
            '"message":{"role":"assistant","content":[{"type":"text","text":"Subagent final answer"}]}}\n'
        ),
        encoding="utf-8",
    )

    app = create_app([session_path], title="Subagent Folding", include_related=True)
    client = TestClient(app)
    response = client.get("/")

    assert response.status_code == 200
    assert "Sub-agent call" in response.text
    assert "Investigate X" in response.text
    assert "Subagent final answer" in response.text
    assert "Subagent Conversations" not in response.text
    assert "hidden progress prompt" not in response.text


def test_tool_result_is_rendered_inside_tool_call_block(tmp_path: Path) -> None:
    session_path = tmp_path / "inline-tools.jsonl"
    session_path.write_text(
        (
            '{"type":"assistant","sessionId":"inline-tools","timestamp":"2026-01-01T00:00:00Z",'
            '"message":{"role":"assistant","content":[{"type":"tool_use","id":"toolu_inline","name":"Bash",'
            '"input":{"command":"echo hello"}}]}}\n'
            '{"type":"progress","timestamp":"2026-01-01T00:00:01Z","data":{"message":{"message":{"role":"user",'
            '"content":[{"type":"tool_result","tool_use_id":"toolu_inline","content":"hello world"}]}}}}\n'
        ),
        encoding="utf-8",
    )

    app = create_app([session_path], title="Inline Tool Result", include_related=False)
    client = TestClient(app)
    response = client.get("/")

    assert response.status_code == 200
    assert "Tool call: Bash" in response.text
    assert "hello world" in response.text
    assert "Tool result: toolu_inline" not in response.text


def test_external_and_summary_blocks_fold_into_claude_message(tmp_path: Path) -> None:
    session_path = tmp_path / "special-folding.jsonl"
    session_path.write_text(
        (
            '{"type":"summary","summary":"Summary block text"}\n'
            '{"type":"progress","userType":"external","summary":"External block text"}\n'
            '{"type":"assistant","timestamp":"2026-01-01T00:00:02Z","message":{"role":"assistant","content":[{"type":"text","text":"Claude message text"}]}}\n'
        ),
        encoding="utf-8",
    )

    app = create_app([session_path], title="Special Folding", include_related=False)
    client = TestClient(app)
    response = client.get("/")

    assert response.status_code == 200
    assert "Summary block text" in response.text
    assert "External block text" in response.text
    assert "Claude message text" in response.text
    assert response.text.count('class="chat-message') == 1


def test_file_history_snapshot_folds_into_claude_message(tmp_path: Path) -> None:
    session_path = tmp_path / "snapshot-folding.jsonl"
    session_path.write_text(
        (
            '{"type":"file-history-snapshot","messageId":"msg-1","snapshot":{"timestamp":"2026-01-01T00:00:00Z"},"isSnapshotUpdate":false}\n'
            '{"type":"assistant","timestamp":"2026-01-01T00:00:01Z","message":{"role":"assistant","content":[{"type":"text","text":"Claude continues"}]}}\n'
        ),
        encoding="utf-8",
    )

    app = create_app([session_path], title="Snapshot Folding", include_related=False)
    client = TestClient(app)
    response = client.get("/")

    assert response.status_code == 200
    assert "File history snapshot" in response.text
    assert "Claude continues" in response.text
    assert response.text.count('class="chat-message') == 1


def test_technical_mode_toggle_filters_blocks(tmp_path: Path) -> None:
    session_path = tmp_path / "technical-mode.jsonl"
    session_path.write_text(
        (
            '{"type":"assistant","sessionId":"technical-mode","timestamp":"2026-01-01T00:00:00Z",'
            '"message":{"role":"assistant","content":[{"type":"text","text":"Friendly assistant text"},'
            '{"type":"mystery","foo":"bar"}]}}\n'
            '{"type":"system","timestamp":"2026-01-01T00:00:01Z","message":{"role":"system","content":"System technical text"}}\n'
        ),
        encoding="utf-8",
    )

    app = create_app([session_path], title="Technical Mode", include_related=False)
    client = TestClient(app)

    default_response = client.get("/")
    assert default_response.status_code == 200
    assert "Friendly assistant text" in default_response.text
    assert "System technical text" not in default_response.text
    assert "mystery" not in default_response.text

    technical_response = client.get("/?technical=1")
    assert technical_response.status_code == 200
    assert "Friendly assistant text" in technical_response.text
    assert "System technical text" in technical_response.text
    assert "mystery" in technical_response.text


def test_slug_dummy_text_is_not_rendered(tmp_path: Path) -> None:
    session_path = tmp_path / "slug-noise.jsonl"
    session_path.write_text(
        (
            '{"type":"progress","userType":"external","slug":"fuzzy-giggling-thunder"}\n'
            '{"type":"assistant","timestamp":"2026-01-01T00:00:01Z","message":{"role":"assistant","content":[{"type":"text","text":"Actual Claude response"}]}}\n'
        ),
        encoding="utf-8",
    )

    app = create_app([session_path], title="Slug Noise", include_related=False)
    client = TestClient(app)
    response = client.get("/")

    assert response.status_code == 200
    assert "Actual Claude response" in response.text
    assert "fuzzy-giggling-thunder" not in response.text
