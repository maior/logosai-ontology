"""MCP 연결과 안내서 — 인공지능이 설치·검색·제안까지 스스로 한다 (2026-12-24).

계약:
  · 승인 도구는 없다. 승인하는 길은 사람에게 안내한다
  · 찾지 못함·서버 꺼짐·임베딩 없음을 서로 구별해서 말한다
  · 허용한 프로젝트 밖은 요청을 보내기 전에 막는다. 읽기 전용이면 쓰는 도구가 없다
  · stdout 에는 프로토콜만 나간다
  · 안내서에 적힌 도구·명령은 실제로 있다
"""
import io
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ontology.server import cli, mcp

ROOT = Path(__file__).resolve().parents[1]
HIT = {"chunk_id": "c1", "text": "Norwell is our only supplier.", "source": "contract.md", "section": "",
       "char_start": 0, "char_end": 29, "matched_via": ["Supplier:Norwell"], "meta": {}}


class Api:
    def __init__(self, **answers):
        self.calls, self.answers = [], answers

    def __call__(self, method, path, params=None, body=None):
        self.calls.append((method, path, params, body))
        for key, value in self.answers.items():
            if path.endswith(key.replace("__", "/")):
                if isinstance(value, Exception):
                    raise value
                return value
        return {}


def ask(server, name, **args):
    r = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}})
    return r["result"]["content"][0]["text"], r["result"]["isError"]


def names(server):
    return [t["name"] for t in server.handle({"id": 1, "method": "tools/list"})["result"]["tools"]]


def test_handshake_carries_the_guide_and_no_tool_can_approve():
    s = mcp.McpServer(Api())
    r = s.handle({"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})["result"]
    assert r["protocolVersion"] == "2025-03-26" and "propose" in r["instructions"]
    assert names(s) == ["ontology_projects", "ontology_search", "ontology_read", "ontology_related",
                        "ontology_save_text", "ontology_propose", "ontology_waiting"]
    assert not [n for n in names(s) if re.search("approve|confirm|decide|reject|delete", n)]
    assert s.handle({"method": "notifications/initialized"}) is None
    assert s.handle({"id": 1, "method": "nope"})["error"]["code"] == -32601


def test_search_shows_passage_position_and_the_way_there():
    text, bad = ask(mcp.McpServer(Api(retrieve={"hits": [HIT], "index_pending": 7})), "ontology_search",
                    project="demo", question="who supplies?")
    assert not bad
    for part in ("Norwell is our only supplier.", "contract.md", "0-29", "c1", "Supplier:Norwell", "7"):
        assert part in text


def test_ai_written_text_is_marked():
    hit = {**HIT, "meta": {"origin": "ai"}}
    assert "saved by an AI" in ask(mcp.McpServer(Api(retrieve={"hits": [hit]})), "ontology_search",
                                   project="d", question="q")[0]
    assert "saved by an AI" not in ask(mcp.McpServer(Api(retrieve={"hits": [HIT]})), "ontology_search",
                                       project="d", question="q")[0]


def test_nothing_found_server_down_and_no_embeddings_read_differently():
    empty = mcp.McpServer(Api(retrieve={"hits": []}, health={"components": {}}))
    assert ask(empty, "ontology_search", project="d", question="q") == ("No passage matched in 'd'.", False)
    noemb = mcp.McpServer(Api(retrieve={"hits": []}, health={"degraded": ["embedder:x"]}))
    text, bad = ask(noemb, "ontology_search", project="d", question="q")
    assert bad and "logosai-ontology[server,embeddings]" in text
    text, bad = ask(mcp.McpServer(Api(retrieve=mcp.ApiError("not running"))), "ontology_search",
                    project="d", question="q")
    assert bad and "not running" in text


def test_only_allowed_projects_and_read_only():
    api = Api(namespaces={"namespaces": [{"namespace": "a"}, {"namespace": "b"}]})
    s = mcp.McpServer(api, projects=["a"], read_only=True)
    assert "b" not in ask(s, "ontology_projects")[0].split()
    api.calls.clear()
    text, bad = ask(s, "ontology_search", project="b", question="q")
    assert bad and "a" in text and api.calls == []
    assert "ontology_propose" not in names(s) and "ontology_save_text" not in names(s)
    assert "error" in s.handle({"id": 1, "method": "tools/call", "params": {"name": "ontology_propose", "arguments": {}}})
    assert api.calls == []


def test_saving_text_never_replaces_silently():
    api = Api(text={"chunks": 1})
    s = mcp.McpServer(api)
    ask(s, "ontology_save_text", project="d", source="a.md", text="t")
    assert api.calls[-1][3] == {"source": "a.md", "text": "t", "replace": False, "origin": "ai", "actor": "mcp"}
    assert len(api.calls) == 1                                            # 없는 프로젝트를 몰래 만들지 않는다
    ask(s, "ontology_save_text", project="d", source="a.md", text="t", create_project=True, replace=True)
    assert [c[1] for c in api.calls[1:]] == ["/admin/projects", "/graphs/d/documents/text"]
    assert api.calls[-1][3]["replace"] is True


def test_proposing_tells_how_a_person_approves_and_reports_refusals():
    api = Api(proposals={"accepted": [{"id": "p1", "label": "Supplier:Norwell"}],
                         "refused": [{"label": "X:Y", "reason": "rejected_before", "detail": "wrong company"}]})
    text, bad = ask(mcp.McpServer(api), "ontology_propose", project="d", nodes=[{"type": "Supplier"}])
    assert not bad and "p1" in text and "wrong company" in text and "logosai-ontology review d" in text
    assert api.calls[-1][3]["actor"] == "mcp"


def test_bad_arguments_are_answers_not_crashes():
    s = mcp.McpServer(Api())
    for name, args in (("ontology_search", {}), ("ontology_search", {"project": "d", "question": " "}),
                       ("ontology_propose", {"project": "d"}), ("ontology_read", {"project": "../x", "id": "c"})):
        assert ask(s, name, **args)[1], (name, args)


def test_guide_only_names_what_exists():
    text = (ROOT / "llms.txt").read_text(encoding="utf-8")
    assert set(re.findall(r"\bontology_[a-z_]+\b", text)) == set(names(mcp.McpServer(Api())))
    used = set(re.findall(r"logosai-ontology (mcp|serve|stop|guide|review|[a-z]+)\b", text))
    assert used and used <= set(cli.COMMANDS)
    out = io.StringIO()
    assert cli.main(["guide"], out=out) == 0 and out.getvalue().strip() == text.strip()
    import tomllib
    p = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert p["project"]["scripts"]["logosai-ontology"] == "ontology.server.cli:main"
    assert "llms.txt" in p["tool"]["setuptools"]["package-data"]["ontology"]


def test_mcp_imports_nothing_heavy():
    code = "import sys; import ontology.server.mcp, ontology.server.cli; print([m for m in ('numpy','fastapi','torch','networkx','loguru') if m in sys.modules])"
    env = {**os.environ, "PYTHONPATH": str(ROOT.parent)}
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd="/").stdout.strip() == "[]"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_real_process_starts_the_server_and_a_person_approves(tmp_path, monkeypatch):
    """설치한 사람이 겪는 순서 그대로 — 서버를 띄우지 않고 MCP 부터 부른다."""
    port = _free_port()
    boot = "import sys;sys.path.insert(0,%r);from ontology.server.cli import main;sys.exit(main())" % str(ROOT.parent)
    env = {k: v for k, v in os.environ.items() if not k.startswith("ONTOLOGY_")}
    env.update(PYTHONPATH=str(ROOT.parent), ONTOLOGY_DATA_DIR=str(tmp_path / "d"), LOGOS_PULSE_DISABLED="1",
               ONTOLOGY_PORT=str(port))

    def run(args, stdin=""):
        return subprocess.run([sys.executable, "-c", boot, *args], input=stdin, capture_output=True, text=True,
                              env=env, cwd=tmp_path, timeout=60)

    def mcp_call(*calls):
        lines = [json.dumps({"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": n, "arguments": a}})
                 for i, (n, a) in enumerate(calls)]
        done = run(["mcp"], "\n".join(lines) + "\n")
        replies = [json.loads(x) for x in done.stdout.splitlines()]       # 프로토콜 아닌 줄이 있으면 여기서 깨진다
        assert len(replies) == len(calls), done.stderr
        return [r["result"]["content"][0]["text"] for r in replies]
    try:
        saved, docs = mcp_call(("ontology_save_text", dict(project="demo", source="c.md", create_project=True,
                                                           text="Norwell is our only supplier.")),
                               ("ontology_projects", {}))
        assert "demo" in docs
        chunk = re.search(r"id: (\S+)", saved)[1]
        said, waiting = mcp_call(("ontology_propose", dict(project="demo", nodes=[dict(
            type="Supplier", name="Norwell", chunk_id=chunk, quote="Norwell is our only supplier")])),
            ("ontology_waiting", dict(project="demo")))
        pid = re.search(r"\b(p[0-9a-f]{10})\b", said)[1]
        assert pid in waiting and "Norwell is our only supplier" in run(["review", "demo"]).stdout
        assert pid in run(["review", "demo", "--by", "kim"], "a\n").stdout       # 터미널이 아니면 보여 주기만 한다
        assert pid in run(["review", "demo"]).stdout
        monkeypatch.setenv("ONTOLOGY_PORT", str(port))
        monkeypatch.delenv("ONTOLOGY_URL", raising=False)
        assert cli.main(["review", "demo", "--by", "kim"], out=io.StringIO(), ask=lambda q: "a") == 0
        assert pid not in run(["review", "demo"]).stdout
        assert (tmp_path / "d" / "kg_demo.json").exists()
        mcp_call(("ontology_propose", dict(project="demo", nodes=[dict(type="Buyer", name="us", chunk_id=chunk,
                 quote="our", definition="the reader")], relations=[dict(subject="Supplier:Norwell",
                 predicate="supplies", object="Buyer:us", chunk_id=chunk, quote="only supplier")])))
        cli.main(["review", "demo", "--by", "kim"], out=io.StringIO(), ask=lambda q: "a")
        inside, opened, near, passage, missing = mcp_call(
            ("ontology_projects", dict(project="demo")), ("ontology_read", dict(project="demo", id="Buyer:us")),
            ("ontology_related", dict(project="demo", node="Supplier:Norwell")),
            ("ontology_read", dict(project="demo", id=chunk)), ("ontology_search", dict(project="nope", question="q")))
        assert "c.md" in inside and "Supplier" in inside and "Relations: supplies" in inside
        assert "the reader" in opened and "Norwell is our only supplier." in opened
        assert "-supplies-> Buyer:us [Buyer:us: confirmed by a person]" in near and "evidence: Norwell" in near
        assert "saved by an AI" in passage and "there is no project 'nope'" in missing
    finally:
        assert run(["stop"]).returncode == 0
    time.sleep(1)
    with socket.socket() as s:
        assert s.connect_ex(("127.0.0.1", port)) != 0


def test_review_asks_one_by_one_and_rejecting_asks_why():
    items = [{"id": f"p{i}", "kind": "node", "node_id": f"T:n{i}", "quote": "q", "source": "a.md", "similar_to": []}
             for i in range(3)]
    api, out = Api(proposals={"items": items}, decide={"done": ["x"], "skipped": []}), io.StringIO()
    answers = iter(["kim", "a", "r", "", "wrong", "s"])
    assert cli.main(["review", "d"], out=out, ask=lambda q: next(answers), api=api) == 0
    assert [c[3] for c in api.calls if c[0] == "POST"] == [
        {"ids": ["p0"], "decision": "approve", "actor": "kim", "reason": ""},
        {"ids": ["p1"], "decision": "reject", "actor": "kim", "reason": "wrong"}]


def test_a_named_server_is_never_started_for_you(monkeypatch):
    """ONTOLOGY_URL 은 이미 있는 서버다 — 꺼져 있을 때 빈 서버를 대신 띄우면 '아무것도 없다'로 읽힌다."""
    monkeypatch.setenv("ONTOLOGY_URL", f"http://127.0.0.1:{_free_port()}")
    monkeypatch.setattr(mcp.subprocess, "Popen", lambda *a, **k: pytest.fail("started a server"))
    with pytest.raises(mcp.ApiError, match="ONTOLOGY_URL"):
        mcp.HttpApi()("GET", "/namespaces")


def test_stop_only_stops_what_was_started_for_you(monkeypatch, tmp_path):
    monkeypatch.setenv("ONTOLOGY_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(mcp, "answering", lambda port: 4242)
    monkeypatch.setattr(mcp.os, "kill", lambda *a: pytest.fail("killed a process that is not ours"))
    with pytest.raises(mcp.ApiError, match="left running"):
        mcp.stop_local_server()
    mcp._pid_file().write_text("4241")                 # 옛 기록 — 지금 답하는 것은 다른 프로세스다
    with pytest.raises(mcp.ApiError, match="left running"):
        mcp.stop_local_server()


def test_without_a_terminal_review_only_shows(monkeypatch):
    """셸을 쓰는 인공지능이 이름을 적어 넣어도 스스로 승인할 수 없다."""
    api = Api(proposals={"items": [{"id": "p0", "kind": "node", "node_id": "T:n", "quote": "q", "source": "a.md"}]})
    monkeypatch.setattr(cli.sys, "stdin", io.StringIO("a\n"))
    out = io.StringIO()
    assert cli.main(["review", "d", "--by", "kim"], out=out, api=api) == 0
    assert "T:n" in out.getvalue() and [c[0] for c in api.calls] == ["GET"]
