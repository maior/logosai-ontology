"""처음 써 보는 사람 — 검색 모델 고르기와 `logosai-ontology demo` (2026-12-26).

기본 모델(ko-sroberta)은 영어 질문 200개에서 정답 문서를 1순위로 36.5% 만 찾았다(다국어 e5-small 88.5%).
그래서 새 폴더는 다국어로 시작한다. 이미 데이터가 있는 폴더와 서버를 직접 띄우는 길은 그대로다.
"""
import importlib.util
import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ontology.server import cli, mcp

ROOT = Path(__file__).resolve().parents[1]
E5, MINI, KO = "intfloat/multilingual-e5-small", "sentence-transformers/all-MiniLM-L6-v2", "jhgan/ko-sroberta-nli"


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("ONTOLOGY_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.delenv("ONTOLOGY_EMBEDDING_MODEL", raising=False)
    return tmp_path / "d"


def model():
    return mcp.server_env()["ONTOLOGY_EMBEDDING_MODEL"]


def test_a_new_folder_starts_multilingual_and_remembers_it(folder):
    assert model() == E5
    (folder / "kg_demo.json").write_text("{}")
    assert model() == E5                                   # 데이터가 생겨도 바뀌지 않는다


@pytest.mark.parametrize("name", ["kg_a.json", "chunks_a.jsonl", "ontology.sqlite3"])
def test_a_folder_that_already_has_data_keeps_its_model(folder, name):
    folder.mkdir()
    (folder / name).write_text("{}")
    assert model() == KO


def test_a_log_file_is_not_data(folder):
    folder.mkdir()
    (folder / "server.log").write_text("x")
    assert model() == E5


def test_a_choice_is_remembered_for_the_next_start(folder, monkeypatch):
    monkeypatch.setenv("ONTOLOGY_EMBEDDING_MODEL", "english")
    assert model() == MINI
    monkeypatch.delenv("ONTOLOGY_EMBEDDING_MODEL")
    assert model() == MINI                                  # MCP 는 환경변수 없이 다시 뜬다
    monkeypatch.setenv("ONTOLOGY_EMBEDDING_MODEL", "BAAI/bge-m3")
    assert model() == "BAAI/bge-m3"


def test_short_names_work_however_the_server_is_started():
    code = ("from ontology.core import semantic_index as s; from ontology.ml.config import _resolve_embedding_model as m;"
            "print(s.DEFAULT_EMBEDDING_MODEL, s.resolve_node_model(), s.resolve_chunk_model(), m(), s.resolve_embedding_dim())")

    def run(value):
        env = {k: v for k, v in os.environ.items() if not k.startswith("ONTOLOGY_")}
        env.update(PYTHONPATH=str(ROOT.parent), **({"ONTOLOGY_EMBEDDING_MODEL": value} if value else {}))
        return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True).stdout.split()
    assert run("english") == [MINI] * 4 + ["384"]
    assert run("") == [KO] * 4 + ["768"]                    # logos_api 의 학습된 정책이 이 값에 묶여 있다


def test_demo_says_what_to_install(monkeypatch, capsys):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda n, *a: None if n == "sentence_transformers" else real(n, *a))
    assert cli.main(["demo"], out=io.StringIO()) == 1
    assert 'pip install "logosai-ontology[server,embeddings]"' in capsys.readouterr().err


def test_serve_says_what_to_install(folder, monkeypatch, capsys):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n == "uvicorn" else real(n, *a))
    monkeypatch.setattr(os, "execv", lambda *a: pytest.fail("started"))
    assert cli.main(["serve"], out=io.StringIO()) == 1
    assert "[server,embeddings]" in capsys.readouterr().err


def test_demo_runs_and_leaves_nothing_behind(tmp_path):
    """임베더만 가짜(단어 겹침)로 바꾸고 나머지는 진짜 — 서버·저장·제안·승인·검색·내보내기."""
    fake = tmp_path / "fake" / "sentence_transformers"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text(
        "import re, zlib, numpy as np\n"
        "class SentenceTransformer:\n"
        "    def __init__(self, *a, **k): pass\n"
        "    def encode(self, texts, **k):\n"
        "        out = np.zeros((len(texts), 512), dtype='float32')\n"
        "        for i, t in enumerate(texts):\n"
        "            for w in re.findall(r'\\w+', t.lower()): out[i, zlib.crc32(w.encode()) % 512] += 1\n"
        "        return out\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("ONTOLOGY_")}
    env.update(PYTHONPATH=os.pathsep.join([str(tmp_path / "fake"), str(ROOT.parent)]), HOME=str(tmp_path),
               TMPDIR=str(tmp_path), LOGOS_PULSE_DISABLED="1", ONTOLOGY_URL="http://127.0.0.1:1")
    done = subprocess.run([sys.executable, "-c", "import sys;from ontology.server.cli import main;sys.exit(main(['demo']))"],
                          env=env, cwd=tmp_path, capture_output=True, text=True, timeout=100)
    text = done.stdout
    assert done.returncode == 0, done.stderr + text
    assert "Refused:" in text and "not in that passage word for word" in text
    assert text.count("Question:") == 3 and "supplier-contract.md" in text and "found through" in text
    assert "owl:" in text and "claude mcp add ontology" in text
    assert not (tmp_path / ".logosai").exists() and not list(tmp_path.glob("logosai-ontology-demo*"))
    assert not subprocess.run(["pgrep", "-f", str(tmp_path)], capture_output=True, text=True).stdout.strip()
