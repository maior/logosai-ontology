"""체크포인트 저장은 C 인코더로 (2026-12-20).

쓰기마다 그래프 전체(12.5MB)를 저장한다. `json.dump(obj, f)` 는 파이썬으로 짠 느린 인코더를 쓰고(조각마다 f.write),
쓰기는 이벤트 루프에서 돌아 그동안 서버가 답하지 못했다 — 수정 뒤 스택 표본에서 루프가 바쁜 11개 중 8개가 이 저장이었다.
`json.dumps` 는 같은 결과를 C 인코더로 한 번에 만든다(실측 0.23초 → 0.07초).
"""
import ast
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import networkx as nx

from ontology.engines import knowledge_graph_clean as kgc


def _engine(tmp_path, graph):
    eng = kgc.KnowledgeGraphEngine.__new__(kgc.KnowledgeGraphEngine)
    eng.namespace = "t"
    eng.graph_engine = SimpleNamespace(graph=graph)
    eng.metadata = {"k": "값"}
    return eng


def test_the_saved_file_holds_the_same_graph(tmp_path):
    g = nx.MultiDiGraph()
    g.add_node("A:가", type="A", name="가", at=datetime(2026, 12, 20, 9, 0), tags=["x", "y"])
    g.add_node("B:x", type="B", name="x")
    g.add_edge("A:가", "B:x", predicate="p")
    path = tmp_path / "kg.json"
    assert _engine(tmp_path, g).save_to_disk(str(path)) is True
    raw = path.read_text(encoding="utf-8")
    saved = json.loads(raw)
    assert saved["version"] == "2.0" and saved["metadata"] == {"k": "값"}
    back = nx.node_link_graph(saved["graph"])
    assert set(back.nodes) == {"A:가", "B:x"} and back.number_of_edges() == 1
    assert back.nodes["A:가"]["at"] == str(datetime(2026, 12, 20, 9, 0))      # 종전과 같은 표기(default=str)
    assert "가" in raw and not (tmp_path / "kg.tmp").exists()                  # 한글 그대로, 임시 파일은 치웠다


def test_save_uses_the_one_shot_encoder():
    src = Path(kgc.__file__).read_text(encoding="utf-8")
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "save_to_disk")
    calls = {f"{getattr(c.func.value, 'id', '')}.{c.func.attr}" for c in ast.walk(fn)
             if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)}
    assert "json.dumps" in calls and "json.dump" not in calls
