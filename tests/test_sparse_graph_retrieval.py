"""일부 문단만 노드에 이어진 그래프 — 처음 써 보는 사람이 늘 겪는 상태 (2026-12-26).

노드에 이어지지 않은 문단은 그래프 채널의 표를 받을 길이 없다. 그 채널은 무관해도 가장 가까운 노드를
고르므로, 이어진 문단이 거의 모든 질문에서 1위가 됐다(영어 150문항 hit@1: 문단만 0.90, 20% 연결 0.36).
"""
from types import SimpleNamespace

import networkx as nx
import pytest

from ontology.core.graph_retrieval import GraphConditionedRetriever


def make(linked, total=4, wanted="p3"):
    """질문의 정답은 wanted. 노드 N 은 무관하지만 유일하게 가까운 노드이고 linked 문단에 달려 있다."""
    chunks = [SimpleNamespace(chunk_id=f"p{i}", text="", source=f"{i % 2}.md", node_ids=["N"] if i < linked else [])
              for i in range(total)]
    by = {c.chunk_id: c for c in chunks}
    graph = nx.MultiDiGraph()
    graph.add_node("N", name="Norwell", type="Supplier")
    asked = []

    class Index:
        def search(self, query, top_k=5, source=None):
            asked.append(query)
            order = [by[wanted]] + [c for c in chunks if c.chunk_id != wanted]
            return [(c, 0.9 - 0.1 * i) for i, c in enumerate(order) if source in (None, c.source)][:top_k]

    class Store:
        def __len__(self): return len(chunks)
        def all(self): return chunks
        def get(self, i): return by.get(i)
        def chunks_for_node(self, n): return [c for c in chunks if n in c.node_ids]
    kg = SimpleNamespace(graph=graph, semantic_search=lambda q, top_k=5: [{"node_id": "N", "score": 0.1}],
                         get_ancestors=lambda *a, **k: [], get_descendants=lambda *a, **k: [])
    return GraphConditionedRetriever(namespace="sparse", kg=kg, store=Store(), index=Index()), asked


def ids(r, **k):
    return [h.chunk.chunk_id for h in r.search("why a dry room?", **k)]


def test_an_unlinked_passage_can_win():
    r, asked = make(linked=1)
    assert ids(r)[0] == "p3"
    assert set(asked) == {"why a dry room?"}               # 무관한 노드 이름을 질문에 섞지 않는다


def test_the_linked_passage_still_wins_when_it_is_the_answer():
    r, _ = make(linked=1, wanted="p0")
    hit = r.search("why a dry room?")[0]
    assert hit.chunk.chunk_id == "p0" and hit.matched_via == ["N"] and hit.channels == ["chunk", "graph"]


def test_a_mostly_linked_graph_works_as_before():
    r, asked = make(linked=3)
    assert ids(r)[0] == "p0"                                # 종전 동작 그대로 (그래프 표가 앞선다)
    assert asked == ["why a dry room? Norwell"]


def test_exactly_half_counts_as_sparse():
    assert ids(make(linked=2)[0])[0] == "p3"


def test_links_to_nodes_that_are_gone_do_not_count():
    r, _ = make(linked=3)
    for c in r.store.all()[1:3]:
        c.node_ids[:] = ["Rejected"]
    assert ids(r)[0] == "p3"


def test_the_document_filter_still_holds():
    assert ids(make(linked=1)[0], source="0.md") == ["p0", "p2"]


@pytest.mark.parametrize("linked", [0, 4])
def test_all_or_nothing_linked_runs(linked):
    assert len(ids(make(linked=linked)[0])) == 4
