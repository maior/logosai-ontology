"""문서 적재로 만들어진 관계도 어느 문단에서 나왔는지 남긴다.

2026-12-12 실측: ins_cancer_demo 의 관계 145건 중 96건이 적재 때 만들어졌고
출처 문단 기록이 없었다(PROJ-A 는 전부). 승인 경로만 문단 id 를 남겼다.

지킬 것:
- 문단이 실제로 저장됐을 때만 적는다 (저장을 끈 적재는 적지 않는다).
- 이미 살아 있는 문단을 가리키는 관계는 덮어쓰지 않는다 (사람이 승인한 근거일 수 있다).
- 사라진 문단을 가리키고 있으면 새 문단으로 바꾼다.
"""

import asyncio

import pytest

from test_ontology_builder import SAMPLE_MD, fake_llm

S, P, O = "Clause:청약철회", "citesRegulation", "Regulation:금융소비자 보호에 관한 법률"


def run(coro):
    return asyncio.run(coro)


@pytest.fixture()
def schema():
    from ontology.builder import BuilderSchema
    return BuilderSchema(
        node_types=["Document", "Clause", "Coverage", "Regulation"],
        predicates={"hasProvision": ("Document", "Clause"),
                    "citesRegulation": ("Clause", "Regulation"),
                    "hasCoverage": ("Document", "Coverage")})


@pytest.fixture()
def kg():
    from ontology.engines.knowledge_graph_clean import KnowledgeGraphEngine
    return KnowledgeGraphEngine(fast_mode=True)


@pytest.fixture()
def chunks(tmp_path):
    from ontology.core.chunk_store import ChunkStore
    return ChunkStore("ingest_ev", path=tmp_path / "chunks.jsonl")


def _builder(schema, kg, **kw):
    from ontology.builder import OntologyBuilder
    return OntologyBuilder(schema=schema, llm_fn=fake_llm, kg=kg, auto_save=False, **kw)


def _edge(kg):
    for a in (kg.graph.get_edge_data(S, O) or {}).values():
        if a.get("predicate") == P:
            return a
    raise AssertionError("관계가 만들어지지 않았다")


class TestIngestRecordsTheChunk:
    def test_relation_points_at_the_chunk_it_was_read_from(self, schema, kg, chunks):
        run(_builder(schema, kg, chunk_store=chunks).build_from_text(SAMPLE_MD, source="s.md"))
        stored = chunks.get(_edge(kg)["chunk_id"])
        assert stored is not None
        assert "청약" in stored.text and "금융소비자 보호에 관한 법률" in stored.text
        assert S in stored.node_ids and O in stored.node_ids

    def test_no_chunk_id_when_chunks_are_not_stored(self, schema, kg):
        run(_builder(schema, kg, store_chunks=False).build_from_text(SAMPLE_MD, source="s.md"))
        assert _edge(kg)["predicate"] == P                 # 대조: 관계는 만들어졌다
        assert "chunk_id" not in _edge(kg)

    def test_living_evidence_is_not_overwritten(self, schema, kg, chunks):
        from ontology.builder.models import Chunk
        builder = _builder(schema, kg, chunk_store=chunks)
        run(builder.build_from_text(SAMPLE_MD, source="s.md"))
        approved = chunks.add(Chunk(text="사람이 승인한 근거 문단", source="h.md", index=0,
                                    char_start=0, char_end=13), node_ids=[S, O])
        _edge(kg)["chunk_id"] = approved
        run(builder.build_from_text(SAMPLE_MD.replace("15일", "30일"), source="other.md"))
        assert _edge(kg)["chunk_id"] == approved

    def test_dangling_evidence_is_replaced(self, schema, kg, chunks):
        builder = _builder(schema, kg, chunk_store=chunks)
        run(builder.build_from_text(SAMPLE_MD, source="s.md"))
        _edge(kg)["chunk_id"] = "gone-chunk"
        run(builder.build_from_text(SAMPLE_MD, source="s.md"))
        assert chunks.get(_edge(kg)["chunk_id"]) is not None

    def test_rebuild_keeps_one_edge_and_its_chunk(self, schema, kg, chunks):
        builder = _builder(schema, kg, chunk_store=chunks)
        run(builder.build_from_text(SAMPLE_MD, source="s.md"))
        first, n = _edge(kg)["chunk_id"], kg.graph.number_of_edges()
        run(builder.build_from_text(SAMPLE_MD, source="s.md"))
        assert kg.graph.number_of_edges() == n and _edge(kg)["chunk_id"] == first

    def test_neighbors_can_show_it(self, schema, kg, chunks):
        from ontology.core.graph_store import InMemoryGraphStore
        run(_builder(schema, kg, chunk_store=chunks).build_from_text(SAMPLE_MD, source="s.md"))
        links = InMemoryGraphStore(kg.graph, 1000).list_neighbors("n", S, evidence=True)["links"]
        link = [l for l in links if l["target"] == O][0]
        assert chunks.get(link["chunk_id"]) is not None
