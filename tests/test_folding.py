"""
접기 층 — 접는 선 한 종류를 따라 한 걸음, 그 순서 있는 합성 (커널, LLM 0콜).

계약:
- 접기는 원본(그래프·청크)을 바꾸지 않는다.
- 접기 한 번은 질량을 보존한다. 그 종류의 선이 없는 곳의 질량은 제자리에 남는다.
- **근거 접기 한 번으로는 새 문단에 닿지 못한다** (자기 문단뿐). 여러 번 접어야 닿는다.
- 순서가 결과를 바꾼다 (구조→근거 ≠ 근거→구조).
- 가린 링크는 실제로 가리고, 잰 뒤 되돌린다.
"""

import networkx as nx
import pytest

from ontology.core.folding import (FOLD_KINDS, apply_fold, fold_lines,
                                   make_fold_ranker, parse_plan, plan_name,
                                   run_plan)
from ontology.core.graph_propagation import CHUNK_PREFIX


class C:
    def __init__(self, chunk_id, node_ids, source="d.pdf", index=0):
        self.chunk_id = chunk_id
        self.node_ids = list(node_ids)
        self.source = source
        self.index = index


def _graph(nodes, edges=()):
    g = nx.MultiDiGraph()
    g.add_nodes_from(nodes)
    for s, t, p in edges:
        g.add_edge(s, t, predicate=p)
    return g


def ch(cid):
    return f"{CHUNK_PREFIX}{cid}"


class TestFoldLines:
    def test_each_predicate_goes_to_its_own_kind(self):
        g = _graph(["T:a", "T:b", "T:c", "T:d"],
                   [("T:a", "T:b", "sameAs"), ("T:b", "T:c", "is_a"),
                    ("T:c", "T:d", "hasParty")])
        lines = fold_lines(g, [])
        assert set(FOLD_KINDS) <= set(lines)
        assert lines["syn"] == {"T:a": {"T:b"}, "T:b": {"T:a"}}       # 대칭
        assert lines["hier"] == {"T:b": {"T:c"}, "T:c": {"T:b"}}
        assert lines["rel"] == {"T:c": {"T:d"}, "T:d": {"T:c"}}
        assert lines["evid"] == {} and lines["struct"] == {}

    def test_evidence_skips_dangling_nodes(self):
        g = _graph(["T:a"])
        lines = fold_lines(g, [C("c1", ["T:a", "T:ghost"])])
        assert lines["evid"] == {"T:a": {ch("c1")}, ch("c1"): {"T:a"}}

    def test_structure_links_neighbours_within_one_document_only(self):
        g = _graph(["T:a"])
        chunks = [C("c2", [], index=1), C("c1", [], index=0),
                  C("c3", [], index=5), C("x1", [], source="other.pdf", index=1)]
        struct = fold_lines(g, chunks)["struct"]
        assert struct[ch("c1")] == {ch("c2")}
        assert struct[ch("c2")] == {ch("c1"), ch("c3")}     # 색인 순서로 이웃
        assert ch("x1") not in struct                       # 다른 문서와는 안 잇는다

    def test_original_is_untouched(self):
        g = _graph(["T:a", "T:b"], [("T:a", "T:b", "sameAs")])
        chunks = [C("c1", ["T:a"])]
        before = (list(g.edges(data=True)), list(chunks[0].node_ids))
        fold_lines(g, chunks)
        make_fold_ranker(g, chunks, ("syn", "evid"))("T:b", "none", 5)
        assert (list(g.edges(data=True)), list(chunks[0].node_ids)) == before


class TestApplyFold:
    def test_mass_is_conserved_and_split_evenly(self):
        out = apply_fold({"a": 1.0}, {"a": {"b", "c"}}, keep=0.5)
        assert out == {"a": 0.5, "b": 0.25, "c": 0.25}
        assert sum(out.values()) == pytest.approx(1.0)

    def test_mass_without_a_line_stays_put(self):
        assert apply_fold({"z": 1.0}, {"a": {"b"}}, keep=0.5) == {"z": 1.0}

    def test_keep_zero_moves_everything(self):
        assert apply_fold({"a": 1.0}, {"a": {"b"}}, keep=0.0) == {"b": 1.0}


class TestPlan:
    def test_parse_and_name_round_trip(self):
        assert parse_plan("evid>struct") == ("evid", "struct")
        assert parse_plan(["syn", "evid"]) == ("syn", "evid")
        assert plan_name(("evid", "struct")) == "fold:evid>struct"

    def test_unknown_kind_and_empty_are_refused(self):
        assert parse_plan("evid") == ("evid",)              # 대조군: 옳은 것은 통과
        with pytest.raises(ValueError, match="fold"):
            parse_plan("evid>origami")
        with pytest.raises(ValueError):
            parse_plan("")

    def test_order_changes_the_result(self):
        g = _graph(["T:a"])
        chunks = [C("c1", ["T:a"], index=0), C("c2", [], index=1)]
        lines = fold_lines(g, chunks)
        evid_then_struct = run_plan(lines, {"T:a": 1.0}, ("evid", "struct"), 0.5)
        struct_then_evid = run_plan(lines, {"T:a": 1.0}, ("struct", "evid"), 0.5)
        assert evid_then_struct.get(ch("c2"), 0.0) > 0.0    # 이웃 문단에 닿는다
        assert ch("c2") not in struct_then_evid             # 개체에는 구조 선이 없다
        assert struct_then_evid == run_plan(lines, {"T:a": 1.0}, ("evid",), 0.5)


class TestFoldRanker:
    #  T:a ─ c1(가림) , c2        T:b ─ c1 , c2        c3 은 c2 의 이웃 문단
    def _world(self):
        g = _graph(["T:a", "T:b", "T:lonely", "T:twin"],
                   [("T:lonely", "T:twin", "sameAs")])
        chunks = [C("c1", ["T:a", "T:b"], index=0), C("c2", ["T:a", "T:b"], index=1),
                  C("c3", [], index=2), C("c9", ["T:twin"], source="z.pdf")]
        return g, chunks

    def test_one_evidence_fold_never_reaches_the_hidden_chunk(self):
        g, chunks = self._world()
        ranked = make_fold_ranker(g, chunks, ("evid",))("T:a", "c1", 10)
        assert ranked == ["c2"]                             # 자기 문단뿐 — 가린 것은 없다

    def test_three_evidence_folds_reach_it_through_a_co_cited_entity(self):
        g, chunks = self._world()
        ranked = make_fold_ranker(g, chunks, ("evid", "evid", "evid"))("T:a", "c1", 10)
        assert "c1" in ranked

    def test_mask_is_restored_for_the_next_link(self):
        g, chunks = self._world()
        rank = make_fold_ranker(g, chunks, ("evid",))
        rank("T:a", "c1", 10)
        assert rank("T:a", "c2", 10) == ["c1"]              # c1 링크가 돌아와 있다

    def test_structure_fold_reaches_the_neighbouring_paragraph(self):
        g, chunks = self._world()
        assert "c3" not in make_fold_ranker(g, chunks, ("evid",))("T:a", "none", 10)
        assert "c3" in make_fold_ranker(g, chunks, ("evid", "struct"))("T:a", "none", 10)

    def test_entity_without_evidence_needs_another_fold_first(self):
        g, chunks = self._world()
        assert make_fold_ranker(g, chunks, ("evid",))("T:lonely", "none", 10) == []
        assert make_fold_ranker(g, chunks, ("syn", "evid"))("T:lonely", "none", 10) == ["c9"]

    def test_limit_and_deterministic_tie_break(self):
        g = _graph(["T:a"])
        chunks = [C("cb", ["T:a"]), C("ca", ["T:a"])]
        rank = make_fold_ranker(g, chunks, ("evid",))
        assert rank("T:a", "none", 10) == ["ca", "cb"]      # 동점은 id 순
        assert rank("T:a", "none", 1) == ["ca"]

    def test_ties_are_ordered_by_id_whatever_the_set_order(self):
        g = _graph(["T:a"])
        ids = [f"c{i:02d}" for i in range(40)]
        chunks = [C(cid, ["T:a"]) for cid in reversed(ids)]
        assert make_fold_ranker(g, chunks, ("evid",))("T:a", "none", 40) == ids

    def test_unknown_node_is_empty(self):
        g, chunks = self._world()
        assert make_fold_ranker(g, chunks, ("evid",))("T:nope", "c1", 10) == []


class TestStrictMask:
    """관계는 가린 문단에서 추출됐을 수 있다 — 엄격 모드는 그 문단을 함께 인용한
    개체들 사이의 선까지 가린다 (출처를 모르므로 넓게 가리는 보수적 근사)."""

    def _world(self):
        # T:a 와 T:b 는 c1 을 같이 인용하고 관계로 이어져 있다. T:z 는 무관한 c5.
        g = _graph(["T:a", "T:b", "T:z"],
                   [("T:a", "T:b", "hasParty"), ("T:a", "T:z", "hasParty")])
        chunks = [C("c1", ["T:a", "T:b"], index=0),
                  C("c5", ["T:z"], source="z.pdf", index=0)]
        return g, chunks

    def test_loose_mode_walks_back_through_the_relation(self):
        g, chunks = self._world()
        assert "c1" in make_fold_ranker(g, chunks, ("rel", "evid"))("T:a", "c1", 10)

    def test_strict_mode_blocks_that_path_but_keeps_unrelated_relations(self):
        g, chunks = self._world()
        ranked = make_fold_ranker(g, chunks, ("rel", "evid"), strict=True)("T:a", "c1", 10)
        assert "c1" not in ranked
        assert ranked == ["c5"]                 # 가린 문단과 무관한 관계는 살아 있다

    def test_strict_mask_is_restored(self):
        g, chunks = self._world()
        chunks.append(C("c2", ["T:b"], source="b.pdf"))     # T:a 는 관계로만 닿는다
        rank = make_fold_ranker(g, chunks, ("rel", "evid"), strict=True)
        assert "c2" not in rank("T:a", "c1", 10)            # 가린 동안에는 끊긴다
        assert "c2" in rank("T:a", "none", 10)              # 잰 뒤에는 돌아와 있다


class TestStrictPpr:
    def test_ppr_strict_blocks_the_co_cited_relation(self):
        from ontology.core.link_prediction import make_ppr_ranker
        g = _graph(["T:a", "T:b", "T:z"],
                   [("T:a", "T:b", "hasParty"), ("T:a", "T:z", "hasParty")])
        chunks = [C("c1", ["T:a", "T:b"]), C("c5", ["T:z"])]
        assert "c1" in make_ppr_ranker(g, chunks)("T:a", "c1", 10)
        strict = make_ppr_ranker(g, chunks, strict=True)
        assert strict("T:a", "c1", 10) == ["c5"]

    def test_ppr_strict_puts_every_edge_back(self, monkeypatch):
        import ontology.core.link_prediction as lp
        held = {}
        real = lp.build_bipartite

        def capture(graph, chunks):
            held["g"] = real(graph, chunks)
            return held["g"]
        monkeypatch.setattr(lp, "build_bipartite", capture)
        g = _graph(["T:a", "T:b"], [("T:a", "T:b", "hasParty")])
        rank = lp.make_ppr_ranker(g, [C("c1", ["T:a", "T:b"])], strict=True)
        before = sorted(map(sorted, held["g"].edges()))
        assert ["T:a", "T:b"] in before                     # 대조군: 가릴 선이 있다
        rank("T:a", "c1", 10)
        assert sorted(map(sorted, held["g"].edges())) == before


def _typed(nodes, edges=()):
    """{id: type} → 타입 속성이 있는 그래프."""
    g = nx.MultiDiGraph()
    for node_id, node_type in nodes.items():
        g.add_node(node_id, type=node_type)
    for s_, t_, p_ in edges:
        g.add_edge(s_, t_, predicate=p_)
    return g


class TestPredicateFold:
    def _world(self):
        g = _typed({"D:암": "Disease", "P:계약자": "Party", "K:계약": "Contract"},
                   [("K:계약", "D:암", "coversDisease"), ("K:계약", "P:계약자", "hasParty")])
        chunks = [C("c_d", ["D:암"]), C("c_p", ["P:계약자"], source="p.pdf")]
        return g, chunks

    def test_lines_are_split_per_predicate(self):
        g, chunks = self._world()
        lines = fold_lines(g, chunks)
        assert lines["rel:coversDisease"] == {"K:계약": {"D:암"}, "D:암": {"K:계약"}}
        assert lines["rel"]["K:계약"] == {"D:암", "P:계약자"}     # 묶음은 그대로 있다

    def test_one_predicate_follows_only_its_own_lines(self):
        g, chunks = self._world()
        both = make_fold_ranker(g, chunks, ("rel", "evid"))("K:계약", "none", 10)
        only = make_fold_ranker(g, chunks, ("rel:coversDisease", "evid"))("K:계약", "none", 10)
        assert sorted(both) == ["c_d", "c_p"]
        assert only == ["c_d"]

    def test_unknown_predicate_is_refused_not_silently_empty(self):
        g, chunks = self._world()
        assert parse_plan("rel:coversDisease>evid") == ("rel:coversDisease", "evid")
        make_fold_ranker(g, chunks, ("rel:hasParty", "evid"))    # 대조군: 있는 술어
        with pytest.raises(ValueError, match="coversDisese"):
            make_fold_ranker(g, chunks, ("rel:coversDisese", "evid"))
        with pytest.raises(ValueError):
            parse_plan("rel:>evid")

    def test_strict_mask_also_hides_the_per_predicate_line(self):
        g = _typed({"K:계약": "Contract", "D:암": "Disease"},
                   [("K:계약", "D:암", "coversDisease")])
        chunks = [C("c1", ["K:계약", "D:암"])]
        plan = ("rel:coversDisease", "evid")
        assert make_fold_ranker(g, chunks, plan)("K:계약", "c1", 10) == ["c1"]
        strict = make_fold_ranker(g, chunks, plan, strict=True)
        assert strict("K:계약", "c1", 10) == []
        assert strict("K:계약", "none", 10) == ["c1"]             # 되돌려 놓는다


class TestClassFold:
    def _world(self):
        g = _typed({"D:암": "Disease", "D:유방암": "Disease", "P:계약자": "Party"})
        chunks = [C("c_sib", ["D:유방암"]), C("c_party", ["P:계약자"], source="p.pdf")]
        return g, chunks

    def test_class_fold_reaches_siblings_through_the_class(self):
        g, chunks = self._world()
        assert make_fold_ranker(g, chunks, ("evid",))("D:암", "none", 10) == []
        ranked = make_fold_ranker(g, chunks, ("class", "class", "evid"))("D:암", "none", 10)
        assert ranked == ["c_sib"]                  # 같은 클래스만 — 다른 클래스는 아니다

    def test_type_falls_back_to_the_id_prefix(self):
        g = _graph(["D:암", "D:유방암"])            # type 속성 없음
        ranked = make_fold_ranker(g, [C("c1", ["D:유방암"])],
                                  ("class", "class", "evid"))("D:암", "none", 10)
        assert ranked == ["c1"]


class TestSameClassFilter:
    """걸러내는 접기 — 출발 개체와 같은 클래스의 개체가 인용한 문단만 남긴다."""

    def _world(self, extra=()):
        g = _typed({"D:암": "Disease", "D:유방암": "Disease", "P:계약자": "Party"},
                   [("D:암", "P:계약자", "hasParty")])
        chunks = [C("c_own", ["D:암"], index=0),
                  C("c_dis", ["D:유방암"], index=1),
                  C("c_party", ["P:계약자"], source="p.pdf", index=0)] + list(extra)
        return g, chunks

    def test_filter_drops_chunks_no_same_class_entity_cites(self):
        g, chunks = self._world()
        loose = make_fold_ranker(g, chunks, ("rel", "evid", "struct"))("D:암", "none", 10)
        tight = make_fold_ranker(g, chunks, ("rel", "evid", "struct", "same"))("D:암", "none", 10)
        assert "c_party" in loose and "c_dis" in loose
        assert "c_party" not in tight and "c_dis" in tight

    def test_hidden_link_does_not_vouch_for_its_own_chunk(self):
        # c_own 을 가리면, 그 문단을 인용한 Disease 는 더 없다 → 걸러진다
        plan = ("evid", "struct", "same")
        g2, chunks2 = self._world()
        chunks2[1].node_ids = ["D:유방암", "D:암"]      # c_dis 를 D:암 도 인용
        rank = make_fold_ranker(g2, chunks2, plan)
        assert "c_dis" in rank("D:암", "c_dis", 10)     # 유방암이 보증한다 (대조군)
        chunks3 = [C("c_a", ["D:암"], index=0), C("c_b", ["D:암"], index=1)]
        g3 = _typed({"D:암": "Disease"})
        assert make_fold_ranker(g3, chunks3, ("evid", "struct"))("D:암", "c_b", 10) == ["c_a", "c_b"]
        assert "c_b" not in make_fold_ranker(g3, chunks3, plan)("D:암", "c_b", 10)

    def test_filter_also_drops_entities_of_other_classes(self):
        # 관계로 Party 에 갔다가 걸러내면, 그 뒤의 근거 접기는 Party 의 문단에 못 간다
        g, chunks = self._world()
        assert "c_party" in make_fold_ranker(g, chunks, ("rel", "evid"))("D:암", "none", 10)
        assert "c_party" not in make_fold_ranker(
            g, chunks, ("rel", "same", "evid"))("D:암", "none", 10)

    def test_filter_needs_no_lines_and_parses(self):
        assert parse_plan("evid>same") == ("evid", "same")
