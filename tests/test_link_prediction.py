"""
근거 링크 가리고 맞히기 — 후보 생성 기준선의 자 (커널, LLM 0콜).

계약:
- 링크 표본은 결정적 (같은 그래프에서 두 번 뽑으면 같다).
- **예산 절단과 '이미 아는 링크' 제외는 평가기 한 곳에서** — 방법마다 따로
  하면 "같은 예산"이 거짓이 된다.
- 무작위는 표집이 아니라 기대값 (해석적, 손계산으로 검증).
- PPR 은 가린 엣지를 **실제로** 가린다 — 안 가리면 정답이 항상 1위다.
- 0건은 0.0 이 아니라 measured:false.
"""

import networkx as nx
import pytest

from ontology.core.link_prediction import (evaluate_links, evidence_links,
                                           make_fused_ranker, make_ppr_ranker,
                                           random_expectation, rrf_fuse,
                                           sample_links)


class C:
    """StoredChunk 대역 — chunk_id · node_ids 만 본다."""

    def __init__(self, chunk_id, node_ids):
        self.chunk_id = chunk_id
        self.node_ids = list(node_ids)


def _graph(*nodes, edges=()):
    g = nx.MultiDiGraph()
    g.add_nodes_from(nodes)
    g.add_edges_from(edges)
    return g


class TestEvidenceLinks:
    def test_sorted_and_dangling_excluded(self):
        g = _graph("T:b", "T:a")
        chunks = [C("c2", ["T:b", "T:ghost"]), C("c1", ["T:a", "T:b"])]
        assert evidence_links(g, chunks) == [
            ("T:a", "c1"), ("T:b", "c1"), ("T:b", "c2")]

    def test_duplicate_link_counted_once(self):
        g = _graph("T:a")
        assert evidence_links(g, [C("c1", ["T:a", "T:a"])]) == [("T:a", "c1")]


class TestSampleLinks:
    LINKS = [(f"T:{i:02d}", "c") for i in range(10)]

    def test_deterministic(self):
        assert sample_links(self.LINKS, 4) == sample_links(self.LINKS, 4)

    def test_size_and_spread(self):
        picked = sample_links(self.LINKS, 4)
        assert len(picked) == 4
        # 앞에서 4개가 아니라 전체에 걸쳐 뽑는다 (삽입 순서 편향 — 골든셋
        # 샘플링에서 실측된 결함)
        assert picked[-1][0] > "T:05"

    def test_all_when_cap_not_binding(self):
        assert sample_links(self.LINKS, 100) == self.LINKS
        assert sample_links(self.LINKS, 0) == self.LINKS


class TestRandomExpectation:
    def test_hand_computed(self):
        # 후보 4, 예산 2: hit = 2/4, MRR@2 = (1/1 + 1/2) / 4
        exp = random_expectation(4, 2)
        assert exp["hit"] == pytest.approx(0.5)
        assert exp["mrr"] == pytest.approx(0.375)

    def test_budget_larger_than_candidates(self):
        exp = random_expectation(2, 10)
        assert exp["hit"] == pytest.approx(1.0)
        assert exp["mrr"] == pytest.approx((1 + 0.5) / 2)

    def test_no_candidates_is_none(self):
        assert random_expectation(0, 5) is None


def _fixed(ranking):
    return lambda node_id, chunk_id, limit: list(ranking)[:limit]


class TestEvaluateLinks:
    KNOWN = {"T:a": {"c1", "k1", "k2"}}     # T:a 의 전체 근거 (가린 것 포함)

    def _run(self, ranking, budget, links=(("T:a", "c1"),), known=None):
        return evaluate_links(list(links), {"m": _fixed(ranking)}, budget,
                              known=self.KNOWN if known is None else known,
                              total_chunks=10)["methods"]["m"]

    def test_hit_and_mrr(self):
        m = self._run(["x", "c1", "y"], budget=3)
        assert m["n"] == 1
        assert m["hit@budget"] == 1.0
        assert m["mrr"] == pytest.approx(0.5)

    def test_budget_is_enforced_by_the_evaluator(self):
        # 순위기가 예산보다 길게 내도 평가기가 자른다 — 3위는 예산 2 밖
        assert self._run(["x", "y", "c1"], budget=2)["hit@budget"] == 0.0
        # 대조군: 같은 순위, 예산 3 이면 맞다
        assert self._run(["x", "y", "c1"], budget=3)["hit@budget"] == 1.0

    def test_known_links_filtered_before_truncation(self):
        # 이미 아는 근거(k1,k2)는 '제안'이 아니다 — 걸러낸 뒤 순위를 센다
        m = self._run(["k1", "k2", "c1"], budget=1)
        assert m["hit@budget"] == 1.0
        assert m["mrr"] == pytest.approx(1.0)

    def test_ranker_gets_headroom_for_known_links(self):
        seen = {}

        def ranker(node_id, chunk_id, limit):
            seen["limit"] = limit
            return []

        evaluate_links([("T:a", "c1")], {"m": ranker}, 5, known=self.KNOWN,
                       total_chunks=10)
        assert seen["limit"] == 5 + 2          # 예산 + 가린 것 외의 아는 링크

    def test_empty_ranking_counted_separately(self):
        m = self._run([], budget=3)
        assert m["hit@budget"] == 0.0
        assert m["no_candidates"] == 1

    def test_zero_links_is_not_measured(self):
        res = evaluate_links([], {"m": _fixed([])}, 3, known={},
                             total_chunks=10)
        m = res["methods"]["m"]
        assert m["measured"] is False
        assert m["hit@budget"] is None and m["mrr"] is None
        assert res["methods"]["random"]["measured"] is False

    def test_cold_and_warm_segments(self):
        known = {"T:a": {"c1", "k1"}, "T:solo": {"c9"}}
        res = evaluate_links(
            [("T:a", "c1"), ("T:solo", "c9")],
            {"m": lambda n, c, limit: ["c1"]}, 3, known=known,
            total_chunks=10)["methods"]["m"]
        assert res["segments"]["warm"]["n"] == 1
        assert res["segments"]["warm"]["hit@budget"] == 1.0
        assert res["segments"]["cold"]["n"] == 1        # 유일한 근거를 가렸다
        assert res["segments"]["cold"]["hit@budget"] == 0.0

    def test_random_expectation_uses_candidate_count(self):
        # 후보 = 전체 10 − 가린 것 외의 아는 링크 2 = 8, 예산 4 → 4/8
        res = evaluate_links([("T:a", "c1")], {}, 4, known=self.KNOWN,
                             total_chunks=10)
        assert res["methods"]["random"]["hit@budget"] == pytest.approx(0.5)
        assert res["methods"]["random"]["expected"] is True

    def test_ranker_failure_is_a_miss_not_a_crash(self):
        def boom(node_id, chunk_id, limit):
            raise RuntimeError("x")

        m = evaluate_links([("T:a", "c1")], {"m": boom}, 3, known=self.KNOWN,
                           total_chunks=10)["methods"]["m"]
        assert m["n"] == 1 and m["hit@budget"] == 0.0 and m["errors"] == 1


class TestPprRanker:
    def test_reaches_held_out_chunk_through_a_shared_neighbour(self):
        # A–c1, (A–c2 가림), B–c1, B–c2 : A→c1→B→c2
        g = _graph("T:A", "T:B")
        chunks = [C("c1", ["T:A", "T:B"]), C("c2", ["T:A", "T:B"]),
                  C("c3", [])]
        rank = make_ppr_ranker(g, chunks)
        assert "c2" in rank("T:A", "c2", 10)

    def test_held_out_edge_is_really_masked(self):
        # c2 는 A 로만 닿는다 → 가리면 못 찾아야 한다. 찾으면 엣지가 새는 것.
        g = _graph("T:A", "T:B")
        chunks = [C("c1", ["T:A", "T:B"]), C("c2", ["T:A"])]
        rank = make_ppr_ranker(g, chunks)
        assert "c2" not in rank("T:A", "c2", 10)
        # 대조군: 닿는 청크(c1)는 나온다 — 순위기가 빈 목록만 내는 게 아니다
        assert "c1" in rank("T:A", "c2", 10)

    def test_graph_restored_after_ranking(self):
        g = _graph("T:A", "T:B")
        chunks = [C("c1", ["T:A", "T:B"]), C("c2", ["T:A", "T:B"])]
        rank = make_ppr_ranker(g, chunks)
        first = rank("T:A", "c2", 10)
        rank("T:B", "c1", 10)
        assert rank("T:A", "c2", 10) == first       # 앞 호출이 상태를 남기지 않는다

    def test_cold_node_returns_nothing(self):
        # 유일한 근거를 가리면 고립 — 균등 분포 잡음을 순위로 내지 않는다
        g = _graph("T:A", "T:B")
        chunks = [C("c1", ["T:A"]), C("c2", ["T:B"])]
        assert make_ppr_ranker(g, chunks)("T:A", "c1", 10) == []

    def test_entity_edge_carries_a_cold_node(self):
        # 근거는 없어도 개체-개체 엣지가 있으면 닿는다: A–B(관계), B–c1
        g = _graph("T:A", "T:B", edges=[("T:A", "T:B")])
        chunks = [C("c1", ["T:A", "T:B"])]
        assert make_ppr_ranker(g, chunks)("T:A", "c1", 10) == ["c1"]


class TestRrfFuse:
    def test_item_in_both_lists_beats_a_single_first_place(self):
        # k=1: a = 1/3 + 1/3 = 0.667 > x = 1/2
        assert rrf_fuse([["x", "a"], ["y", "a"]], k=1)[0] == "a"

    def test_hand_computed_order_and_deterministic_ties(self):
        # a: 1/61+1/62, b: 1/62+1/61 (동점) → id 순. c, d 도 1/63 동점 → id 순
        assert rrf_fuse([["a", "b", "c"], ["b", "a", "d"]], k=60) == [
            "a", "b", "c", "d"]

    def test_ties_break_by_id_not_by_insertion_order(self):
        # b 가 먼저 들어와도 동점이면 id 순 — 삽입 순서에 맡기면 호출 순서가 순위를 정한다
        assert rrf_fuse([["b", "a"], ["a", "b"]], k=60) == ["a", "b"]

    def test_rank_matters_not_just_appearance_count(self):
        # 둘 다 두 번 나오지만 b 가 두 번 다 1위 — 횟수만 세면 id 순으로 a 가 앞선다
        assert rrf_fuse([["b", "a"], ["b", "a"]], k=60) == ["b", "a"]

    def test_repeat_inside_one_list_counts_once(self):
        # 한 목록 안의 반복이 표를 두 번 얻으면 안 된다
        assert rrf_fuse([["a", "a", "b"], ["b"]], k=1)[0] == "b"

    def test_empty(self):
        assert rrf_fuse([], k=60) == []
        assert rrf_fuse([[], []], k=60) == []


class TestFusedRanker:
    def test_pool_factor_reaches_members(self):
        seen = []

        def member(node_id, chunk_id, limit):
            seen.append(limit)
            return ["a"]

        make_fused_ranker([member, member], k=60, pool_factor=3)("n", "c", 4)
        assert seen == [12, 12]

    def test_one_dead_member_does_not_kill_the_fusion(self):
        def dead(node_id, chunk_id, limit):
            raise RuntimeError("x")

        fused = make_fused_ranker([dead, lambda n, c, limit: ["a", "b"]], k=60)
        assert fused("n", "c", 5) == ["a", "b"]

    def test_fills_in_where_one_member_has_nothing(self):
        # cold 노드: 확산은 빈손, kNN 이 채운다 — 융합의 존재 이유
        fused = make_fused_ranker(
            [lambda n, c, limit: [], lambda n, c, limit: ["k1", "k2"]], k=60)
        assert fused("n", "c", 5) == ["k1", "k2"]
