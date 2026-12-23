"""
후보 생성 기준선 러너 — 배선 회귀 계약.

- 세 방법(random · knn · ppr)이 **같은 링크 표본·같은 예산**으로 돈다.
- 레코드는 layer="link_prediction" — retrieval 층(화면·추천)과 섞이지 않는다.
- eval_history 우회 (운영 품질 블록 오염 금지).
- kNN 은 라이브와 같은 부품(청크 색인)을 노드 텍스트로 묻는다.
- 잘못된 입력은 소리내어 거부.
"""

import pytest

from ontology.builder.models import Chunk

NS = "lpns"


@pytest.fixture()
def svc(tmp_path, monkeypatch):
    import ontology.core.chunk_index as ci
    import ontology.core.chunk_store as cs
    import ontology.core.eval_history as eh
    import ontology.core.experiment as ex
    from ontology.core.chunk_store import reset_chunk_stores
    from ontology.core.experiment import reset_experiment_stores
    from ontology.engines import knowledge_graph_clean as kgc
    from ontology.server.service import OntologyBuilderService

    monkeypatch.setattr(cs, "_DEFAULT_DATA_DIR", tmp_path)
    monkeypatch.setattr(ex, "_DEFAULT_DATA_DIR", tmp_path)
    monkeypatch.setattr(eh, "_DEFAULT_DATA_DIR", tmp_path)
    reset_chunk_stores()
    reset_experiment_stores()
    kgc._kg_instances.pop(NS, None)

    service = OntologyBuilderService()
    engine = kgc.get_knowledge_graph_engine(NS)
    engine.graph.clear()
    engine.graph.add_node("T:암", type="T", name="암")
    engine.graph.add_node("T:계약", type="T", name="계약")

    store = cs.get_chunk_store(NS)
    store.clear()

    def add(text, i, nodes):
        return store.add(Chunk(text=text, source="w.pdf", index=i,
                               char_start=i * 10, char_end=i * 10 + 10),
                         node_ids=nodes)

    c1 = add("암 보장 조항", 0, ["T:암", "T:계약"])
    c2 = add("암 진단 확정", 1, ["T:암", "T:계약"])
    c3 = add("그 밖의 조항", 2, [])

    queries = []

    class FakeIndex:
        def search(self, query, top_k=5):
            queries.append((query, top_k))
            return [(store.get(cid), 1.0) for cid in (c1, c2, c3)][:top_k]

    monkeypatch.setattr(ci, "get_chunk_index", lambda ns: FakeIndex())
    monkeypatch.setattr(service, "_namespace_exists", lambda ns: ns == NS)
    return service, queries, tmp_path, (c1, c2, c3)


class TestRunner:
    def test_all_methods_same_sample_same_budget(self, svc):
        service, *_ = svc
        res = service.run_link_prediction_baselines(NS, budget=2)
        methods = {r["axes"]["method"]: r for r in res["records"]}
        assert set(methods) == {"random", "knn", "ppr", "rrf"}
        assert res["sample"]["links_total"] == 4
        for r in methods.values():
            assert r["layer"] == "link_prediction"
            assert r["config"]["budget"] == 2
            assert r["metrics"]["n"] == 4               # 같은 표본
            assert r["metrics"]["measured"] is True
            assert r["cost"]["llm_calls"] == 0
            assert r["graph"]["hash"]
            assert "small_sample" in r["warnings"]

    def test_records_do_not_leak_into_other_layers(self, svc):
        service, _, tmp, _ = svc
        service.run_link_prediction_baselines(NS, budget=2)
        assert service.get_experiments(NS, layer="retrieval")["entries"] == []
        assert len(service.get_experiments(
            NS, layer="link_prediction")["entries"]) == 4
        assert not (tmp / f"evalhistory_{NS}.jsonl").exists()

    def test_knn_asks_the_chunk_index_with_node_text(self, svc):
        service, queries, *_ = svc
        service.run_link_prediction_baselines(NS, budget=2, methods=["knn"])
        assert queries, "kNN 이 청크 색인을 부르지 않았다"
        assert any("암" in q for q, _ in queries)
        # 예산 2 + 가린 것 외의 아는 링크 1
        assert all(top_k == 3 for _, top_k in queries)

    def test_ppr_finds_links_through_shared_chunks(self, svc):
        service, *_ = svc
        res = service.run_link_prediction_baselines(NS, budget=2,
                                                    methods=["ppr"])
        ppr = res["records"][0]["metrics"]
        # 암–c1 을 가려도 암→c2→계약→c1 로 닿는다 (네 링크 모두 같은 구조)
        assert ppr["hit@budget"] == 1.0

    def test_max_links_caps_the_sample(self, svc):
        service, *_ = svc
        res = service.run_link_prediction_baselines(NS, budget=2, max_links=2)
        assert res["sample"] == {"links_total": 4, "links_sampled": 2}
        assert all(r["metrics"]["n"] == 2 for r in res["records"])

    def test_known_links_come_from_all_links_not_the_sample(self, svc):
        """표본에 안 뽑힌 링크도 '이미 아는 것'이다 — 표본에서 만들면 아는
        근거가 제안으로 세어진다."""
        service, queries, *_ = svc
        service.run_link_prediction_baselines(NS, budget=2, max_links=2,
                                              methods=["knn"])
        assert len(queries) == 2
        assert all(top_k == 3 for _, top_k in queries)   # 예산 2 + 아는 링크 1

    def test_rrf_reuses_member_rankings_and_records_its_knobs(self, svc):
        from ontology.core.graph_retrieval import RRF_K
        service, queries, *_ = svc
        res = service.run_link_prediction_baselines(NS, budget=2)
        rrf = next(r for r in res["records"] if r["axes"]["method"] == "rrf")
        assert rrf["config"]["rrf_k"] == RRF_K          # 라이브 융합과 같은 값
        factor = rrf["config"]["fusion_pool_factor"]
        assert factor >= 2
        # kNN 은 링크당 한 번만 — 단독과 융합이 같은 순위를 나눠 쓴다
        assert len(queries) == 4
        assert all(top_k == 3 * factor for _, top_k in queries)
        assert rrf["cost"]["embed_calls"] == next(
            r for r in res["records"]
            if r["axes"]["method"] == "knn")["cost"]["embed_calls"]
        # 두 방법 모두 맞히는 구조이므로 융합도 맞힌다
        assert rrf["metrics"]["hit@budget"] == 1.0

    def test_rrf_fuses_both_members_with_the_live_k(self, svc, monkeypatch):
        """융합이 두 구성원을 다 받는다 — 하나만 받으면 이름만 융합이다."""
        import ontology.core.link_prediction as lp
        from ontology.core.graph_retrieval import RRF_K
        service, *_ = svc
        seen = {}
        real = lp.make_fused_ranker

        def spy(members, k, **kw):
            seen["members"], seen["k"] = len(members), k
            return real(members, k, **kw)

        monkeypatch.setattr(lp, "make_fused_ranker", spy)
        service.run_link_prediction_baselines(NS, budget=2)
        assert seen == {"members": 2, "k": RRF_K}

    def test_rrf_alone_still_runs_its_members(self, svc):
        service, queries, *_ = svc
        res = service.run_link_prediction_baselines(NS, budget=2,
                                                    methods=["rrf"])
        assert [r["axes"]["method"] for r in res["records"]] == ["rrf"]
        assert queries and res["records"][0]["metrics"]["n"] == 4

    def test_invalid_input_is_loud(self, svc):
        service, *_ = svc
        assert service.run_link_prediction_baselines(
            NS, budget=0)["error"] == "invalid"
        assert service.run_link_prediction_baselines(
            NS, methods=["gnn"])["error"] == "invalid"
        assert service.run_link_prediction_baselines(
            NS, methods=[])["error"] == "invalid"
        assert service.run_link_prediction_baselines(
            "없는NS")["error"] == "namespace_not_found"

    def test_route_is_wired_to_the_service(self):
        """라우트가 서비스 메서드를 실제로 부른다 (칸만 있고 안 읽는 결함 방지)."""
        import ast
        from pathlib import Path

        import ontology.server.router as router_mod
        tree = ast.parse(Path(router_mod.__file__).read_text(encoding="utf-8"))
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.AsyncFunctionDef)
                  and n.name == "run_link_prediction_baselines")
        src = ast.unparse(fn)
        assert "service.run_link_prediction_baselines" in src
        for field in ("budget", "max_links", "methods", "actor"):
            assert f"request.{field}" in src, f"{field} 가 서비스에 안 닿는다"


class TestFoldPlans:
    def test_plans_add_rows_on_the_same_sample(self, svc):
        service, *_ = svc
        res = service.run_link_prediction_baselines(
            NS, budget=2, methods=["random"], plans=["evid", "evid>evid>evid"])
        rows = {r["axes"]["method"]: r for r in res["records"]}
        assert set(rows) == {"random", "fold:evid", "fold:evid>evid>evid"}
        three = rows["fold:evid>evid>evid"]
        assert three["axes"]["folds"] == 3 and three["axes"]["plan"] == "evid>evid>evid"
        assert three["config"]["fold_keep"] is not None
        assert three["layer"] == "link_prediction"
        assert {r["metrics"]["n"] for r in rows.values()} == {4}   # 같은 표본
        # 한 번으로는 못 닿고 세 번이면 닿는다 (두 개체가 두 문단을 같이 인용)
        assert rows["fold:evid"]["metrics"]["hit@budget"] == 0.0
        assert three["metrics"]["hit@budget"] == 1.0

    def test_no_plans_means_no_fold_rows(self, svc):
        service, *_ = svc
        res = service.run_link_prediction_baselines(NS, budget=2)
        assert not [r for r in res["records"]
                    if r["axes"]["method"].startswith("fold:")]

    def test_bad_plan_is_loud(self, svc):
        service, *_ = svc
        ok = service.run_link_prediction_baselines(NS, budget=2, plans=["evid"])
        assert "error" not in ok                                   # 대조군
        bad = service.run_link_prediction_baselines(NS, budget=2, plans=["evid>nope"])
        assert bad["error"] == "invalid" and "nope" in bad["detail"]

    def test_route_passes_plans_through(self):
        import inspect

        from ontology.server import router as r
        assert "plans" in r.LinkPredictionRequest.model_fields
        src = inspect.getsource(r.run_link_prediction_baselines)
        assert "request.plans" in src


class TestFusionAndStrict:
    def test_fuse_knn_adds_a_fused_row_per_plan(self, svc):
        service, queries, *_ = svc
        res = service.run_link_prediction_baselines(
            NS, budget=2, methods=["random", "knn"], plans=["evid>evid>evid"],
            fuse_knn=True)
        assert len(queries) == 4                # 링크당 한 번 — 단독 행과 융합이 나눠 쓴다
        rows = {r["axes"]["method"]: r for r in res["records"]}
        fused = rows["knn+fold:evid>evid>evid"]
        assert fused["config"]["members"] == ["knn", "fold:evid>evid>evid"]
        assert fused["config"]["rrf_k"] is not None
        assert fused["cost"]["latency_ms_p50"] is not None   # 두 구성원 비용의 합
        # 대조군(fold 단독 0.0 · 융합 1.0): 융합이 fold 구성원을 실제로 쓴다.
        # 가짜 색인은 가린 문단을 항상 앞쪽에 내므로 kNN 단독도 맞힌다.
        assert fused["metrics"]["hit@budget"] == 1.0
        assert fused["metrics"]["n"] == rows["knn"]["metrics"]["n"]

    def test_fused_row_gets_both_members(self, svc, monkeypatch):
        import ontology.core.link_prediction as lp
        service, *_ = svc
        sizes = []
        real = lp.make_fused_ranker

        def spy(members, k, **kw):
            sizes.append(len(members))
            return real(members, k, **kw)
        monkeypatch.setattr(lp, "make_fused_ranker", spy)
        service.run_link_prediction_baselines(NS, budget=2, methods=["random"],
                                              plans=["evid"], fuse_knn=True)
        assert sizes == [2]

    def test_default_has_no_fused_or_strict_rows(self, svc):
        service, *_ = svc
        res = service.run_link_prediction_baselines(NS, budget=2, plans=["evid"])
        names = [r["axes"]["method"] for r in res["records"]]
        assert "fold:evid" in names                          # 대조군
        assert not [n for n in names if "|strict" in n or n.startswith("knn+")]

    def test_strict_adds_marked_rows_for_graph_methods(self, svc):
        service, *_ = svc
        res = service.run_link_prediction_baselines(
            NS, budget=2, methods=["random", "ppr"], plans=["evid>evid>evid"],
            strict=True)
        rows = {r["axes"]["method"]: r for r in res["records"]}
        assert {"ppr|strict", "fold:evid>evid>evid|strict"} <= set(rows)
        assert rows["fold:evid>evid>evid|strict"]["axes"]["strict"] is True
        assert rows["fold:evid>evid>evid"]["axes"].get("strict") is not True
        assert rows["fold:evid>evid>evid|strict"]["axes"]["folds"] == 3

    def test_strict_actually_reaches_the_ranker(self, svc, monkeypatch):
        service, *_ = svc
        import ontology.core.folding as folding
        seen = []
        real = folding.make_fold_ranker

        def spy(graph, chunks, plan, **kw):
            seen.append(kw.get("strict", False))
            return real(graph, chunks, plan, **kw)
        monkeypatch.setattr(folding, "make_fold_ranker", spy)
        service.run_link_prediction_baselines(NS, budget=2, methods=["random"],
                                              plans=["evid"], strict=True)
        assert sorted(seen) == [False, True]

    def test_route_passes_the_new_fields(self):
        import inspect

        from ontology.server import router as r
        src = inspect.getsource(r.run_link_prediction_baselines)
        for field in ("fuse_knn", "strict"):
            assert field in r.LinkPredictionRequest.model_fields
            assert f"request.{field}" in src


class TestNewFoldKindsInRunner:
    def test_class_and_filter_plans_run(self, svc):
        service, *_ = svc
        res = service.run_link_prediction_baselines(
            NS, budget=2, methods=["random"], plans=["class>class>evid", "evid>evid>evid>same"])
        assert "error" not in res
        rows = {r["axes"]["method"]: r for r in res["records"]}
        assert rows["fold:evid>evid>evid>same"]["metrics"]["hit@budget"] == 1.0

    def test_unknown_predicate_is_loud(self, svc):
        service, *_ = svc
        bad = service.run_link_prediction_baselines(NS, budget=2,
                                                    plans=["rel:nope>evid"])
        assert bad["error"] == "invalid" and "nope" in bad["detail"]
