"""술어 정의 · 추출 범위 — 관계 품질을 올리는 두 장치 (2026-12-13).

기술 논문 50건 검수(정답률 33%)가 지목한 원인 둘:
1. 추출 프롬프트에 술어 이름만 있고 뜻이 없어 맞는 술어가 없으면 가장
   비슷한 이름에 억지로 끼운다 → 스키마가 술어 정의를 실을 수 있게 한다.
2. 참고문헌 목록·페이지마다 반복되는 라이선스 문구가 추출 대상에 들어가
   "논문 → 학회 이름" 같은 관계가 생긴다 → 모델에 보내기 전에 결정적으로 뺀다.
   청크 자체는 저장한다(검색에는 남는다).
"""

import asyncio
import json

import pytest


def run(coro):
    return asyncio.run(coro)


# ─── 1. 술어 정의 ────────────────────────────────────────────────────

class TestPredicateDefinitions:
    def _schema(self, **extra):
        from ontology.builder import BuilderSchema
        data = {"node_types": ["Method", "Baseline"],
                "predicates": {"outperforms": ["Method", "Baseline"]}}
        data.update(extra)
        return BuilderSchema.from_dict(data)

    def test_from_dict_reads_definitions(self):
        s = self._schema(definitions={"outperforms": "같은 과제에서 수치로 더 나을 때만"})
        assert s.definitions == {"outperforms": "같은 과제에서 수치로 더 나을 때만"}

    def test_definitions_default_empty(self):
        assert self._schema().definitions == {}

    def test_prompt_includes_definition_text(self):
        from ontology.builder.extractor import build_extraction_prompt
        s = self._schema(definitions={"outperforms": "같은 과제에서 수치로 더 나을 때만"})
        p = build_extraction_prompt(s, "본문")
        assert "같은 과제에서 수치로 더 나을 때만" in p
        assert "outperforms" in p

    def test_prompt_unchanged_without_definitions(self):
        """정의 없는 기존 스키마는 프롬프트가 바이트 단위로 같아야 한다."""
        from ontology.builder.extractor import _PROMPT_TEMPLATE, build_extraction_prompt
        s = self._schema()
        expected = _PROMPT_TEMPLATE.format(
            node_types="Method, Baseline",
            predicates="outperforms(Method→Baseline)", text="본문")
        assert build_extraction_prompt(s, "본문") == expected

    def test_definition_for_unknown_predicate_rejected(self):
        """스키마에 없는 술어의 정의는 오타다 — 조용히 무시하면 정의가 안 실린다."""
        with pytest.raises(ValueError):
            self._schema(definitions={"outperform": "오타"})


# ─── 2. 추출 범위 (순수 함수) ────────────────────────────────────────

LICENSE = ("Authorized licensed use limited to: Example University. "
           "Downloaded on May 1,2026 at 01:00:00 UTC from IEEE Xplore.")


class TestScopeDetection:
    def test_heading_line(self):
        from ontology.builder.extract_scope import references_start
        t = "결론 문장입니다.\nREFERENCES\n[1] A. Kim, ..."
        assert references_start(t) == t.index("REFERENCES")

    def test_heading_with_roman_numeral(self):
        from ontology.builder.extract_scope import references_start
        t = "editing.\nVIII. REFERENCES\n[1] Q. Qia et al."
        assert references_start(t) is not None
        assert t[:references_start(t)].rstrip().endswith("editing.")

    def test_heading_glued_to_sentence(self):
        """PDF 추출이 줄바꿈을 잃어 문장 끝에 붙는 형태 (실측)."""
        from ontology.builder.extract_scope import references_start
        t = "benchmark for evaluating StressScore.REFERENCES\n[1] Lim et al."
        assert references_start(t) == t.index("REFERENCES")

    def test_titlecase_heading_line(self):
        from ontology.builder.extract_scope import references_start
        assert references_start("본문.\nReferences\n[1] x") is not None

    def test_word_in_sentence_is_not_heading(self):
        """대조군: 문장 속 'references' 는 제목이 아니다."""
        from ontology.builder.extract_scope import references_start
        assert references_start("The model references prior work [3].") is None
        assert references_start("See the references below for details.") is None

    def test_citation_markers(self):
        from ontology.builder.extract_scope import citation_markers
        assert citation_markers("[1] a\n[2] b\n  [13] c") == 3
        assert citation_markers("as shown in [3] and [4].") == 0   # 본문 인용은 줄머리가 아니다

    def test_repeated_lines(self):
        from ontology.builder.extract_scope import repeated_lines
        texts = [f"본문 {i}\n{LICENSE}" for i in range(3)] + ["다른 것"]
        assert LICENSE in repeated_lines(texts)
        # 대조군: 두 번(청크 겹침으로 흔함)은 반복으로 치지 않는다
        assert repeated_lines([f"x\n{LICENSE}", f"y\n{LICENSE}"]) == set()

    def test_cut_fragment_of_repeated_line_is_stripped(self):
        """창 분할이 반복 줄을 반으로 자른 조각도 뺀다 (30자 이상만)."""
        from ontology.builder.extract_scope import plan_scope
        texts = [f"본문 {i} 문장입니다.\n{LICENSE}" for i in range(3)]
        texts.append("마지막 본문 문장입니다.\nAuthorized licensed use limited to: Example")
        out = plan_scope(texts)[3][0]
        assert "Authorized" not in out and "마지막 본문" in out

    def test_short_repeated_lines_ignored(self):
        from ontology.builder.extract_scope import repeated_lines
        assert repeated_lines(["표 1\n가", "표 1\n나", "표 1\n다"]) == set()


class TestPlanScope:
    def test_plan_marks_references_and_strips_boilerplate(self):
        from ontology.builder.extract_scope import plan_scope
        body = "The proposed method outperforms the baseline by 12% on the benchmark."
        texts = [
            f"{body}\n{LICENSE}",
            f"{body} Second paragraph.\n{LICENSE}",
            f"Conclusion text goes here and is long enough.\nREFERENCES\n[1] A. B, C.\n{LICENSE}",
            "[2] D. E, \"Title,\" Proc. ECTC, 2024.\n[3] F. G, IEEE Trans., 2023.",
            "APPENDIX\nAdditional derivation of the model without any citations here.",
        ]
        plan = plan_scope(texts)
        assert len(plan) == 5
        # 본문: 라이선스 줄이 빠진다
        assert plan[0][1] == "" and LICENSE not in plan[0][0] and body in plan[0][0]
        # 제목 청크: 제목 앞 결론만 남는다
        assert plan[2][1] == ""
        assert "Conclusion text" in plan[2][0] and "[1]" not in plan[2][0]
        # 참고문헌 연속 청크: 제외
        assert plan[3] == (None, "references")
        # 인용 표지가 없는 다음 청크에서 참고문헌 구간이 끝난다
        assert plan[4][1] == "" and "APPENDIX" in plan[4][0]

    def test_dense_citations_without_heading_excluded(self):
        from ontology.builder.extract_scope import plan_scope
        refs = "[4] a, 2020.\n[5] b, 2021.\n[6] c, 2022."
        assert plan_scope(["본문 문장이 충분히 깁니다. " * 3, refs])[1] == (None, "references")

    def test_heading_chunk_with_nothing_before_is_excluded(self):
        from ontology.builder.extract_scope import plan_scope
        assert plan_scope(["REFERENCES\n[1] A. B, 2020."])[0] == (None, "references")

    def test_plain_text_untouched(self):
        """대조군: 참고문헌·반복 줄이 없으면 텍스트가 그대로다."""
        from ontology.builder.extract_scope import plan_scope
        texts = ["제1조 청약철회 관련 조항입니다.", "제2조 암진단비 지급."]
        assert plan_scope(texts) == [(t, "") for t in texts]

    def test_never_raises_on_odd_input(self):
        from ontology.builder.extract_scope import plan_scope
        assert plan_scope([]) == []
        assert plan_scope([""]) == [("", "")]


# ─── 3. 파이프라인 배선 ──────────────────────────────────────────────

def _paper_text():
    para = ("The proposed method outperforms the baseline on warpage prediction "
            "with a lower error across all test packages and conditions.")
    pages = []
    for i in range(6):                     # 실제 논문처럼 페이지마다 같은 꼬리말
        pages += [f"{para} Page {i}.", LICENSE]
    return "\n".join(pages + [
        "In conclusion the approach is effective for packaging design work.",
        "REFERENCES",
        "[1] A. Kim, \"Warpage model,\" in Proc. ECTC, 2024, pp. 1-5.",
        "[2] B. Lee, \"Stress analysis,\" IEEE Trans. CPMT, 2023.",
        "[3] C. Park, \"Thermal study,\" in Proc. EPTC, 2022.",
        "[4] D. Choi, \"Reliability,\" Microelectron. Rel., 2021.",
    ])


class TestPipelineScope:
    def _build(self, extract_scope):
        from ontology.builder import BuilderSchema, OntologyBuilder
        from ontology.core.chunk_store import reset_chunk_stores
        from ontology.engines.knowledge_graph_clean import KnowledgeGraphEngine
        reset_chunk_stores()
        prompts = []

        def llm(prompt):
            prompts.append(prompt)
            return json.dumps({"entities": [], "relations": []})

        schema = BuilderSchema(node_types=["Method"], predicates={})
        b = OntologyBuilder(schema=schema, llm_fn=llm,
                            kg=KnowledgeGraphEngine(fast_mode=True),
                            auto_save=False, segment_mode="window",
                            chunk_size=200, overlap=0,
                            extract_scope=extract_scope)
        b.chunk_store.clear()
        report = run(b.build_from_text(_paper_text(), source="paper.pdf"))
        return b, report, prompts

    def test_scope_on_keeps_references_and_license_out_of_prompts(self):
        b, report, prompts = self._build(True)
        assert prompts, "본문은 추출돼야 한다"
        joined = "\n".join(prompts)
        assert "Proc. ECTC" not in joined
        assert "IEEE Xplore" not in joined
        assert "outperforms the baseline" in joined
        assert report.chunks_out_of_scope >= 1
        assert report.scope_reasons.get("references", 0) >= 1

    def test_scope_on_still_stores_excluded_chunks(self):
        b, report, _ = self._build(True)
        stored = "\n".join(c.text for c in b.chunk_store.all())
        assert "Proc. ECTC" in stored        # 검색에는 남는다

    def test_scope_off_is_unchanged(self):
        """대조군: 기본(off)이면 참고문헌도 모델에 간다 — 기존 동작 보존."""
        b, report, prompts = self._build(False)
        assert "Proc. ECTC" in "\n".join(prompts)
        assert report.chunks_out_of_scope == 0

    def test_env_flag(self, monkeypatch):
        from ontology.builder import BuilderSchema, OntologyBuilder
        from ontology.engines.knowledge_graph_clean import KnowledgeGraphEngine
        monkeypatch.setenv("ONTOLOGY_EXTRACT_SCOPE", "true")
        b = OntologyBuilder(schema=BuilderSchema(node_types=["M"], predicates={}),
                            llm_fn=lambda p: "{}", kg=KnowledgeGraphEngine(fast_mode=True),
                            auto_save=False, store_chunks=False)
        assert b.extract_scope is True
        monkeypatch.setenv("ONTOLOGY_EXTRACT_SCOPE", "false")
        b2 = OntologyBuilder(schema=BuilderSchema(node_types=["M"], predicates={}),
                             llm_fn=lambda p: "{}", kg=KnowledgeGraphEngine(fast_mode=True),
                             auto_save=False, store_chunks=False)
        assert b2.extract_scope is False


class TestRequestWiring:
    def test_build_request_has_extract_scope(self):
        from ontology.server.router import BuildRequest
        r = BuildRequest(dataset_id="d", namespace="n", extract_scope=True)
        assert r.extract_scope is True
        assert BuildRequest(dataset_id="d", namespace="n").extract_scope is None

    def test_router_passes_extract_scope_to_service(self):
        import inspect
        from ontology.server import router, service
        assert "extract_scope=request.extract_scope" in inspect.getsource(router.start_build)
        src = inspect.getsource(service.OntologyBuilderService.run_build)
        assert "extract_scope" in inspect.signature(
            service.OntologyBuilderService.run_build).parameters
        assert "extract_scope=extract_scope" in src


# ─── 4. 타입 검사 (strict_signature) ─────────────────────────────────
# v3 검수 실측: 스키마의 주어·목적어 타입을 지킨 관계 정답률 50%, 어긴 관계 9%.
# 스키마가 strict_signature 를 켜면 타입이 다른 관계를 저장하지 않는다.

class TestStrictSignature:
    RAW = {
        "entities": [
            {"name": "PINN", "type": "Method"},
            {"name": "FEM baseline", "type": "Baseline"},
            {"name": "SSIM", "type": "Metric"},
        ],
        "relations": [
            {"subject": "PINN", "predicate": "outperforms", "object": "FEM baseline"},
            {"subject": "SSIM", "predicate": "outperforms", "object": "PINN"},      # Metric→Method
            {"subject": "PINN", "predicate": "outperforms", "object": "SSIM"},      # Method→Metric
        ],
    }

    def _schema(self, **extra):
        from ontology.builder import BuilderSchema
        data = {"node_types": ["Method", "Baseline", "Metric"],
                "predicates": {"outperforms": ["Method", "Baseline"]}}
        data.update(extra)
        return BuilderSchema.from_dict(data)

    def test_default_keeps_all(self):
        """대조군: 기본(off)은 종전대로 타입이 달라도 저장한다."""
        from ontology.builder.validator import clean_extraction
        s = self._schema()
        assert s.strict_signature is False
        out = clean_extraction(self.RAW, s)
        assert len(out.relations) == 3
        assert out.dropped_signature == 0

    def test_strict_drops_mismatched_and_counts(self):
        from ontology.builder.validator import clean_extraction
        out = clean_extraction(self.RAW, self._schema(strict_signature=True))
        assert out.relations == [{"subject": "PINN", "predicate": "outperforms",
                                  "object": "FEM baseline"}]
        assert out.dropped_signature == 2
        assert len(out.entities) == 3          # 개체는 건드리지 않는다

    def test_same_name_two_types_uses_any_matching_type(self):
        """같은 이름이 두 타입으로 추출되면, 맞는 타입이 하나라도 있으면 통과."""
        from ontology.builder.validator import clean_extraction
        raw = {"entities": [{"name": "U-Net", "type": "Method"},
                            {"name": "U-Net", "type": "Baseline"},
                            {"name": "CNN", "type": "Baseline"}],
               "relations": [{"subject": "U-Net", "predicate": "outperforms", "object": "CNN"}]}
        out = clean_extraction(raw, self._schema(strict_signature=True))
        assert len(out.relations) == 1

    def test_pipeline_reports_dropped(self):
        from ontology.builder import OntologyBuilder
        from ontology.core.chunk_store import reset_chunk_stores
        from ontology.engines.knowledge_graph_clean import KnowledgeGraphEngine
        reset_chunk_stores()
        kg = KnowledgeGraphEngine(fast_mode=True)
        b = OntologyBuilder(schema=self._schema(strict_signature=True),
                            llm_fn=lambda p: json.dumps(self.RAW), kg=kg,
                            auto_save=False, segment_mode="window", chunk_size=400)
        b.chunk_store.clear()
        report = run(b.build_from_text("PINN outperforms the FEM baseline on SSIM.",
                                       source="p.txt"))
        assert report.relations_added == 1
        assert report.relations_off_signature == 2
        assert kg.graph.number_of_edges() == 1
