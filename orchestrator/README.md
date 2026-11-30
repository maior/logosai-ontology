# Workflow Orchestrator

LLM 기반 지능형 멀티 에이전트 워크플로우 오케스트레이션 시스템입니다.

## 개요

사용자 쿼리를 분석하여 최적의 에이전트 조합과 실행 전략을 자동으로 결정하고, 실시간 진행 상황을 프론트엔드에 스트리밍합니다.

```
쿼리 → QueryPlanner(Flash-Lite) → ExecutionPlan → Validator → ExecutionEngine → Result
                                                                      ↓
                                                              ProgressStreamer → Frontend
```

## 핵심 특징

- **단일 LLM 호출 계획**: gemini-2.5-flash-lite로 빠른 계획 생성 (1-2초)
- **실시간 스트리밍**: SSE, WebSocket, 콜백 지원
- **한글/영문 메시지**: 프론트엔드 UI 친화적
- **자동 데이터 변환**: 에이전트 간 스키마 호환성 자동 처리
- **병렬/순차 실행**: 쿼리 복잡도에 따른 최적 전략 선택

## 빠른 시작

### 기본 사용법

```python
from ontology.orchestrator import WorkflowOrchestrator

# 에이전트 실행 함수 정의
async def my_agent_executor(agent_id: str, sub_query: str, context: dict):
    # 실제 에이전트 호출 로직
    result = await call_agent(agent_id, sub_query)
    return result

# 오케스트레이터 생성
orchestrator = WorkflowOrchestrator(
    agent_executor=my_agent_executor,
    enable_validation=True,
    enable_streaming=True,
)

# 쿼리 실행
result = await orchestrator.run("삼성전자 5일 종가 그래프로 그려줘")
print(result.final_output)
```

### 스트리밍 사용법 (프론트엔드 연동)

```python
# SSE 스트리밍 (FastAPI)
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()

@app.get("/stream")
async def stream_query(query: str):
    return StreamingResponse(
        orchestrator.run_sse(query),
        media_type="text/event-stream"
    )
```

```python
# 이벤트 핸들링
async for event in orchestrator.run_streaming(query):
    print(f"[{event.type.value}] {event.message_ko}")
    print(f"  Progress: {event.progress_percent}%")

    if event.type == ProgressEventType.AGENT_COMPLETE:
        print(f"  {event.icon} {event.display_name} 완료")
```

### 계획만 미리보기

```python
# 실행 없이 계획만 확인
plan = await orchestrator.create_plan_only("삼성전자와 애플 실적 비교해줘")

print(f"전략: {plan.workflow_strategy}")  # "hybrid"
print(f"스테이지: {plan.get_stage_count()}")  # 2
print(f"에이전트: {plan.get_total_agents()}")  # 3
print(f"이유: {plan.reasoning}")
```

## 컴포넌트 구조

⚠️ **정본은 `logosai.orchestration` 이다 (2026-10-04~05, orchestrator-unify).**
계획·검증·실행의 메커니즘은 SDK 로 옮겼고, 여기에는 **Logos 인스턴스**와 **호환 경로**만 남는다.
import 경로(`from ontology.orchestrator import ...`)는 그대로 동작한다.

```
ontology/orchestrator/
├── __init__.py              # 패키지 exports (경로 호환)
├── models.py · exceptions.py · progress_streamer.py · agent_registry.py
├── plan_validator.py · data_transformer.py · execution_engine.py · result_aggregator.py
│                            # ↑ 별칭: 모듈 자체가 logosai.orchestration.<같은 이름> 이다
│                            #   (싱글턴·isinstance·패치가 한 객체로 유지된다)
├── query_planner.py         # Logos 플래너 — SDK QueryPlanner 상속. Logos 프롬프트·Gemini·
│                            #   GNN+RL 힌트·배제 관문·키워드 gap 만 훅으로 남는다
├── workflow_orchestrator.py # Logos 오케스트레이터 — SDK 상속, 플래너만 Logos 것
├── logos_agents.py          # Logos 기본 에이전트 12개 (logos_default_agents())
└── plan_regression.py       # 계획 회귀 판정 (scripts/plan_regression.py 가 실행)
```

**레지스트리는 빈 상태로 시작한다.** Logos 기본 목록이 필요하면 명시한다:

```python
from ontology.orchestrator import AgentRegistry
from ontology.orchestrator.logos_agents import logos_default_agents

registry = AgentRegistry(defaults=logos_default_agents())   # 기본 먼저, DB 나중
```

기본 목록을 빼면 플래너 프롬프트의 에이전트 나열 순서가 바뀌어 계획이 달라진다
(계획 회귀 하네스 안정 시나리오 30개 중 6개, 실측). 같은 이유로 `rag_search_agent`
(실체 없는 유령)도 일부러 남겨 두었다 — `KNOWN_GHOSTS` 참고.

동작이 옮기기 전과 같음을 지키는 테스트: `tests/test_planner_golden.py`(프롬프트·계획
바이트 동일), `tests/test_orchestrator_characterization.py`(이벤트 흐름), 그리고
실제 LLM 분포 비교 `python scripts/plan_regression.py compare`.

### 에이전트 목록을 줄여 봤다 — 기본은 그대로 전체 형태 (2026-11-17)

프롬프트 33,416자 중 에이전트 목록이 20,870자다. 줄이면 계획이 덜 흔들릴 것이라 보고 쟀다.
`QueryPlanner.COMPACT_AGENT_LISTING`(기본 `False`) · `AgentRegistry.build_prompt_context(compact=True)`.

| 조건 (35 시나리오 × 8회, 번갈아 실행) | 목록 크기 | 정답 기준 통과 |
|---|---|---|
| 전체 형태 (운영) | 20,870자 | 264 · 266 / 280 (두 번) |
| 줄임 — id 와 같은 이름·기본 입출력 줄만 뺌 | 18,270자 | 264 / 280 |
| 줄임 — 태그도 뺌 (채택 안 함, 코드에 없음) | 14,484자 | 267 / 280 |

**총점은 구분되지 않고, 실패하는 시나리오만 바뀐다.**

| 시나리오 (8회 중 통과) | 전체 | 이름·입출력만 뺌 | 태그도 뺌 |
|---|---|---|---|
| X2 날씨 비교 → 마지막 단계가 `analysis_agent` 가 아님 | 8 · 7 | 4 | 1 |
| D4 맛집 지도 + 길찾기 → PPT | 2 · 2 | 0 | 7 |
| B3 검색 → 메일 본문 정리 (`mail_desktop_agent` 금지) | 1 · 2 | 7 | 5 |
| C5 시가총액 검색 | 8 · 8 | 8 | 6 |

- 정보가 하나도 없는 줄(id 와 같은 이름, 전부 같은 `query → text`)만 빼도 계획이 움직였다.
- X2 의 기준은 원래 'weather_agent 가 있으면 통과'였다. `analysis_agent` 는 숫자 분석용이라 날씨 두 건을
  받으면 "분석할 숫자 데이터가 없습니다"로 실패한다(실서비스 4회 확인) → `scenarios.json` X2 에
  `forbid: [analysis_agent]` 를 넣었다. 위 표는 그 기준이다.
- ⚠️ **하네스는 이 시나리오에서 운영을 대표하지 못한다.** 하네스(선택기 끔, 스냅샷 레지스트리)의 전체 형태는
  X2 를 15/16 `llm_search_agent` 로 보내는데, 실서비스(선택기 켬, DB 레지스트리)는 전체 형태에서도 3/3
  `analysis_agent` 로 보내 실패한다. 처음엔 이 실패를 태그 제거 탓으로 읽었다가, 되돌린 뒤에도 같아서 고쳐 적는다.
  **운영에서 '두 도시 날씨 비교'는 지금 실패한다** — 목록 형태와 무관한 기존 결함이다(미수정).
- 그래서 켜지 않았다. 같은 날 다른 손잡이 둘도 쟀고 결과가 같았다 — `analysis_agent` 설명에 배제 문구 한 줄
  (X2 는 8/8, 대신 "지금 몇 시야?" 가 8회 모두 `weather_agent` 로 · 총점 251/280), 선택기 힌트 켬/끔(264/266).
  **지금 플래너에는 전체를 낫게 하는 손잡이가 없다.** 날씨 비교는 라우팅이 아니라 `analysis_agent` 가 앞 단계 자료를
  읽고 답하게 해서 고쳤다(루트 `CLAUDE.md` "두 도시 날씨 비교 결함" 절).

황금 기록(`tests/fixtures/planner_golden.json`)은 전체 형태로 다시 떴다 — 2026-11-11 에 레지스트리
스냅샷을 바꾸고(`c860a99`) 다시 뜨지 않아 그날부터 빨갰다. 기준선(`baseline.json`)은 그대로다.
`build_prompt_context(compact=)` 를 모르는 레지스트리에는 전체 형태로 요청한다.

## 스트리밍 이벤트

### 이벤트 타입

| 이벤트 | 설명 | 진행률 |
|--------|------|--------|
| `planning_start` | 쿼리 분석 시작 | 5% |
| `planning_complete` | 실행 계획 생성 완료 | 10% |
| `validation_start` | 계획 검증 시작 | 12% |
| `validation_complete` | 검증 완료 | 15% |
| `workflow_start` | 워크플로우 실행 시작 | 0% |
| `stage_start` | 스테이지 시작 | 동적 계산 |
| `agent_queued` | 에이전트 대기열 추가 | - |
| `agent_start` | 에이전트 실행 시작 | - |
| `agent_complete` | 에이전트 실행 완료 | 동적 계산 |
| `stage_complete` | 스테이지 완료 | 동적 계산 |
| `transform_start` | 데이터 변환 시작 | - |
| `transform_complete` | 데이터 변환 완료 | - |
| `workflow_complete` | 전체 완료 | 100% |

### 이벤트 데이터 구조

```python
@dataclass
class ProgressEvent:
    type: ProgressEventType       # 이벤트 타입
    timestamp: datetime           # 발생 시각
    workflow_id: str              # 워크플로우 ID
    stage_id: int                 # 스테이지 번호
    agent_id: str                 # 에이전트 ID
    status: AgentStatus           # 상태 (pending/running/completed/failed)
    progress_percent: float       # 진행률 (0-100)
    message: str                  # 영문 메시지
    message_ko: str               # 한글 메시지
    display_name: str             # UI 표시명
    icon: str                     # 에이전트 아이콘 (🌐📊📈🔍 등)
    elapsed_time_ms: float        # 경과 시간
    error: str                    # 에러 메시지 (실패 시)
```

### 프론트엔드 연동 예시 (React)

```typescript
// EventSource를 사용한 SSE 연동
const eventSource = new EventSource(`/api/stream?query=${encodeURIComponent(query)}`);

eventSource.onmessage = (event) => {
  const data = JSON.parse(event.data);

  // 진행률 업데이트
  setProgress(data.progress_percent);

  // 상태 메시지 표시
  setMessage(data.message_ko);

  // 에이전트 상태 업데이트
  if (data.type === 'agent_complete') {
    updateAgentStatus(data.agent_id, 'completed');
  }

  // 완료 처리
  if (data.type === 'workflow_complete') {
    setFinalResult(data.data);
    eventSource.close();
  }
};
```

## 실행 전략

### Sequential (순차)

```
Stage 1: [internet_agent] → Stage 2: [analysis_agent] → Stage 3: [visualization_agent]
```

이전 스테이지 결과가 다음 스테이지 입력으로 전달됩니다.

### Parallel (병렬)

```
Stage 1: [internet_agent(삼성)] + [internet_agent(애플)]  (동시 실행)
         ↓
Stage 2: [analysis_agent]  (결과 병합 후 분석)
```

독립적인 작업을 동시에 실행하여 시간을 단축합니다.

### Hybrid (하이브리드)

복잡한 쿼리에서 병렬과 순차를 조합합니다.

## 스테이지 간 데이터 전달 (핸드오프)

**계약**: 각 스테이지는 이전 스테이지 결과를 받아 → **핵심만 가공(압축)** → 다음 에이전트 쿼리에 통합해 전달하고, 다음 에이전트가 이를 활용해 재가공한다.

```
Stage 1 결과(들)
  → _extract_core_result()     # answer/result/content 만 재귀 추출 (metadata 배제)
  → _enrich_query_with_input() # 아래 형식으로 sub_query 에 통합 (최대 2000자)
  → 다음 에이전트 실행
```

**enriched query 형식** (`execution_engine.py`):

```
[이전 단계 결과]
[결과 1]
<Stage 1 에이전트 A 의 핵심 결과>

[결과 2]
<Stage 1 에이전트 B 의 핵심 결과>

[요청]
<이 스테이지의 sub_query>

위의 이전 단계 결과를 활용하여 요청에 응답해주세요.
```

**핵심 추출 규칙** (`_extract_core_result`, 2026-07-07 개편):

| 입력 형태 | 처리 |
|-----------|------|
| dict | `answer` → `result` → `content` → `data` → `text` 순으로 재귀 추출 |
| **다중 항목 리스트** (병렬 결과) | **각 항목의 핵심만 추출해 `[결과 N]` 라벨로 join** — 통 JSON 직렬화 금지 |
| 단일 항목 리스트 | 항목의 핵심만 (라벨 없음) |
| **JSON 문자열** | **파싱 후 위 규칙 적용** — 상류(DataTransformer)가 stage 결과를 pretty-JSON 문자열로 직렬화해 전달하는 실경로 대응 |
| **full-HTML** (`<!DOCTYPE`/`<html`/`<style` 시작) | **태그 제거한 순수 텍스트로 변환** (`_html_to_text`) — 표시용 HTML(예: scheduler 프리미엄 뷰)은 핸드오프 데이터로 부적합. 인라인 태그 섞인 markdown 은 오탐 방지 위해 그대로 |
| 일반 텍스트 | 그대로 |

**Why (2026-07-07 하이브리드 실측)**: 병렬 결과를 metadata(`source_info`·`success`·`reasoning` 등) 포함 통 JSON 으로 직렬화하면 2000자 truncate 예산을 잠식해 **뒷 병렬 결과가 잘렸다**(서울·제주 사례: 제주 데이터 truncate 발동). 핵심(answer)만 압축한 뒤에는 두 결과가 온전히 전달되고 truncate 미발동. 또한 stage 간 데이터가 ExecutionEngine 에 **list 가 아니라 JSON 문자열로 도착**하는 실경로(DataTransformer 직렬화)가 프로브로 확인되어 문자열 파싱 경로가 필수다. HTML 변환은 D3 실측(scheduler HTML 이 다음 stage 입력을 오염, 9KB HTML → 수십 자 텍스트) 대응 — 표시 경로(프론트 rehypeRaw 렌더)는 건드리지 않는다.

테스트: `test_extract_core_parallel.py` (X-1~X-17).

## 에이전트 레지스트리

### 기본 등록 에이전트

| ID | 이름 | 아이콘 | 입력 | 출력 |
|----|------|--------|------|------|
| `internet_agent` | 인터넷 검색 | 🌐 | query | text |
| `analysis_agent` | 데이터 분석 | 📊 | structured_data | json |
| `data_visualization_agent` | 시각화 | 📈 | json | html |
| `llm_search_agent` | LLM 검색 | 🔍 | query | text |
| `samsung_gateway_agent` | 삼성 게이트웨이 | 🏭 | query | json |
| `shopping_agent` | 쇼핑 검색 | 🛒 | query | json |
| `code_agent` | 코드 생성 | 💻 | query | text |
| `rag_search_agent` | RAG 검색 | 📚 | query | text |

### 커스텀 에이전트 등록

```python
from ontology.orchestrator import AgentRegistry, AgentRegistryEntry, AgentSchema

registry = AgentRegistry()

# 커스텀 에이전트 등록
registry.register(AgentRegistryEntry(
    agent_id="my_custom_agent",
    name="내 커스텀 에이전트",
    description="특수 분석을 수행하는 에이전트",
    capabilities=["custom_analysis", "special_processing"],
    tags=["custom", "analysis"],
    schema=AgentSchema(input_type="json", output_type="json"),
    icon="🔧",
    color="#10b981",
))
```

## 스키마 호환성

에이전트 간 데이터 전달 시 자동으로 타입 변환됩니다:

| 출력 타입 | 입력 타입 | 변환 방식 |
|-----------|-----------|-----------|
| text | query | 직접 전달 |
| text | structured_data | JSON 파싱 시도 |
| json | query | 문자열화 |
| json | structured_data | 직접 전달 |
| structured_data | query | 문자열화 |
| any | * | 항상 호환 |

## 테스트

### 통합 테스트 실행

```bash
cd /Users/maior/Development/skku/Logos
source .venv/bin/activate
python ontology/orchestrator/test_orchestrator.py
```

### 예상 출력

```
============================================================
🚀 WORKFLOW ORCHESTRATOR INTEGRATION TEST
============================================================

✅ Agent Registry: 8개 에이전트 등록
✅ Plan Creation: 3 stages, 3 agents (1535ms)
✅ Parallel Execution: hybrid 전략 감지
✅ Full Execution: 3/3 agents 성공 (1510ms)
✅ Streaming: 29개 이벤트 정상 스트리밍

============================================================
✅ ALL TESTS COMPLETED SUCCESSFULLY!
============================================================
```

### 수정 후 반드시 테스트

```bash
# 빠른 테스트 (모든 수정 후 필수)
python ontology/orchestrator/test_orchestrator.py

# 개별 컴포넌트 테스트
python -c "
from ontology.orchestrator import AgentRegistry
registry = AgentRegistry()
registry.initialize()
print(f'Agents: {len(registry)}')
"
```

## 트러블슈팅

### 스키마 호환성 에러

```
Schema incompatibility: agent_a outputs 'X' but agent_b expects 'Y'
```

**해결**: `models.py`의 `AgentSchema.is_compatible_with()` 메서드에 새 변환 규칙 추가

### LLM 계획 생성 실패

```
[QueryPlanner] Failed to parse LLM response as JSON
```

**해결**:
1. `query_planner.py`의 프롬프트 확인
2. 에이전트 레지스트리에 누락된 에이전트 추가
3. LLM 응답 로그 확인

### 스트리밍 이벤트 누락

**해결**:
1. `enable_streaming=True` 확인
2. `ProgressStreamer` 버퍼 크기 확인 (기본 100)
3. 이벤트 소비 속도 확인

## 성능 최적화

| 항목 | 현재 값 | 조정 가능 |
|------|---------|-----------|
| LLM 계획 시간 | 1-2초 | 모델 변경 |
| 에이전트 타임아웃 | 30초 | `timeout_ms` |
| 재시도 횟수 | 2회 | `max_retries` |
| 재시도 딜레이 | 1초 * 2^attempt | `RETRY_BASE_DELAY` |

## 변경 이력

### v1.0.0 (2024-12-26)

- 초기 릴리스
- gemini-2.5-flash-lite 기반 단일 LLM 호출 계획
- 실시간 스트리밍 (SSE, WebSocket, 콜백)
- 순차/병렬/하이브리드 실행 전략
- 자동 스키마 호환성 처리
- 한글/영문 메시지 지원

## 관련 문서

- [WORKFLOW_ORCHESTRATOR_DESIGN.md](./WORKFLOW_ORCHESTRATOR_DESIGN.md) - 설계 문서
- [ontology/CLAUDE.md](../CLAUDE.md) - 온톨로지 시스템 가이드라인
- [CLAUDE.md](../../CLAUDE.md) - 프로젝트 메인 가이드라인

## 적합 관문 (2026-11-17)

배제 관문은 마커가 있는 에이전트만, 계획 비평은 에이전트가 둘 이상일 때만 본다. 에이전트 하나짜리 계획에는
`_apply_fit_gate` 가 붙는다 — 전문 에이전트 하나가 골라졌을 때 그 설명으로 요청을 맡을 수 있는지 1회 판정하고,
'불가'면 그 에이전트를 빼고 1회 재계획, 그래도 안 맞으면 gap. 범용 에이전트(`QueryPlanner.FIT_GATE_EXEMPT`)와 gap 계획은 건너뛴다.
본체는 `logosai.orchestration.planner.enforce_fit_gate`, 끄기 `LOGOS_PLAN_FIT_GATE=false`.
측정: 판정 정확도 맞는 짝 72/72 · 다른 짝 42/48, 시나리오 점수 259 → 261 / 280 (회귀 0).

## 계획 보정 · gap 을 범용 에이전트에 먼저 묻기 · 비용 보고 (2026-11-18~19)

- **계획 보정** — `_build_execution_plan` 이 검증 전에 `repair_stage_dependencies` 를 거친다. 같은 단계의 형제를 참조하는 에이전트는 다음 단계로 내리고,
  계획에 없는 출력 참조는 다른 참조가 남을 때만 지운다. "150달러를 원화로 바꾸고 그 10%" 가 검증기 거절 → 대체 답변으로 끝나던 원인이다.
- **배제 관문의 재계획 조건** — 계획이 빌 때뿐 아니라, 남은 단계가 뺀 에이전트의 출력을 가리킬 때도 재계획한다(`orphaned_by_removal`).
- **gap 흡수** — gap 이 선언되면 새 에이전트를 만드는 길로 가기 전에 `GAP_ABSORB_AGENTS`(`calculator_agent`·`llm_search_agent`)에 한 번 묻는다(`_apply_gap_absorption`).
  후보 이름과 정확히 같은 답이면 그 에이전트 하나짜리 계획이 되고 gap 은 걷힌다. 명시적 생성 요청, `required_resources` 가 있는 gap, `rejected_agents` 는 묻지 않는다.
  끄기 `LOGOS_PLAN_GAP_ABSORB=false`. Pulse span `plan.gap_check`(`outcome` = absorbed · kept · failed).
- **비용 보고** — `_call_llm` 은 Gemini 클라이언트를 직접 부르므로 `report_planner_usage` 로 토큰 수를 보고한다(전에는 계획 호출이 비용 집계에 없었다).
- **하네스** — 검증기가 거절한 계획은 `error:PlanValidationError` 로 적는다(gap 계획 제외). `expect.order`, 시나리오 X8. 측정마다
  `ontology/logs/plan_regression_usage.jsonl` 에 호출·토큰 한 줄. 실행은 저장소 루트에서 `PYTHONPATH=. python ontology/scripts/plan_regression.py …`.
  ⚠️ `registry_snapshot.json`(11-11)은 운영 계획 목록과 어긋나 있다 — 다시 뜰 때는 logos_api 의 계획 목록(`GET /api/v1/agents/`)에서. ACP `list_agents` 는 draft 를 포함한다.

수치와 경위는 루트 `CLAUDE.md` 의 "거절된 계획이 대체 답변으로 나가 성공으로 적혔다" · "좁은 자동 생성 에이전트를 빼면" 절.

## 선택기 힌트는 기본 끔 (2026-11-17)

`QueryPlanner.USE_HYBRID_SELECTOR` 는 `selector_hint_enabled()` 에서 온다 — `LOGOS_PLANNER_SELECTOR_HINT=true` 일 때만 켜진다.
켠 것과 끈 것의 계획 점수가 같고(264 vs 266 / 280, 139 vs 140 / 152) 실패하는 시나리오만 옮긴다. 학습 선택기 자체는 고쳐서
다시 학습했다(`ml/intelligent_selector.py` — 못 읽은 정책을 덮어쓰지 않는다, 차원이 다른 경험은 빼고 학습). 하네스의 `--with-selector` 는 그대로 동작한다.
