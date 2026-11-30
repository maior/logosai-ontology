# LogosAI Ontology System

**Knowledge-driven multi-agent orchestration with LLM-powered query analysis and intelligent agent selection.**

The Ontology System is the brain of the LogosAI platform. It analyzes user queries semantically, selects the optimal agent(s), designs execution workflows, and integrates results from multiple agents.

---

## How It Works

```
User Query
    |
    v
Query Analysis (LLM) ──> Intent, entities, complexity
    |
    v
Agent Selection (Hybrid: Knowledge Graph + LLM)
    |
    v
Workflow Design ──> single | sequential | parallel | hybrid
    |
    v
Execution Engine ──> Agent calls with data piping
    |
    v
Result Integration ──> Unified response
```

## Key Features

### LLM-Based Agent Selection
- **No hardcoded keyword matching** -- all agent selection is semantic via LLM
- Agents are evaluated equally based on their metadata (description, capabilities, tags)
- When no suitable agent exists, the system provides constructive feedback instead of a wrong answer

### Hybrid Agent Selection (v2.0)
Combines Knowledge Graph pattern learning with LLM reasoning:

| Phase | Method | Purpose |
|-------|--------|---------|
| 1 | Knowledge Graph | Entity extraction, pattern matching, time-decayed success rates |
| 2 | LLM Decision | Semantic analysis using graph insights + agent metadata |
| 3 | Feedback Loop | EMA success tracking, pattern generalization |

### Workflow Orchestration
Automatically determines the optimal execution strategy:

| Strategy | When to Use | Example |
|----------|-------------|---------|
| `single_agent` | One agent can handle it | "What's the weather?" |
| `parallel` | Independent subtasks | "Search restaurants AND tourist spots" |
| `sequential` | Results feed forward | "Get price -> Convert currency" |
| `hybrid` | Mix of both | "(Weather \|\| Exchange rate) -> Calculate expenses" |

### Agent Sync Service
Automatically synchronizes agent metadata from the ACP runtime server:
- Full sync on system startup
- File watcher detects new/changed agents every 5 seconds
- Updates Knowledge Graph, Agent Registry, and metadata in real-time

## Project Structure

```
ontology/
├── core/                          # Core processing modules
│   ├── unified_query_processor.py # LLM-based unified query processing
│   ├── hybrid_agent_selector.py   # Knowledge Graph + LLM agent selection
│   ├── agent_sync_service.py      # Agent metadata synchronization
│   ├── llm_manager.py             # LLM client management
│   ├── llm_config_loader.py       # LLM configuration loading
│   ├── context_manager.py         # Query context management
│   ├── models.py                  # Data models
│   └── interfaces.py              # Abstract interfaces
│
├── engines/                       # Processing engines
│   ├── workflow_designer.py       # Dynamic workflow generation
│   ├── execution_engine.py        # Agent execution with data piping
│   ├── knowledge_graph.py         # Knowledge graph operations
│   ├── semantic_query_manager.py  # Semantic query handling
│   └── graph/                     # Graph engine and visualization
│
├── orchestrator/                  # Workflow orchestration
│   ├── query_planner.py           # LLM-powered execution planning
│   ├── execution_engine.py        # Multi-stage execution
│   ├── workflow_orchestrator.py   # Top-level orchestration
│   ├── progress_streamer.py       # Real-time progress streaming
│   ├── agent_registry.py          # Agent registration and discovery
│   ├── result_aggregator.py       # Multi-agent result aggregation
│   └── models.py                  # Orchestration data models
│
├── system/                        # System-level modules
│   ├── ontology_system.py         # Main ontology system
│   ├── knowledge_graph_manager.py # Knowledge graph lifecycle
│   ├── reasoning_generator.py     # Reasoning and inference
│   ├── result_integration.py      # Result integration logic
│   ├── strategy_manager.py        # Execution strategy selection
│   └── metrics_manager.py         # Performance metrics
│
├── services/                      # Support services
│   ├── agent_detector.py          # Agent capability detection
│   └── visualization_response_formatter.py
│
├── processors/                    # Query processors
│   └── enhanced_ontology_query_processor.py
│
├── config/                        # Configuration
│   └── llm_config.yaml            # LLM provider settings
│
├── utils/                         # Utilities
│   └── performance_analyzer.py
│
└── examples/                      # Usage examples
    ├── basic_usage.py
    └── advanced_usage.py
```

## Quick Start

### Prerequisites
- Python 3.11+
- Google API key (for Gemini LLM) or OpenAI API key

### Installation

```bash
pip install -r requirements.txt

# Set API keys
export GOOGLE_API_KEY="your-google-api-key"
```

### Basic Usage

```python
import asyncio
from ontology.core.unified_query_processor import UnifiedQueryProcessor

async def main():
    processor = UnifiedQueryProcessor()

    available_agents = ['weather_agent', 'calculator_agent', 'search_agent']

    result = await processor.process_unified_query(
        query="What's the weather in Seoul?",
        available_agents=available_agents
    )

    print(f"Selected agent: {result['agent_mappings']}")
    print(f"Strategy: {result['execution_plan']['strategy']}")

asyncio.run(main())
```

### Hybrid Agent Selection

```python
from ontology.core.hybrid_agent_selector import get_hybrid_selector

selector = get_hybrid_selector()

# Select agent with Knowledge Graph + LLM
agent, metadata = await selector.select_agent(
    query="Show me Samsung stock price",
    available_agents=["search_agent", "finance_agent", "analysis_agent"],
    agents_info={...}
)

print(f"Selected: {agent} (confidence: {metadata['confidence']:.0%})")

# Store feedback for learning
await selector.store_feedback(query, agent, success=True)
```

### Workflow Orchestration

> **Requires the `logosai` extra** — `pip install logosai-ontology[logosai]`.
> The execution engine now lives in `logosai.orchestration`; `ontology.orchestrator`
> keeps its import paths as aliases to it. The knowledge-graph kernel does not need logosai.

```python
from ontology.orchestrator import WorkflowOrchestrator

orchestrator = WorkflowOrchestrator()

# Process a complex multi-step query
async for event in orchestrator.process(query="Convert 100 USD to KRW and EUR, then compare"):
    if event["type"] == "progress":
        print(f"Stage: {event['stage']}")
    elif event["type"] == "final_result":
        print(f"Result: {event['result']}")
```

## Configuration

### LLM Settings (`config/llm_config.yaml`)

```yaml
default_provider: gemini
providers:
  gemini:
    model: gemini-2.5-flash-lite
    temperature: 0.3
    max_tokens: 4096
  openai:
    model: gpt-4
    temperature: 0.3
```

### Agent Selection Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| Time decay half-life | 30 days | How quickly old patterns lose influence |
| Min weight | 0.1 | Minimum weight for old patterns |
| EMA alpha | 0.3 | Exponential moving average smoothing factor |

### 온프레미스 / SQLite 저장소

PostgreSQL 없이 로컬 파일 하나로 그래프를 내구 저장한다 (stdlib `sqlite3`, 추가 의존성 없음).
모델과 읽기 결과는 PostgreSQL 백엔드와 같다 — `tests/test_graph_store.py` 가 두 백엔드에 같은 계약 시험을 건다.

| 환경변수 | 기본값 | 설명 |
|----------|--------|------|
| `ONTOLOGY_GRAPH_BACKEND` | `memory` | `sqlite` 로 두면 SQLite 가 내구 저장소. `postgres` 와 함께 쓰지 않는다(sqlite 면 PG 설정은 무시) |
| `ONTOLOGY_SQLITE_PATH` | `<ontology>/data/ontology.sqlite3` | SQLite 파일 위치 |

동작:
- **모든 네임스페이스**가 SQLite 로 간다(PG 의 `ONTOLOGY_PG_NAMESPACES` 같은 허용목록 없음 — 로컬 파일이라 점진 이전이 필요 없다).
- 기동 시 네임스페이스를 SQLite 에서 읽는다. SQLite 가 아직 모르는 네임스페이스는 JSON 체크포인트(`data/kg_<ns>.json`)를 읽고 그 자리에서 SQLite 로 흡수한다.
- 체크포인트를 저장할 때마다 SQLite 에도 증분 반영된다. JSON 체크포인트는 지금처럼 계속 쓰인다.
- 네임스페이스 삭제는 SQLite 행까지 지운다 — 같은 이름으로 다시 만들면 빈 그래프다.
- 파일을 열 수 없으면 WARNING 을 남기고 memory(JSON) 로 degrade 한다.
- 스키마 버전은 `PRAGMA user_version` 에 있다. 코드보다 새 버전의 파일은 열지 않는다.

기존 데이터 이전 (멱등 — 다시 돌리면 `changed 0`, 끝에 노드·엣지 수를 대조):

```bash
python -m ontology.scripts.migrate_to_sqlite --from json --all
python -m ontology.scripts.migrate_to_sqlite --from json --namespace <ns> --to /path/to/ontology.sqlite3
# PostgreSQL 에서 옮길 때 (접속 정보는 환경변수로만)
ONTOLOGY_PG_DSN=... python -m ontology.scripts.migrate_to_sqlite --from postgres --all
```

## Architecture

### Core Design Principles

1. **No Hardcoded Matching** -- All agent selection uses LLM semantic analysis
2. **Hybrid Intelligence** -- Knowledge Graph patterns + LLM reasoning
3. **Dynamic Workflows** -- Execution strategies determined at runtime
4. **Continuous Learning** -- Feedback loop improves selection over time
5. **Equal Agent Evaluation** -- No agent is a "fallback"; all are scored equally

### Integration with LogosAI

The Ontology System integrates with:
- **ACP Server** (port 8888) -- Executes selected agents
- **logos_api** ([logosai-api](https://github.com/maior/logosai-api)) -- FastAPI backend
- **logos_web** ([logosai-web](https://github.com/maior/logosai-web)) -- Next.js frontend
- **logosai** ([logosai-framework](https://github.com/maior/logosai-framework)) -- Agent SDK & runtime
- **Knowledge Graph** -- Stores and retrieves learned patterns

### Related Repositories

| Repository | Description | URL |
|-----------|-------------|-----|
| **logosai-framework** | Python SDK for building agents | [github.com/maior/logosai-framework](https://github.com/maior/logosai-framework) |
| **logosai-api** | FastAPI backend server | [github.com/maior/logosai-api](https://github.com/maior/logosai-api) |
| **logosai-web** | Next.js frontend | [github.com/maior/logosai-web](https://github.com/maior/logosai-web) |

## Technology Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.11+ |
| LLM | Google Gemini, OpenAI GPT |
| Knowledge Graph | NetworkX, custom graph engine |
| Query Processing | Async/await, aiohttp |
| Configuration | YAML, Pydantic |

## License

MIT License
