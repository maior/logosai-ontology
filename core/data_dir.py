"""데이터 위치 지정 — 이 프레임워크를 쓰는 쪽이 데이터를 자기 폴더에 두게 한다 (커널, 표준 라이브러리만).

    from ontology.core.data_dir import configure
    configure("/path/to/my/store")        # 엔진·서비스를 쓰기 전에 한 번

저장 경로는 모듈마다 상수로 박혀 있다(아래 목록). 쓰는 쪽이 그 이름들을 알고 직접 돌리면,
상수가 하나 늘 때 그쪽은 모른 채 이 저장소의 data/ 에 쓰게 된다. 목록은 여기 하나에 두고,
tests/test_data_dir.py 가 소스 스캔(test_data_isolation)과 대조한다.
"""
import importlib
from pathlib import Path
from typing import List, Optional, Tuple

# (모듈, 상수, 뿌리 아래 하위 폴더)
DATA_PATH_CONSTANTS: Tuple[Tuple[str, str, str], ...] = (
    ("ontology.core.chunk_store", "_DEFAULT_DATA_DIR", ""),
    ("ontology.core.review_store", "_DEFAULT_DATA_DIR", ""),
    ("ontology.core.search_qa", "_DEFAULT_DATA_DIR", ""),
    ("ontology.core.eval_history", "_DEFAULT_DATA_DIR", ""),
    ("ontology.core.experiment", "_DEFAULT_DATA_DIR", ""),
    ("ontology.core.retrieval_config", "_DEFAULT_DATA_DIR", ""),
    ("ontology.core.coverage_expectations", "_DEFAULT_DATA_DIR", ""),
    ("ontology.core.sqlite_store", "_DEFAULT_DATA_DIR", ""),
    ("ontology.core.npy_backend", "_DEFAULT_CACHE_DIR", ""),
    ("ontology.engines.knowledge_graph_clean", "_DEFAULT_DATA_DIR", ""),
    ("ontology.server.service", "_DEFAULT_DATA_DIR", "datasets"),
)
# 이것들을 못 올리면 그래프를 쓸 수 없다. 나머지는 선택 의존성이 없으면 건너뛴다.
_REQUIRED = {"ontology.core.review_store", "ontology.engines.knowledge_graph_clean", "ontology.server.service"}
_configured: Optional[Path] = None


def configured_root() -> Optional[Path]:
    return _configured


def configure(root) -> List[str]:
    """데이터 위치를 root 로 정한다. → 돌린 '모듈.상수' 목록.

    이미 다른 위치의 그래프를 올린 프로세스에서는 거절한다. 그 그래프가 다음 저장 때
    새 위치로 가 버리면 원래 위치의 것은 갱신되지 않고, 아무도 모른다.
    """
    global _configured
    root = Path(root).resolve()
    import sys
    kg = sys.modules.get("ontology.engines.knowledge_graph_clean")
    if kg is not None and getattr(kg, "_kg_instances", None) and Path(kg._DEFAULT_DATA_DIR).resolve() != root:
        raise RuntimeError(f"이 프로세스는 이미 {kg._DEFAULT_DATA_DIR} 의 그래프를 쓰고 있다 — {root} 로 옮기지 않는다")
    root.mkdir(parents=True, exist_ok=True)
    done: List[str] = []
    for mod_name, const, sub in DATA_PATH_CONSTANTS:
        try:
            module = importlib.import_module(mod_name)
        except Exception:
            if mod_name in _REQUIRED:
                raise
            continue
        setattr(module, const, (root / sub) if sub else root)
        done.append(f"{mod_name}.{const}")
    _configured = root
    return done
