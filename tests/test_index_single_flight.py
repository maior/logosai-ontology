"""
첫 검색이 동시에 들어와도 색인은 한 번만 만든다 (2026-12-09 사고).

아직 색인이 없는 네임스페이스에 검색 4건이 동시에 들어왔다. 잠금이 없어서
넷이 각자 임베딩 모델을 올리고(get_embed_fn), 각자 청크 전체를 임베딩했다
(ChunkIndex.refresh). CPU 를 서로 빼앗아 어느 것도 90초 안에 끝나지 못했고,
읽기 작업 풀이 차서 다른 요청까지 10분 넘게 답하지 못했다.

고정하는 계약:
1. 동시에 온 첫 검색들은 청크를 한 번만 임베딩한다 — 그리고 모두 결과를 받는다.
2. 같은 모델의 임베더는 동시에 요청해도 한 번만 만든다 — 그리고 모두 같은 것을 받는다.
"""

import threading
import time
from collections import Counter

import numpy as np

from ontology.builder.models import Chunk
from ontology.core import semantic_index
from ontology.core.chunk_index import ChunkIndex
from ontology.core.chunk_store import ChunkStore

THREADS = 4


def run_together(fn):
    """fn 을 THREADS 개 스레드에서 같은 순간에 출발시킨다. 결과 목록을 돌려준다."""
    start = threading.Barrier(THREADS)
    results, errors = [None] * THREADS, []

    def work(i):
        try:
            start.wait(timeout=5)
            results[i] = fn()
        except Exception as e:  # 스레드 안의 실패를 삼키지 않는다
            errors.append(e)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors, errors
    return results


def test_concurrent_first_searches_embed_each_chunk_once(tmp_path):
    store = ChunkStore(namespace="sf_chunks", path=tmp_path / "chunks.jsonl")
    texts = [f"제{i}조 보험금 지급 사유 {i}" for i in range(6)]
    for i, text in enumerate(texts):
        store.add(Chunk(text=text, source="약관.md", index=i), [])

    embedded = Counter()
    guard = threading.Lock()

    def slow_embed(batch):
        with guard:
            embedded.update(str(t) for t in batch)
        time.sleep(0.05)                       # 다른 스레드가 끼어들 틈
        return np.ones((len(batch), 8), dtype=np.float32)

    index = ChunkIndex(store=store, embed_fn=slow_embed, backend_override="memory")
    results = run_together(lambda: index.search("보험금 지급", top_k=3))

    assert all(len(hits) == 3 for hits in results)          # 대조군: 모두 결과를 받았다
    assert {t: embedded[t] for t in texts} == {t: 1 for t in texts}


def test_concurrent_requests_build_one_embedder(monkeypatch):
    built = []

    def slow_build(model_id):
        built.append(model_id)
        time.sleep(0.05)
        return lambda batch: np.ones((len(batch), 8), dtype=np.float32)

    monkeypatch.setattr(semantic_index, "_build_embed_fn", slow_build)
    monkeypatch.setattr(semantic_index, "_embedders", {})
    monkeypatch.setattr(semantic_index, "_wrapped", {})

    fns = run_together(lambda: semantic_index.get_embed_fn("sf-model"))

    assert all(fn is not None for fn in fns)                # 대조군: 모두 임베더를 받았다
    assert built == ["sf-model"]
    assert len({id(fn) for fn in fns}) == 1
