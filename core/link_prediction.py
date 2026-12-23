"""근거 링크 가리고 맞히기 — 후보 생성 방법의 자 (LLM 0콜, 결정적).

**왜 있는가.** 병목은 검색 모델이 아니라 그래프를 채우는 쪽이다(고아 노드·
미연결 청크·문서 간 표기 상이 노드). "어떤 방법이 빠진 근거 링크를 잘
제안하는가"를 재려면 자가 필요한데, 골든셋(47·65건)은 그 용도로 작고 사람
라벨이 든다. 이미 있는 근거 링크(노드↔청크)를 하나씩 가리고 되찾게 하면
라벨 없이 잴 수 있다.

이 모듈은 **자**만 만든다. 학습하는 방법(GNN 등)을 들이기 전에 학습 없는
기준선(무작위·임베딩 kNN·PPR 확산)을 같은 예산에서 먼저 재기 위한 것이고,
기준선을 이기지 못하는 방법은 채택하지 않는다.

설계 규정:
- **같은 예산은 평가기 한 곳에서 지킨다.** 방법마다 스스로 자르게 두면
  "top-B" 의 정의가 갈라진다. 순위기는 넉넉히 내고, 이미 아는 링크 제외와
  예산 절단은 `evaluate_links` 가 한다.
- **이미 아는 링크는 제안이 아니다.** 가린 것 말고 그 노드에 달려 있는
  청크는 순위에서 뺀다 (링크 예측의 filtered 설정).
- **무작위는 기대값이다.** 표집하면 시드와 잡음이 생긴다. 후보 n 개에서
  B 개를 고를 때 hit = min(B,n)/n, MRR@B = (Σ_{r≤min(B,n)} 1/r)/n.
- **cold / warm 을 나눠 보고한다.** 가린 링크가 그 노드의 유일한 근거였으면
  (cold) 확산은 개체-개체 엣지 없이는 닿을 길이 없다. 그게 실제 고아 노드
  회복 상황이고, 평균에 섞으면 방법의 성격이 가려진다.
- **0건은 0.0 이 아니다.** measured:false + 지표 None.

**이 자의 한계 (읽을 때 감안할 것).** 노드의 정의·이름은 그 노드를 뽑은
청크에서 왔다. 그래서 kNN 은 가린 청크와 노드 텍스트가 겹치는 만큼 유리하다.
또 이미 추출된 링크만 가릴 수 있으므로 "추출이 처음부터 놓친 링크"의
분포와는 다르다. 절대값이 아니라 같은 자로 잰 방법 간 비교로만 쓴다.
"""

from typing import (Any, Callable, Dict, Iterable, List, Mapping, Optional,
                    Sequence, Set, Tuple)

from loguru import logger

from .graph_propagation import (CHUNK_PREFIX, DEFAULT_DAMPING,
                                background_masses, build_bipartite, lift,
                                propagate, split_masses)

Link = Tuple[str, str]                      # (node_id, chunk_id)
# (node_id, 가린 chunk_id, limit) → 청크 id 순위 (가린 것 포함 가능, 길어도 됨)
Ranker = Callable[[str, str, int], List[str]]


def evidence_links(graph, chunks: Iterable[Any]) -> List[Link]:
    """그래프에 실재하는 노드의 근거 링크 전량 — 정렬된 (node_id, chunk_id).

    청크가 가리키지만 그래프에 없는 노드(dangling)는 뺀다. 가릴 수는 있어도
    되찾을 노드가 없다."""
    links: Set[Link] = set()
    for chunk in chunks or ():
        chunk_id = getattr(chunk, "chunk_id", None)
        if not chunk_id:
            continue
        for node_id in getattr(chunk, "node_ids", None) or ():
            if node_id in graph:
                links.add((str(node_id), str(chunk_id)))
    return sorted(links)


def sample_links(links: List[Link], max_links: int) -> List[Link]:
    """결정적 표본 — 전체에 고르게 걸쳐 뽑는다.

    앞에서 N 개를 자르면 정렬 순서(타입 이름)가 앞선 노드에 표본이 몰린다
    (골든셋 생성에서 실측된 결함과 같은 부류). max_links ≤ 0 은 전량."""
    total = len(links)
    if max_links <= 0 or total <= max_links:
        return list(links)
    return [links[(i * total) // max_links] for i in range(max_links)]


def random_expectation(n_candidates: int, budget: int) -> Optional[Dict[str, float]]:
    """후보 n 개에서 무작위로 budget 개를 제안할 때의 기대 hit·MRR.

    후보가 없으면 None — 0.0 은 "다 틀렸다"이고 이건 "잴 것이 없다"다."""
    if n_candidates <= 0:
        return None
    top = min(max(0, budget), n_candidates)
    return {"hit": top / n_candidates,
            "mrr": sum(1.0 / r for r in range(1, top + 1)) / n_candidates}


def make_ppr_ranker(graph, chunks: Iterable[Any],
                    damping: float = DEFAULT_DAMPING,
                    strict: bool = False) -> Ranker:
    """확산 순위기 — 가린 엣지를 실제로 뺀 이분 그래프에서 PPR.

    라이브 확산 채널과 같은 부품(build_bipartite·propagate·lift)을 쓴다.
    순위는 lift 다 (raw 질량은 허브 청크에 쏠린다 — graph_retrieval 실측).

    **닿을 수 있는 청크만 낸다.** PageRank 는 균등 분포에서 시작하므로 seed 와
    끊긴 성분에도 수렴 전 잔여 질량이 남는다. 그걸 순위로 내면 잡음이 후보가
    된다. seed 의 연결 성분 밖은 버린다.
    """
    import networkx as nx

    bipartite = build_bipartite(graph, list(chunks or ()))

    def rank(node_id: str, chunk_id: str, limit: int) -> List[str]:
        if node_id not in bipartite:
            return []
        held_out = f"{CHUNK_PREFIX}{chunk_id}"
        masked = bipartite.has_edge(node_id, held_out)
        hidden: List[Tuple[str, str]] = []
        if masked and strict:
            # 가린 문단을 함께 인용한 개체들 사이의 선도 가린다 (folding 과 같은 규칙)
            co_cited = sorted(n for n in bipartite[held_out]
                              if not n.startswith(CHUNK_PREFIX))
            for i, a in enumerate(co_cited):
                for b in co_cited[i + 1:]:
                    if bipartite.has_edge(a, b):
                        bipartite.remove_edge(a, b)
                        hidden.append((a, b))
        if masked:
            bipartite.remove_edge(node_id, held_out)
        try:
            reachable = nx.node_connected_component(bipartite, node_id)
            if len(reachable) <= 1:
                return []
            _, chunk_masses = split_masses(
                propagate(bipartite, {node_id: 1.0}, damping=damping))
            _, chunk_background = split_masses(
                background_masses(bipartite, damping=damping))
            scored = lift(chunk_masses, chunk_background)
        finally:
            if masked:                      # 다음 링크는 온전한 그래프에서 잰다
                bipartite.add_edge(node_id, held_out)
            bipartite.add_edges_from(hidden)
        ranked = sorted(
            ((cid, score) for cid, score in scored.items()
             if score > 0.0 and f"{CHUNK_PREFIX}{cid}" in reachable),
            key=lambda kv: (-kv[1], kv[0]))
        return [cid for cid, _ in ranked[:limit]]

    return rank


def rrf_fuse(rankings: Sequence[List[str]], k: int) -> List[str]:
    """순위 목록들을 Reciprocal Rank Fusion 으로 합친다 — 점수 Σ 1/(k+rank).

    점수가 아니라 순위를 합치는 이유는 검색 융합과 같다: kNN 의 코사인과
    확산의 lift 는 척도가 달라 더할 수 없다. 한 목록 안의 반복은 첫 등장만
    센다. 동점은 id 순으로 갈라 결정적이다 (dict 삽입 순서에 맡기지 않는다).
    """
    scores: Dict[str, float] = {}
    for ranking in rankings or ():
        seen: Set[str] = set()
        rank = 0
        for item in ranking or ():
            if item in seen:
                continue
            seen.add(item)
            rank += 1
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))


def make_fused_ranker(members: Sequence[Ranker], k: int,
                      pool_factor: int = 1) -> Ranker:
    """여러 순위기의 RRF 융합 — 학습 없는 네 번째 방법.

    실측이 이걸 요구했다: 근거가 남은 노드(warm)는 확산이, 유일한 근거를
    가린 노드(cold)는 kNN 이 두 네임스페이스 모두에서 앞섰다. 한쪽이 빈손일
    때 다른 쪽이 채운다.

    구성원에게는 limit × pool_factor 만큼 깊게 묻는다 — 각자의 상위 B 만
    합치면 한쪽에서 B+1 위, 다른 쪽에서 2 위인 후보가 아예 후보에 못 든다.
    제안 수(예산)는 여전히 평가기가 자른다. 구성원 하나가 죽어도 나머지로
    계속한다 (그 구성원 단독 행의 errors 가 죽음을 보여준다).
    """
    def rank(node_id: str, chunk_id: str, limit: int) -> List[str]:
        rankings: List[List[str]] = []
        for member in members:
            try:
                rankings.append(list(
                    member(node_id, chunk_id, limit * pool_factor) or []))
            except Exception as e:
                logger.warning(f"⚠️ 융합 구성원 순위기 실패 ({node_id}): {e}")
        return rrf_fuse(rankings, k)

    return rank


class _Tally:
    def __init__(self) -> None:
        self.n = 0
        self.hits = 0.0
        self.rr = 0.0

    def add(self, hit: float, rr: float) -> None:
        self.n += 1
        self.hits += hit
        self.rr += rr

    def summary(self) -> Dict[str, Any]:
        return {"n": self.n,
                "hit@budget": (self.hits / self.n) if self.n else None,
                "mrr": (self.rr / self.n) if self.n else None}


def _method_block() -> Dict[str, Any]:
    return {"all": _Tally(), "cold": _Tally(), "warm": _Tally(),
            "no_candidates": 0, "errors": 0}


def _finish(block: Dict[str, Any], expected: bool = False) -> Dict[str, Any]:
    out = block["all"].summary()
    out["measured"] = out["n"] > 0
    out["segments"] = {"cold": block["cold"].summary(),
                       "warm": block["warm"].summary()}
    if expected:
        out["expected"] = True              # 표집이 아니라 기대값
    else:
        out["no_candidates"] = block["no_candidates"]
        out["errors"] = block["errors"]
    return out


def evaluate_links(links: List[Link], rankers: Mapping[str, Ranker],
                   budget: int, known: Mapping[str, Set[str]],
                   total_chunks: int) -> Dict[str, Any]:
    """링크마다 가리고 → 각 방법의 상위 budget 안에 되돌아오는지 센다.

    known 은 {node_id: 그 노드의 근거 청크 전량(가린 것 포함)}. 표본이 아니라
    전체 링크에서 만들어야 한다 — 표본에 안 뽑힌 링크도 '이미 아는 것'이다.

    순위기 예외는 그 링크의 실패로 세고 계속한다 (errors) — 방법 하나가 죽어
    비교 전체가 멈추면 안 된다. 다만 조용히 넘기지 않고 센다.
    """
    blocks = {name: _method_block() for name in rankers}
    rand = _method_block()

    for node_id, chunk_id in links:
        others = set(known.get(node_id, ())) - {chunk_id}
        segment = "warm" if others else "cold"

        expectation = random_expectation(total_chunks - len(others), budget)
        if expectation is not None:
            for key in ("all", segment):
                rand[key].add(expectation["hit"], expectation["mrr"])

        for name, ranker in rankers.items():
            block = blocks[name]
            try:
                raw = ranker(node_id, chunk_id, budget + len(others)) or []
            except Exception as e:
                logger.warning(f"⚠️ 링크 예측 순위기 '{name}' 실패 "
                               f"({node_id}): {e}")
                block["errors"] += 1
                raw = []
            proposals: List[str] = []
            for cid in raw:
                if cid in others or cid in proposals:
                    continue
                proposals.append(cid)
                if len(proposals) >= budget:
                    break
            if not proposals:
                block["no_candidates"] += 1
            rank = proposals.index(chunk_id) + 1 if chunk_id in proposals else 0
            for key in ("all", segment):
                block[key].add(1.0 if rank else 0.0,
                               (1.0 / rank) if rank else 0.0)

    methods = {name: _finish(block) for name, block in blocks.items()}
    methods["random"] = _finish(rand, expected=True)
    return {"budget": budget, "links": len(links), "methods": methods}
