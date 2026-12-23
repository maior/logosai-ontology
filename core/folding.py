"""접기 층 — 원본을 고치지 않는 보기 변환과 그 순서 있는 합성 (커널, LLM 0콜).

**정의.**
- *접는 선*: 두 대상을 가깝게 만들 수 있는 구조 하나. 종류는 다섯이다 —
  동의(`sameAs`), 상하위(`is_a`), 그 밖의 관계, 근거(개체↔문단), 구조(같은
  문서에서 이웃한 문단).
- *접기*: 한 종류의 선을 따라 질량을 **한 걸음** 옮기는 연산. 선이 없는 곳의
  질량은 제자리에 남는다. 질량의 합은 보존된다.
- *접기 계획*: 접기의 순서 있는 목록. 연산이 교환되지 않으므로 순서가 결과를
  바꾼다 (구조→근거 ≠ 근거→구조).

**왜 확산(graph_propagation)과 따로 두나.** 확산은 모든 선을 한 그래프로 합쳐
수렴할 때까지 퍼뜨린다 — 몇 번 접었는지, 어떤 순서였는지를 물을 수 없다. 여기는
그것을 물을 수 있게 종류와 횟수를 드러낸다. 확산은 비교 대상으로 남는다.

**원본 불변.** 그래프와 청크를 읽기만 한다. 가린 링크는 이 모듈이 만든 선
사본에서만 빼고, 잰 뒤 되돌린다.

**미측정 상수**: `DEFAULT_KEEP` 0.5 (한 번 접을 때 제자리에 남기는 비율).
"""

from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Set, Tuple, Union

from .graph_propagation import CHUNK_PREFIX, lift
from .graph_retrieval import HIERARCHY_PREDICATE, SYNONYM_PREDICATE

FOLD_KINDS: Tuple[str, ...] = ("syn", "hier", "rel", "evid", "struct", "class")
# 걸러내는 접기 — 선을 따라 옮기지 않고, 출발 개체에 맞지 않는 것을 버린다.
# 질량이 줄어든다 (끌어오는 접기와 달리 보존하지 않는다).
FILTER_KINDS: Tuple[str, ...] = ("same",)
PREDICATE_PREFIX = "rel:"           # "rel:coversDisease" — 그 술어의 선만
CLASS_PREFIX = "class::"            # 클래스 노드. 개체 id 규약("{Type}:{이름}")과 안 겹친다
DEFAULT_KEEP = 0.5
PLAN_SEPARATOR = ">"
PLAN_PREFIX = "fold:"

Lines = Dict[str, Set[str]]
Ranker = Callable[[str, str, int], List[str]]


def _link(lines: Lines, a: str, b: str) -> None:
    if a == b:
        return
    lines.setdefault(a, set()).add(b)
    lines.setdefault(b, set()).add(a)


def entity_type(graph, node_id: str) -> str:
    """개체의 클래스 — type 속성, 없으면 id 규약("{Type}:{이름}")의 앞부분."""
    node_type = (graph.nodes[node_id] or {}).get("type") if node_id in graph else None
    return str(node_type) if node_type else str(node_id).split(":", 1)[0]


def fold_lines(graph, chunks: Iterable[Any]) -> Dict[str, Lines]:
    """원본에서 접는 선을 종류별로 읽어 낸다 (방향은 버린다 — 확산과 같은 이유).

    관계는 묶음("rel")과 술어별("rel:<술어>") 두 벌로 낸다. 클래스 선은 개체를
    클래스 노드에 잇는다 — 두 번 접으면 같은 클래스의 다른 개체에 닿는다.
    """
    lines: Dict[str, Lines] = {kind: {} for kind in FOLD_KINDS}
    for node_id in graph.nodes():
        _link(lines["class"], node_id, f"{CLASS_PREFIX}{entity_type(graph, node_id)}")

    for source, target, attrs in graph.edges(data=True):
        predicate = (attrs or {}).get("predicate")
        if predicate == SYNONYM_PREDICATE:
            kind = "syn"
        elif predicate == HIERARCHY_PREDICATE:
            kind = "hier"
        else:
            kind = "rel"
            if predicate:
                _link(lines.setdefault(f"{PREDICATE_PREFIX}{predicate}", {}),
                      source, target)
        _link(lines[kind], source, target)

    by_source: Dict[Any, List[Tuple[int, str]]] = {}
    for chunk in chunks or ():
        chunk_id = getattr(chunk, "chunk_id", None)
        if not chunk_id:
            continue
        chunk_node = f"{CHUNK_PREFIX}{chunk_id}"
        for node_id in getattr(chunk, "node_ids", None) or ():
            if node_id in graph:            # 지워진 개체를 되살리지 않는다
                _link(lines["evid"], node_id, chunk_node)
        index = getattr(chunk, "index", None)
        if isinstance(index, int):
            by_source.setdefault(getattr(chunk, "source", None), []).append(
                (index, chunk_node))

    for ordered in by_source.values():      # 같은 문서 안에서 순서상 이웃만
        ordered.sort()
        for (_, left), (_, right) in zip(ordered, ordered[1:]):
            _link(lines["struct"], left, right)
    return lines


def apply_fold(mass: Mapping[str, float], lines: Lines,
               keep: float = DEFAULT_KEEP) -> Dict[str, float]:
    """접기 한 번 — 선이 있는 곳은 (1-keep) 을 이웃에 고르게 나눠 준다."""
    out: Dict[str, float] = {}
    for item, amount in mass.items():
        neighbours = lines.get(item)
        if not neighbours:
            out[item] = out.get(item, 0.0) + amount
            continue
        if keep > 0.0:
            out[item] = out.get(item, 0.0) + amount * keep
        share = amount * (1.0 - keep) / len(neighbours)
        for neighbour in neighbours:
            out[neighbour] = out.get(neighbour, 0.0) + share
    return out


def run_plan(lines_by_kind: Mapping[str, Lines], seeds: Mapping[str, float],
             plan: Sequence[str], keep: float = DEFAULT_KEEP,
             allowed: Any = None) -> Dict[str, float]:
    """계획을 순서대로 적용한다. 걸러내는 접기는 allowed(남길 대상 집합)가 필요하다."""
    mass = {k: v for k, v in seeds.items() if v > 0.0}
    for kind in plan:
        if kind in FILTER_KINDS:
            if allowed is None:
                raise ValueError(f"fold {kind!r} 는 남길 대상(allowed)이 필요하다")
            mass = {k: v for k, v in mass.items() if k in allowed}
        else:
            mass = apply_fold(mass, lines_by_kind[kind], keep)
    return mass


def parse_plan(spec: Union[str, Sequence[str]]) -> Tuple[str, ...]:
    """"evid>struct" 또는 ["evid", "struct"] → 검증된 계획. 틀리면 ValueError."""
    parts = spec.split(PLAN_SEPARATOR) if isinstance(spec, str) else list(spec)
    plan = tuple(str(p).strip() for p in parts)
    def known(part: str) -> bool:
        return (part in FOLD_KINDS or part in FILTER_KINDS
                or (part.startswith(PREDICATE_PREFIX)
                    and len(part) > len(PREDICATE_PREFIX)))
    bad = [p for p in plan if not known(p)]
    if not plan or bad:
        raise ValueError(f"unknown fold {bad or spec!r} — 허용: "
                         f"{list(FOLD_KINDS + FILTER_KINDS)} 또는 "
                         f"{PREDICATE_PREFIX}<술어>")
    return plan


def plan_name(plan: Sequence[str]) -> str:
    return PLAN_PREFIX + PLAN_SEPARATOR.join(plan)


ENTITY_KINDS: Tuple[str, ...] = ("syn", "hier", "rel")


def co_cited_pairs(entities: Iterable[str]) -> List[Tuple[str, str]]:
    """가린 문단을 함께 인용한 개체들의 모든 쌍 (엄격 모드가 가릴 선의 후보)."""
    ordered = sorted(set(entities))
    return [(a, b) for i, a in enumerate(ordered) for b in ordered[i + 1:]]


def make_fold_ranker(graph, chunks: Iterable[Any], plan: Sequence[str],
                     keep: float = DEFAULT_KEEP, strict: bool = False) -> Ranker:
    """접기 계획 순위기 — link_prediction 의 Ranker 계약 `(개체, 가린 문단, 한도)`.

    순위는 배경 대비 배율이다 (확산과 같은 교정 — 원 질량은 허브 문단에 쏠린다).
    배경은 온전한 선에서 한 번만 계산한다: 가린 링크 하나가 배경에 주는 차이는
    그 문단의 배율을 조금 **낮추는** 방향이라 접기 쪽에 불리한 근사다.

    strict: 관계는 가린 문단에서 추출됐을 수 있다 (그 관계를 타면 가린 문단으로
    되돌아간다 — 누수). 관계의 출처 문단을 모르는 그래프가 많으므로, 가린 문단을
    함께 인용한 개체들 사이의 선을 **전부** 같이 가린다. 실제 누수보다 넓게
    가리는 보수적 근사다.
    """
    plan = parse_plan(plan)
    lines = fold_lines(graph, list(chunks or ()))
    missing = [k for k in plan if k not in FILTER_KINDS and k not in lines]
    if missing:                             # 오타난 술어가 조용히 빈 결과를 내면 안 된다
        raise ValueError(f"unknown fold {missing} — 이 그래프에 그 술어의 관계가 없다")
    entities = list(graph.nodes())
    evid = lines["evid"]
    filtered = any(k in FILTER_KINDS for k in plan)
    types = {n: entity_type(graph, n) for n in entities}
    # 클래스별: 그 클래스의 개체가 인용한 문단 → 인용한 개체 수 (가림 판정에 쓴다)
    cited_by: Dict[str, Dict[str, int]] = {}
    if filtered:
        for node_id, node_type in types.items():
            counts = cited_by.setdefault(node_type, {})
            for chunk_node in evid.get(node_id, ()):
                counts[chunk_node] = counts.get(chunk_node, 0) + 1
    backgrounds: Dict[Any, Dict[str, float]] = {}

    def allowed_for(node_type: str) -> Set[str]:
        return ({n for n, t in types.items() if t == node_type}
                | set(cited_by.get(node_type, ())))

    def background_for(node_type: Any) -> Dict[str, float]:
        # 걸러내는 계획의 배경은 출발 클래스마다 다르다. 아니면 하나를 나눠 쓴다.
        key = node_type if filtered else None
        if key not in backgrounds:
            backgrounds[key] = (run_plan(
                lines, {n: 1.0 / len(entities) for n in entities}, plan, keep,
                allowed=allowed_for(node_type) if filtered else None)
                if entities else {})
        return backgrounds[key]

    def rank(node_id: str, chunk_id: str, limit: int) -> List[str]:
        if node_id not in graph:
            return []
        held_out = f"{CHUNK_PREFIX}{chunk_id}"
        masked = held_out in evid.get(node_id, ())
        hidden: List[Tuple[str, str, str]] = []
        if masked and strict:
            between_entities = [k for k in lines if k in ENTITY_KINDS
                                or k.startswith(PREDICATE_PREFIX)]
            for a, b in co_cited_pairs(evid[held_out]):
                for kind in between_entities:
                    if b in lines[kind].get(a, ()):
                        lines[kind][a].discard(b)
                        lines[kind][b].discard(a)
                        hidden.append((kind, a, b))
        if masked:
            evid[node_id].discard(held_out)
            evid[held_out].discard(node_id)
        node_type = types[node_id]
        allowed = None
        if filtered:
            allowed = allowed_for(node_type)
            # 가린 링크는 자기 문단을 보증하지 못한다 — 같은 클래스의 다른 개체가
            # 그 문단을 인용할 때만 남긴다.
            if masked and cited_by[node_type].get(held_out, 0) <= 1:
                allowed.discard(held_out)
        try:
            mass = run_plan(lines, {node_id: 1.0}, plan, keep, allowed=allowed)
        finally:
            if masked:                      # 다음 링크는 온전한 선에서 잰다
                evid[node_id].add(held_out)
                evid[held_out].add(node_id)
            for kind, a, b in hidden:
                lines[kind][a].add(b)
                lines[kind][b].add(a)
        scored = lift({k: v for k, v in mass.items()
                       if k.startswith(CHUNK_PREFIX) and v > 0.0},
                      background_for(node_type))
        ranked = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))
        return [key[len(CHUNK_PREFIX):] for key, _ in ranked[:limit]]

    return rank
