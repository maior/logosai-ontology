"""제안의 규칙 — 무엇을 받고, 무엇을 승인할 수 있는가 (2026-12-24, LLM 0콜, 결정적).

인공지능이 낸 노드·관계는 여기를 지나 review_store 의 대기 목록에만 들어간다. 그래프는 사람이
승인할 때 service.decide_proposals 가 바꾼다. 받는 조건:
  · 인용이 저장된 문단에 글자 그대로 있다 (공백만 무시 — evidence_checker 와 같은 규칙)
  · 관계의 두 끝은 그래프에 있거나 함께 대기 중이다
  · 전에 거절된 것이 아니다 — 거절 사유를 돌려준다
인용이 있다는 것은 그 문장이 원문에 있다는 뜻일 뿐, 주장이 옳다는 뜻은 아니다. 그래서 사람이 본다.
"""
import hashlib
from typing import Any, Dict, List

from .evidence_checker import _quote_in_chunks
from .graph_health import normalize_name


def _text(item: Dict[str, Any], key: str) -> str:
    value = item.get(key)
    return value.strip() if isinstance(value, str) else ""


def _pid(*parts: str) -> str:
    return "p" + hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()[:10]


def _evidence(chunks, chunk_id: str, quote: str) -> str:
    """근거가 성립하지 않는 이유 ("" = 성립)."""
    stored = chunks.get(chunk_id) if chunk_id else None
    if stored is None:
        return "chunk_not_found"
    return "" if _quote_in_chunks(quote, [stored.text or ""]) else "quote_not_found"


def _has_edge(graph, a: str, predicate: str, b: str) -> bool:
    return any(e.get("predicate") == predicate for e in (graph.get_edge_data(a, b) or {}).values())


def submit(graph, chunks, reviews, nodes: List[Dict[str, Any]], relations: List[Dict[str, Any]],
           actor: str) -> Dict[str, Any]:
    accepted: List[Dict[str, Any]] = []
    refused: List[Dict[str, Any]] = []
    waiting = {p["id"]: p for p in reviews.pending_proposals()}
    rejected = {e["node_id"]: e for e in reviews.rejected()}
    similar: Dict[str, List[str]] = {}
    if nodes:
        for node_id in graph.nodes:
            similar.setdefault(normalize_name(node_id), []).append(node_id)

    def take(pid: str, label: str, record: Dict[str, Any], **extra) -> None:
        if pid not in waiting:
            waiting[pid] = record
            reviews.record("propose", pid, after=record, actor=actor, source=record["source"])
        accepted.append({"id": pid, "label": label, **extra})

    for raw in nodes:
        kind, name = _text(raw, "type"), _text(raw, "name")
        node_id = f"{kind}:{name}"
        chunk_id, quote = _text(raw, "chunk_id"), _text(raw, "quote")
        why, detail = "", ""
        if not kind or not name or ":" in kind:
            why, detail = "invalid", "type and name are required; type cannot contain ':'"
        elif node_id in graph:
            why, detail = "already_exists", node_id
        elif node_id in rejected:
            why, detail = "rejected_before", rejected[node_id].get("reason") or "no reason recorded"
        else:
            why = _evidence(chunks, chunk_id, quote)
        if why:
            refused.append({"label": node_id, "reason": why, "detail": detail})
            continue
        near = similar.get(normalize_name(node_id), [])
        take(_pid("node", node_id), node_id,
             {"kind": "node", "node_id": node_id, "type": kind, "name": name, "definition": _text(raw, "definition"),
              "chunk_id": chunk_id, "quote": quote, "source": chunks.get(chunk_id).source, "similar_to": near},
             **({"similar_to": near} if near else {}))

    proposed = {p["node_id"] for p in waiting.values() if p["kind"] == "node"}
    for raw in relations:
        a, p, b = _text(raw, "subject"), _text(raw, "predicate"), _text(raw, "object")
        chunk_id, quote = _text(raw, "chunk_id"), _text(raw, "quote")
        label = f"{a} -{p}-> {b}"
        why, detail = "", ""
        missing = [n for n in (a, b) if n not in graph and n not in proposed]
        old = reviews.relation_rejection(a, p, b)
        if not a or not p or not b or a == b:
            why, detail = "invalid", "subject, predicate and object are required and the two ends must differ"
        elif old:
            why, detail = "rejected_before", old.get("reason") or "no reason recorded"
        elif missing:
            why, detail = "node_not_found", f"propose these nodes first, as 'Type:Name': {', '.join(missing)}"
        elif _has_edge(graph, a, p, b):
            why, detail = "already_exists", label
        else:
            why = _evidence(chunks, chunk_id, quote)
        if why:
            refused.append({"label": label, "reason": why, "detail": detail})
            continue
        take(_pid("relation", a, p, b), label,
             {"kind": "relation", "subject": a, "predicate": p, "object": b,
              "chunk_id": chunk_id, "quote": quote, "source": chunks.get(chunk_id).source})
    return {"accepted": accepted, "refused": refused}


def cannot_approve(graph, chunks, item: Dict[str, Any]) -> str:
    """지금 승인할 수 없는 이유 ("" = 가능). 제안과 승인 사이에 글이 바뀌었을 수 있어 근거를 다시 본다."""
    why = _evidence(chunks, item["chunk_id"], item["quote"])
    if why:
        return why
    if item["kind"] == "relation":
        if item["subject"] not in graph or item["object"] not in graph:
            return "node_not_approved"
        if _has_edge(graph, item["subject"], item["predicate"], item["object"]):
            return "already_exists"
    return ""


def remember_rejection(graph, reviews, item: Dict[str, Any], actor: str, reason: str) -> None:
    """같은 제안이 다시 오지 않게 남긴다. 그 사이 다른 길로 그래프에 들어온 것은 제안만 걷는다 —
    있는 노드·관계에 거절 표시가 붙으면 기록과 그래프가 서로 다른 말을 한다."""
    if item["kind"] == "node":
        if item["node_id"] not in graph:
            reviews.reject(item["node_id"], reason=reason, actor=actor, before=item)
    elif not _has_edge(graph, item["subject"], item["predicate"], item["object"]):
        reviews.reject_relation(item["subject"], item["predicate"], item["object"],
                                chunk_id=item["chunk_id"], reason=reason, actor=actor)
