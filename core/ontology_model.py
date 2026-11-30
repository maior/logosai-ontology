"""클래스 · 액션 · 함수 — 온톨로지 원시 타입의 순수 규칙 (커널, 표준 라이브러리만).

팔란티어 대조(docs/palantir-ontology-comparison.html)가 짚은 결손을 메운다.
  · 클래스(Object Type): 부모 하나 + 프로퍼티 스키마(상속). 값은 타입·필수·허용값·ref 로 검사
  · 액션(Action Type): '한 번에 할 수 있는 변경 묶음의 스키마'. 파라미터를 선언하고, 건드릴 수 있는
    클래스(affects)를 좁힌다. 묶음은 적용 전에 **전부** 검사한다 — 반쯤 적용된 변경을 남기지 않기 위해
  · 함수(Function): 입력 클래스 → 출력 프로퍼티. 로직은 앱에 있고, 온톨로지는 선언과 결과(출처 포함)를 갖는다

열린 세계: 선언되지 않은 프로퍼티는 거부하지 않는다. 선언된 것만 검사한다.
이 모듈은 그래프를 모른다 — 스냅샷 콜백(node, has_edge)만 받는다.
"""
from datetime import datetime
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

PROP_TYPES = ("string", "integer", "number", "boolean", "datetime", "list", "object", "ref")
EDIT_OPS = ("create", "upsert", "update", "link", "unlink", "derive")

Types = Dict[str, Dict[str, Any]]           # name → {"parent": str, "properties": {name: spec}}
NodeType = Callable[[str], Optional[str]]


# ── 클래스 ─────────────────────────────────────────────────────────────
def ancestors(types: Types, t: str) -> List[str]:
    out, seen, cur = [], {t}, (types.get(t) or {}).get("parent") or ""
    while cur and cur not in seen:
        out.append(cur)
        seen.add(cur)
        cur = (types.get(cur) or {}).get("parent") or ""
    return out


def is_subclass(types: Types, t: Optional[str], base: str) -> bool:
    return bool(t) and (t == base or base in ancestors(types, t))


def _spec_errors(name: str, spec: Dict[str, Any], types: Types) -> List[str]:
    if not isinstance(spec, dict) or spec.get("type") not in PROP_TYPES:
        return [f"프로퍼티 {name}: 타입은 {', '.join(PROP_TYPES)} 중 하나"]
    if spec["type"] == "ref" and not spec.get("ref"):
        return [f"프로퍼티 {name}: ref 타입은 가리킬 클래스(ref)가 필요하다"]
    if spec["type"] == "ref" and spec["ref"] not in types:
        return [f"프로퍼티 {name}: ref 클래스 {spec['ref']} 가 선언되지 않았다"]
    if "enum" in spec and not isinstance(spec["enum"], list):
        return [f"프로퍼티 {name}: enum 은 목록이어야 한다"]
    return []


def validate_class_decl(types: Types, name: str, parent: str, properties: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    if parent:
        if parent not in types:
            errs.append(f"부모 클래스 {parent} 가 선언되지 않았다")
        elif parent == name or name in [parent] + ancestors(types, parent):
            errs.append(f"순환: {name} → {parent} → … → {name}")
    for pname, spec in (properties or {}).items():
        errs += _spec_errors(pname, spec, {**types, name: {}})
    return errs


def effective_properties(types: Types, t: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for cls in reversed([t] + ancestors(types, t)):           # 조상 먼저, 자식이 덮는다
        out.update((types.get(cls) or {}).get("properties") or {})
    return out


def check_value(name: str, spec: Dict[str, Any], v: Any, types: Types, node_type: NodeType) -> Optional[str]:
    t = spec.get("type")
    ok = {
        "string": lambda: isinstance(v, str),
        "integer": lambda: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda: isinstance(v, bool),
        "list": lambda: isinstance(v, list),
        "object": lambda: isinstance(v, dict),
        "datetime": lambda: isinstance(v, str) and _is_iso(v),
        "ref": lambda: isinstance(v, str),
    }.get(t, lambda: True)()
    if not ok:
        return f"{name}: {t} 이어야 한다 (받은 값 {v!r})"
    if spec.get("enum") is not None and v not in spec["enum"]:
        return f"{name}: 허용값 {spec['enum']} 밖의 값 {v!r}"
    if t == "ref":
        target = node_type(v)
        if target is None:
            return f"{name}: 없는 노드 {v}"
        if not is_subclass(types, target, spec["ref"]):
            return f"{name}: {spec['ref']} 를 가리켜야 한다 ({v} 는 {target})"
    return None


def _is_iso(v: str) -> bool:
    try:
        datetime.fromisoformat(v)
        return True
    except ValueError:
        return False


def validate_attrs(types: Types, t: str, attrs: Dict[str, Any], *, partial: bool = False,
                   node_type: NodeType = lambda _: None) -> List[str]:
    props = effective_properties(types, t)
    errs = []
    for name, spec in props.items():
        if name in attrs:
            if attrs[name] is None:
                if spec.get("required"):
                    errs.append(f"{name}: 필수 프로퍼티는 지울 수 없다")
                continue
            e = check_value(name, spec, attrs[name], types, node_type)
            if e:
                errs.append(e)
        elif spec.get("required") and not partial:
            errs.append(f"{name}: 필수 프로퍼티가 없다 ({t})")
    return errs


# ── 액션 ──────────────────────────────────────────────────────────────
def validate_params(action: Dict[str, Any], params: Dict[str, Any], *, types: Types = None,
                    node_type: NodeType = lambda _: None) -> List[str]:
    declared = action.get("params") or {}
    types = types or {}
    errs = [f"선언되지 않은 파라미터 {k}" for k in params if k not in declared]
    for name, spec in declared.items():
        if name not in params or params[name] is None:
            if spec.get("required"):
                errs.append(f"{name}: 필수 파라미터가 없다")
            continue
        e = check_value(name, spec, params[name], types, node_type)
        if e:
            errs.append(e)
    return errs


def check_edits(edits: Iterable[Dict[str, Any]], *, action: Dict[str, Any], types: Types,
                predicates: Dict[str, Dict[str, Any]], functions: Dict[str, Dict[str, Any]],
                snapshot) -> Tuple[List[str], List[str]]:
    """묶음 전체를 적용 전에 검사한다 → (오류 목록, 속성이 바뀌는 노드 id 목록).

    snapshot: .node(id) → attrs dict | None, .has_edge(s, p, t) → bool
    묶음 안에서 앞서 만든 노드는 뒤 편집에서 존재로 본다.
    """
    created: Dict[str, str] = {}
    errs: List[str] = []
    touched: List[str] = []
    affects = action.get("affects") or []

    def type_of(nid: str) -> Optional[str]:
        if nid in created:
            return created[nid]
        n = snapshot.node(nid)
        return (n or {}).get("type") if n is not None else None

    def allowed(t: Optional[str]) -> bool:
        return not affects or any(is_subclass(types, t, a) for a in affects)

    def touch(nid):
        if nid not in touched:
            touched.append(nid)

    for i, e in enumerate(edits):
        tag = f"#{i} {e.get('op')}"
        op = e.get("op")
        if op not in EDIT_OPS:
            errs.append(f"{tag}: 알 수 없는 편집 {op!r} (허용: {', '.join(EDIT_OPS)})")
            continue
        if op in ("create", "upsert"):
            t, name = e.get("type") or "", (e.get("name") or "").strip()
            nid = f"{t}:{name}"
            if t not in types:
                errs.append(f"{tag}: 선언되지 않은 클래스 {t}")
                continue
            if not name:
                errs.append(f"{tag}: 이름이 비어 있다")
                continue
            if not allowed(t):
                errs.append(f"{tag}: {t} 는 이 액션의 affects {affects} 밖이다")
                continue
            exists = type_of(nid) is not None
            if op == "create" and exists:
                errs.append(f"{tag}: {nid} 는 이미 있다")
                continue
            for msg in validate_attrs(types, t, e.get("attrs") or {}, partial=exists, node_type=type_of):
                errs.append(f"{tag} {nid}: {msg}")
            created.setdefault(nid, t)
            touch(nid)
        elif op == "update":
            nid = e.get("node_id", "")
            t = type_of(nid)
            if t is None:
                errs.append(f"{tag}: 없는 노드 {nid}")
                continue
            if not allowed(t):
                errs.append(f"{tag}: {t} 는 이 액션의 affects {affects} 밖이다")
                continue
            for msg in validate_attrs(types, t, e.get("set") or {}, partial=True, node_type=type_of):
                errs.append(f"{tag} {nid}: {msg}")
            touch(nid)
        elif op in ("link", "unlink"):
            s, p, tgt = e.get("source", ""), e.get("predicate", ""), e.get("target", "")
            if op == "unlink":
                continue                                  # 없는 관계를 끊는 것은 무해하다
            decl = predicates.get(p)
            if decl is None:
                errs.append(f"{tag}: 선언되지 않은 술어 {p}")
                continue
            st, tt = type_of(s), type_of(tgt)
            if st is None or tt is None:
                errs.append(f"{tag}: 없는 노드 {s if st is None else tgt}")
                continue
            if not allowed(st):
                errs.append(f"{tag}: {st} 는 이 액션의 affects {affects} 밖이다")
            if decl.get("domain") and not is_subclass(types, st, decl["domain"]):
                errs.append(f"{tag}: {p} 의 domain 은 {decl['domain']} 인데 {s} 는 {st}")
            if decl.get("range") and not is_subclass(types, tt, decl["range"]):
                errs.append(f"{tag}: {p} 의 range 는 {decl['range']} 인데 {tgt} 는 {tt}")
        elif op == "derive":
            nid, fname = e.get("node_id", ""), e.get("function", "")
            fn = functions.get(fname)
            t = type_of(nid)
            if fn is None:
                errs.append(f"{tag}: 선언되지 않은 함수 {fname}")
                continue
            if t is None:
                errs.append(f"{tag}: 없는 노드 {nid}")
                continue
            if fn.get("input_type") and not is_subclass(types, t, fn["input_type"]):
                errs.append(f"{tag}: 함수 {fname} 의 입력은 {fn['input_type']} 인데 {nid} 는 {t}")
                continue
            out = fn.get("output") or {}
            msg = check_value(out.get("property", "?"), out, e.get("value"), types, type_of)
            if msg:
                errs.append(f"{tag} {nid}: {msg}")
            touch(nid)
    return errs, touched
