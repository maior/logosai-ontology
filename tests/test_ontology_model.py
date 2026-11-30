"""클래스 · 액션 · 함수 — 온톨로지 원시 타입의 순수 규칙 (2026-10-17, LogosWorks P3-0).

팔란티어 대조(docs/palantir-ontology-comparison.html)가 짚은 결손: 타입은 이름·설명뿐이고,
'한 번에 할 수 있는 변경 묶음의 스키마'(Action Type)와 '온톨로지에 결합된 로직'(Function)이 없었다.

계약:
  · 클래스는 부모 하나를 갖는다. 부모는 선언된 클래스여야 하고 순환은 거부한다
  · 프로퍼티 스키마는 상속된다. 자식이 같은 이름을 다시 선언하면 자식 것이 이긴다
  · 값 검사: 타입·필수·허용값(enum)·ref(가리키는 노드의 클래스, 하위 클래스 허용)
  · 선언되지 않은 프로퍼티는 거부하지 않는다 (열린 세계) — 선언된 것만 검사한다
  · 액션 묶음은 적용 전에 전부 검사한다. 묶음 안에서 앞서 만든 노드는 뒤 편집에서 존재로 본다
  · 관계는 선언된 술어만, domain/range 는 하위 클래스를 허용한다
  · 액션은 선언한 affects 클래스(와 그 하위)만 건드린다
  · derive 는 선언된 함수만, 입력 클래스·출력 타입이 맞아야 한다
"""

from ontology.core import ontology_model as om

TYPES = {
    "Entity": {"parent": "", "properties": {"title": {"type": "string", "required": True}}},
    "Project": {"parent": "Entity", "properties": {
        "status": {"type": "string", "enum": ["active", "closed"], "required": True},
        "budget_usd": {"type": "number"}}},
    "Meeting": {"parent": "Entity", "properties": {"round": {"type": "integer"}}},
    "Debate": {"parent": "Meeting", "properties": {"max_rounds": {"type": "integer", "required": True}}},
    "Role": {"parent": "", "properties": {}},
    "WorkOrder": {"parent": "Entity", "properties": {
        "assignee": {"type": "ref", "ref": "Role"}, "tags": {"type": "list"}}},
}
PREDS = {"inProject": {"domain": "Entity", "range": "Project"},
         "attendedBy": {"domain": "Meeting", "range": "Role"}}


def test_ancestors_and_subclass():
    assert om.ancestors(TYPES, "Debate") == ["Meeting", "Entity"]
    assert om.is_subclass(TYPES, "Debate", "Entity") and om.is_subclass(TYPES, "Debate", "Debate")
    assert not om.is_subclass(TYPES, "Role", "Entity")


def test_class_declaration_rules():
    assert om.validate_class_decl(TYPES, "Review", "Meeting", {"x": {"type": "string"}}) == []
    assert "부모" in om.validate_class_decl(TYPES, "X", "Ghost", {})[0]
    assert "순환" in om.validate_class_decl(TYPES, "Entity", "Debate", {})[0]           # Entity→Debate→…→Entity
    assert "타입" in om.validate_class_decl(TYPES, "X", "", {"p": {"type": "money"}})[0]
    assert "ref" in om.validate_class_decl(TYPES, "X", "", {"p": {"type": "ref"}})[0]


def test_properties_are_inherited_and_child_overrides():
    props = om.effective_properties(TYPES, "Debate")
    assert set(props) == {"title", "round", "max_rounds"}
    types = {**TYPES, "Debate": {"parent": "Meeting", "properties": {"round": {"type": "integer", "required": True}}}}
    assert om.effective_properties(types, "Debate")["round"]["required"] is True


def node_type(nid):
    return {"Role:pm": "Role", "Project:P1": "Project"}.get(nid)


def test_attribute_validation_on_create_and_partial_update():
    ok = {"title": "t", "status": "active", "budget_usd": 50}
    assert om.validate_attrs(TYPES, "Project", ok, node_type=node_type) == []
    errs = om.validate_attrs(TYPES, "Project", {"status": "paused", "budget_usd": "많이"}, node_type=node_type)
    assert any("title" in e and "필수" in e for e in errs)
    assert any("status" in e and "paused" in e for e in errs)
    assert any("budget_usd" in e for e in errs)
    assert om.validate_attrs(TYPES, "Project", {"budget_usd": 3}, partial=True, node_type=node_type) == []
    assert om.validate_attrs(TYPES, "Project", {**ok, "extra": 1}, node_type=node_type) == []      # 열린 세계


def test_bool_is_not_a_number_and_ref_checks_the_class():
    assert om.validate_attrs(TYPES, "Project", {"budget_usd": True}, partial=True, node_type=node_type)
    wo = {"title": "w", "assignee": "Role:pm", "tags": ["a"]}
    assert om.validate_attrs(TYPES, "WorkOrder", wo, node_type=node_type) == []
    bad = om.validate_attrs(TYPES, "WorkOrder", {**wo, "assignee": "Project:P1"}, node_type=node_type)
    assert bad and "Role" in bad[0]


ACTION = {"name": "open_debate", "affects": ["Meeting", "Project"],
          "params": {"project": {"type": "ref", "ref": "Project", "required": True},
                     "title": {"type": "string", "required": True},
                     "rounds": {"type": "integer"}}}


def test_action_params():
    assert om.validate_params(ACTION, {"project": "Project:P1", "title": "결제"}, node_type=node_type) == []
    errs = om.validate_params(ACTION, {"title": 3, "rounds": "two", "ghost": 1}, node_type=node_type)
    assert any("project" in e for e in errs) and any("title" in e for e in errs)
    assert any("rounds" in e for e in errs) and any("ghost" in e for e in errs)      # 선언 안 된 파라미터는 거부


class Snapshot:
    def __init__(self):
        self.nodes = {"Project:P1": {"type": "Project", "title": "p", "status": "active"}, "Role:pm": {"type": "Role"}}
        self.edges = set()

    def node(self, nid):
        return self.nodes.get(nid)

    def has_edge(self, s, p, t):
        return (s, p, t) in self.edges


FUNCS = {"meeting_outcome": {"input_type": "Meeting", "output": {"property": "outcome", "type": "string"}}}


def check(edits, action=ACTION, snap=None):
    return om.check_edits(edits, action=action, types=TYPES, predicates=PREDS, functions=FUNCS,
                          snapshot=snap or Snapshot())


def test_bundle_sees_nodes_created_earlier_in_the_same_bundle():
    edits = [{"op": "create", "type": "Debate", "name": "MTG-1", "attrs": {"title": "결제", "max_rounds": 3}},
             {"op": "link", "source": "Debate:MTG-1", "predicate": "inProject", "target": "Project:P1"},
             {"op": "link", "source": "Debate:MTG-1", "predicate": "attendedBy", "target": "Role:pm"},
             {"op": "derive", "node_id": "Debate:MTG-1", "function": "meeting_outcome", "value": "진행 중"}]
    errs, touched = check(edits)
    assert errs == [] and touched == ["Debate:MTG-1"]


def test_bundle_errors_are_all_reported_with_their_index():
    edits = [{"op": "create", "type": "Debate", "name": "MTG-1", "attrs": {"title": "결제"}},          # max_rounds 필수
             {"op": "link", "source": "Debate:MTG-1", "predicate": "inProject", "target": "Role:pm"},  # range
             {"op": "link", "source": "Debate:MTG-1", "predicate": "ghostPred", "target": "Role:pm"},
             {"op": "update", "node_id": "Project:P9", "set": {"title": "x"}},
             {"op": "create", "type": "Project", "name": "P1", "attrs": {"title": "t", "status": "active"}},
             {"op": "derive", "node_id": "Project:P1", "function": "meeting_outcome", "value": "x"},
             {"op": "explode"}]
    errs, _ = check(edits)
    joined = "\n".join(errs)
    for i, word in ((0, "max_rounds"), (1, "range"), (2, "ghostPred"), (3, "P9"), (4, "이미"),
                    (5, "meeting_outcome"), (6, "explode")):
        assert f"#{i}" in joined and word in joined, (i, word, joined)


def test_action_cannot_touch_classes_outside_affects():
    errs, _ = check([{"op": "create", "type": "Role", "name": "qa", "attrs": {}}])
    assert errs and "affects" in errs[0]
    sub_ok, _ = check([{"op": "update", "node_id": "Project:P1", "set": {"status": "closed"}}])
    assert sub_ok == []


def test_upsert_link_and_unlink_are_idempotent_shapes():
    snap = Snapshot()
    snap.edges.add(("Project:P1", "inProject", "Project:P1"))
    errs, touched = check([{"op": "upsert", "type": "Project", "name": "P1", "attrs": {"status": "closed"}},
                           {"op": "unlink", "source": "Debate:none", "predicate": "attendedBy", "target": "Role:pm"}],
                          snap=snap)
    assert errs == [] and touched == ["Project:P1"]


def test_derive_output_type_is_checked():
    errs, _ = check([{"op": "create", "type": "Debate", "name": "M", "attrs": {"title": "t", "max_rounds": 2}},
                     {"op": "derive", "node_id": "Debate:M", "function": "meeting_outcome", "value": 3}])
    assert errs and "outcome" in errs[0]
