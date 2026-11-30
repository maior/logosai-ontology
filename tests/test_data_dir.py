"""데이터 위치 지정 — 프레임워크를 쓰는 쪽이 자기 폴더에 데이터를 두게 한다.

지금까지는 쓰는 쪽(FORGE)이 이 저장소의 모듈 상수 이름을 알고 직접 돌렸다. 상수가 하나
늘면 그쪽은 모른 채 실 data/ 에 쓰게 된다. 목록을 여기(프레임워크)에 두고 시험으로 지킨다.
"""
import importlib
from pathlib import Path

import pytest

from ontology.core import data_dir as DD
from ontology.tests.test_data_isolation import ISOLATED


def test_list_matches_the_isolation_scan():
    """목록이 소스 스캔(test_data_isolation)과 어긋나면 지정이 조용히 샌다."""
    mine = {(m.replace("ontology.", "").replace(".", "/") + ".py", c) for m, c, _ in DD.DATA_PATH_CONSTANTS}
    assert mine == set(ISOLATED)


def test_configure_points_every_constant_at_the_root(tmp_path):
    saved = [(importlib.import_module(m), c) for m, c, _ in DD.DATA_PATH_CONSTANTS]
    before = [getattr(mod, c) for mod, c in saved]
    from ontology.engines import knowledge_graph_clean as kg
    loaded = dict(kg._kg_instances)                               # 앞선 시험이 올려 둔 그래프가 있으면 거절된다(그게 맞다)
    kg._kg_instances.clear()
    try:
        done = DD.configure(tmp_path / "store")
        assert len(done) == len(DD.DATA_PATH_CONSTANTS)
        for m, c, sub in DD.DATA_PATH_CONSTANTS:
            want = (tmp_path / "store" / sub) if sub else (tmp_path / "store")
            assert Path(getattr(importlib.import_module(m), c)) == want.resolve()
        assert DD.configured_root() == (tmp_path / "store").resolve()
        assert (tmp_path / "store").is_dir()
    finally:
        for (mod, c), old in zip(saved, before):
            setattr(mod, c, old)
        DD._configured = None
        kg._kg_instances.update(loaded)


def test_configure_refuses_to_move_a_live_graph(tmp_path):
    """이미 다른 곳의 그래프를 올린 프로세스에서 위치를 바꾸면, 그 그래프가 엉뚱한 곳에 저장된다."""
    from ontology.engines import knowledge_graph_clean as kg
    saved = dict(kg._kg_instances)
    kg._kg_instances["dd_probe"] = object()
    try:
        with pytest.raises(RuntimeError):
            DD.configure(tmp_path / "elsewhere")
        assert DD.configure(kg._DEFAULT_DATA_DIR)                 # 대조군: 같은 곳이면 된다
    finally:
        kg._kg_instances.clear()
        kg._kg_instances.update(saved)
        DD._configured = None
