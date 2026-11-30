"""학습 선택기 — 못 읽은 정책을 덮어쓰지 않고, 차원이 섞인 버퍼로 학습이 죽지 않는다.

2026-11-17 실측. 정책은 1152차원(bge-m3)으로 학습돼 저장됐는데, 선택기가 사는 프로세스(logos_api)는
ontology/.env 를 읽지 않아 896차원(ko-sroberta)으로 떴다. 그래서
  ① 기동마다 정책 로드가 실패해 무작위 정책으로 시작했고,
  ② 종료할 때 그 무작위 정책이 학습된 policy.pt 를 덮어썼고 (이후 로드는 '성공'한다),
  ③ 버퍼에 1152차원 361건과 896차원 81건이 섞여 학습 단계가 매번 죽었다 (경고 101회, 손실값 불변).
본 적 없는 질문에서 실제 선택과의 일치는 무작위 0~4% / 학습 후 77~80% 였다 — 학습이 아니라 적재가 문제였다.
"""
import json
from pathlib import Path

import torch

from ontology.ml.config import GNNConfig, RLConfig, SelectorConfig
from ontology.ml.experience_buffer import Experience

AGENTS = ["weather_agent", "calculator_agent", "internet_agent"]


def _selector(tmp_path, query_dim=16, auto_load=False):
    from ontology.ml.intelligent_selector import IntelligentAgentSelector
    cfg = SelectorConfig(
        gnn=GNNConfig(hidden_dim=32, output_dim=16, heads=2),
        rl=RLConfig(query_embedding_dim=query_dim, graph_embedding_dim=16, history_dim=16,
                    hidden_dim=32, max_agents=10, epochs_per_update=2),
        models_dir=str(tmp_path / "models"),
        min_buffer_size_for_training=4, training_batch_size=4,
        cold_start_buffer_size=10, enable_background_training=False,
    )
    sel = IntelligentAgentSelector(config=cfg, auto_load=auto_load, device="cpu")
    sel.rl_policy.register_agents(AGENTS)
    return sel


def _experience(dim, action=0):
    return Experience(state=torch.randn(dim), action=action, reward=1.0, next_state=torch.zeros(dim), done=True,
                      info={"agent_id": AGENTS[action], "query": "q", "log_prob": -1.0, "value": 0.0})


def _policy_bytes(tmp_path):
    return (Path(tmp_path) / "models" / "policy.pt").read_bytes()


# ── 못 읽은 정책은 덮어쓰지 않는다 ────────────────────────────────────────────

def test_a_policy_that_failed_to_load_is_not_overwritten(tmp_path):
    trained = _selector(tmp_path, query_dim=32)             # 다른 임베더로 학습·저장된 정책
    trained.save_models()
    before = _policy_bytes(tmp_path)

    other = _selector(tmp_path, query_dim=16, auto_load=True)   # 차원이 다른 프로세스가 연다
    assert other.policy_load_failed is True
    other.save_models()                                      # 종료 시 저장
    assert _policy_bytes(tmp_path) == before                 # 학습된 정책이 그대로 있다
    assert other.stats["save_skipped_unloaded_policy"] == 1


def test_a_policy_that_loaded_is_saved_as_before(tmp_path):
    first = _selector(tmp_path)
    first.save_models()
    again = _selector(tmp_path, auto_load=True)
    assert again.policy_load_failed is False
    with torch.no_grad():
        for p in again.rl_policy.actor.parameters():
            p.add_(1.0)
    before = _policy_bytes(tmp_path)
    again.save_models()
    assert _policy_bytes(tmp_path) != before                 # 대조군: 읽은 정책은 저장된다


def test_a_first_run_with_no_file_saves(tmp_path):
    sel = _selector(tmp_path, auto_load=True)                # 파일 없음 = 실패가 아니다
    assert sel.policy_load_failed is False
    sel.save_models()
    assert (Path(tmp_path) / "models" / "policy.pt").is_file()


def test_the_saved_config_says_which_embedder_and_dimension(tmp_path):
    sel = _selector(tmp_path)
    sel.save_models()
    saved = json.loads((Path(tmp_path) / "models" / "config.json").read_text())
    assert saved["state_dim"] == sel.config.rl.state_dim == 48
    assert saved["embedding_model"] == sel.config.embedding_model


# ── 차원이 섞인 버퍼 ──────────────────────────────────────────────────────────

def test_a_buffer_with_mixed_dimensions_does_not_kill_training(tmp_path):
    import asyncio
    sel = _selector(tmp_path)                                # state_dim 48
    for i in range(8):
        sel.experience_buffer.add(_experience(48, i % 3), 1.0)
    for i in range(8):
        sel.experience_buffer.add(_experience(80, i % 3), 1.0)   # 다른 임베더 시절의 경험
    result = asyncio.run(sel.train_step())
    assert result is not None and "total_loss" in result     # 죽지 않고 맞는 것으로 학습한다
    assert sel.stats["train_skipped_state_dim"] >= 1
    assert sel.stats["training_steps"] == 1


def test_a_buffer_of_only_foreign_dimensions_trains_nothing_and_says_so(tmp_path):
    import asyncio
    sel = _selector(tmp_path)
    for i in range(8):
        sel.experience_buffer.add(_experience(80, i % 3), 1.0)
    assert asyncio.run(sel.train_step()) is None
    assert sel.stats["training_steps"] == 0 and sel.stats["train_skipped_state_dim"] >= 1


def test_a_uniform_buffer_trains_and_skips_nothing(tmp_path):
    import asyncio
    sel = _selector(tmp_path)
    for i in range(8):
        sel.experience_buffer.add(_experience(48, i % 3), 1.0)
    assert asyncio.run(sel.train_step()) is not None
    assert sel.stats["train_skipped_state_dim"] == 0
