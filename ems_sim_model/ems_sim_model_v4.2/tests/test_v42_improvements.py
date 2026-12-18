# -*- coding: utf-8 -*-
"""v4.2 新增回归测试：DR 结算口径、seed 可复现、参数原子校验、提前收敛。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import run_simulation as RS
from ems_sim import config as C
from ems_sim import environment as ENV
from ems_sim import optimizer as OPT


def make_env(scene="economic", seed=1):
    return ENV.ParkEnvironment(scene=scene, seed=seed)


def test_dr_subsidy_uses_actual_response_not_throughput():
    """削峰按实际削减负荷、填谷按实际电网侧充电结算。"""
    env = make_env("demand_response", 42)
    st = env.state()
    p = np.zeros(env.H)
    for h in C.VALLEY_HOURS[:4]:
        p[h] = -C.STORAGE_POWER_MW * 0.9
    for h in C.PEAK_HOURS[:3]:
        p[h] = C.STORAGE_POWER_MW * 0.7
    r = env.step(p, 0.3, st["pv"], st["load"], st["price"],
                 st["dr_cut"], st["dr_fill"])
    d = r["detail"]

    expected_cut = sum(C.SUBSIDY_CUT * d["curtail"][h] * C.DT_HOURS * 1000.0
                       for h in d["dr_cut"])
    expected_fill = sum(C.SUBSIDY_FILL * d["grid_charge"][h] * C.DT_HOURS * 1000.0
                        for h in d["dr_fill"])
    assert r["dr_revenue"] == pytest.approx(expected_cut + expected_fill, abs=1e-6)
    # 旧口径按电池吞吐量估算，会显著高估；v4.2 必须与之不同
    old = (sum(C.SUBSIDY_CUT * d["batt_out_hr"][h] * 1000.0 for h in d["dr_cut"])
           + sum(C.SUBSIDY_FILL * d["batt_in_hr"][h] * 1000.0 for h in d["dr_fill"]))
    assert r["dr_revenue"] < old
    assert env.daily_revenue_breakdown(r)["arbitrage"] + r["dr_revenue"] \
        == pytest.approx(r["f_econ"], abs=1e-6)


def test_grid_charge_separates_pv_and_grid_energy():
    """光伏余电充电不计入电网购电/填谷补贴。"""
    env = make_env("economic", 3)
    pv = np.zeros(env.H); pv[0] = 2.0
    load = np.zeros(env.H); load[0] = 1.0
    price = np.full(env.H, 1.0)
    p = np.zeros(env.H); p[0] = -3.0        # 请求充 3MW：1MW 用余光，2MW 从电网
    r = env.step(p, 0.3, pv, load, price, [], [])
    d = r["detail"]
    assert d["grid_charge"][0] == pytest.approx(2.0, abs=1e-9)
    assert d["p_grid"][0] == pytest.approx(2.0, abs=1e-9)
    assert d["pv_discard"][0] == pytest.approx(0.0, abs=1e-9)


def test_seed_controls_scenario_curves():
    """--seed 必须同时控制场景随机曲线，而不只是优化器随机种子。"""
    a = RS.run_scene("economic", {"restarts": 1}, seed=7,
                     n_particles=6, n_iter=5)
    b = RS.run_scene("economic", {"restarts": 1}, seed=99,
                     n_particles=6, n_iter=5)
    assert not np.allclose(a["state_used"]["load"], b["state_used"]["load"])
    expected = ENV.ParkEnvironment(scene="economic", seed=99).state()
    assert np.allclose(b["state_used"]["load"], expected["load"])


@pytest.mark.parametrize("bad", [
    {"storage_cap_mwh": float("nan")},
    {"storage_power_mw": float("inf")},
    {"storage_cap_mwh": "abc"},
    {"price_peak": -1.0},
    {"soc_min": 0.95, "soc_max": 0.5},
    {"work_days": -3},
    {"scenes": ["unknown_scene"]},
    {"w_econ": {"alpha": float("nan")}},
])
def test_invalid_params_rejected_with_full_rollback(bad):
    """非法参数显式报错，且 config 完整回滚，不留半生效状态。"""
    snap = RS._snapshot_config()
    try:
        with pytest.raises(RS.ConfigError):
            RS.apply_params(bad)
        after = RS._snapshot_config()
        assert after["WORK_DAYS"] == snap["WORK_DAYS"]
        assert after["SCENES"] == snap["SCENES"]
        for name, v in snap["scalars"].items():
            assert after["scalars"][name] == v, name
        assert after["PRICE"] == snap["PRICE"]
        assert after["WEIGHTS"] == snap["WEIGHTS"]
    finally:
        RS._restore_config(snap)


def test_early_stop_shortens_search_without_breaking_feasibility():
    """开启提前收敛后迭代数下降，且最终策略仍通过可行性验收。"""
    env = make_env("economic", 11)
    opt = OPT.IPSOOptimizer(env, n_particles=10, n_iter=60, seed=11,
                            early_stop_patience=5)
    out = opt.optimize()
    assert out["iterations_run"] < 60
    assert out["valid"] is True, out["issues"]
    assert len(out["history"]) == out["iterations_run"]
