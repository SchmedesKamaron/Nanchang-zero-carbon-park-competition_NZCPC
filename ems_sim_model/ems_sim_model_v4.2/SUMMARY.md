# ems_sim_model_v4.2 — 优化变更摘要

> 基线：v4.1（审查意见 P0/P1/P2 修复版）。
> 本次优化聚焦三件事：**收益结算不虚高、实验可复现、错误配置不留残余**。
> 所有结论以实际运行与回归测试为准。

## 一、需求响应补贴按实际响应量结算

- 削峰：由 `p_curtail`（实际削减负荷）× `SUBSIDY_CUT` 结算，不再用峰段电池放电量近似。
- 填谷：`step()` 新增逐时 `grid_charge`，只统计从电网购入的充电电量，
  光伏余电充电不再领取填谷补贴。
- `daily_revenue_breakdown()` 与 `f_econ` 共用同一结算函数，保证“套利 + DR = 日净收益”。

效果（默认参数、3 次重启）：

| 场景 | v4.1 DR 补贴 | v4.2 DR 补贴 | v4.1 F | v4.2 F |
| ---- | ---- | ---- | ---- | ---- |
| 需求响应 | 37852 元/日 | 23790 元/日 | 0.400 | 0.315 |

其余三场景 DR 补贴为 0，关键指标不变。

## 二、随机种子贯穿场景与优化

- v4.1 的 `run_scene()` 创建环境时未传 `seed`，`--seed` 只改变优化器随机性。
- v4.2 把 `--seed` 同时传给 `ParkEnvironment` 与 `IPSOOptimizer`；
  同一 seed 可稳定复现负荷/光伏曲线、基线与优化结果。

## 三、参数校验原子化

- 覆盖 `NaN`/`Inf`/非数值输入，补充电价非负、光伏容量、SOC∈[0,1]、循环次数、
  权重完备性与有限性等检查。
- 采用“快照 → 应用 → 校验 → 失败回滚”，`ConfigError` 抛出后全局配置不残留错误值。
- 明确区分场景权重：孤岛场景允许三个权重全为 0（目标函数改用缺供量）。

## 四、可选提前收敛

- `IPSOOptimizer(..., early_stop_patience=N)`：连续 N 轮全局最优无实质改进即停止。
- CLI `--patience N`、参数文件 `early_stop_patience`；默认 0（关闭），保持与 v4.1 结果一致。
- 返回 `iterations_run`，JSON 载荷记录实际迭代数。

## 五、报告与版本控制

- 孤岛场景目标不再误标为“归一化”，改为“孤岛目标 F(-缺供MWh)”。
- 根目录 `.gitignore` 补充 Python 缓存忽略，并显式反忽略 `ems_sim_model_v4.2`，
  避免该目录被既有 `*.[1-9]` 规则吞掉。

## 六、验证结果

1. `python -m pytest -q` → **44 passed**（原 32 项 + 新增 12 项）。
2. `python run_simulation.py --params demo_params.json` → 四场景均 **可行性验收：通过 ✓**；
   SOC 全程 20%~90%，停电场景电网购电为 0。
3. `python run_simulation.py --scene demand_response --seed 42 --particles 20 --iterations 40 --restarts 1 --out results.json`
   → JSON `version="v4.2"`，约束检查全部通过。
4. 回归覆盖：DR 结算口径、电网/光伏充电分账、seed 可复现、8 组非法参数回滚、提前收敛不破坏可行性。
