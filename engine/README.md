# Engine 模块

## 模块职责
`Engine` 是分析核算器，输入：
- `Workload`（算子张量与操作计数）
- `MapSpace` 映射点 `M=<F,P,S,B,C>`
- `Hardware` 元数据
- `Topology` 物理连通图

输出：
- 访存访问次数与流量
- 能耗分解（Storage / Network / Compute）
- 延迟分解（Compute / Memory / Network）
- 系统瓶颈（Roofline 风格）

## 形式化核算项（MVP）
1. `A_read(t,l), A_write(t,l)`：张量-层级访问次数（含 bypass 生效）。
2. `E_total = E_storage + E_compute + E_network`。
3. `T_total = max(T_compute, max_l(T_mem,l), T_network)`。
4. 空间/容量可行性由 `mapspace.constraints` 先行裁剪。

## 核心接口
```python
from engine import AnalyticalEvaluator
from hardware import default_f1_architecture, default_f1_topology
from mapspace import build_seed_mapping_point
from workload import KeySwitchConfig, build_keyswitch_operator

workload = build_keyswitch_operator(KeySwitchConfig(L=16, N=16384))
arch = default_f1_architecture()
topology = default_f1_topology()
mapping = build_seed_mapping_point(workload, arch)

evaluator = AnalyticalEvaluator()
result = evaluator.evaluate(workload, mapping, arch, topology)
print(result.to_dict())
```
