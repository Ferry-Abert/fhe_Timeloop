# Search 模块

## 模块职责
`Search` 负责在离散映射空间 `M=<F,P,S,B,C>` 中搜索最优映射点。
它调用 `Engine` 对候选点打分（默认目标：最小总能耗）。

## 已实现策略
- `random_search`：随机采样 + 可行性剪枝。
- `evolutionary_search`：精英保留 + 锦标赛选择 + 交叉 + 变异。

## 核心接口
```python
from engine import AnalyticalEvaluator
from hardware import default_f1_architecture, default_f1_topology
from search import MapperSearch, SearchConfig
from workload import KeySwitchConfig, build_keyswitch_operator

workload = build_keyswitch_operator(KeySwitchConfig(L=16, N=16384))
arch = default_f1_architecture()
topology = default_f1_topology()

searcher = MapperSearch(
    evaluator=AnalyticalEvaluator(),
    config=SearchConfig(random_seed=42, objective="energy"),
)

rnd = searcher.random_search(workload, arch, topology, num_samples=200)
evo = searcher.evolutionary_search(
    workload, arch, topology,
    population_size=48, generations=40, elite_count=8
)
print(rnd.best.score if rnd.best else None)
print(evo.best.score if evo.best else None)
```

## 目标函数
- `energy`: `score = E_total + 1e-6 * T_total`
- `cycles`: `score = T_total + 1e-9 * E_total`
- `edp`: `score = E_total * T_total`
