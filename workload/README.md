# Workload 模块

## 模块职责
本模块负责定义 FHE 计算任务。它将高级的密码学计算图节点，降级并解析为底层硬件可理解的**张量计算闭包（Tensor Computation Closures）**。

## 当前支持与抽象逻辑
当前重点支持 CKKS 主题下的 `KeySwitch` 算子。
在底层物理视角下，`KeySwitch` 表现为一个 3D 嵌套循环：
- 外层循环 $i$: 模数分解维度 ($L$)
- 中层循环 $j$: 目标模数维度 ($L$)
- 内层循环 $k$: 多项式系数维度 ($N$)

## 核心文件规划
- `parser.py`: (预留) 用于未来解析外部 YAML 或 MLIR 输入。
- `fhe_operator.py`: 定义各种基础算子的维度特征（$L$, $N$, 以及数据张量的 Shape）。

## MVP: 仅支持 CKKS-KeySwitch
当前 `workload` 模块实现了：
- 统一算子抽象：循环维度、张量、访问模式、算子统计。
- `KeySwitch` workload 构建器：输入 `L` 和 `N`，生成规范化 `i-j-k` 三层循环模型。
- 解析入口：从 `dict` 或 `json/yaml` 文件读取 workload 规格（仅 `operator=keyswitch`）。

### Python 直接构建
```python
from workload import KeySwitchConfig, build_keyswitch_operator

op = build_keyswitch_operator(KeySwitchConfig(L=16, N=16384))
print(op.to_dict())
```

### 通过 parser 构建
```python
from workload import parse_workload_spec

program = parse_workload_spec(
    {
        "scheme": "ckks",
        "operator": "keyswitch",
        "params": {"L": 16, "N": 16384, "word_bytes": 4},
    }
)
print(program.to_dict())
```

### 规格格式（闭包形式）
虽然 MVP 只支持 `keyswitch`，但 parser 已支持算子序列形式，便于后续扩展：
```json
{
  "scheme": "ckks",
  "operators": [
    {"operator": "keyswitch", "params": {"L": 16, "N": 16384}}
  ]
}
```
