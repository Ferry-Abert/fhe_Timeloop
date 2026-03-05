# MapSpace 模块

## 模块职责
本模块是调度引擎的核心，负责定义数据在硬件时空中的流动规则。它将无限的调度可能，约束在一个可计算的离散数学空间中。

## 搜索的 5 个数学维度
任何一种映射方案，都可以通过以下 5 个维度被唯一形式化锁定：
1. **Factorization (切分)**: 如何将 $L \times L \times N$ 切块分配给各级存储容量。
2. **Permutation (顺序)**: 各级存储内的循环内外层顺序（决定数据留存与复用）。
3. **Spatial (并行展开)**: 在多个 Compute Clusters 上是按 $N$ 展开还是按 $L$ 展开。
4. **Bypass (数据旁路)**: 特殊张量（如 Hint 矩阵）是否直接穿透某级 Cache 以防污染。
5. **Compute Binding (异构绑定)**: 乘法绑定至 Mod-Mul，蝶形运算绑定至 NTT 单元。

## 核心文件规划
- `dimensions.py`: 定义上述 5 个维度的变量空间。
- `constraints.py`: 定义物理约束（如存储不能溢出，Bypass 强制规则），用于剪除不可行解。

## 形式化定义（MVP）
当前 MapSpace 显式实现五元组：

\[
\mathcal{M}=\langle F,P,S,B,C\rangle
\]

- `F` (Factorization): `f[d,l]`，并强制 `Π_l f[d,l] = N_d`。
- `P` (Permutation): 每层一个循环维度排列 `π_l`。
- `S` (Spatial): 每个 `(d,l)` 标记 `Temporal/Spatial_X/Spatial_Y`。
- `B` (Bypass): 每个 `(tensor, level)` 一个布尔驻留位 `b[t,l]`。
- `C` (Compute Binding): 原子操作绑定到异构单元类型。

## 为什么不会出现“反物理”解
`constraints.py` 在可行性检查里同时验证：
- 拓扑路径合法（必须沿 `HBM <-> NoC <-> Scratchpad <-> RF` 逐级走）。
- 输入/参数张量必须在最外层存储（HBM）有来源。
- 计算张量必须能在最内层存储（RF）被消费/产出。
- 每层单张量和总占用都不能超过容量。
- 空间并行度不能超过硬件实例数量。
- 计算绑定必须指向真实存在的异构单元。

## 最小示例
```python
from hardware import default_f1_architecture, default_f1_topology
from mapspace import build_seed_mapping_point, validate_mapping_point
from workload import KeySwitchConfig, build_keyswitch_operator

workload = build_keyswitch_operator(KeySwitchConfig(L=16, N=16384))
arch = default_f1_architecture()
topology = default_f1_topology()
mapping = build_seed_mapping_point(workload, arch)

report = validate_mapping_point(mapping, workload, arch, topology)
print(report.is_valid, report.summary())
```
