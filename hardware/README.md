# Hardware 模块

## 模块职责
本模块负责对 FHE 异构加速器进行物理建模。硬件不被视为单一的计算池，而是被建模为一棵具有严格层级和路由成本的**存储拓扑树（Storage Topology Tree）**。

## 建模层级设计
为了准确评估 FHE 数据流，硬件抽象必须包含以下层级：
1. **HBM (DRAM)**: 全局离片存储，高带宽、极高能耗。
2. **NoC (Network-on-Chip)**: 片上网络路由，决定分布式读取的惩罚成本。
3. **Scratchpad Banks**: 分布式的片上全局缓存，存在“垂直/水平”数据布局策略。
4. **RF (Register File)**: 绑定在异构计算单元（Mod-Mul, Mod-Add, NTT）上的私有极速缓存。

## 核心文件规划
- `architecture.py`: 定义存储层级的容量（Capacity）和单次访问能耗（Energy/Access）。
- `topology.py`: 定义硬件节点之间的物理连接图（DAG）。

## MVP 实现
当前实现包含：
- `default_f1_architecture()`：F1-like 默认硬件（`rf -> scratchpad -> noc -> hbm`）。
- 每簇异构计算单元规格：
  - `2 x Mod-Add`
  - `2 x Mod-Mul`
  - `1 x NTT`
  - `1 x AUT`
- 每个计算单元带私有寄存器预算（`register_bytes_per_unit`），并可聚合成 RF 容量约束。
- `default_f1_topology()`：双向物理数据路径图（支持读写交易，禁止非法跨层跳跃）。

## 默认元数据表（来自 `default_f1_architecture()`）
> 数据源：`hardware/architecture.py` 中的 `default_f1_architecture()`。

### 1) 全局元数据
| 字段 | 值 |
|---|---|
| `name` | `f1` |
| `mesh` | `4 x 4` |
| `cluster_count` | `16` |
| `description` | `Default CKKS-focused F1-like heterogeneous architecture` |

### 2) 层级元数据（`levels`）
| Level | `level_id` | `level_type` | `scope` | `capacity_bytes` | `bandwidth_bytes_per_cycle` | `energy_per_access_pj` |
|---|---:|---|---|---:|---:|---:|
| `rf` | 0 | `storage` | `per_cluster` | 40,960 | 1,024 | 0.2 |
| `scratchpad` | 1 | `storage` | `per_cluster` | 2,097,152 | 512 | 1.2 |
| `noc` | 2 | `interconnect` | `global` | 0 (not storage) | 256 | 2.0 |
| `hbm` | 3 | `storage` | `global` | 17,179,869,184 | 128 | 20.0 |

### 3) 计算单元元数据（每个 cluster）
| `unit_type` | `count` | `register_bytes_per_unit` | `throughput_ops_per_cycle` |
|---|---:|---:|---:|
| `mod_add` | 2 | 4,096 | 1.0 |
| `mod_mul` | 2 | 8,192 | 1.0 |
| `ntt` | 1 | 8,192 | 1.0 |
| `aut` | 1 | 4,096 | 1.0 |

### 4) RF 一致性检查
| 检查项 | 公式 | 当前值 |
|---|---|---|
| 每簇寄存器总和 | `Σ(count * register_bytes_per_unit)` | 40,960 bytes |
| RF 容量约束 | `rf.capacity_bytes >= 每簇寄存器总和` | `40,960 >= 40,960` (pass) |

## 核心接口
```python
from hardware import default_f1_architecture, default_f1_topology

arch = default_f1_architecture()
topology = default_f1_topology()

print(arch.cluster_count)                # 16
print(arch.instance_capacity_bytes("rf"))
print(topology.find_path("hbm", "rf", directed=False))
```
