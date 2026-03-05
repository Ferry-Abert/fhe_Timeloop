# FHE-Timeloop: Analytical Modeling Framework for FHE Accelerators

## 项目简介
FHE-Timeloop 是一个针对全同态加密（FHE）异构硬件加速器的设计空间探索（DSE）与性能评估平台。
本项目旨在为 FHE 编译图（如 HEIR 降级后的 IR）和底层物理芯片之间，提供一个统一的、基于纯数学分析的能耗与延迟评估标准。

## 核心架构
本项目由以下五个核心模块组成：
1. **Workload**: 将 FHE 密码学计算（如 KeySwitch, NTT）抽象为标准的多维张量嵌套循环。
2. **Hardware**: 描述 FHE 异构芯片的物理拓扑（HBM -> NoC -> Scratchpad -> RF -> ALU）。
3. **MapSpace**: 定义数据映射与调度的 5 个核心数学维度。
4. **Engine**: 精算师核心，基于映射推导数据足迹（Footprint）和复用率（Reuse）。
5. **Search**: 启发式搜索算法，在庞大的 MapSpace 中寻找最优调度解。

## 🚀 研发进度路线图 (Roadmap)

### Phase 1: MVP (Minimum Viable Product) 验证 - [进行中]
- **支持主题**: 仅支持 CKKS (Cheon-Kim-Kim-Song) 方案。
- **支持算子**: 仅支持核心重型算子 **KeySwitch**。
- **目标**: 跑通 KeySwitch 算子在极简异构存储树上的 DRAM 读写次数评估闭环。

### Phase 2: 算子扩展与异构建模 - [TODO]
- 引入非规则算子 NTT 的访存建模。
- 完善 Scratchpad Banks 与 NoC 的网络拓扑惩罚机制。

### Phase 3: 软硬协同搜索 - [TODO]
- 对接 HEIR 编译器的前端输出。
- 实现完整的 MapSpace 自动探索闭环。
