# Triton 实验可视化规范

## 目标

把 Triton 内核实验里的作图、指标口径和数据落盘方式统一下来，后续阶段一写对实验、初版性能实验、优化实验都按同一套图表语义输出，避免每次临时拼接脚本。

## 图表类型

后续固定保留两类图。

### 1. 指定轮次指标对比图

用途：
- 查看某个 `task` 在某个 `round`、某个 `candidate` 上的当前指标
- 与 baseline 做显式对比

要求：
- 允许按 `task_name + round + candidate_id` 选择
- 不同指标使用不同颜色
- baseline 必须显式出现
  - 可以是并列柱状图
  - 或统一基准线
- 当前阶段优先使用单位一致或可归一化后的指标

当前统一口径：
- `speedup_vs_reference`
- `p50_ratio_vs_reference`
- `p90_ratio_vs_reference`
- `bandwidth_gain_vs_reference`

图形表现：
- 当前 candidate 用彩色柱
- baseline 用 `y=1.0` 的水平虚线

输出文件名规范：
- `selected_round_metric_ratios.svg`

### 2. 按轮次进化图

用途：
- 观察内核指标是否随轮次改进
- 对齐 AVO 风格“随进化轮次变化”的展示方式

要求：
- 横轴固定为 `round`
- 纵轴固定为单个指标
- baseline 用水平虚线显示
- 后续如果存在同一轮多个 candidate，可以先取该轮主 candidate 或 best candidate；第一阶段允许先用固定执行流里的当前候选

当前阶段至少保留两张：
- `latency_evolution.svg`
- `speedup_evolution.svg`

后续可扩展：
- `effective_bandwidth_evolution.svg`
- `peak_memory_evolution.svg`

## 数据 schema

为了支持上述图表，每个 candidate/round 至少要稳定落下这些字段：

- `task_name`
- `round`
- `candidate_id`
- `parent_candidate_id`
- `status`
- `latency`
- `baseline_latency`
- `speedup`
- `p50_latency`
- `p90_latency`
- `effective_bandwidth_gbps`
- `baseline_effective_bandwidth_gbps`
- `bandwidth_gain_vs_reference`
- `peak_memory_allocated_mb`

## Baseline 规范

### 单轮对比图

- 使用 ratio 归一化后，baseline 固定为 `1.0`
- 用水平虚线表示

### 轮次进化图

- `latency` 图使用 `baseline_latency` 水平虚线
- `speedup` 图使用 `1.0` 水平虚线

## 当前接入策略

第一阶段先在下面两类脚本里复用统一绘图模块：

- `scripts/triton_generation_stage1_experiment.py`
- `scripts/triton_initial_kernel_performance_experiment.py`

当前这一步先把：
- 通用 SVG 绘图函数
- 单轮指标对比图
- 轮次进化图

接进 `triton_initial_kernel_performance_experiment.py`。

后续再把阶段一“写对实验”的图也逐步切到同一套工具层。

## 文件布局

通用绘图工具：
- `scripts/triton_experiment_plot_utils.py`

每个任务自己的图：
- `<experiment_output>/<task_name>/figures/selected_round_metric_ratios.svg`
- `<experiment_output>/<task_name>/figures/latency_evolution.svg`
- `<experiment_output>/<task_name>/figures/speedup_evolution.svg`

实验级总图：
- `<experiment_output>/figures/*.svg`

## 当前限制

- 当前 baseline 主要覆盖 `latency` 和 `effective_bandwidth`
- `p50/p90` 的 baseline 采用 `baseline_latency` 近似归一化
- 当前轮次进化图默认使用 `history` 中带 benchmark/performance 的候选点
- 还没有把多 candidate 同轮聚合单独抽成公共策略

这些限制不会阻塞当前实验展示，但后续优化阶段需要进一步规范。
