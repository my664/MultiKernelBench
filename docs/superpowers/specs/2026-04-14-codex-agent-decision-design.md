# Codex Agent 决策下放小设计

## 背景

当前 `MultiKernelBench` 已经完成了 `Codex-first` 的真实接入：

- 默认无 `--model` 路线会直接调用本机 `codex exec`
- `generate_candidate` 与 `plan_retrieval` 已经可以由 Codex 执行
- `bench` 继续负责编译、正确性、性能与 artifact

但主循环中的很多关键判断仍然是程序硬编码：

- `critic.py` 负责失败归因和下一步建议
- `planner.py` 负责决定 `repair / rewrite / stop / rollback`
- `repair_policy.py` 负责把 repair 细化成 operator 和资源需求

这会带来两个问题：

1. 决策上限被规则表限制，难以像 AVO 那样持续演化
2. `Codex` 目前更像强生成器，而不是主脑

因此下一阶段的目标是：

`把 critic / planner / repair_policy 逐步从“硬编码决策器”降级成“结构化 fallback 与动作边界层”，让 Codex 成为真正的决策主体。`

## 总体原则

### 1. 不是一次性全放权

不建议直接删除程序层决策。

更稳的方式是：

- 先把决策以结构化 schema 交给 Codex
- 程序层保留 heuristic fallback
- 当 Codex 输出缺失、非法、超时、或明显越界时，回退到程序路径

### 2. bench 仍然只给事实

`bench` 不参与 agent 决策，只输出：

- `status`
- `failure_summary`
- `compile/correctness/benchmark` 结果
- artifact 路径
- 性能结果

Codex 只消费这些事实，并输出结构化判断。

### 3. 动作空间先受控

`planner` 和 `repair_policy` agent 化后，不应该让 Codex 无限自由发挥。

第一阶段程序仍然定义允许动作集合，例如：

- `repair`
- `rewrite`
- `retry_generation`
- `rollback_to_last_correct`
- `stop`

Codex 负责在这个动作空间内做选择，而不是随意发明新动作。

## 三块职责迁移

## 1. Critic：第一优先下放给 Codex

### 当前问题

当前 `critic.py` 主要依赖规则映射：

- `compile_failed -> compile_error -> repair`
- `correctness_failed -> correctness_error -> repair`
- `benchmark_failed -> rewrite`
- `success -> optimize`

这种规则虽然稳定，但：

- 不能利用更细的错误上下文
- 难以处理复杂失败模式
- 不能灵活给出更高质量的归因与建议

### 迁移目标

让 Codex 根据结构化评测事实输出：

```python
{
    "task_name": "...",
    "status": "...",
    "error_type": "... | null",
    "failure_stage": "... | null",
    "root_cause_hypotheses": ["..."],
    "analysis_notes": ["..."],
    "target_candidate_ids": ["..."],
    "severity": "success | repairable | performance | infrastructure | terminal",
    "next_action": "repair | rewrite | retry_generation | stop",
    "next_action_reason": "...",
    "recommended_action": "...",
    "recommended_strategy": "... | null",
    "next_actions": ["..."],
    "should_repair": true,
    "should_query_knowledge": true,
    "should_query_experience": true,
    "should_retrieve_knowledge": true,
    "should_retrieve_experience": true,
    "should_switch_strategy": false,
    "should_switch_island": false
}
```

### 第一阶段实现

- 新增 `analyze_round_outcome_with_codex(...)`
- 在 `model="codex"` 时优先调用 Codex critic
- 如果 Codex critic 失败，则回退到当前 heuristic critic

### 保留的程序职责

- 负责准备 critic 输入
- 负责校验输出结构是否合法
- 负责 fallback

## 2. Planner：第二阶段下放给 Codex

### 当前问题

当前 `planner.py` 仍然在程序里决定：

- 初始 `strategy`
- 下一步是 `repair / rewrite / stop`
- 是否回退到 `best_correct_candidate`

这导致 Codex 虽然会生成和检索，但主循环方向仍被程序框死。

### 迁移目标

让 Codex 基于：

- `task_context`
- `critic_feedback`
- `population_summary`
- `selection_summary`
- `best_correct_candidate_id`

输出结构化动作决策：

```python
{
    "next_action": "repair | rewrite | retry_generation | rollback_to_last_correct | stop",
    "strategy": "... | null",
    "seed_candidate_ids": ["..."],
    "rollback_candidate_id": "... | null",
    "retrieve_experience": true,
    "retrieve_knowledge": true,
    "notes": ["..."]
}
```

### 第一阶段边界

程序仍保留合法动作空间与 fallback：

- 非法动作直接 fallback
- 缺少关键字段直接 fallback
- `rollback_to_last_correct` 只允许回到程序记录的正确检查点

### 为什么不先做

因为 planner 一旦放权，影响范围比 critic 大得多。

因此顺序应是：

1. 先让 Codex 负责诊断
2. 再让 Codex 负责主循环动作选择

## 3. Repair Policy：第三阶段逐步下放

### 当前问题

当前 `repair_policy.py` 仍然是人工定义 operator + 程序选择：

- `local_patch`
- `reference_guided_patch`
- `repair_compile_native_cuda`
- `repair_correctness_native_cuda`

这使 repair 仍然更像 workflow，而不是 agent 驱动。

### 迁移目标

第一阶段不让 Codex 发明动作空间，而是让它在已有 operator 中选择，并组织资源。

结构化输出建议为：

```python
{
    "mode": "local_patch | reference_guided_patch | rewrite_from_last_correct",
    "operator": "...",
    "target_candidate_ids": ["..."],
    "feedback_mode": "reuse_failure_feedback | clear_feedback",
    "retrieve_experience": true,
    "retrieve_knowledge": true,
    "prompt_requirements": ["reference", "failure_summary", "candidate_code"],
    "lineage_action": "continue_lineage | rollback_lineage | stop_lineage",
    "notes": ["..."]
}
```

### 第一阶段边界

程序继续定义：

- 可选 operator 列表
- 可选 `prompt_requirements`
- 合法的 `lineage_action`

Codex 只做：

- 选哪个 operator
- 需要哪些资源
- 当前这轮 repair 该怎么组织

## 推荐实施顺序

### Phase 1：Codex Critic

目标：

- 让失败归因与下一步建议先 agent 化
- 不改变主循环动作边界

改动：

- `kernel_agent/codex_executor.py`
  - 新增 `analyze_round_outcome_with_codex(...)`
- `kernel_agent/critic.py`
  - 新增 Codex 路线 + heuristic fallback
- `kernel_agent/runner.py`
  - 在 `model="codex"` 时使用 Codex critic

### Phase 2：Codex Planner

目标：

- 让 `next_action` 从程序规则迁移到 Codex

改动：

- `planner.py` 保留成 fallback planner
- 新增 `plan_next_round_with_codex(...)`
- `runner.py` 优先使用 Codex planner 决策

### Phase 3：Codex Repair Policy

目标：

- 让 repair 的 operator 选择和资源组织迁移到 Codex

改动：

- `repair_policy.py` 保留成 fallback
- 新增 `select_repair_policy_with_codex(...)`
- `runner.py` / `planner.py` 消费 Codex repair policy

## Fallback 设计

任何阶段都遵循：

1. 优先尝试 Codex 决策
2. 若 Codex 调用失败、schema 不合法、关键字段缺失，则 fallback
3. fallback 直接调用当前程序实现

这样可以保证：

- 主链持续可用
- 不会因为 agent 决策失控把系统整体打坏
- 能逐步比较 `Codex` 决策与 `heuristic` 决策的差异

## 本轮实现边界

本轮只开工 `Phase 1`：

- 写入这份设计文档
- 开始实现 `Codex Critic + fallback`

本轮不做：

- Codex planner
- Codex repair policy
- 多 island 改造
