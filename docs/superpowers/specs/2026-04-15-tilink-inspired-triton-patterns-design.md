# TileLink 风格 Triton 模式任务设计

## 目标

在现有 `communication` Triton 任务基础上，补入第一批更接近 TileLink 风格的局部模式任务，用于验证 agent 能否把“计算 + 通信前后处理”一体化的小型模式先生成到正确。

这一阶段只做：

- 任务资产接入
- `train_until_correct`
- manifest / reference / dataset / planner 分流
- 轻量测试覆盖

这一阶段不做：

- 多 GPU runtime
- 真正 collective
- 性能优化
- 多 island 搜索

## 任务范围

第一批新增 3 个任务：

1. `scaled_interleaved_shard_pack`
   类型：`compute + shard pack`
   语义：先做本地缩放，再按 shard-major 方式打包。

2. `relu_interleaved_shard_pack`
   类型：`pack + local compute`
   语义：先把输入整理成 shard-major 打包形式，再做局部逐元素 `relu`。

3. `local_sum_shard_pack`
   类型：`local reduce + pack`
   语义：先沿最后一维做局部求和，再把结果整理成 shard-major 输出。

## 设计原则

- 保持任务语义简单、reference 短小、correctness 易验证。
- 所有任务继续归入 `communication` 类别。
- 所有任务 manifest 都显式允许 `torch` 和 `triton`。
- 首轮策略不再把所有通信任务都视作 `layout_transform`，而是细分为：
  - `triton_comm_layout_transform`
  - `triton_comm_fused_pack`
  - `triton_comm_local_reduce_pack`

## 任务语义

### 1. `scaled_interleaved_shard_pack`

输入：`x`，shape 为 `[batch, shards, width]`

输出：`[shards, batch * width]`

reference 语义：

```python
batch, shards, width = x.shape
return (x * 0.5).transpose(0, 1).contiguous().reshape(shards, batch * width)
```

### 2. `relu_interleaved_shard_pack`

输入：`x`，shape 为 `[batch, shards, width]`

输出：`[shards, batch * width]`

reference 语义：

```python
batch, shards, width = x.shape
packed = x.transpose(0, 1).contiguous().reshape(shards, batch * width)
return torch.relu(packed)
```

### 3. `local_sum_shard_pack`

输入：`x`，shape 为 `[batch, shards, width]`

输出：`[shards, batch]`

reference 语义：

```python
return x.sum(dim=-1).transpose(0, 1).contiguous()
```

## 主链接入

需要同步接入：

- `dataset.py`
- `reference/communication/*.py`
- `task_manifests/*.json`
- `prompt_generators/prompt_utils.py`
- `kernel_agent/planner.py`
- 对应测试

## family / strategy 映射

### classify_task_family

- `transpose_last_two_dims`
- `interleaved_shard_pack`
  -> `layout_transform`

- `scaled_interleaved_shard_pack`
- `relu_interleaved_shard_pack`
  -> `fused_pack`

- `local_sum_shard_pack`
  -> `local_reduce_pack`

### choose_initial_plan(language="triton", task_family="communication")

- `layout_transform`
  -> `triton_comm_layout_transform`

- `fused_pack`
  -> `triton_comm_fused_pack`

- `local_reduce_pack`
  -> `triton_comm_local_reduce_pack`

## 验证

至少验证：

- dataset 注册成功
- manifest / reference 可加载
- 新任务 family 分类正确
- Triton communication 初始策略分流正确
- reference 代码可直接运行得到输出
