# Triton 生成阶段一实验实现计划

> **给 agent worker 的要求：** 必须按任务拆分执行，优先使用 `subagent-driven-development` 或 `executing-plans`。步骤继续采用 `- [ ]` 复选框风格追踪。

**目标：** 建立第一条真正可运行的 Triton 生成实验线，用来验证 agent 能否把 Triton 通信相关内核写正确，并自动产出结果图。

**架构：** 新增一个实验脚本，以小规模 Triton 任务白名单为输入，使用 `kernel_agent.run_task` 的 `train_until_correct` 模式逐任务多次运行，持久化每次 run 的结果，再聚合成 `summary.json`、Markdown 报告和轻量 SVG 图。执行主循环保持程序固定控制，实验脚本只承担编排与汇报职责。

**技术栈：** Python 3.12、`kernel_agent.run_task`、JSON、Markdown、纯 SVG 图形生成、`unittest`

---

### 任务 1：新增阶段一 Triton 实验脚本

**Files:**
- Create: `/home/liruoqi/MultiKernelBench/scripts/triton_generation_stage1_experiment.py`
- Test: `/home/liruoqi/MultiKernelBench/tests/test_triton_generation_stage1_experiment.py`

- [ ] **步骤 1：先写批量汇总的失败测试**

```python
def test_run_experiment_writes_summary_report_and_figures():
    summary_path = module.run_experiment(
        output_root=output_root,
        tasks=["transpose_last_two_dims", "interleaved_shard_pack"],
        repeats=2,
        max_rounds=3,
        model="codex",
    )

    report = json.loads(summary_path.read_text(encoding="utf-8"))
    assert report["schema_version"] == "triton_generation_stage1_v1"
    assert report["summary"]["task_count"] == 2
    assert report["summary"]["repeat_count"] == 2
    assert (output_root / "report.md").exists()
    assert (output_root / "figures" / "first_correct_success_rate.svg").exists()
```

- [ ] **步骤 2：运行测试，确认当前失败**

Run: `./.venv/bin/python -m unittest tests.test_triton_generation_stage1_experiment.TritonGenerationStage1ExperimentTests.test_run_experiment_writes_summary_report_and_figures -v`
预期：FAIL，因为 `scripts/triton_generation_stage1_experiment.py` 还不存在。

- [ ] **步骤 3：实现最小实验脚本与报告写出逻辑**

```python
DEFAULT_TASKS = ["transpose_last_two_dims", "interleaved_shard_pack"]

def run_experiment(...):
    # call run_task(... objective="train_until_correct", language="triton")
    # aggregate first-correct metrics
    # write summary.json, report.md, and SVG figures
```

- [ ] **步骤 4：重新运行定向测试**

Run: `./.venv/bin/python -m unittest tests.test_triton_generation_stage1_experiment.TritonGenerationStage1ExperimentTests.test_run_experiment_writes_summary_report_and_figures -v`
预期：PASS

- [ ] **步骤 5：提交**

```bash
git add scripts/triton_generation_stage1_experiment.py tests/test_triton_generation_stage1_experiment.py
git commit -m "feat: add triton generation stage1 experiment runner"
```

### 任务 2：补齐 SVG 图与报告细节

**Files:**
- Modify: `/home/liruoqi/MultiKernelBench/scripts/triton_generation_stage1_experiment.py`
- Test: `/home/liruoqi/MultiKernelBench/tests/test_triton_generation_stage1_experiment.py`

- [ ] **步骤 1：先写图表内容相关的失败测试**

```python
def test_report_contains_expected_figure_links_and_error_breakdown():
    report_md = (output_root / "report.md").read_text(encoding="utf-8")
    assert "first_correct_success_rate.svg" in report_md
    assert "first_correct_round_distribution.svg" in report_md
    assert "error_type_breakdown.svg" in report_md
    assert "compile_error" in report_md
```

- [ ] **步骤 2：运行定向测试**

Run: `./.venv/bin/python -m unittest tests.test_triton_generation_stage1_experiment.TritonGenerationStage1ExperimentTests.test_report_contains_expected_figure_links_and_error_breakdown -v`
预期：FAIL，因为图和报告内容还没有补完整。

- [ ] **步骤 3：补齐轻量图表生成函数**

```python
def _write_bar_chart_svg(...): ...
def _write_stacked_bar_chart_svg(...): ...
def _write_report_markdown(...): ...
```

- [ ] **步骤 4：运行整组实验测试**

Run: `./.venv/bin/python -m unittest tests.test_triton_generation_stage1_experiment -v`
预期：PASS

- [ ] **步骤 5：提交**

```bash
git add scripts/triton_generation_stage1_experiment.py tests/test_triton_generation_stage1_experiment.py
git commit -m "feat: add triton stage1 experiment figures"
```

### 任务 3：补齐 CLI 入口与轻量回归验证

**Files:**
- Modify: `/home/liruoqi/MultiKernelBench/scripts/triton_generation_stage1_experiment.py`
- Test: `/home/liruoqi/MultiKernelBench/tests/test_triton_generation_stage1_experiment.py`

- [ ] **步骤 1：先写 CLI 调用的失败测试**

```python
def test_main_cli_accepts_task_repeat_and_output_arguments():
    exit_code = module.main([
        "--tasks", "transpose_last_two_dims",
        "--repeats", "1",
        "--max-rounds", "2",
        "--output-root", str(output_root),
    ])
    assert exit_code == 0
```

- [ ] **步骤 2：运行定向 CLI 测试**

Run: `./.venv/bin/python -m unittest tests.test_triton_generation_stage1_experiment.TritonGenerationStage1ExperimentTests.test_main_cli_accepts_task_repeat_and_output_arguments -v`
预期：在 `main()` 和参数解析实现前应当失败。

- [ ] **步骤 3：实现 CLI 参数解析与最终输出格式**

```python
def build_parser() -> argparse.ArgumentParser: ...
def main(argv=None) -> int: ...
```

- [ ] **步骤 4：运行完整 Triton 实验测试集**

Run: `./.venv/bin/python -m unittest tests.test_triton_generation_stage1_experiment -v`
预期：PASS

- [ ] **步骤 5：提交**

```bash
git add scripts/triton_generation_stage1_experiment.py tests/test_triton_generation_stage1_experiment.py
git commit -m "feat: add triton stage1 experiment cli"
```

## 自检

- 规格覆盖：这份计划已经覆盖阶段一 Triton 正确性实验所需的批量执行、单次结果持久化、报告生成和图表生成。
- 占位检查：没有遗留 `TODO` 或抽象空步骤。
- 接口一致性：三项任务都围绕同一套 `run_experiment()/main()` 接口展开。
