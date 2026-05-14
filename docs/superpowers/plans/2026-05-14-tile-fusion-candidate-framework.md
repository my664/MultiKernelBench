# Tile Fusion Candidate Framework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade KernelPilot's candidate object from a code-centric record to a tile-fusion lifecycle record while preserving the current execution loop.

**Architecture:** Keep `CandidateStore` as the lineage source of truth, extend each candidate with tile-fusion lifecycle fields, and expose compact lifecycle metadata through `PopulationView`. Preserve top-level `code` as a compatibility alias while making `generated_implementation` the canonical artifact container.

**Tech Stack:** Python 3.12, pytest, existing `kernel_agent` lineage and population modules.

---

### Task 1: Lock the upgraded candidate contract with tests

**Files:**
- Modify: `tests/test_kernel_agent_population_modules.py`
- Test: `tests/test_kernel_agent_population_modules.py`

- [ ] **Step 1: Write the failing tests**

```python
def test_append_candidate_initializes_tile_fusion_lifecycle_and_wraps_legacy_code(self):
    store = CandidateStore(task_name="local_sum_shard_pack", language="triton", task_family="communication")

    candidate = store.append_candidate(code="def kernel(): pass", generation_round=0)

    self.assertEqual(candidate["candidate_kind"], "tile_fusion_candidate")
    self.assertEqual(candidate["lifecycle_stage"], "generated_implementation")
    self.assertEqual(candidate["tile_graph"], {})
    self.assertEqual(candidate["tile_community"], {})
    self.assertEqual(candidate["fusion_plan"], {})
    self.assertEqual(candidate["measurement"], {})
    self.assertEqual(candidate["lesson"], {})
    self.assertEqual(candidate["generated_implementation"]["generated_kernel_code"], "def kernel(): pass")
    self.assertEqual(candidate["generated_implementation"]["implementation_backend"], "triton")
```

```python
self.assertEqual(summary["candidate_kinds"], {"tile_fusion_candidate": 2})
self.assertEqual(summary["lifecycle_stage_counts"], {"generated_implementation": 2})
```

- [ ] **Step 2: Run the tests to verify they fail**

Run:

```bash
wsl bash -lc 'cd /home/liruoqi/MultiKernelBench && .venv/bin/python -m pytest tests/test_kernel_agent_population_modules.py -q'
```

Expected: failures for missing `candidate_kind` and missing lifecycle summary keys.

### Task 2: Extend CandidateStore with tile-fusion lifecycle fields

**Files:**
- Modify: `kernel_agent/candidate_store.py`
- Test: `tests/test_kernel_agent_population_modules.py`

- [ ] **Step 1: Add lifecycle defaults and compatibility mapping**

Implement candidate initialization so every appended candidate includes:

```python
"candidate_kind": "tile_fusion_candidate",
"lifecycle_stage": "generated_implementation" if code else "fusion_plan",
"tile_graph": {},
"tile_community": {},
"fusion_plan": {},
"generated_implementation": {
    "generated_kernel_code": code,
    "generated_launcher_code": "",
    "generated_comm_schedule": {},
    "implementation_backend": self.language,
},
"measurement": {},
"lesson": {},
```

- [ ] **Step 2: Update evaluation attachment to populate measurement**

Add measurement synchronization inside `attach_evaluation`:

```python
candidate["measurement"] = {
    "status": candidate["evaluation_summary"].get("status"),
    "correctness_passed": candidate["evaluation_summary"].get("correctness_passed"),
    "evaluation_summary": deepcopy(candidate["evaluation_summary"]),
}
candidate["lifecycle_stage"] = "measurement"
```

- [ ] **Step 3: Preserve new fields in state restore**

Ensure `from_state` backfills missing lifecycle keys for older snapshots:

```python
candidate.setdefault("candidate_kind", "tile_fusion_candidate")
candidate.setdefault("lifecycle_stage", "generated_implementation" if candidate.get("code") else "fusion_plan")
candidate.setdefault("tile_graph", {})
candidate.setdefault("tile_community", {})
candidate.setdefault("fusion_plan", {})
candidate.setdefault("generated_implementation", {...})
candidate.setdefault("measurement", {})
candidate.setdefault("lesson", {})
```

- [ ] **Step 4: Run the focused tests**

Run:

```bash
wsl bash -lc 'cd /home/liruoqi/MultiKernelBench && .venv/bin/python -m pytest tests/test_kernel_agent_population_modules.py -q'
```

Expected: candidate lifecycle tests move closer to green; any remaining failure should come from population summary fields.

### Task 3: Expose lifecycle metadata in PopulationView summaries

**Files:**
- Modify: `kernel_agent/population_view.py`
- Test: `tests/test_kernel_agent_population_modules.py`

- [ ] **Step 1: Add compact lifecycle counters**

Implement helper-style counting in `to_summary`:

```python
"candidate_kinds": self._count_by_key("candidate_kind"),
"lifecycle_stage_counts": self._count_by_key("lifecycle_stage"),
```

with counting logic that treats missing values as `"unknown"`.

- [ ] **Step 2: Run the focused tests again**

Run:

```bash
wsl bash -lc 'cd /home/liruoqi/MultiKernelBench && .venv/bin/python -m pytest tests/test_kernel_agent_population_modules.py -q'
```

Expected: all tests in `tests/test_kernel_agent_population_modules.py` pass.

### Task 4: Run regression checks on adjacent lineage behavior

**Files:**
- Modify: none expected
- Test: `tests/test_kernel_agent_runner.py`, `tests/test_kernel_agent_population_modules.py`

- [ ] **Step 1: Run narrow regression coverage**

Run:

```bash
wsl bash -lc 'cd /home/liruoqi/MultiKernelBench && .venv/bin/python -m pytest tests/test_kernel_agent_population_modules.py tests/test_kernel_agent_runner.py -q'
```

Expected: pass without regressions caused by additional candidate fields.

- [ ] **Step 2: Inspect failures if runner assumptions break**

If failures appear, patch only the compatibility surface they reveal, keeping the
first stage limited to candidate storage and summary behavior.
