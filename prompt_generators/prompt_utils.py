import json
import os

from config import project_root_path
from dataset import dataset
from utils.task_manifest import get_allowed_libs, get_disallowed_patterns, get_task_definition
from utils.utils import read_file, underscore_to_pascalcase

template_statement = """You write custom {} kernels to replace the pytorch operators in the given architecture to get speedups. \n
    You have complete freedom to choose the set of operators you want to replace. You may make the decision to replace some operators with custom {} kernels and leave others unchanged. You may replace multiple operators with custom implementations, consider operator fusion opportunities (combining multiple operators into a single kernel, for example, combining matmul+relu), or algorithmic changes (such as online softmax). You are only limited by your imagination.\n
"""
template_instruction = """
Optimize the architecture named Model with custom {} operators! Name your optimized output architecture ModelNew. Output the new code in codeblocks. Please generate real code, NOT pseudocode, make sure the code compiles and is fully functional. Just output the new model code, no other text, and NO testing code! \n
"""
CUDA_OUTPUT_DISCIPLINE = """Output discipline:
- Define `ModelNew` and only the minimal helper functions or small helper classes it directly needs.
- Do not redefine `Model`, `get_inputs`, `get_init_inputs`, or benchmark shape globals unless the original task strictly requires constructor metadata.
- Prefer legal `torch` tensor programs over runtime-generated extensions when the task can be expressed safely with existing torch ops.
"""

template_example_intro = """
Here's an example to show you the syntax of inline embedding custom {} operators in torch: The example given architecture is:
"""

template_new_arch_intro = """
The example new arch with custom {} kernels looks like this:
"""

EXPERIENCE_SECTION_TITLE = "Relevant experience memory"

REPAIR_PROMPT_REQUIRED_FIELDS = (
    "original_code",
    "error_message",
    "expected_behavior",
)

ACTIVATION_ELEMENTWISE_OPS = {
    "relu",
    "elu",
    "selu",
    "leaky_relu",
    "hardtanh",
    "hardsigmoid",
    "sigmoid",
    "tanh",
    "swish",
    "softplus",
    "softsign",
}
ACTIVATION_GELU_LIKE_OPS = {
    "gelu",
    "min_gpt_new_gelu",
}
ACTIVATION_SOFTMAX_LIKE_OPS = {
    "softmax",
    "log_softmax",
}
COLLECTIVE_KEYWORDS = (
    "all_reduce",
    "all_gather",
    "reduce_scatter",
    "all_to_all",
    "collective",
    "communication",
)
GEMM_FUSED_KEYWORDS = ("gemm", "matmul", "bmm")

CUDA_TASK_FAMILY_COMMON_REQUIREMENTS = """Additional CUDA kernel requirements:
- Only output the `ModelNew` implementation and keep the public interface identical to the original `Model`.
- Do not fuse in unrelated operators and do not change the operator graph beyond the target task behavior.
- Preserve tensor shape, dtype, device placement, and forward signature exactly.
- If the implementation handles `half` or `bfloat16`, use explicit `float` accumulation for numerically sensitive intermediate values and cast back to the original output dtype.
- Do not use runtime compilation or generated native source strings. This means no `torch.utils.cpp_extension.load_inline`, no `load`, no `pybind11`, no embedded C++/CUDA source strings, no temporary source files, and no shell/subprocess-based code generation.
"""
CUDA_FAILURE_INFORMED_REQUIREMENTS = """Failure-informed generation policy:
- Prefer pure `torch`, `torch.nn`, or `torch.nn.functional` tensor programs whenever they can satisfy the task under the current import policy.
- Do not import `os`, `tempfile`, `pathlib`, `subprocess`, or `ctypes` for source generation, file staging, or runtime compilation.
- Do not write Python loops over full tensor dimensions when an equivalent vectorized torch op exists. Timeout-prone code will be rejected.
- If the safe optimized variant is unclear, return the safest legal implementation first and preserve semantics exactly.
"""
CUDA_TASK_FAMILY_REQUIREMENTS = {
    "elementwise": """Elementwise activation constraints:
- Implement only the target elementwise activation semantics.
- The kernel should apply the activation independently per element without changing layout or reduction axes.
""",
    "reduction": """Reduction constraints:
- Preserve the reduction axis semantics exactly.
- Be explicit about accumulator dtype, keep reduction dimensions consistent, and avoid silently changing `keepdim`-like behavior.
- Prefer built-in torch reductions over manual Python loops.
""",
    "normalization": """Normalization constraints:
- Preserve normalization axis semantics, affine parameters, epsilon handling, and output dtype.
- Do not reorder normalization with surrounding operators.
- Prefer `torch.nn.functional` or stable tensor formulas over custom native extension builds.
""",
    "softmax_like": """Softmax-family constraints:
- Implement softmax or log_softmax strictly over the last logical feature dimension used by the reference model.
- Use numerically stable computation, including max-subtraction before exponentiation and stable normalization.
- Keep output semantics exactly aligned with PyTorch for the requested operator.
- Use pure torch tensor expressions only. Do not attempt custom extension registration, pybind wrappers, or inline CUDA/C++ compilation for this family.
""",
    "gemm_fused": """GEMM-fused constraints:
- Preserve matmul/GEMM output semantics and any fused epilogue ordering exactly.
- Be careful with accumulator precision, transpose assumptions, and broadcasted bias/add semantics.
- Do not use `os`, `tempfile`, `pathlib`, `torch.utils.cpp_extension`, or any runtime compilation path. If no legal fused implementation is available under the import policy, keep the implementation as a direct torch program.
""",
    "collective_like": """Collective-like constraints:
- Preserve communication semantics exactly, including rank-local shapes and synchronization assumptions.
- Prefer explicit, stable communication ordering over risky overlap tricks when fixing correctness issues.
""",
}
CUDA_REPAIR_GUIDANCE = {
    "compile_failed": """Repair focus:
- Fix only the compile-breaking issues first.
- Keep the original algorithm structure unless the compiler error clearly requires a localized rewrite.
- Pay special attention to dtype conversions, missing includes, invalid CUDA syntax, and mismatched helper signatures.
""",
    "correctness_failed": """Repair focus:
- Preserve the interface but fix semantic mismatches.
- Re-check dtype preservation, tensor shape handling, broadcasting expectations, and activation-specific numerical behavior.
- For low precision inputs, ensure the output matches reference semantics after any temporary float accumulation.
""",
    "runtime_internal_assert": """Repair focus:
- Treat this as a runtime stability issue, not a normal correctness mismatch.
- Prefer simplifying risky CUDA control flow, memory access patterns, or launch assumptions instead of changing the public interface.
""",
    "runner_timeout": """Repair focus:
- Treat this as a runtime stability or performance issue, not a normal correctness mismatch.
- Avoid unbounded loops, excessive synchronization, and launch configurations that can hang or starve the device.
""",
}

ASCENDC_PROBLEM_STATEMENT = "You are an expert in writing custom AscendC kernels to optimize PyTorch architectures by replacing specific operators for performance gains.\n"
ASCENDC_PROBLEM_INSTRUCTION = """
Your task: Replace relevant PyTorch operators in the architecture named Model with custom AscendC kernels. Generate an optimized version named ModelNew, including the six Python strings listed above. Just output the code, no other text, and NO testing code!\n
"""


def read_relavant_files(language, op, example):
    category = dataset[op]["category"]
    example_arch_path = os.path.join(project_root_path, f"prompts/cuda_model_{example}.py")
    example_new_arch_path = os.path.join(
        project_root_path,
        f"prompts/{language}_new_model_{example}.py",
    )
    new_arch_path = os.path.join(project_root_path, f"reference/{category}/{op}.py")

    if not os.path.exists(example_arch_path):
        raise FileNotFoundError(f"Example architecture file not found: {example_arch_path}")
    if not os.path.exists(example_new_arch_path):
        raise FileNotFoundError(f"Example new architecture file not found: {example_new_arch_path}")
    if not os.path.exists(new_arch_path):
        raise FileNotFoundError(f"Example new architecture file not found: {new_arch_path}")
    example_arch = read_file(example_arch_path)
    example_new_arch = read_file(example_new_arch_path)
    arch = read_file(new_arch_path)
    return arch, example_arch, example_new_arch


def generate_template(
    arc_src,
    example_arch_src,
    example_new_arch_src,
    language,
    experience_context=None,
    include_experience=True,
    include_failures=True,
    include_successes=True,
    max_experience_items=3,
):
    prompt = template_statement.format(language, language)

    if example_arch_src != "" and example_new_arch_src != "":
        prompt += f"""
        {template_example_intro.format(language)} \n
        ``` \n
        {example_arch_src}
        ``` \n
        {template_new_arch_intro.format(language)}
        ```
        {example_new_arch_src}
        ``` \n
        """

    prompt += f"""
    You are given the following architecture: \n
    ```
    {arc_src}
    ```
    """
    prompt += template_instruction.format(language)
    if str(language).upper() == "CUDA":
        prompt += CUDA_OUTPUT_DISCIPLINE
    if include_experience:
        prompt = append_experience_summary(
            prompt,
            experience_context,
            include_failures=include_failures,
            include_successes=include_successes,
            max_items=max_experience_items,
        )
    return prompt


def build_manifest_policy_text(op):
    task_manifest = get_task_definition(op).get("manifest")
    if task_manifest is None:
        return ""

    allowed_libs = get_allowed_libs(task_manifest)
    disallowed_patterns = get_disallowed_patterns(task_manifest)
    lines = ["Task policy constraints:"]
    if allowed_libs:
        lines.append("- Allowed imports: " + ", ".join(sorted(allowed_libs)))
    if disallowed_patterns:
        preview = ", ".join(disallowed_patterns[:12])
        if len(disallowed_patterns) > 12:
            preview += ", ..."
        lines.append("- Forbidden APIs/patterns: " + preview)
    lines.append("- Any candidate that violates this policy will be rejected before evaluation.")
    return "\n".join(lines)


def _coerce_experience_items(items):
    if items is None:
        return []
    if isinstance(items, str):
        stripped = items.strip()
        return [stripped] if stripped else []
    if isinstance(items, dict):
        return [items]
    if isinstance(items, (list, tuple)):
        normalized = []
        for item in items:
            normalized.extend(_coerce_experience_items(item))
        return normalized
    text = str(items).strip()
    return [text] if text else []


def _format_experience_item(item):
    if isinstance(item, str):
        return item.strip()
    if not isinstance(item, dict):
        return str(item).strip()

    parts = []
    label = item.get("label") or item.get("task_name") or item.get("op") or item.get("name")
    if label:
        parts.append(f"case={label}")
    error_type = item.get("error_type")
    if error_type:
        parts.append(f"error={error_type}")
    status = item.get("status")
    if status:
        parts.append(f"status={status}")
    metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    lesson = item.get("lesson") or metadata.get("lesson") or item.get("fix") or item.get("summary")
    if lesson:
        parts.append(f"lesson={lesson}")
    note = item.get("note") or metadata.get("note")
    if note:
        parts.append(f"note={note}")
    triggers = item.get("triggers") or metadata.get("triggers")
    if triggers:
        if isinstance(triggers, (list, tuple)):
            triggers = ", ".join(str(v) for v in triggers)
        parts.append(f"triggers={triggers}")

    if parts:
        return "; ".join(parts)
    return json.dumps(item, ensure_ascii=False, sort_keys=True)


def build_experience_summary_text(
    experience_context,
    *,
    include_failures=True,
    include_successes=True,
    max_items=3,
    section_title=EXPERIENCE_SECTION_TITLE,
):
    if not experience_context:
        return ""

    if isinstance(experience_context, str):
        stripped = experience_context.strip()
        if not stripped:
            return ""
        return f"{section_title}:\n- {stripped}"

    if not isinstance(experience_context, dict):
        items = _coerce_experience_items(experience_context)
        if not items:
            return ""
        rendered = "\n".join(f"- {_format_experience_item(item)}" for item in items[:max_items])
        return f"{section_title}:\n{rendered}"

    sections = []
    task_family = experience_context.get("task_family")
    if task_family:
        sections.append(f"- task_family: {task_family}")

    if include_failures:
        failure_items = (
            experience_context.get("failure_cases")
            or experience_context.get("failed_cases")
            or experience_context.get("failure_examples")
            or []
        )
        failure_items = _coerce_experience_items(failure_items)[:max_items]
        if failure_items:
            sections.append("- failure experience:")
            sections.extend(f"  - {_format_experience_item(item)}" for item in failure_items)

    if include_successes:
        success_items = (
            experience_context.get("success_cases")
            or experience_context.get("successful_cases")
            or experience_context.get("success_examples")
            or []
        )
        success_items = _coerce_experience_items(success_items)[:max_items]
        if success_items:
            sections.append("- success experience:")
            sections.extend(f"  - {_format_experience_item(item)}" for item in success_items)

    rules = _coerce_experience_items(experience_context.get("rules"))
    if rules:
        sections.append("- rules:")
        sections.extend(f"  - {_format_experience_item(item)}" for item in rules[:max_items])

    notes = _coerce_experience_items(experience_context.get("notes"))
    if notes:
        sections.append("- notes:")
        sections.extend(f"  - {_format_experience_item(item)}" for item in notes[:max_items])

    if not sections:
        return ""

    return f"{section_title}:\n" + "\n".join(sections)


def append_experience_summary(
    base_prompt,
    experience_context,
    *,
    include_failures=True,
    include_successes=True,
    max_items=3,
    section_title=EXPERIENCE_SECTION_TITLE,
):
    experience_text = build_experience_summary_text(
        experience_context,
        include_failures=include_failures,
        include_successes=include_successes,
        max_items=max_items,
        section_title=section_title,
    )
    if not experience_text:
        return base_prompt

    base_prompt = base_prompt.rstrip()
    return f"{base_prompt}\n\n{experience_text}\n"


def classify_activation_family(op):
    if op in ACTIVATION_ELEMENTWISE_OPS:
        return "elementwise"
    if op in ACTIVATION_SOFTMAX_LIKE_OPS:
        return "softmax_like"
    if op in ACTIVATION_GELU_LIKE_OPS:
        return "elementwise"
    return None


def classify_task_family(op, category=None):
    category = category or dataset.get(op, {}).get("category")
    normalized_op = (op or "").lower()

    if any(keyword in normalized_op for keyword in COLLECTIVE_KEYWORDS):
        return "collective_like"
    if category == "communication" or "communication" in normalized_op:
        if any(keyword in normalized_op for keyword in ("reduce", "sum")):
            return "local_reduce_pack"
        if any(keyword in normalized_op for keyword in ("scale", "scaled", "relu", "bias", "fused", "compute")):
            return "fused_pack"
        return "layout_transform"
    if category == "normalization" or "norm" in normalized_op:
        return "normalization"
    if op in ACTIVATION_SOFTMAX_LIKE_OPS or "softmax" in normalized_op:
        return "softmax_like"
    if category == "reduce" or "reduction" in normalized_op:
        return "reduction"
    if category in {"matmul", "attention"}:
        return "gemm_fused"
    if category == "fuse" and any(keyword in normalized_op for keyword in GEMM_FUSED_KEYWORDS):
        return "gemm_fused"
    if category == "activation":
        return classify_activation_family(op) or "elementwise"
    return None


def augment_cuda_task_family_prompt(
    base_prompt,
    op,
    experience_context=None,
    include_experience=True,
    include_failures=True,
    include_successes=True,
    max_experience_items=3,
):
    family = classify_task_family(op)
    if family is None:
        if include_experience:
            return append_experience_summary(
                base_prompt,
                experience_context,
                include_failures=include_failures,
                include_successes=include_successes,
                max_items=max_experience_items,
            )
        return base_prompt

    sections = [base_prompt, CUDA_TASK_FAMILY_COMMON_REQUIREMENTS, CUDA_FAILURE_INFORMED_REQUIREMENTS]
    policy_text = build_manifest_policy_text(op)
    if policy_text:
        sections.append(policy_text)
    if family in CUDA_TASK_FAMILY_REQUIREMENTS:
        sections.append(CUDA_TASK_FAMILY_REQUIREMENTS[family])
    prompt = "\n".join(section.rstrip() for section in sections if section).strip() + "\n"
    if include_experience:
        prompt = append_experience_summary(
            prompt,
            experience_context,
            include_failures=include_failures,
            include_successes=include_successes,
            max_items=max_experience_items,
    )
    return prompt


def augment_cuda_activation_prompt(
    base_prompt,
    op,
    experience_context=None,
    include_experience=True,
    include_failures=True,
    include_successes=True,
    max_experience_items=3,
):
    return augment_cuda_task_family_prompt(
        base_prompt,
        op,
        experience_context=experience_context,
        include_experience=include_experience,
        include_failures=include_failures,
        include_successes=include_successes,
        max_experience_items=max_experience_items,
    )


def generate_repair_template(
    base_prompt,
    repair_context,
    op=None,
    experience_context=None,
    include_experience=True,
    include_failures=True,
    include_successes=True,
    max_experience_items=3,
):
    missing_fields = [
        field_name
        for field_name in REPAIR_PROMPT_REQUIRED_FIELDS
        if not repair_context.get(field_name)
    ]
    if missing_fields:
        missing_fields_text = ", ".join(missing_fields)
        raise ValueError(f"repair_context is missing required fields: {missing_fields_text}")

    failure_status = repair_context.get("failure_status")
    family = classify_task_family(op) if op is not None else None
    repair_sections = []
    if op is not None:
        repair_sections.append(CUDA_TASK_FAMILY_COMMON_REQUIREMENTS.strip())
        if family is not None and family in CUDA_TASK_FAMILY_REQUIREMENTS:
            repair_sections.append(CUDA_TASK_FAMILY_REQUIREMENTS[family].strip())
        if failure_status in CUDA_REPAIR_GUIDANCE:
            repair_sections.append(CUDA_REPAIR_GUIDANCE[failure_status].strip())
    if include_experience:
        experience_text = build_experience_summary_text(
            experience_context,
            include_failures=include_failures,
            include_successes=include_successes,
            max_items=max_experience_items,
        )
        if experience_text:
            repair_sections.append(experience_text)

    extra_guidance = ""
    if repair_sections:
        extra_guidance = "\n\nAdditional repair guidance:\n" + "\n\n".join(repair_sections)

    return f"""{base_prompt}{extra_guidance}

The previous implementation needs repair. Keep the original task requirements above, but rewrite the code to fix the failure details below.

Original code:
```
{repair_context['original_code']}
```

Compiler or runtime errors:
```
{repair_context['error_message']}
```

Expected behavior:
{repair_context['expected_behavior']}

Return only the corrected implementation in a single code block. Do not include explanations or tests.
"""


def ascendc_template(arc_src, example_arch_src, example_new_arch_src, op, example_op):
    op = op + "_custom"
    example_op = example_op + "_custom"
    prompt = ASCENDC_PROBLEM_STATEMENT

    if example_arch_src != "" and example_new_arch_src != "":
        prompt += f"""
Here is an example to illustrate the expected transformation using custom AscendC operators. **Original architecture with kernel name `{example_op}`:**\n
```python \n
{example_arch_src}
``` \n
Transformed version using custom AscendC kernels:
This transformation includes six embedded Python strings: `project_json_src`, `host_tiling_src`, `host_operator_src`, `kernel_src`, `python_bind_src` and `model_src`.
The kernel function name in `kernel_src` must exactly match the provided kernel name. The operator definition in `project_json_src` and `host_operator_src` should also correspond to the kernel name, but follow PascalCase naming:
```python
{example_new_arch_src}
``` \n
"""

    prompt += f"""
Now, you are given the following architecture with kernel name {op}(PascalCase: {underscore_to_pascalcase(op)}): \n
```python
{arc_src}
```
    """
    prompt += ASCENDC_PROBLEM_INSTRUCTION
    return prompt
