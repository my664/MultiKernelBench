import os

# path
# 基于仓库文件位置确定根目录，避免受启动 cwd 影响。
project_root_path = os.path.dirname(os.path.abspath(__file__))
ref_impl_base_path = os.path.join(project_root_path, 'reference')
# Virtual include path placeholder for Catlass backend.
catlass_include_path = "/virtual/path/to/catlass/include"

# trial
max_turn = 1
num_correct_trials = 5
correctness_case_tier = 'standard'
num_perf_trials = 100
num_warmup = 3

# multi-candidate generation
num_candidates = 4
max_repair_rounds = 1
candidate_selection_strategy = 'best_success_speedup_then_latency'
benchmark_top_k = 1
prompt_version = 'v1'

# LLM config
max_tokens = 8192
temperature = 0.0
top_p=1.0
num_completions=1

seed_num=1024

# cuda device
arch_list = ['Ada']
arch_list_xpu = ['dg2']

# Ascend compile related
op_engineer_dir = os.path.join(project_root_path, 'ascend_op_projects')
deploy_path = os.path.join(op_engineer_dir, 'opp')
ascendc_device = 'ai_core-Ascend910B2'
