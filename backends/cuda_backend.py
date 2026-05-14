import torch
from backends.backend_registry import register_backend, Backend
import os
import hashlib
from utils.correctness import execute_template
from utils.performance import time_execution_event_template
from config import arch_list

@register_backend('cuda')
class CudaBackend(Backend):
    def __init__(self):
        self.context = {}
        self.device = self.get_device()
        self.compile_cache = {}
        self.compile_cache_hits = 0
        self.compile_cache_misses = 0
        self.last_timing_metadata = {}

    def _cache_key(self, generated_code, op):
        digest = hashlib.sha256(generated_code.encode("utf-8")).hexdigest()
        return f"{op}:{digest}"

    def get_device(self):
        return torch.device('cuda:0')

    def get_hardware_name(self):
        return torch.cuda.get_device_name(device=self.device)

    def compile(self, generated_code, op):
        os.environ["TORCH_USE_CUDA_DSA"] = "1"
        os.environ["TORCH_CUDA_ARCH_LIST"] = ";".join(arch_list)
        cache_key = self._cache_key(generated_code, op)
        cached_entry = self.compile_cache.get(cache_key)
        if cached_entry is not None:
            self.compile_cache_hits += 1
            self.context = dict(cached_entry["context"]) if cached_entry["compiled"] else {}
            return cached_entry["compiled"], cached_entry["compile_info"]

        self.compile_cache_misses += 1
        try:
            compiled_code = compile(generated_code, "<string>", "exec")
            compiled_context = {}
            exec(compiled_code, compiled_context)
            self.context = dict(compiled_context)
            self.compile_cache[cache_key] = {
                "compiled": True,
                "compile_info": None,
                "context": dict(compiled_context),
            }
            return True, None
        except Exception as e:
            compile_info = str(e)
            self.context = {}
            self.compile_cache[cache_key] = {
                "compiled": False,
                "compile_info": compile_info,
                "context": {},
            }
            return False, compile_info

    def get_compile_cache_stats(self):
        return {
            "entries": len(self.compile_cache),
            "hits": self.compile_cache_hits,
            "misses": self.compile_cache_misses,
        }

    def correctness_execution(self, ref_src, task_manifest=None):
        synchronize = torch.cuda.synchronize
        try:
            exec(ref_src, self.context)
        except Exception as e:
            raise RuntimeError(f"Failed to compile reference model: {str(e)}")
        return execute_template(synchronize, self.device, self.context, task_manifest=task_manifest)

    def time_execution(self, eval_target='ModelNew', task_manifest=None):
        synchronize = torch.cuda.synchronize
        event_class = torch.cuda.Event
        elapsed_times, telemetry = time_execution_event_template(
            self.context,
            self.device,
            synchronize,
            event_class,
            eval_target,
            task_manifest=task_manifest,
        )
        self.last_timing_metadata = telemetry
        return elapsed_times

    def cleanup(self):
        del self.context
        with torch.cuda.device(self.device):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device=self.device)
            torch.cuda.synchronize(
                device=self.device
            )  # Wait for all CUDA operations to complete
