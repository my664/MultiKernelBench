import torch
from utils.task_manifest import apply_task_manifest_to_context, get_benchmark_protocol

def time_execution_event_template(context, device, synchronize, event_class, eval_target, task_manifest=None):
    benchmark_protocol = get_benchmark_protocol(task_manifest)
    apply_task_manifest_to_context(context, task_manifest)

    get_inputs = context['get_inputs']
    get_init_inputs = context['get_init_inputs']
    generated_elapsed_times = []
    telemetry = {
        "peak_memory_allocated_bytes": None,
        "peak_memory_reserved_bytes": None,
    }
    ModelNew = context[eval_target]
    inputs = get_inputs()
    inputs = [
        x.to(device) if isinstance(x, torch.Tensor) else x
        for x in inputs
    ]
    init_inputs = get_init_inputs()
    init_inputs = [
        x.to(device=device) if isinstance(x, torch.Tensor) else x for x in init_inputs
    ]
    with torch.no_grad():
        custom_model = ModelNew(*init_inputs).to(device)
        if torch.cuda.is_available():
            with torch.cuda.device(device):
                torch.cuda.reset_peak_memory_stats(device=device)
        def internel_eval(kernel_fn, elapsed_times):
            for _ in range(benchmark_protocol['warmup']):
                kernel_fn(*inputs)
                synchronize(device=device)
            for trail in range(benchmark_protocol['reps']):
                start_event = event_class(enable_timing=True)
                end_event = event_class(enable_timing=True)
                start_event.record()
                kernel_fn(*inputs)
                end_event.record()
                # Synchronize to ensure the events have completed
                synchronize(device=device)
                # Calculate the elapsed time in milliseconds
                elapsed_time_ms = start_event.elapsed_time(end_event)
                elapsed_times.append(elapsed_time_ms)
        internel_eval(custom_model, generated_elapsed_times)
        if torch.cuda.is_available():
            with torch.cuda.device(device):
                telemetry["peak_memory_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device=device))
                telemetry["peak_memory_reserved_bytes"] = int(torch.cuda.max_memory_reserved(device=device))
    return generated_elapsed_times, telemetry
