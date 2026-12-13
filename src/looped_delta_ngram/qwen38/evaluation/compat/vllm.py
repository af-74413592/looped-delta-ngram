"""Upstream process settings for vLLM's asynchronous request cleanup protocol."""

RUNNER_FIELD = "use_v2_model_runner"
WORKER_ENV = {
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "VLLM_ENABLE_V1_MULTIPROCESSING": "1",
    "VLLM_USE_V2_MODEL_RUNNER": "1",
    "VLLM_PLE_CPU_OFFLOAD": "1",
}


def check_runner(config):
    if not getattr(config, RUNNER_FIELD, False):
        raise ValueError("fixed snapshots require vLLM's GPUModelRunnerV2 with per-request state tracking")
