"""Local and Hugging Face Spaces entry point. All paths can be supplied via environment."""
import argparse
import os
from pathlib import Path
import sys


def _env(name, default=None):
    value = os.getenv(name, "").strip()
    if value:
        return value
    # Gradio reads these independently at import, including int(GRADIO_SERVER_PORT).
    if name in ("GRADIO_SERVER_PORT", "GRADIO_SERVER_NAME", "SPACE_ID"):
        os.environ.pop(name, None)
    return default


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=_env("QWEN8B_MODEL", "Qwen/Qwen3-8B"))
    parser.add_argument("--bundle", default=_env("QWEN8B_BUNDLE"), help="Local directory or Hub model ID")
    parser.add_argument("--method", choices=("mean_slot", "bucket_delta", "both"),
                        default=_env("QWEN8B_METHOD", "both"))
    parser.add_argument("--device", default=_env("QWEN8B_DEVICE", "cuda"))
    parser.add_argument("--max-rows", type=int, default=_env("QWEN8B_MAX_ROWS", "50000"))
    parser.add_argument("--max-file-mb", type=int, default=_env("QWEN8B_MAX_FILE_MB", "128"))
    parser.add_argument("--zero-gpu", action="store_true", default=_env("QWEN8B_ZERO_GPU") == "1")
    default_host = "0.0.0.0" if _env("SPACE_ID") else "127.0.0.1"
    parser.add_argument("--host", default=_env("GRADIO_SERVER_NAME", default_host))
    parser.add_argument("--port", type=int, default=_env("GRADIO_SERVER_PORT", "7860"))
    args = parser.parse_args(argv)
    if not args.bundle:
        parser.error("Set QWEN8B_BUNDLE or pass --bundle with the adapter bundle directory or repo ID.")
    if args.zero_gpu:
        if not args.device.startswith("cuda"):
            parser.error("ZeroGPU requires a CUDA device.")
        import spaces  # Import before torch so ZeroGPU can intercept startup device placement.

    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from looped_delta_ngram.qwen8b.webui.bundle_runtime import load_bundle
    from looped_delta_ngram.qwen8b.webui.interface import build_demo, launch_options
    from looped_delta_ngram.qwen8b.webui.service import MemoryService

    chains = load_bundle(args.model, args.bundle, method=args.method, device=args.device, zero_gpu=args.zero_gpu)
    service = MemoryService(chains, max_rows=args.max_rows, max_file_mb=args.max_file_mb)
    demo = build_demo(service, zero_gpu=args.zero_gpu)
    blocked = [str(Path(p).expanduser().resolve()) for p in (args.model, args.bundle)
               if Path(p).expanduser().is_dir()]
    demo.launch(server_name=args.host, server_port=args.port, blocked_paths=blocked, **launch_options(service))


if __name__ == "__main__":
    main()
