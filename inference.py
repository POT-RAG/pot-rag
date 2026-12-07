"""Run POT-RAG and its baselines on one GPU, with resumable RNG state.

Each process generates videos for one backbone and context method.
Runs retain their configuration, input hashes, and resumable random-generator state.
"""
import argparse
try:
    import fcntl
except ImportError:
    fcntl = None
import hashlib
import json
import os
from pathlib import Path
import random
try:
    import resource
except ImportError:
    resource = None
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
os.environ.setdefault("PYTHONHASHSEED", "0")
REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=["causal_forcing", "self_forcing", "longlive"], default="longlive")
    parser.add_argument("--method", choices=["native", "longlive_rag", "pot_rag"], default="pot_rag")
    parser.add_argument("--seconds", type=int, choices=[30, 60, 120], default=30)
    parser.add_argument("--run-root", type=Path, default=Path("outputs"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--config-path", "--config_path", dest="config_path", type=Path)
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--window", type=int)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--query-mode", choices=["latest", "mean_recent", "aot_temporal"])
    args = parser.parse_args()
    # Resolve user-supplied paths before changing to the portable repository root.
    args.run_root = args.run_root.resolve()
    if args.config_path:
        args.config_path = args.config_path.resolve()
    if args.prompt_file:
        args.prompt_file = args.prompt_file.resolve()
    from utils.run_config import prepare
    config_dict, prompts, required, missing = prepare(args, REPO)
    if args.check_only:
        print(json.dumps(dict(backbone=args.backbone, method=args.method,
            prompts=len(prompts), limit=args.limit, nominal_seconds=args.seconds,
            missing_assets=missing, ready=not missing,
            query_mode=config_dict.get("query_retrieval", {}).get("mode", "latest")), indent=2))
        raise SystemExit(0 if not missing else 2)
    if missing:
        raise FileNotFoundError("Required model assets are missing: " + ", ".join(missing))
    if fcntl is None or resource is None:
        raise RuntimeError("Inference targets Linux with NVIDIA CUDA; configuration checks are portable")
    os.chdir(REPO)

    import av
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from torchvision.io import write_video
    from pipeline import CausalInferencePipeline
    from utils.memory import DynamicSwapInstaller
    from utils.misc import set_seed

    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    config = OmegaConf.create(config_dict)
    from utils.retrieval_query import QueryConfig
    from dataclasses import asdict
    query_config = QueryConfig(**dict(config.get('query_retrieval', {})))
    if config.get('query_retrieval') is not None:
        config.query_retrieval = asdict(query_config)
    out = args.run_root.resolve() / f"{args.seconds}s" / f"{args.backbone}_{args.method}"
    videos = out / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    lock = (out / "worker.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Compute portable content hashes instead of relying on source-server mtimes.
    weights = {}
    for name in required:
        path = Path(name)
        if path.is_file():
            h = hashlib.sha256()
            with path.open('rb') as stream:
                while block := stream.read(8 * 1024 * 1024):
                    h.update(block)
            weights[name] = h.hexdigest()
    source_files = ["inference.py", "utils/run_config.py", "pipeline/causal_inference.py", "utils/wan_wrapper.py",
                    "wan/modules/causal_model.py", "wan/modules/causal_model_latentmem.py",
                    "ae/model.py", "utils/retrieval_query.py", "utils/aot_temporal.py",
                    "utils/aot_source.json", "utils/AOT_LICENSE"]
    protocol = {
        "config": OmegaConf.to_container(config, resolve=True),
        "prompt_sha256": digest(config.data_path),
        "weights": weights,
        "sources": {p: digest(REPO / p) for p in source_files},
        "rng_protocol": "upstream-sequential-config-seed-with-post-video-state",
        "prompt_condition": "one fixed prompt per video",
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "limit": args.limit,
    }
    protocol_id = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    protocol["id"] = protocol_id
    manifest = out / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise RuntimeError(f"Protocol changed: choose a new run root ({out})")
    atomic_json(manifest, protocol)
    for path in source_files:
        snapshot = out / "source" / path
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes((REPO / path).read_bytes())
    OmegaConf.save(config, out / "config.yaml")
    expected_frames = 4 * config.num_output_frames - 3 * ((config.num_output_frames + 59) // 60)

    def valid(index):
        video = videos / f"p-{index:03d}.mp4"
        meta = out / f"p-{index:03d}.json"
        state = out / f"p-{index:03d}.rng.pt"
        if not (video.exists() and meta.exists() and state.exists()):
            return False
        data = json.loads(meta.read_text())
        if data["protocol_id"] != protocol_id or data["prompt"] != prompts[index]:
            return False
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            return (stream.frames == expected_frames and stream.width == 832
                    and stream.height == 480 and stream.average_rate == 16)

    start = 0
    while start < args.limit and valid(start):
        start += 1
    if start == args.limit:
        print(f"COMPLETE {out} ({start} validated videos)", flush=True)
        return
    print(f"START {out} from prompt {start}, expected frames={expected_frames}", flush=True)
    set_seed(config.seed)
    pipeline = CausalInferencePipeline(config, device=device)
    if args.method != "native" and (pipeline.ae_model is None or pipeline.compression_method != "ae"):
        raise RuntimeError("RAG must use the published AE; fallback is forbidden")
    if pipeline.ae_model is not None:
        ae = torch.load(config.model_kwargs.ae_ckpt, map_location="cpu", weights_only=False)
        pipeline.ae_model.load_state_dict(ae["model"], strict=True)
        del ae
    state = torch.load(config.generator_ckpt, map_location="cpu", weights_only=False)
    if "generator" in state or "generator_ema" in state:
        state = state["generator_ema" if config.use_ema else "generator"]
    elif "model" in state:
        state = state["model"]
    else:
        raise RuntimeError("Unrecognized generator checkpoint")
    if config.use_ema:
        state = {k.replace("_fsdp_wrapped_module.", ""): v for k, v in state.items()}
    pipeline.generator.load_state_dict(state, strict=True)
    del state
    # Work around the installed optional torchao / PEFT integration, not the LoRA math.
    import peft
    import peft.import_utils as iu
    import peft.tuners.lora.torchao as ta
    iu.is_torchao_available = lambda: False
    ta.is_torchao_available = lambda: False
    if config.get("adapter"):
        from utils.lora_utils import configure_lora_for_model
        pipeline.generator.model = configure_lora_for_model(
            pipeline.generator.model, model_name="generator", lora_config=config.adapter,
            is_main_process=True)
        lora = torch.load(config.lora_ckpt, map_location="cpu", weights_only=False)
        result = peft.set_peft_model_state_dict(pipeline.generator.model, lora.get("generator_lora", lora))
        missing_adapters = [k for k in result.missing_keys if "lora_" in k]
        if missing_adapters or result.unexpected_keys:
            raise RuntimeError(f"LoRA mismatch: {missing_adapters}, {result.unexpected_keys}")
        del lora
    pipeline.to(dtype=torch.bfloat16)
    DynamicSwapInstaller.install_model(pipeline.text_encoder, device=device)
    pipeline.generator.to(device=device)
    pipeline.vae.to(device=device)
    if start:
        rng = torch.load(out / f"p-{start-1:03d}.rng.pt", map_location="cpu", weights_only=False)
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["cpu"])
        torch.cuda.set_rng_state(rng["cuda"], device)

    for index in range(start, args.limit):
        started = time.monotonic()
        noise = torch.randn([1, config.num_output_frames, 16, 60, 104], device=device, dtype=torch.bfloat16)
        input_noise_sha256 = hashlib.sha256(noise.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
        video, latents = pipeline.inference(noise=noise, text_prompts=[prompts[index]],
            return_latents=True, low_memory=True, profile=False)
        pixels = (255.0 * video.permute(0, 1, 3, 4, 2).cpu())[0]
        if tuple(pixels.shape) != (expected_frames, 480, 832, 3):
            raise RuntimeError(f"Unexpected video shape: {pixels.shape}")
        target = videos / f"p-{index:03d}.mp4"
        temp_video = videos / f"p-{index:03d}.tmp.mp4"
        write_video(str(temp_video), pixels, fps=16)
        temp_video.replace(target)
        pipeline.vae.model.clear_cache()
        rng = {"python": random.getstate(), "numpy": np.random.get_state(),
               "cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device)}
        state_path = out / f"p-{index:03d}.rng.pt"
        torch.save(rng, str(state_path) + ".tmp")
        Path(str(state_path) + ".tmp").replace(state_path)
        memory_log = getattr(pipeline, "memory_indices_log", [])
        if args.method != "native" and not memory_log:
            raise RuntimeError("No retrieval occurred")
        atomic_json(out / f"p-{index:03d}.json", {
            "index": index, "prompt": prompts[index], "protocol_id": protocol_id,
            "input_noise_sha256": input_noise_sha256, "nominal_seconds": args.seconds,
            "frames": expected_frames, "fps": 16, "seconds": expected_frames / 16,
            "generation_seconds": time.monotonic() - started, "memory_log": memory_log,
            "video_sha256": digest(target), "peak_vram_bytes": torch.cuda.max_memory_allocated(),
            "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        })
        print(f"DONE prompt={index} elapsed={time.monotonic()-started:.1f}s {target}", flush=True)
        del video, latents, pixels, noise


if __name__ == "__main__":
    main()
