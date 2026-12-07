"""Portable launch configuration; does not import CUDA or load model weights."""
from pathlib import Path


def prepare(args, root):
    import yaml

    root = Path(root)
    path = args.config_path or root / 'configs' / f'{args.backbone}_{args.method}.yaml'
    config = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(config, dict):
        raise ValueError('The configuration must be a YAML mapping')
    if args.prompt_file:
        config['data_path'] = str(args.prompt_file.resolve())
    if args.seed is not None:
        config['seed'] = args.seed
    if args.query_mode:
        config.setdefault('query_retrieval', {})['mode'] = args.query_mode
    if args.window is not None:
        if args.window < 2:
            raise ValueError('The query window must contain at least two latent frames')
        config.setdefault('query_retrieval', {})['window'] = args.window
    retrieval = config.get('model_kwargs', {}).get('use_latentmem', False)
    if bool(retrieval) != (args.method != 'native'):
        raise ValueError('The configuration retrieval flag disagrees with --method')
    mode = config.get('query_retrieval', {}).get('mode', 'latest')
    if mode not in {'latest', 'mean_recent', 'aot_temporal'}:
        raise ValueError('Unknown query construction mode')
    if not retrieval and mode != 'latest':
        raise ValueError('A multi-frame query requires historical retrieval')
    config.update(num_output_frames=args.seconds * 4, text_encoder_cpu_init=True,
                  host_cache_cleanup_interval=10, release_kv_before_decode=True,
                  pageable_kv_offload=True)
    prompt_path = Path(config['data_path'])
    if not prompt_path.is_absolute():
        prompt_path = root / prompt_path
    prompt_missing = not prompt_path.is_file()
    if prompt_missing and not getattr(args, 'check_only', False):
        raise FileNotFoundError(
            f'Prompt file is missing: {prompt_path}. Download the LongLive-RAG '
            'checkpoints and prompt assets as described in README.md, or use --prompt-file.')
    prompts = [] if prompt_missing else prompt_path.read_text(encoding='utf-8').splitlines()
    if not prompt_missing and (not prompts or any(not p.strip() for p in prompts)):
        raise ValueError('The prompt file must contain one nonempty prompt per line')
    if not prompt_missing and args.prompt_file is None and len(prompts) != 128:
        raise ValueError('The benchmark prompt file must contain exactly 128 prompts')
    if args.limit is None:
        args.limit = 128 if prompt_missing else len(prompts)
    if args.limit < 1 or (not prompt_missing and args.limit > len(prompts)):
        raise ValueError('--limit must be between one and the number of prompts')
    required = [config['data_path'], config['generator_ckpt']]
    if config.get('lora_ckpt'):
        required.append(config['lora_ckpt'])
    if retrieval:
        required.append(config['model_kwargs']['ae_ckpt'])
    wan = 'wan_models/Wan2.1-T2V-1.3B/'
    # from_pretrained also reads the base generator configuration and weights.
    # Check the individual tokenizer files, rather than just its directory.
    required += [wan + 'config.json',
                 wan + 'diffusion_pytorch_model.safetensors',
                 wan + 'Wan2.1_VAE.pth',
                 wan + 'models_t5_umt5-xxl-enc-bf16.pth',
                 wan + 'google/umt5-xxl/tokenizer_config.json',
                 wan + 'google/umt5-xxl/tokenizer.json',
                 wan + 'google/umt5-xxl/special_tokens_map.json',
                 wan + 'google/umt5-xxl/spiece.model']
    missing = []
    for name in required:
        asset = Path(name)
        if not asset.is_absolute():
            asset = root / asset
        if not asset.is_file() or asset.stat().st_size == 0:
            missing.append(str(name))
    return config, prompts, required, missing
