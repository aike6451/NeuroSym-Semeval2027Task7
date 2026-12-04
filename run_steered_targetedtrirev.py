#!/usr/bin/env python3
"""Baseline generation with optional DiffMean steering."""

import argparse
import torch
import numpy as np
from vllm import LLM, SamplingParams
from pathlib import Path
from clas import languages as L
from clas.io_utils import load_questions, write_json

# ROLLBACK TO LEGACY VLLM FOR STEERING
import os
os.environ["VLLM_USE_V1"] = "0"

INSTRUCTIONS = {
    "none": lambda q, s, t: q,
    "english": lambda q, s, t: f"{q} Respond in {L.get(t).name}.",
    "target_native": lambda q, s, t: f"{q} {L.get(t).instruction}",
    "source_native": lambda q, s, t: f"{q} {L.get(s).instruction}",
}


def build_prompts(questions: list, src: str, tgt: str, mode: str) -> list:
    fmt = INSTRUCTIONS[mode]
    return [fmt(q, src, tgt) for q in questions]


def generate(model, prompts: list, params) -> list:
    """vLLM batched chat generation."""
    msgs = [[{"role": "user", "content": p}] for p in prompts]
    return [o.outputs[0].text.strip() for o in model.chat(msgs, sampling_params=params)]


def alpha_slug(value: float) -> str:
    """Stable filesystem-friendly representation of an alpha."""
    return f"{value:g}".replace("-", "m").replace(".", "p").replace("+", "")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-m", "--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--track", default="t1", choices=["t1", "t2", "t3"])
    p.add_argument("--t3-target", default="ja", choices=L.T3_TARGETS)
    p.add_argument("--instruction", default="english", choices=list(INSTRUCTIONS))
    p.add_argument("--questions-dir", type=Path, default=Path("data/validation"))
    p.add_argument("--out", type=Path, default=Path("generations"))
    p.add_argument("-k", "--num-questions", type=int, default=70)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--dry-run", action="store_true")

    # LANGUAGE ACTIVATION OPTIONS
    p.add_argument("--language-directions", type=Path, default=None, help="Directory containing per-language normalized vectors")
    p.add_argument("--language-alpha", type=float, default=1.0, help="Language activation strength; 0.0 disables activation")

    # STEERING OPTIONS
    p.add_argument("--direction", type=Path, default=None, help="Path to the first saved DiffMean vector file (.npy)")
    p.add_argument("--direction-2", type=Path, default=None, help="Path to the second saved DiffMean vector file (.npy)")
    p.add_argument("--direction-3", type=Path, default=None, help="Path to the third saved DiffMean vector file (.npy)")
    p.add_argument("--layer", type=int, default=15, help="Decoder layer for the first and second vectors")
    p.add_argument("--layer-3", type=int, default=19, help="Decoder layer for the third vector")
    p.add_argument("--alpha-by-target", type=str, default="", help="Per-target alphas for the first vector, e.g. ja=2.0,tr=1.5.")
    p.add_argument("--alpha-2-by-target", type=str, default="", help="Per-target alphas for the second vector, e.g. ja=-2.0,tr=1.5.")
    p.add_argument("--alpha-3-by-target", type=str, default="", help="Per-target alphas for the third vector, e.g. ja=2.0,tr=1.5.")

    args = p.parse_args()

    #PER TARGET ALPHAS FOR VECTOR 1
    alpha_by_target = {}
    for item in filter(None, args.alpha_by_target.split(",")):
        try:
            lang, value = item.split("=", 1)
            lang = lang.strip()
            if not lang:
                raise ValueError("empty target language")
            if lang in alpha_by_target:
                p.error(f"Duplicate target in --alpha-by-target: {lang}")
            alpha_by_target[lang] = float(value)
        except ValueError:
            p.error(f"Invalid --alpha-by-target entry: {item!r}. Use comma-separated lang=alpha entries, e.g. ja=2.0,tr=1.5.")

    #PER TARGET ALPHAS FOR VECTOR 2
    alpha_2_by_target = {}
    for item in filter(None, args.alpha_2_by_target.split(",")):
        try:
            lang, value = item.split("=", 1)
            lang = lang.strip()
            if not lang:
                raise ValueError("empty target language")
            if lang in alpha_2_by_target:
                p.error(f"Duplicate target in --alpha-2-by-target: {lang}")
            alpha_2_by_target[lang] = float(value)
        except ValueError:
            p.error(f"Invalid --alpha-2-by-target entry: {item!r}. Use comma-separated lang=alpha entries, e.g. ja=-2.0,tr=1.5.")

    #PER TARGET ALPHAS FOR VECTOR 3
    alpha_3_by_target = {}
    for item in filter(None, args.alpha_3_by_target.split(",")):
        try:
            lang, value = item.split("=", 1)
            lang = lang.strip()
            if not lang:
                raise ValueError("empty target language")
            if lang in alpha_3_by_target:
                p.error(f"Duplicate target in --alpha-3-by-target: {lang}")
            alpha_3_by_target[lang] = float(value)
        except ValueError:
            p.error(f"Invalid --alpha-3-by-target entry: {item!r}. Use comma-separated lang=alpha entries, e.g. ja=2.0,tr=1.5.")

    pairs = L.pairs(args.track, args.t3_target)
    sources = sorted({s for s, _ in pairs})
    targets = sorted({t for _, t in pairs})
    track_dir = args.track if args.track != "t3" else f"t3/{args.t3_target}"

    #USE SPECIFIED ALPHAS OR ELSE APPLY 0 ALPHA
    def get_alpha(tgt):
        return alpha_by_target.get(tgt, 0.0)

    def get_alpha_2(tgt):
        return alpha_2_by_target.get(tgt, 0.0)

    def get_alpha_3(tgt):
        return alpha_3_by_target.get(tgt, 0.0)

    steering_enabled_1 = any(get_alpha(t) != 0 for t in targets)
    steering_enabled_2 = any(get_alpha_2(t) != 0 for t in targets)
    steering_enabled_3 = any(get_alpha_3(t) != 0 for t in targets)
    steering_enabled = steering_enabled_1 or steering_enabled_2 or steering_enabled_3
    language_enabled = args.language_directions is not None and args.language_alpha != 0

    if steering_enabled_1 and args.direction is None:
        p.error("--direction is required when the first vector has a nonzero alpha")
    if steering_enabled_2 and args.direction_2 is None:
        p.error("--direction-2 is required when the second vector has a nonzero alpha")
    if steering_enabled_3 and args.direction_3 is None:
        p.error("--direction-3 is required when the third vector has a nonzero alpha")

    #STEERING CONFIGURATION
    if not steering_enabled:
        method = "baseline"
    else:
        active_layers = []
        if steering_enabled_1 or steering_enabled_2:
            active_layers.append(str(args.layer))
        if steering_enabled_3:
            active_layers.append(str(args.layer_3))

        active_alphas = []
        if steering_enabled_1:
            active_alphas.append(f"a1-{alpha_slug(get_alpha(t))}" for t in targets if get_alpha(t) != 0)
        if steering_enabled_2:
            active_alphas.append(f"a2-{alpha_slug(get_alpha_2(t))}" for t in targets if get_alpha_2(t) != 0)
        if steering_enabled_3:
            active_alphas.append(f"a3-{alpha_slug(get_alpha_3(t))}" for t in targets if get_alpha_3(t) != 0)

        method = f"diffmean_L{'-'.join(active_layers)}_{'_'.join(str(a) for a in active_alphas)}"

    if language_enabled:
        method += f"_lav_layer14_alpha{alpha_slug(args.language_alpha)}"

    #OUTPUT DIRECTORY
    out_dir = args.out / args.model.split("/")[-1] / track_dir / args.instruction / "steered" / method

    print(f"{args.track.upper()}: {len(pairs)} pairs, {len(sources)} source languages")
    print("Language activation layer: 14")
    print(f"Language activation alpha: {args.language_alpha}")
    print(f"Method: {method}")
    print(f"Output directory: {out_dir}")

    if args.dry_run:
        for s, t in pairs:
            print(f"  {s} -> {t}: alpha1={get_alpha(t)}, alpha2={get_alpha_2(t)}, alpha3={get_alpha_3(t)}, language_alpha={args.language_alpha if language_enabled else 0}")
        return 0

    #LOAD DIRECTIONS IF STEERING ENABLED
    direction = None
    direction_2 = None
    direction_3 = None

    def load_direction(path, layer):
        directions = np.load(path)
        if directions.ndim == 1:
            direction = directions
        elif directions.ndim == 2:
            if not 0 <= layer < directions.shape[0]:
                p.error(f"Layer must be between 0 and {directions.shape[0] - 1}")
            direction = directions[layer]
        else:
            p.error("Direction file must be a 1D vector or 2D layer-by-hidden matrix")
        return torch.tensor(direction, dtype=torch.float32)

    if steering_enabled_1:
        direction = load_direction(args.direction, args.layer)

    if steering_enabled_2:
        direction_2 = load_direction(args.direction_2, args.layer)

    if steering_enabled_3:
        direction_3 = load_direction(args.direction_3, args.layer_3)

    questions = load_questions(args.questions_dir, sources, args.num_questions)

    model = LLM(
        model=args.model,
        tensor_parallel_size=max(1, torch.cuda.device_count()),
        max_model_len=args.max_model_len,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
    )

    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=0)

    #APPLY INTERVENTIONS TO THEIR RESPECTIVE DECODER LAYERS
    hook_handles = []
    current_alphas = [0.0, 0.0, 0.0]

    #ACCESS INTERNAL PYTORCH MODEL
    worker_model = model.llm_engine.model_executor.driver_worker.model_runner.model
    layers = worker_model.model.layers

    #LANGUAGE ACTIVATION VECTOR AT LAYER 14
    language_direction = None
    language_layer = 14

    if language_enabled:
        if not 0 <= language_layer < len(layers):
            p.error(f"Language layer must be between 0 and {len(layers) - 1}")

        def language_steering_hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if language_direction is None:
                return output
            u = language_direction.to(device=hidden.device, dtype=hidden.dtype)
            u = u.reshape(*([1] * (hidden.ndim - 1)), -1)
            steered = hidden + args.language_alpha * u
            if isinstance(output, tuple):
                return (steered,) + output[1:]
            return steered

        # REGISTER LANGUAGE ACTIVATION HOOK FIRST
        hook_handles.append(layers[language_layer].register_forward_hook(language_steering_hook))

    #TYPOLOGY STEERING HOOKS
    def make_steering_hook(index, direction):
        def steering_hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            u = direction.to(device=hidden.device, dtype=hidden.dtype)
            u = u.reshape(*([1] * (hidden.ndim - 1)), -1)
            steered = hidden + current_alphas[index] * u
            if isinstance(output, tuple):
                return (steered,) + output[1:]
            return steered
        return steering_hook

    #CHECK FOR VALID LAYERS
    if direction is not None:
        if not 0 <= args.layer < len(layers):
            p.error(f"Layer must be between 0 and {len(layers) - 1}")
        hook_handles.append(layers[args.layer].register_forward_hook(make_steering_hook(0, direction)))

    if direction_2 is not None:
        if not 0 <= args.layer < len(layers):
            p.error(f"Layer must be between 0 and {len(layers) - 1}")
        hook_handles.append(layers[args.layer].register_forward_hook(make_steering_hook(1, direction_2)))

    if direction_3 is not None:
        if not 0 <= args.layer_3 < len(layers):
            p.error(f"Layer 3 must be between 0 and {len(layers) - 1}")
        hook_handles.append(layers[args.layer_3].register_forward_hook(make_steering_hook(2, direction_3)))

    try:
        for i, (src, tgt) in enumerate(pairs, 1):
            alpha = get_alpha(tgt)
            alpha_2 = get_alpha_2(tgt)
            alpha_3 = get_alpha_3(tgt)

            current_alphas[0] = alpha
            current_alphas[1] = alpha_2
            current_alphas[2] = alpha_3

            # LOAD TARGET-SPECIFIC LANGUAGE ACTIVATION VECTOR
            language_path = None
            if language_enabled:
                language_path = args.language_directions / f"{tgt}_normalized.npy"
                if not language_path.is_file():
                    p.error(f"Language direction file not found: {language_path}")
                language_direction = torch.tensor(np.load(language_path), dtype=torch.float32)

            path = out_dir / f"{src}_to_{tgt}.json"
            if path.exists():
                print(f"[{i}/{len(pairs)}] {src}->{tgt}: exists, skipping")
                continue

            prompts = build_prompts(questions[src], src, tgt, args.instruction)
            outputs = generate(model, prompts, params)

            write_json(path, {
                "source_language": src,
                "target_language": tgt,
                "model": args.model,
                "method": method,
                "track": args.track,
                "alpha": alpha,
                "alpha_2": alpha_2,
                "alpha_3": alpha_3,
                "steering_layer": args.layer if (steering_enabled_1 or steering_enabled_2) else None,
                "steering_layer_3": args.layer_3 if steering_enabled_3 else None,
                "direction_file": str(args.direction) if direction is not None else None,
                "direction_file_2": str(args.direction_2) if direction_2 is not None else None,
                "direction_file_3": str(args.direction_3) if direction_3 is not None else None,
                "language_alpha": args.language_alpha if language_enabled else None,
                "language_steering_layer": language_layer if language_enabled else None,
                "language_direction_file": str(language_path) if language_path is not None else None,
                "results": [
                    {
                        "question_idx": j,
                        "input": prompt,
                        "output": output,
                        "original_prompt": question,
                    }
                    for j, (question, prompt, output) in enumerate(zip(questions[src], prompts, outputs))
                ],
            })

            print(
                f"[{i}/{len(pairs)}] {src}->{tgt}: "
                f"alpha1={alpha}, alpha2={alpha_2}, alpha3={alpha_3}, "
                f"language_alpha={args.language_alpha if language_enabled else 0}, "
                f"{len(outputs)} generations -> {path}"
            )

    finally:
        for hook_handle in hook_handles:
            hook_handle.remove()

    print(f"\ndone -> {out_dir}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())