#!/usr/bin/env python3
"""Baseline generation with optional DiffMean and language activation steering."""

import argparse
from pathlib import Path

import numpy as np
import torch
from vllm import LLM, SamplingParams

from clas import languages as L
from clas.io_utils import load_questions, write_json

#ROLLBACK TO LEGACY VLLM FOR STEERING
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


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-m", "--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--track", default="t1", choices=["t1", "t2", "t3"])
    p.add_argument("--t3-target", default="ja", choices=L.T3_TARGETS)
    p.add_argument("--instruction", default="none", choices=list(INSTRUCTIONS))
    p.add_argument("--questions-dir", type=Path, default=Path("data/validation"))
    p.add_argument("--out", type=Path, default=Path("generations"))
    p.add_argument("-k", "--num-questions", type=int, default=70)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--dry-run", action="store_true")

    #NEW LANGUAGE ACTIVATION ARGUMENTS
    #PER-TARGET LANGUAGE DISTILLED VECTORS
    p.add_argument("--language-directions", type=Path, default=None,
                   help="Directory containing per-language normalized vectors")
    #LANGUAGE ACTIVATION STRENGTH
    p.add_argument("--language-alpha", type=float, default=1.0,
                   help="Language activation strength; 0.0 disables activation")

    #EXISTING TYPOLOGY STEERING ARGUMENTS
    #DIFFMEAN STEERING DIRECTION
    p.add_argument("--direction", type=Path, default=None,
                   help="Path to a saved DiffMean vector file (.npy)")
    #INTERVENTION LAYER
    p.add_argument("--layer", type=int, default=15,
                   help="Decoder layer to steer")
    #ALPHA VALUE
    p.add_argument("--alpha", type=float, default=0.0,
                   help="Typology steering strength; 0.0 disables steering")

    args = p.parse_args()

    pairs = L.pairs(args.track, args.t3_target)
    sources = sorted({s for s, _ in pairs})
    targets = sorted({t for _, t in pairs})
    track_dir = args.track if args.track != "t3" else f"t3/{args.t3_target}"

    #OUTPUT TO UNIQUE EXPERIMENT DIRECTORY
    method = (
        f"diffmean_layer{args.layer}_alpha{args.alpha}"
        if args.direction and args.alpha != 0
        else "baseline"
    )
    #APPLY ACTIVATION ONLY IF NO STEERING
    if args.language_directions and args.language_alpha != 0:
        method += f"_lav_layer14_alpha{args.language_alpha}"

    out_dir = (
        args.out / args.model.split("/")[-1] / track_dir
        / args.instruction / "steered" / method
    )

    print(f"{args.track.upper()}: {len(pairs)} pairs, {len(sources)} source languages")
    print(f"Language activation alpha: {args.language_alpha}; layer: 14")
    print(f"Typology steering alpha: {args.alpha}; layer: {args.layer}")

    #REQUIRE DIRECTION FILE FOR TYPOLOGY STEERING
    if args.alpha != 0 and args.direction is None:
        p.error("--direction is required when --alpha is nonzero")
        
    if args.language_alpha != 0 and args.language_directions is None:
        print("Language activation disabled: no --language-directions supplied")

    if args.dry_run:
        for s, t in pairs:
            print(f"  {s} -> {t}")
        return 0

    #IF TYPOLOGY STEERING ENABLED, LOAD DIRECTION FILE
    direction = None
    if args.alpha != 0:
        directions = np.load(args.direction)
        #DIRECTION MAY BE 1D STEERING FILE
        if directions.ndim == 1:
            direction = directions
        #OR 2D SET OF STEERING FILES
        elif directions.ndim == 2:
            #IF 2D, ENSURE LAYER IS VALID
            if not 0 <= args.layer < directions.shape[0]:
                p.error(f"Layer must be between 0 and {directions.shape[0] - 1}")
            direction = directions[args.layer]
        else:
            p.error("Direction file must be a 1D vector or 2D layer-by-hidden matrix")
        #CONVERT TO PYTORCH TENSOR
        direction = torch.tensor(direction, dtype=torch.float32)

    #LOAD QUESTION
    questions = load_questions(args.questions_dir, sources, args.num_questions)
    #INSTANTIATE MODEL, WITH CUDA IF AVAILABLE
    model = LLM(model=args.model, tensor_parallel_size=max(1, torch.cuda.device_count()),
                max_model_len=args.max_model_len, dtype="bfloat16",
                gpu_memory_utilization=args.gpu_memory_utilization, trust_remote_code=True)
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=0)

    #ACCESS INTERNAL PYTORCH MODEL
    worker_model = model.llm_engine.model_executor.driver_worker.model_runner.model
    #ACCESS DECODER LAYERS
    layers = worker_model.model.layers

    ###ACTIVATION VECTOR AT LAYER 14
    language_direction = None
    language_hook_handle = None

    if args.language_directions is not None and args.language_alpha != 0:

        language_layer = 14

        if not 0 <= language_layer < len(layers):
            p.error(f"Language layer must be between 0 and {len(layers) - 1}")

        #INSTANTIATE LANGUAGE ACTIVATION HOOK
        def language_steering_hook(module, inputs, output):
            # ACCESS HIDDEN REPRESENTATION OUTPUT OF THAT LAYER
            hidden = output[0] if isinstance(output, tuple) else output

            if language_direction is None:
                return output
            u = language_direction.to(device=hidden.device, dtype=hidden.dtype)
            
            #BROADCAST STEERING VECTOR TO HIDDEN DIMENSIONS
            u = u.reshape(*([1] * (hidden.ndim - 1)), -1)
            # APPLY ACTIVATION
            steered = hidden + args.language_alpha * u
            # PASS ON THROUGH MODEL IN SAME FORMAT
            if isinstance(output, tuple):
                return (steered,) + output[1:]
            return steered
            
        # CALL HOOK AT LAYER 14
        language_hook_handle = layers[language_layer].register_forward_hook(language_steering_hook)

    ###TYPOLOGY STEERING AT INTERVENTION LAYER

    if direction is not None:

        #ENSURE VALID LAYER
        if not 0 <= args.layer < len(layers):
            p.error(f"Layer must be between 0 and {len(layers) - 1}")

        #INSTANTIATE STEERING HOOK
        def steering_hook(module, inputs, output):
            # ACCESS HIDDEN REPRESENTATION OUTPUT OF THAT LAYER
            hidden = output[0] if isinstance(output, tuple) else output
            u = direction.to(device=hidden.device, dtype=hidden.dtype)
            #BROADCAST STEERING VECTOR TO HIDDEN DIMENSIONS
            u = u.reshape(*([1] * (hidden.ndim - 1)), -1)
            #APPLY STEERING OPERATION MODULATED BY ALPHA
            steered = hidden + args.alpha * u
            #PASS ON THROUGH MODEL IN SAME FORMAT
            if isinstance(output, tuple):
                return (steered,) + output[1:]
            return steered
        #CALL STEERING HOOK AT INTENDED LAYER
        hook_handle = layers[args.layer].register_forward_hook(steering_hook)
    else:
        hook_handle = None

    try:
        for i, (src, tgt) in enumerate(pairs, 1):

            #POINT TO TARGET-SPECIFIC NORMALIZED ACTIVATION FILES
            if args.language_directions is not None and args.language_alpha != 0:
                language_path = (args.language_directions / f"{tgt}_normalized.npy")
                if not language_path.is_file():
                    p.error(f"Language direction file not found: {language_path}")

                language_direction = torch.tensor(np.load(language_path),dtype=torch.float32)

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
                # APPEND EXTRA METADATA TO OUTPUT
                "alpha": args.alpha,
                "steering_layer": args.layer if direction is not None else None,
                "direction_file": str(args.direction) if direction is not None else None,
                "language_alpha": args.language_alpha if language_direction is not None else None,
                "language_steering_layer": 14 if language_direction is not None else None,
                "language_direction_file": (
                    str(args.language_directions / f"{tgt}_normalized.npy")
                    if language_direction is not None else None
                ),
                "results": [
                    {
                        "question_idx": j,
                        "input": prompt,
                        "output": output,
                        "original_prompt": question,
                    }
                    for j, (question, prompt, output) in enumerate(
                        zip(questions[src], prompts, outputs)
                    )
                ],
            })

            print(f"[{i}/{len(pairs)}] {src}->{tgt}: {len(outputs)} generations -> {path}")

    #FORWARD HOOK CLEANUP
    finally:
        if hook_handle is not None:
            hook_handle.remove()
        if language_hook_handle is not None:
            language_hook_handle.remove()

    print(f"\ndone -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())