#!/usr/bin/env python3

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from clas import languages as L

###BUILD INSTRUCTIONS WITH BASELINE PROMPTING FORMAT
def build_instruction(question: str, target: str) -> str:
    return f"{question} Respond in {L.get(target).name}."

def build_chat_prompt(tokenizer, text: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
    )

###EXTRACT LAST HIDDEN STATE AT LAYER, FINAL NON-PADDED TOKEN
def extract_last_token_hidden_states(
    model, tokenizer, prompts: list, layer: int,
    batch_size: int, max_length: int, device: str,
):
    extracted = []

    for start in range(0, len(prompts), batch_size):
        batch = tokenizer(
            prompts[start:start + batch_size],
            padding=True, truncation=True,
            max_length=max_length, return_tensors="pt",
        )

        batch = {key: value.to(device) for key, value in batch.items()}
        last_positions = batch["attention_mask"].sum(dim=1) - 1

        with torch.inference_mode():
            outputs = model(
                **batch, output_hidden_states=True,
                use_cache=False, return_dict=True,
            )

            hidden = outputs.hidden_states[layer + 1]
            batch_indices = torch.arange(hidden.shape[0], device=hidden.device)
            last_hidden = hidden[batch_indices, last_positions, :]

            extracted.append(last_hidden.float().cpu().numpy())
            del outputs, hidden, last_hidden

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return np.concatenate(extracted, axis=0)
    

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)

    #MODEL
    p.add_argument("-m", "--model", default="meta-llama/Llama-3.1-8B-Instruct")

    #FLORES DATA
    p.add_argument("--questions-dir", type=Path, default=Path("data/train"),
                   help="Directory containing individual FLORES language .txt files.")
    p.add_argument("-k", "--num-questions", type=int, default=70,
                   help="Maximum number of FLORES sentences per source language.")

    #LAYER OF EXTRACTION
    p.add_argument("--layer", type=int, default=14,
                   help="Zero-indexed decoder block to extract.")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--local-files-only", action="store_true")

    #OUTPUT
    p.add_argument("--out", type=Path, default=Path("artifacts/language_vectors/flores/t1"))
    p.add_argument("--dry-run", action="store_true")

    args = p.parse_args()

    if args.batch_size < 1:
        p.error("--batch-size must be positive")
    if args.num_questions < 1:
        p.error("--num-questions must be positive")
    if args.max_length < 1:
        p.error("--max-length must be positive")
    if args.layer < 0:
        p.error("--layer must be non-negative")

    #GET TRACK 1 LANGUAGE PAIRS
    pairs = L.pairs("t1")
    sources = sorted({src for src, tgt in pairs})
    targets = sorted({tgt for src, tgt in pairs})

    print("Track: T1")
    print("Calibration dataset: FLORES-200")
    print(f"FLORES directory: {args.questions_dir}")
    print(f"Source languages: {len(sources)}")
    print(f"Target languages: {len(targets)}")
    print(f"Extraction layer: {args.layer}")
    print("Instruction: English (baseline setting)")

    for target in targets:
        print(f"  Target: {target} ({L.get(target).name})")

    if args.dry_run:
        return 0

    #LOAD FLORES SENTENCES
    questions = {}

    for src in sources:
        flores_path = args.questions_dir / f"{src}.txt"

        if not flores_path.exists():
            raise FileNotFoundError(f"Missing FLORES file for {src}: {flores_path}")

        with flores_path.open("r", encoding="utf-8") as f:
            sentences = [line.strip() for line in f if line.strip()]

        questions[src] = sentences[:args.num_questions]

        if not questions[src]:
            raise RuntimeError(f"No FLORES sentences found for {src}")

        print(f"  Loaded {len(questions[src])} FLORES sentences for {src}")

    calibration = {}

    for target in targets:
        calibration[target] = [
            {
                "source": src, "target": target, "question": question,
                "instructed": build_instruction(question, target),
            }
            for src, tgt in pairs if tgt == target
            for question in questions[src]
        ]

        print(f"{target}: {len(calibration[target])} calibration examples")

    #LOAD TOKENIZER AND MODEL
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run on a GPU compute node.")

    load_kwargs = {"trust_remote_code": True}
    if args.local_files_only:
        load_kwargs["local_files_only"] = True

    tokenizer = AutoTokenizer.from_pretrained(args.model, **load_kwargs)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, **load_kwargs,
    ).to("cuda")

    model.eval()

    for param in model.parameters():
        param.requires_grad_(False)

    n_layers = model.config.num_hidden_layers
    hidden_size = model.config.hidden_size

    if args.layer >= n_layers:
        p.error(f"Layer {args.layer} is invalid. Model has {n_layers} decoder blocks.")

    print(
        f"\nModel loaded: {args.model}"
        f"\nDecoder blocks: {n_layers}"
        f"\nHidden size: {hidden_size}"
        f"\nExtracting block: {args.layer}",
        flush=True,
    )

    #PREP OUTPUT DICTIONARY
    args.out.mkdir(parents=True, exist_ok=True)

    metadata = {
        "model": args.model,
        "track": "t1",
        "dataset": "FLORES-200",
        "dataset_directory": str(args.questions_dir),
        "layer": args.layer,
        "hf_hidden_state_index": args.layer + 1,
        "instruction": "english",
        "instruction_template": "Respond in {target_language_name}.",
        "extraction": "final non-padding prompt token",
        "pooling": "mean paired difference across examples",
        "hidden_size": hidden_size,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "num_questions_per_source": args.num_questions,
        "languages": {},
    }

    #DISTILL ONE VECTOR PER TARGET LANGUAGE
    for target in targets:
        examples = calibration[target]

        if not examples:
            print(f"WARNING: No examples for {target}, skipping.")
            continue

        print(f"\nDistilling {target} ({L.get(target).name})...", flush=True)

        baseline_prompts = [
            build_chat_prompt(tokenizer, ex["question"]) for ex in examples
        ]
        instructed_prompts = [
            build_chat_prompt(tokenizer, ex["instructed"]) for ex in examples
        ]

        baseline_hidden = extract_last_token_hidden_states(
            model, tokenizer, baseline_prompts, args.layer,
            args.batch_size, args.max_length, "cuda",
        )

        instructed_hidden = extract_last_token_hidden_states(
            model, tokenizer, instructed_prompts, args.layer,
            args.batch_size, args.max_length, "cuda",
        )

        #CALCULATE DIFFERENCES
        differences = instructed_hidden.astype(np.float32) - baseline_hidden.astype(np.float32)
        vector = differences.mean(axis=0)
        norm = float(np.linalg.norm(vector))

        if norm < 1e-12:
            raise RuntimeError(f"Near-zero activation vector for {target}")

        normalized_vector = vector / norm

        #SAVE VECTORS
        raw_path = args.out / f"{target}.npy"
        normalized_path = args.out / f"{target}_normalized.npy"

        np.save(raw_path, vector.astype(np.float32))
        np.save(normalized_path, normalized_vector.astype(np.float32))

        individual_norms = np.linalg.norm(differences, axis=1)

        metadata["languages"][target] = {
            "language_name": L.get(target).name,
            "n_examples": len(examples),
            "source_languages": sorted({ex["source"] for ex in examples}),
            "raw_vector": raw_path.name,
            "normalized_vector": normalized_path.name,
            "vector_norm": norm,
            "mean_individual_difference_norm": float(individual_norms.mean()),
            "std_individual_difference_norm": float(individual_norms.std()),
        }

        print(
            f"  Examples: {len(examples)}"
            f"\n  Vector norm: {norm:.6f}"
            f"\n  Mean individual difference norm: {individual_norms.mean():.6f}"
            f"\n  Saved: {raw_path}"
            f"\n  Saved: {normalized_path}",
            flush=True,
        )

        del baseline_hidden, instructed_hidden, differences

    #SAVE METADATE
    metadata_path = args.out / "metadata.json"

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("\nDistillation complete.", flush=True)
    print(f"Output directory: {args.out}")
    print(f"Metadata: {metadata_path}")
    print(f"Languages distilled: {len(metadata['languages'])}")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())