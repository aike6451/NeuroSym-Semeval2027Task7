#!/usr/bin/env python3
"""Extract layer-wise mean-pooled hidden states for WALS feature probing.

Example:
python probing/extract_hidden.py \
    --data data/tatoeba_85a.csv \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --out artifacts/wals_85a
"""

###IMPORTS
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    
    #Arguments for running file
    #Select model checkpoint to use
    p.add_argument(
        "-m", "--model",
        default="meta-llama/Llama-3.1-8B-Instruct",
    )
    
    #Select input and output paths
    p.add_argument(
        "--data", type=Path, required=True,
        help="Annotated Tatoeba CSV",
    )
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/wals_85a"),
    )
    
    #Select batch size, max token length
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-length", type=int, default=256)
    
    #Access model locally
    p.add_argument("--local-files-only", action="store_true")
    args = p.parse_args()

    #Stop early is batch size or max length is invalig
    if args.batch_size < 1 or args.max_length < 1:
        p.error("--batch-size and --max-length must be positive")
    
    #Stop early if CSV file is invalid
    if not args.data.is_file():
        p.error(f"CSV file not found: {args.data}")

    #Make output directory if it doesn't exist
    args.out.mkdir(parents=True, exist_ok=True)

    #Load CSV and confirm that it has required fields (columns)
    df = pd.read_csv(args.data)

    required = [
        "language",
        "tatoeba_lang_code",
        "sentence_id",
        "text",
        "wals_85A",
    ]
    
    #Return error if any fields are missing
    missing = set(required) - set(df.columns)
    if missing:
        p.error(f"CSV missing columns: {sorted(missing)}")

    #Remove unuseable rows if sentence text or WALS label missing
    df = df.dropna(subset=["text", "wals_85A"]).copy()
    
    #Convert fields to strings, strip whitespace
    for col in required:
        df[col] = df[col].astype(str).str.strip()

    #If WALS label is an empty string, remove
    df = df[
        df["text"].ne("")
        & df["wals_85A"].ne("")
    #Give remaining rows a fresh index
    ].reset_index(drop=True)

    #Return error if no useable rows in CSV
    if df.empty:
        p.error("No usable rows found in the CSV")

    #Sort by WALS label, map labels to interger values
    categories = sorted(df["wals_85A"].unique().tolist())
    label_to_id = {
        label: i for i, label in enumerate(categories)
    }
    df["label_id"] = df["wals_85A"].map(label_to_id).astype(int)

    #Import model and tokenizer
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    #Require python file to run on GPU
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Run this script on a GPU compute node."
        )

    #Allow code from model repository in not designated as local only
    load_kwargs = {
        "trust_remote_code": True,
    }
    if args.local_files_only:
        load_kwargs["local_files_only"] = True

    #Load selected model tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, **load_kwargs
    )
    
    #Pad short input on right, these will be ignored by pooling calculations
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    ###LOAD MODEL IN EVAL MODE, MOVE TO GPU
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        **load_kwargs,
    )
    model = model.to("cuda")
    model.eval()

    #FREEZE MODEL PARAMETERS
    for param in model.parameters():
        param.requires_grad_(False)

    #Print model layer and hidden dimensionality information
    #Index 0 is initial representaion of token embeddings + positionality before feeding into decoder. Adding 1 here to represent.
    #Remaining indices correspond to transformer block numbers in model
    n_layers = model.config.num_hidden_layers + 1
    hidden_size = model.config.hidden_size
    n = len(df)
    print(
        f"Model loaded: {n_layers} hidden-state outputs, "
        f"hidden size {hidden_size}",
        flush=True,
    )

    #Saved array will have shape NumSentences x LayersWithHiddenStateOutput x HiddenDimensionValue
    #Set output path for extracted hidden state array
    states_path = args.out / "hidden_states.npy"
    #Write to .npy file
    states = np.lib.format.open_memmap(
        states_path,
        mode="w+",
        dtype=np.float16,
        shape=(n, n_layers, hidden_size),
    )

    #Gather input tatoeba sentences, convert to python list
    texts = df["text"].tolist()

    #Iterate through list until end, at batch_size intervals
    for start in range(0, n, args.batch_size):
        end = min(start + args.batch_size, n)

        #Feed model only sentence text
        batch = tokenizer(
            texts[start:end],
            padding=True,
            #Truncate if too large, default 256 tokens
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        
        #Move batch to GPU
        batch = {
            key: value.to("cuda")
            for key, value in batch.items()
        }

        #Call .unsqueeze to extend shape to Batch x Tokens x 1.
        mask = batch["attention_mask"].unsqueeze(-1)
        
        #Set model to inference mode, run batches through
        #Set model to output hidden states from all layers, returned outputs.hidden_states will be tuple of tensors shaped Batch x Tokens x Hidden 
        with torch.inference_mode():
            outputs = model(
                **batch,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
            
            #Iterate over every hidden state tensor, with index starting at 0. Hidden is tensor containing representation per output.
            for layer_idx, hidden in enumerate(outputs.hidden_states):
                # Mean pooling over non-padding input tokens. This converts token reps for each sentence into a fixed-size vector
                pooled = (
                    #Exclude padding tokens, sum across token dimensions. Shape now changed to Batch x Hidden
                    (hidden.float() * mask).sum(dim=1)
                    #Divide by non-buffer token count to get mean-pooled representaion
                    / mask.sum(dim=1).clamp(min=1)
                )
                #Later probes will receive one vector per sentence per layer
                #Write current batch pooled vectors into array
                #Final array has mean-pooled representation of every sentence at every layer (+initial representation)
                states[start:end, layer_idx, :] = (
                    pooled.cpu().numpy().astype(np.float16)
                )

            del outputs

    states.flush()
    del states

    #Save a copy of processed CSV information with row order corresponding to hidden_states.npy.
    examples_path = args.out / "examples.csv"
    df.to_csv(examples_path, index=False)


    #Save session metadata, print to json
    metadata = {
        "model": args.model,
        "n_examples": n,
        "n_languages": int(df["language"].nunique()),
        "n_layers_including_embedding": n_layers,
        "hidden_size": hidden_size,
        "categories": categories,
        "label_to_id": label_to_id,
        "pooling": "mean over non-padding input tokens",
        "max_length": args.max_length,
        "storage_dtype": "float16",
    }

    with (args.out / "metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


    #Print session completion info with output paths and array shape
    print("\nExtraction complete.", flush=True)
    print(f"Hidden states: {states_path}", flush=True)
    print(f"Examples:      {examples_path}", flush=True)
    print(f"Metadata:      {args.out / 'metadata.json'}", flush=True)
    print(
        f"Array shape:   ({n}, {n_layers}, {hidden_size})",
        flush=True,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())