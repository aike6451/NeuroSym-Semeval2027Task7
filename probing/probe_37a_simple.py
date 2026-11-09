#!/usr/bin/env python3
"""Pairwise language-held-out probing and DiffMean for WALS 37A.

Sample run line:
python probing/probe_37a_simple.py \
    --data-dir artifacts/wals_37a \
    --out artifacts/simple_probe_37a \
"""

###IMPORTS
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.preprocessing import StandardScaler

#Define classes for major categories of the typological feature
def category(label):
    label = str(label).strip()
    if label.startswith("1."):
        return "definite"
    if label.startswith("5."):
        return "indefinite"
    return None

#Define Main
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    
    #Define file input, output
    parser.add_argument(
        "--data-dir", type=Path, default=Path("artifacts/wals_37a")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/simple_probe_37a")
    )
    args = parser.parse_args()
    
    #Directions, steering vectors
    args.out.mkdir(parents=True, exist_ok=True)
    directions_dir = args.out / "directions"
    directions_dir.mkdir(parents=True, exist_ok=True)

    #Load processed CSV and hidden states
    original_df = pd.read_csv(args.data_dir / "examples.csv")
    states = np.load(
        args.data_dir / "hidden_states.npy", mmap_mode="r"
    )

    #Check .npy array and CSV have correct shapes
    if states.ndim != 3 or len(original_df) != states.shape[0]:
        raise ValueError("CSV and hidden-state rows do not match")

    #Check CSV has correct fields
    required = {"language", "wals_37A"}
    if not required.issubset(original_df.columns):
        raise ValueError(f"CSV must contain {sorted(required)}")

    original_rows = np.arange(len(original_df))
    df = original_df.reset_index(drop=True)

    #Remove labels not considered
    all_labels = df["wals_37A"].map(category)
    valid = all_labels.notna().to_numpy()
    original_rows = original_rows[valid]
    
    #Produce alligned array with only valid examples and languages
    df = df.loc[valid].reset_index(drop=True)
    labels = all_labels.loc[valid].to_numpy()
    languages = df["language"].astype(str).to_numpy()

    #Create list dividing languages into the classes considered
    classes = ("definite", "indefinite")
    definite_langs = sorted(set(languages[labels == classes[0]]))
    indefinite_langs = sorted(set(languages[labels == classes[1]]))

    #Make sure there's enough for pairwise evaluation
    if len(definite_langs) < 2 or len(indefinite_langs) < 2:
        raise ValueError("Need at least two languages per class")
        
    #Prepare to iterate layer-wise, instantiate results
    n_layers, hidden_size = states.shape[1:]
    fold_results = []
    
    #Generate every combination of all opposing languages
    folds = list(itertools.product(definite_langs, indefinite_langs))

    ###ITERATE TRAINING OVER ALL PAIRS
    for fold_num, (held_definite, held_indefinite) in enumerate(folds):
        fold_id = f"{held_definite}_vs_{held_indefinite}"

        #Hold out pair of languages as test set, train on all remaining languages
        #This tests if the feature info can be recovered from held-out languages not seen in training
        test_mask = np.isin(languages, [held_definite, held_indefinite])
        train_mask = ~test_mask

        y_train = labels[train_mask]
        y_test = labels[test_mask]
        train_languages = sorted(set(languages[train_mask]))

        #Raise error if both classes not represented in train and test tests
        if set(y_train) != set(classes) or set(y_test) != set(classes):
            raise ValueError(f"{fold_id}: training or test set lacks a class")

        # Store one DiffMean direction for every layer in this fold.
        vectors = np.zeros((n_layers, hidden_size), dtype=np.float32)

        #Per layer, extract hidden reps, divide into test and train sets
        for layer in range(n_layers):
            X = np.asarray(
                states[original_rows, layer, :], dtype=np.float32
            )
            X_train, X_test = X[train_mask], X[test_mask]

            # Fit scaling on training examples only.
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

            #Train linear probe, eval on held-out pair test set
            probe = LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42,
            )  
            probe.fit(X_train, y_train)
            pred = probe.predict(X_test)

            #Store eval results with Accuracy, Balanced Acc, and MacroF1
            fold_results.append({
                "fold": fold_id,
                "heldout_definite_language": held_definite,
                "heldout_indefinite_language": held_indefinite,
                "layer": layer,
                "accuracy": accuracy_score(y_test, pred),
                "balanced_accuracy": balanced_accuracy_score(y_test, pred),
                "macro_f1": f1_score(
                    y_test, pred, labels=list(classes),
                    average="macro", zero_division=0,
                ),
                "n_train": len(y_train),
                "n_test": len(y_test),
            })

            ###CALCULATE DIFFMEAN USING TRAIN LANGUAGES
            class_means = {}
            #Per-class
            for cls in classes:
                lang_means = []
                #Per train language, gather all samples
                for lang in train_languages:
                    mask = (languages == lang) & (labels == cls)
                    #Generate one mean hidden-state vector
                    if mask.any():
                        rows = original_rows[mask]
                        mean = np.asarray(
                            states[rows, layer, :], dtype=np.float32
                        ).mean(axis=0)
                        lang_means.append(mean)
                #Raise error if no samples for a class
                if not lang_means:
                    raise ValueError(
                        f"{fold_id}, layer {layer}: no examples for {cls}"
                    )

                #Generate one mean hidden-state vector per class
                #This is a language-balanced DiffMean
                class_means[cls] = np.stack(lang_means).mean(axis=0)
            
            #Derive direction - Vector for difference between classes in model representation space
            #Positive direction is towards prepositions.
            direction = (
                class_means["definite"]
                - class_means["definite"]
            )

            #Normalize vector length, store for this layer
            #This will be used for later steering experiments
            norm = np.linalg.norm(direction)
            if norm > 1e-8:
                direction /= norm

            vectors[layer] = direction

        #Save set of layer-wise directions for this pair holdout as a distinct file, for later steering experiments
        np.save(directions_dir / f"{fold_id}.npy", vectors)

    # Save metrics for every language pair and layer.
    results = pd.DataFrame(fold_results)
    results.to_csv(args.out / "fold_layer_metrics.csv", index=False)

    #Generate summary which averages all holdout pairs per-layer. Compares average performance per layer
    summary = (
        results.groupby("layer")
        .agg(
            mean_accuracy=("accuracy", "mean"),
            std_accuracy=("accuracy", "std"),
            mean_balanced_accuracy=("balanced_accuracy", "mean"),
            std_balanced_accuracy=("balanced_accuracy", "std"),
            mean_macro_f1=("macro_f1", "mean"),
            std_macro_f1=("macro_f1", "std"),
        )
        .reset_index()
    )

    #Save summary to CSV
    summary.to_csv(args.out / "layer_summary.csv", index=False)

if __name__ == "__main__":
    main()