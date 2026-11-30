import argparse
import csv
import gc
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
)
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
)

# ===================== CONFIG =====================

MODEL_NAME = "xlm-roberta-base"

CONFIGS = [(2e-5, 0.01)] + [
    (lr, wd)
    for lr in (1e-5, 3e-5)
    for wd in (0.0, 0.01, 0.05)
]

EPOCHS = 2
BATCH_SIZE = 16
MAX_LENGTH = 128

PRUNE_BELOW = 0.70
PRUNE_GAP = 0.05

METRICS = [
    "accuracy", "precision", "recall", "f1",
    "mcc", "roc_auc", "pr_auc",
    "news_f1", "reddit_f1",
    "news_en_f1", "news_ru_f1", "news_kk_f1",
    "reddit_en_f1", "reddit_ru_f1", "reddit_kk_f1",
]


# ===================== HELPERS =====================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def append_csv(path, row, columns):
    exists = path.exists() and path.stat().st_size > 0

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)

        if not exists:
            writer.writeheader()

        writer.writerow(row)
        f.flush()


def load_completed(path):
    if not path.exists() or path.stat().st_size == 0:
        return set()

    df = pd.read_csv(path)

    return {
        (
            round(float(row["lr"]), 9),
            round(float(row["weight_decay"]), 6)
        )
        for _, row in df.iterrows()
    }


def get_best_first_epoch(path):
    if not path.exists() or path.stat().st_size == 0:
        return -1.0

    df = pd.read_csv(path)
    scores = df.loc[df["epoch"] == 1, "f1"].dropna()

    return float(scores.max()) if len(scores) else -1.0


def save_combined_results(summary_path, pruned_path, output_path):
    frames = []

    for path, status in [
        (summary_path, "COMPLETE"),
        (pruned_path, "PRUNED"),
    ]:
        if path.exists() and path.stat().st_size > 0:
            df = pd.read_csv(path)
            df["status"] = status
            frames.append(df)

    if frames:
        pd.concat(
            frames, ignore_index=True
        ).sort_values("config").to_csv(
            output_path, index=False
        )


# ===================== DATASET =====================

class TextDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.encodings = tokenizer(
            df["text"].fillna("").astype(str).tolist(),
            truncation=True,
            max_length=MAX_LENGTH,
        )
        self.labels = df["label"].astype(int).tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {
            key: values[idx]
            for key, values in self.encodings.items()
        }
        item["labels"] = self.labels[idx]
        return item


# ===================== EVALUATION =====================

def evaluate(model, loader, val_df, amp_dtype):
    model.eval()

    y_true = []
    y_pred = []
    probabilities = []

    with torch.inference_mode():
        for batch in loader:
            labels = batch.pop("labels")

            inputs = {
                k: v.to("cuda", non_blocking=True)
                for k, v in batch.items()
            }

            with torch.autocast("cuda", dtype=amp_dtype):
                logits = model(**inputs).logits

            probs = logits.float().softmax(-1)[:, 1]

            probabilities.extend(probs.cpu().tolist())
            y_pred.extend((probs >= 0.5).int().cpu().tolist())
            y_true.extend(labels.tolist())

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    probabilities = np.asarray(probabilities)

    scores = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "roc_auc": roc_auc_score(
            y_true, probabilities
        ),
        "pr_auc": average_precision_score(
            y_true, probabilities
        ),
    }

    if "domain" in val_df.columns:
        domains = (
            val_df["domain"]
            .fillna("")
            .astype(str)
            .str.lower()
            .to_numpy()
        )

        for domain in ["news", "reddit"]:
            mask = domains == domain

            if mask.any():
                scores[f"{domain}_f1"] = f1_score(
                    y_true[mask],
                    y_pred[mask],
                    zero_division=0,
                )

        if "language" in val_df.columns:
            languages = (
                val_df["language"]
                .fillna("")
                .astype(str)
                .str.lower()
                .to_numpy()
            )

            for domain in ["news", "reddit"]:
                for language in ["en", "ru", "kk"]:
                    mask = (
                        (domains == domain)
                        & (languages == language)
                    )

                    if mask.any():
                        scores[f"{domain}_{language}_f1"] = (
                            f1_score(
                                y_true[mask],
                                y_pred[mask],
                                zero_division=0,
                            )
                        )

    return {k: float(v) for k, v in scores.items()}


# ===================== MAIN =====================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train",
        default="mixed_train_multilingual.csv",
    )
    parser.add_argument(
        "--val",
        default="mixed_val_multilingual.csv",
    )
    parser.add_argument(
        "--out",
        default="results",
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable")

    print("GPU:", torch.cuda.get_device_name(0))

    amp_dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    print("Mixed precision:", amp_dtype)

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_file = output_dir / "summary.csv"
    pruned_file = output_dir / "pruned_trials.csv"
    history_file = output_dir / "epoch_history.csv"
    combined_file = output_dir / "tuning_results.csv"

    checkpoint_dir = output_dir / "best_checkpoint"
    best_record_file = output_dir / "best_checkpoint_metrics.json"

    train_df = pd.read_csv(args.train)
    val_df = pd.read_csv(args.val)

    print("Train:", len(train_df))
    print("Validation:", len(val_df))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    collator = DataCollatorWithPadding(
        tokenizer,
        pad_to_multiple_of=8,
    )

    train_dataset = TextDataset(train_df, tokenizer)
    val_dataset = TextDataset(val_df, tokenizer)

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        pin_memory=True,
        num_workers=2,
    )

    del train_df
    gc.collect()

    # Restore previous results
    completed = load_completed(summary_file)
    previously_pruned = load_completed(pruned_file)

    best_first_epoch_f1 = get_best_first_epoch(history_file)

    best_overall = -1.0

    if best_record_file.exists() and checkpoint_dir.exists():
        with best_record_file.open(encoding="utf-8") as f:
            best_overall = float(json.load(f)["f1"])

    print(f"\nTotal configurations: {len(CONFIGS)}")
    print(f"Max epochs per configuration: {EPOCHS}")
    print(f"Prune below: {PRUNE_BELOW}")
    print(f"Prune gap: {PRUNE_GAP}")

    started = time.time()

    for config_number, (lr, wd) in enumerate(CONFIGS, start=1):

        config_key = (
            round(lr, 9),
            round(wd, 6),
        )

        if config_key in completed:
            print(f"\nSkipping completed config {config_number}")
            continue

        if config_key in previously_pruned:
            print(f"\nSkipping pruned config {config_number}")
            continue

        set_seed(42)

        generator = torch.Generator().manual_seed(42)

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=generator,
            collate_fn=collator,
            pin_memory=True,
            num_workers=2,
        )

        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME,
            num_labels=2,
        ).to("cuda")

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=wd,
        )

        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(amp_dtype == torch.float16),
        )

        best_trial_f1 = -1.0
        best_trial_epoch = 0
        best_trial_scores = None
        prune_reason = None

        print(
            f"\nCONFIG {config_number}/{len(CONFIGS)}"
            f" | LR={lr} | WD={wd}"
        )

        # ===================== TRAINING =====================

        for epoch in range(1, EPOCHS + 1):
            epoch_start = time.time()

            model.train()
            total_loss = 0.0

            progress = tqdm(
                train_loader,
                desc=f"Config {config_number} | Epoch {epoch}/{EPOCHS}",
            )

            for batch in progress:
                batch = {
                    k: v.to("cuda", non_blocking=True)
                    for k, v in batch.items()
                }

                optimizer.zero_grad(set_to_none=True)

                with torch.autocast("cuda", dtype=amp_dtype):
                    loss = model(**batch).loss

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite loss in config {config_number}"
                    )

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                scaler.step(optimizer)
                scaler.update()

                total_loss += loss.item()

            # ===================== VALIDATION =====================

            scores = evaluate(
                model,
                val_loader,
                val_df,
                amp_dtype,
            )

            elapsed = (time.time() - epoch_start) / 60

            print(
                f"\nEpoch {epoch}"
                f"\nTrain Loss: {total_loss / len(train_loader):.4f}"
                f"\nValidation F1: {scores['f1']:.4f}"
                f"\nReddit F1: {scores.get('reddit_f1', float('nan')):.4f}"
                f"\nTime: {elapsed:.1f} min"
            )

            history_row = {
                "config": config_number,
                "lr": lr,
                "weight_decay": wd,
                "epoch": epoch,
                "train_loss": total_loss / len(train_loader),
                "minutes": round(elapsed, 2),
                **scores,
            }

            append_csv(
                history_file,
                history_row,
                [
                    "config", "lr", "weight_decay",
                    "epoch", "train_loss", "minutes",
                    *METRICS,
                ],
            )

            if scores["f1"] > best_trial_f1:
                best_trial_f1 = scores["f1"]
                best_trial_epoch = epoch
                best_trial_scores = scores

            # ===================== CHECKPOINT =====================

            if scores["f1"] > best_overall:
                temp_dir = output_dir / "new_best_checkpoint"

                if temp_dir.exists():
                    shutil.rmtree(temp_dir)

                model.save_pretrained(temp_dir)
                tokenizer.save_pretrained(temp_dir)

                if checkpoint_dir.exists():
                    shutil.rmtree(checkpoint_dir)

                temp_dir.rename(checkpoint_dir)

                best_overall = scores["f1"]

                metadata = {
                    "config": config_number,
                    "lr": lr,
                    "weight_decay": wd,
                    "epoch": epoch,
                    **scores,
                }

                with best_record_file.open(
                    "w", encoding="utf-8"
                ) as f:
                    json.dump(metadata, f, indent=2)

                print(
                    f"NEW BEST CHECKPOINT: F1={best_overall:.4f}"
                )

            # ===================== PRUNING =====================

            if epoch == 1:

                if scores["f1"] < PRUNE_BELOW:
                    prune_reason = (
                        f"F1={scores['f1']:.4f} < {PRUNE_BELOW:.2f}"
                    )

                elif (
                    best_first_epoch_f1 >= 0
                    and scores["f1"] <
                    best_first_epoch_f1 - PRUNE_GAP
                ):
                    prune_reason = (
                        f"F1={scores['f1']:.4f} is more than "
                        f"{PRUNE_GAP:.2f} below best first-epoch F1"
                    )

                best_first_epoch_f1 = max(
                    best_first_epoch_f1,
                    scores["f1"],
                )

                if prune_reason:
                    print(
                        f"\nPRUNED CONFIG {config_number}: "
                        f"{prune_reason}"
                    )
                    break

        # ===================== SAVE TRIAL =====================

        summary_row = {
            "config": config_number,
            "lr": lr,
            "weight_decay": wd,
            "best_epoch": best_trial_epoch,
            **best_trial_scores,
        }

        summary_columns = [
            "config", "lr", "weight_decay",
            "best_epoch", *METRICS,
        ]

        if prune_reason:
            append_csv(
                pruned_file,
                {
                    **summary_row,
                    "pruned_after_epoch": 1,
                    "prune_reason": prune_reason,
                },
                summary_columns + [
                    "pruned_after_epoch",
                    "prune_reason",
                ],
            )

        else:
            append_csv(
                summary_file,
                summary_row,
                summary_columns,
            )

        save_combined_results(
            summary_file,
            pruned_file,
            combined_file,
        )

        del model, optimizer, scaler, train_loader

        gc.collect()
        torch.cuda.empty_cache()

    # ===================== FINAL RESULTS =====================

    print("\nGRID SEARCH FINISHED")
    print(
        "Total time:",
        round((time.time() - started) / 60, 1),
        "minutes",
    )

    print("Results:", combined_file)
    print("Best checkpoint:", checkpoint_dir)

    if best_record_file.exists():
        print("\nBest model metrics:")
        print(best_record_file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()