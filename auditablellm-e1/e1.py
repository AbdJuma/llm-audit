# -*- coding: utf-8 -*-
# E1 - Auditable fine-tuning (local, CPU-friendly)
# - MovieLens latest-small
# - Chronological split 80/10/10
# - Rating mapped to 1..5 classes (rounded, clipped)
# - LoRA fine-tuning with/without audit logging (hash-chained JSONL)
# - Validation metrics: Accuracy, Macro-F1

import argparse
import gzip
import hashlib
import json
import os
import random
import shutil
import time
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_callback import TrainerCallback
from peft import LoraConfig, get_peft_model
from peft.utils import get_peft_model_state_dict

GENESIS = "0" * 64
MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def canonical_json_bytes(obj) -> bytes:
    s = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return s.encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download_movielens(data_dir: Path) -> Path:
    ensure_dir(data_dir)
    zip_path = data_dir / "ml-latest-small.zip"
    target_folder = data_dir / "ml-latest-small"
    ratings_path = target_folder / "ratings.csv"

    if not zip_path.exists():
        print(f"[data] Downloading: {MOVIELENS_URL}")
        urlretrieve(MOVIELENS_URL, zip_path)

    if not ratings_path.exists():
        print(f"[data] Extracting: {zip_path}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)

    if not ratings_path.exists():
        raise FileNotFoundError(f"ratings.csv not found at {ratings_path.resolve()}")

    return ratings_path


def load_ratings(ratings_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(ratings_csv)
    required = {"userId", "movieId", "rating", "timestamp"}
    if not required.issubset(df.columns):
        raise ValueError(f"ratings.csv missing columns: {required - set(df.columns)}")
    df = df.sort_values("timestamp", ascending=True).reset_index(drop=True)
    return df


def rating_to_class(r: float) -> int:
    # MovieLens has 0.5 increments; paper uses 1..5
    # Map by rounding to nearest int, then clip.
    return int(np.clip(np.rint(r), 1, 5))


def make_prompt(user_id: int, movie_id: int) -> str:
    # Keep prompt short for CPU speed.
    return (
        "You are a recommender system.\n"
        f"User ID: {user_id}\n"
        f"Movie ID: {movie_id}\n"
        "Predict the user's rating as an integer from 1 to 5.\n"
        "Rating: "
    )


def chronological_split(df: pd.DataFrame, train_frac=0.8, val_frac=0.1):
    n = len(df)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train_df = df.iloc[:n_train].copy()
    val_df = df.iloc[n_train:n_train + n_val].copy()
    test_df = df.iloc[n_train + n_val:].copy()
    return train_df, val_df, test_df


def build_hf_dataset(df: pd.DataFrame, max_samples: int = 0) -> Dataset:
    if max_samples and max_samples > 0:
        df = df.iloc[:max_samples].copy()

    prompts = []
    labels = []
    for _, row in df.iterrows():
        y = rating_to_class(float(row["rating"]))
        prompts.append(make_prompt(int(row["userId"]), int(row["movieId"])))
        labels.append(y)

    return Dataset.from_dict({"prompt": prompts, "label": labels})


def tokenize_for_sft(examples, tokenizer, max_len: int):
    # Completion-style SFT: prompt + answer digit + eos
    prompts = examples["prompt"]
    labels = examples["label"]

    input_ids_list = []
    attention_mask_list = []
    label_ids_list = []

    for p, y in zip(prompts, labels):
        answer = str(int(y))
        full = p + answer

        tok_p = tokenizer(p, add_special_tokens=False)
        tok_full = tokenizer(full, add_special_tokens=False)

        input_ids = tok_full["input_ids"][: max_len - 1]  # reserve eos
        attn = tok_full["attention_mask"][: max_len - 1]

        input_ids = input_ids + [tokenizer.eos_token_id]
        attn = attn + [1]

        # Labels: mask prompt tokens, learn only answer token(s) + eos
        prompt_len = len(tok_p["input_ids"])
        label_ids = [-100] * min(prompt_len, len(input_ids))
        # Remaining tokens are answer + eos (if present)
        for tid in input_ids[len(label_ids):]:
            label_ids.append(tid)

        # Pad to max_len
        if len(input_ids) < max_len:
            pad_len = max_len - len(input_ids)
            input_ids = input_ids + [tokenizer.pad_token_id] * pad_len
            attn = attn + [0] * pad_len
            label_ids = label_ids + [-100] * pad_len
        else:
            input_ids = input_ids[:max_len]
            attn = attn[:max_len]
            label_ids = label_ids[:max_len]

        input_ids_list.append(input_ids)
        attention_mask_list.append(attn)
        label_ids_list.append(label_ids)

    return {
        "input_ids": input_ids_list,
        "attention_mask": attention_mask_list,
        "labels": label_ids_list,
    }


def candidate_token_ids(tokenizer):
    # Candidate tokens for "1".."5" and " 1".." 5" to be robust to tokenization.
    cands = {}
    for k in range(1, 6):
        s1 = str(k)
        s2 = " " + str(k)
        ids1 = tokenizer.encode(s1, add_special_tokens=False)
        ids2 = tokenizer.encode(s2, add_special_tokens=False)
        # Prefer single-token candidates; if multi-token, keep first token as approximation.
        cands[k] = {
            "ids1": ids1,
            "ids2": ids2,
            "tok1": ids1[0] if len(ids1) > 0 else None,
            "tok2": ids2[0] if len(ids2) > 0 else None,
        }
    return cands


@torch.no_grad()
def eval_next_token_classifier(model, tokenizer, ds: Dataset, batch_size: int, max_len: int, device: torch.device):
    model.eval()
    cands = candidate_token_ids(tokenizer)

    y_true = []
    y_pred = []

    # Left padding helps for last-position logits alignment
    tokenizer.padding_side = "left"

    for start in range(0, len(ds), batch_size):
        batch = ds.select(range(start, min(start + batch_size, len(ds))))
        prompts = batch["prompt"]
        labels = batch["label"]

        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)

        out = model(input_ids=input_ids, attention_mask=attn)
        logits = out.logits  # [B, T, V]

        # last token position per sample
        last_pos = attn.sum(dim=1) - 1  # [B]
        batch_logits = logits[torch.arange(logits.size(0)), last_pos, :]  # [B, V]

        # score each class by max of token("k") vs token(" k") first-token logits
        scores = []
        for k in range(1, 6):
            t1 = cands[k]["tok1"]
            t2 = cands[k]["tok2"]
            s = batch_logits[:, t1]
            if t2 is not None:
                s = torch.maximum(s, batch_logits[:, t2])
            scores.append(s.unsqueeze(1))
        scores = torch.cat(scores, dim=1)  # [B, 5]
        pred = scores.argmax(dim=1).cpu().numpy() + 1

        y_true.extend(labels)
        y_pred.extend(pred.tolist())

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    return acc, f1


def lora_wrap(model, r: int, alpha: int, dropout: float):
    # Llama-style target modules
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    return get_peft_model(model, cfg)


def peft_param_digest(model) -> str:
    # Hash only LoRA adapter state dict (small, consistent).
    sd = get_peft_model_state_dict(model)
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        h.update(k.encode("utf-8"))
        t = sd[k].detach().cpu()
        if not t.is_contiguous():
            t = t.contiguous()
        h.update(t.numpy().tobytes())
    return h.hexdigest()


class AuditCallback(TrainerCallback):
    def __init__(self, audit_path: Path):
        self.audit_path = audit_path
        ensure_dir(audit_path.parent)
        self.prev = GENESIS

        # open file handle once
        self.f = open(self.audit_path, "w", encoding="utf-8")

    def _chain_hash(self, prev_hash: str, payload: dict) -> str:
        blob = (prev_hash + "|").encode("utf-8") + canonical_json_bytes(payload)
        return sha256_hex(blob)

    def _append(self, record: dict):
        self.f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.f.flush()

    def on_step_end(self, args, state, control, **kwargs):
        # Commit each optimizer step (global_step increments after optimizer step)
        model = kwargs.get("model", None)
        if model is None:
            return control

        step = int(state.global_step)
        ts = time.time()

        digest = peft_param_digest(model)

        payload = {
            "op_id": "finetune",
            "meta": {
                "global_step": step,
                "epoch": float(state.epoch) if state.epoch is not None else None,
            },
            "param_digest": digest,
            "ts": ts,
        }

        chain_hash = self._chain_hash(self.prev, payload)
        record = {"prev_hash": self.prev, "chain_hash": chain_hash, **payload}
        self._append(record)
        self.prev = chain_hash

        return control

    def on_train_end(self, args, state, control, **kwargs):
        try:
            self.f.close()
        except Exception:
            pass
        return control


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--out_dir", type=str, default="outputs_e1")
    ap.add_argument("--download_data", action="store_true")

    ap.add_argument("--model_id", type=str, default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--max_steps", type=int, default=1000)
    ap.add_argument("--max_len", type=int, default=192)

    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=16)  # effective batch ~16
    ap.add_argument("--lr", type=float, default=2e-4)

    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--lora_dropout", type=float, default=0.05)

    ap.add_argument("--eval_batch", type=int, default=8)
    ap.add_argument("--train_max_samples", type=int, default=0)
    ap.add_argument("--val_max_samples", type=int, default=0)

    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--audit", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)

    base_dir = Path(__file__).resolve().parent
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    if not data_dir.is_absolute():
        data_dir = base_dir / data_dir
    if not out_dir.is_absolute():
        out_dir = base_dir / out_dir
    ensure_dir(out_dir)

    ratings_path = data_dir / "ml-latest-small" / "ratings.csv"
    if args.download_data or (not ratings_path.exists()):
        ratings_path = download_movielens(data_dir)

    df = load_ratings(ratings_path)
    train_df, val_df, test_df = chronological_split(df, 0.8, 0.1)

    train_ds = build_hf_dataset(train_df, max_samples=args.train_max_samples)
    val_ds = build_hf_dataset(val_df, max_samples=args.val_max_samples)

    # Tokenizer / model (CPU)
    token = os.environ.get("HF_TOKEN", None)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, token=token, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        token=token,
        torch_dtype=torch.float32,
        device_map={"": "cpu"},
        low_cpu_mem_usage=True,
    )

    model = lora_wrap(model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
    model.print_trainable_parameters()

    # Prepare tokenized training set
    train_tok = train_ds.map(
        lambda ex: tokenize_for_sft(ex, tokenizer, args.max_len),
        batched=True,
        remove_columns=train_ds.column_names,
    )

    # Training args
    run_name = "audited" if args.audit else "no_audit"
    out_run = out_dir / run_name
    ensure_dir(out_run)

    targs = TrainingArguments(
        output_dir=str(out_run),
        overwrite_output_dir=True,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        max_steps=args.max_steps,
        logging_steps=1,
        save_steps=0,
        evaluation_strategy="no",
        report_to=[],
        fp16=False,
        bf16=False,
        dataloader_num_workers=0,
    )

    callbacks = []
    if args.audit:
        audit_path = out_run / "audit_manifest.jsonl"
        callbacks.append(AuditCallback(audit_path))

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_tok,
        tokenizer=tokenizer,
        callbacks=callbacks,
    )

    # Eval before training (base model + LoRA untrained)
    device = torch.device("cpu")
    acc0, f10 = eval_next_token_classifier(model, tokenizer, val_ds, args.eval_batch, args.max_len, device)
    print(f"[val before] acc={acc0:.4f} macro_f1={f10:.4f}")

    # Train
    t0 = time.perf_counter()
    trainer.train()
    t1 = time.perf_counter()
    print(f"[train] wall_time_sec={(t1 - t0):.4f}")

    # Eval after training
    acc1, f11 = eval_next_token_classifier(model, tokenizer, val_ds, args.eval_batch, args.max_len, device)
    print(f"[val after ] acc={acc1:.4f} macro_f1={f11:.4f}")

    # Save LoRA adapters
    model.save_pretrained(str(out_run / "lora_adapter"))
    tokenizer.save_pretrained(str(out_run / "tokenizer"))
    print(f"[done] outputs at: {out_run.resolve()}")


if __name__ == "__main__":
    main()

