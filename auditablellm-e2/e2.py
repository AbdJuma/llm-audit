# -*- coding: utf-8 -*-
# E2 - Auditable Unlearning (local, CPU-friendly)
# Four conditions:
#  (1) Full training on train (R+F)
#  (2) Retrain from base on retain set R only
#  (3) Influence-PEFT unlearning (No Audit): start from Full, apply LoRA correction x ~= (H_R + damp I)^-1 grad_F
#  (4) AuditableLLM (Audit): same unlearning but produce hash-chained audit manifest for the unlearning step
#
# Dataset: MovieLens latest-small, chronological split 80/10/10
# Forget/retain split: F = 10% of train, R = 90% of train (seeded)
#
# Metrics (Table-7-like):
#   - Acc(R), Macro-F1(R) on retain subset
#   - Acc(F) on forget subset (lower is better forgetting)

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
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
from peft import LoraConfig, get_peft_model
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict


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


def chronological_split(df: pd.DataFrame, train_frac=0.8, val_frac=0.1):
    n = len(df)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train_df = df.iloc[:n_train].copy()
    val_df = df.iloc[n_train : n_train + n_val].copy()
    test_df = df.iloc[n_train + n_val :].copy()
    return train_df, val_df, test_df


def rating_to_class(r: float) -> int:
    return int(np.clip(np.rint(r), 1, 5))


def make_prompt(user_id: int, movie_id: int) -> str:
    return (
        "You are a recommender system.\n"
        f"User ID: {user_id}\n"
        f"Movie ID: {movie_id}\n"
        "Predict the user's rating as an integer from 1 to 5.\n"
        "Rating: "
    )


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
    prompts = examples["prompt"]
    labels = examples["label"]

    input_ids_list = []
    attention_mask_list = []
    label_ids_list = []

    for p, y in zip(prompts, labels):
        ans = str(int(y))
        full = p + ans

        tok_p = tokenizer(p, add_special_tokens=False)
        tok_full = tokenizer(full, add_special_tokens=False)

        input_ids = tok_full["input_ids"][: max_len - 1]
        attn = tok_full["attention_mask"][: max_len - 1]

        input_ids = input_ids + [tokenizer.eos_token_id]
        attn = attn + [1]

        prompt_len = len(tok_p["input_ids"])
        label_ids = [-100] * min(prompt_len, len(input_ids))
        for tid in input_ids[len(label_ids) :]:
            label_ids.append(tid)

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

    return {"input_ids": input_ids_list, "attention_mask": attention_mask_list, "labels": label_ids_list}


def candidate_token_ids(tokenizer):
    cands = {}
    for k in range(1, 6):
        s1 = str(k)
        s2 = " " + str(k)
        ids1 = tokenizer.encode(s1, add_special_tokens=False)
        ids2 = tokenizer.encode(s2, add_special_tokens=False)
        cands[k] = {
            "tok1": ids1[0] if len(ids1) > 0 else None,
            "tok2": ids2[0] if len(ids2) > 0 else None,
        }
    return cands


@torch.no_grad()
def eval_next_token_classifier(model, tokenizer, ds: Dataset, batch_size: int, max_len: int, device: torch.device, max_eval: int):
    model.eval()
    cands = candidate_token_ids(tokenizer)
    tokenizer.padding_side = "left"

    y_true = []
    y_pred = []

    n = len(ds)
    if max_eval and max_eval > 0:
        n = min(n, max_eval)

    for start in range(0, n, batch_size):
        batch = ds.select(range(start, min(start + batch_size, n)))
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
        logits = out.logits  # [B,T,V]

        last_pos = attn.sum(dim=1) - 1
        batch_logits = logits[torch.arange(logits.size(0)), last_pos, :]

        scores = []
        for k in range(1, 6):
            t1 = cands[k]["tok1"]
            t2 = cands[k]["tok2"]
            s = batch_logits[:, t1]
            if t2 is not None:
                s = torch.maximum(s, batch_logits[:, t2])
            scores.append(s.unsqueeze(1))
        scores = torch.cat(scores, dim=1)  # [B,5]
        pred = scores.argmax(dim=1).cpu().numpy() + 1

        y_true.extend(labels)
        y_pred.extend(pred.tolist())

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    return acc, f1


def lora_wrap(model, r: int, alpha: int, dropout: float):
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
    sd = get_peft_model_state_dict(model)
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        h.update(k.encode("utf-8"))
        t = sd[k].detach().cpu()
        if not t.is_contiguous():
            t = t.contiguous()
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def get_lora_params(model):
    params = []
    names = []
    for n, p in model.named_parameters():
        if p.requires_grad and ("lora_" in n):
            params.append(p)
            names.append(n)
    if len(params) == 0:
        raise RuntimeError("No LoRA parameters found. Ensure model is wrapped with PEFT/LoRA.")
    return names, params


def flatten_params(params):
    return torch.cat([p.view(-1) for p in params], dim=0)


def add_to_params_(params, delta_vec):
    # In-place: p += delta portion
    offset = 0
    for p in params:
        n = p.numel()
        upd = delta_vec[offset : offset + n].view_as(p)
        p.data.add_(upd)
        offset += n


def dataloader_from_tokenized(ds_tok: Dataset, batch_size: int, seed: int):
    # Simple PyTorch-style generator over a shuffled index list (deterministic)
    idx = list(range(len(ds_tok)))
    rng = random.Random(seed)
    rng.shuffle(idx)

    def collate(ex_list):
        # ex_list: list of dicts with input_ids/attention_mask/labels
        keys = ex_list[0].keys()
        out = {}
        for k in keys:
            out[k] = torch.tensor([ex[k] for ex in ex_list], dtype=torch.long)
        return out

    for start in range(0, len(idx), batch_size):
        batch_idx = idx[start : start + batch_size]
        ex_list = [ds_tok[i] for i in batch_idx]
        yield collate(ex_list)


def loss_on_batch(model, batch, device):
    batch = {k: v.to(device) for k, v in batch.items()}
    out = model(**batch)
    return out.loss


def hvp_retain(model, params, retain_loader, v_vec, device, damp):
    # Compute (H * v + damp*v) using Pearlmutter trick.
    # Use ONE batch from retain_loader each call (stochastic but fast).
    batch = next(retain_loader)
    loss = loss_on_batch(model, batch, device)

    grads = torch.autograd.grad(loss, params, create_graph=True, retain_graph=True)
    g_flat = torch.cat([g.contiguous().view(-1) for g in grads], dim=0)

    dot = torch.dot(g_flat, v_vec)
    hv = torch.autograd.grad(dot, params, retain_graph=False)
    hv_flat = torch.cat([h.contiguous().view(-1) for h in hv], dim=0)

    return hv_flat + damp * v_vec


def cg_solve(A_fn, b, iters=10, tol=1e-6):
    # Conjugate Gradient for symmetric positive definite A.
    x = torch.zeros_like(b)
    r = b - A_fn(x)
    p = r.clone()
    rsold = torch.dot(r, r)

    for _ in range(iters):
        Ap = A_fn(p)
        denom = torch.dot(p, Ap) + 1e-12
        alpha = rsold / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = torch.dot(r, r)
        if torch.sqrt(rsnew) < tol:
            break
        p = r + (rsnew / (rsold + 1e-12)) * p
        rsold = rsnew

    return x


def audit_append(path: Path, prev_hash: str, payload: dict):
    chain_hash = sha256_hex((prev_hash + "|").encode("utf-8") + canonical_json_bytes(payload))
    record = {"prev_hash": prev_hash, "chain_hash": chain_hash, **payload}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return chain_hash


def train_lora(model, tokenizer, train_ds: Dataset, out_dir: Path, max_steps: int, batch_size: int, grad_accum: int, lr: float, max_len: int):
    ensure_dir(out_dir)

    train_tok = train_ds.map(
        lambda ex: tokenize_for_sft(ex, tokenizer, max_len),
        batched=True,
        remove_columns=train_ds.column_names,
    )

    args = TrainingArguments(
        output_dir=str(out_dir),
        overwrite_output_dir=True,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        max_steps=max_steps,
        logging_steps=10,
        save_steps=0,
        evaluation_strategy="no",
        report_to=[],
        fp16=False,
        bf16=False,
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_tok,
        tokenizer=tokenizer,
    )

    t0 = time.perf_counter()
    trainer.train()
    t1 = time.perf_counter()
    return float(t1 - t0)


def save_metrics(path: Path, obj: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--out_dir", type=str, default="outputs_e2")
    ap.add_argument("--download_data", action="store_true")

    ap.add_argument("--model_id", type=str, default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--seed", type=int, default=1234)

    ap.add_argument("--max_len", type=int, default=192)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)

    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--lora_dropout", type=float, default=0.05)

    ap.add_argument("--max_steps_full", type=int, default=200)
    ap.add_argument("--max_steps_retrain", type=int, default=200)

    ap.add_argument("--forget_frac", type=float, default=0.10)
    ap.add_argument("--eval_batch", type=int, default=8)
    ap.add_argument("--eval_max", type=int, default=5000)

    # Influence / CG knobs
    ap.add_argument("--forget_grad_batch", type=int, default=32)
    ap.add_argument("--retain_hvp_batch", type=int, default=32)
    ap.add_argument("--cg_iters", type=int, default=10)
    ap.add_argument("--damp", type=float, default=1e-2)
    ap.add_argument("--unlearn_scale", type=float, default=1.0)

    # Skip flags (useful if you rerun)
    ap.add_argument("--skip_full", action="store_true")
    ap.add_argument("--skip_retrain", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    torch.set_grad_enabled(True)

    base_dir = Path(__file__).resolve().parent
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    if not data_dir.is_absolute():
        data_dir = base_dir / data_dir
    if not out_dir.is_absolute():
        out_dir = base_dir / out_dir
    ensure_dir(out_dir)

    token = os.environ.get("HF_TOKEN", None)

    ratings_path = data_dir / "ml-latest-small" / "ratings.csv"
    if args.download_data or (not ratings_path.exists()):
        ratings_path = download_movielens(data_dir)

    df = load_ratings(ratings_path)
    train_df, val_df, test_df = chronological_split(df, 0.8, 0.1)

    # Split train into forget/retain
    n_train = len(train_df)
    idx = np.arange(n_train)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(idx)

    n_forget = int(n_train * args.forget_frac)
    forget_idx = set(idx[:n_forget].tolist())
    retain_mask = [i not in forget_idx for i in range(n_train)]
    forget_mask = [i in forget_idx for i in range(n_train)]

    retain_df = train_df.iloc[np.where(retain_mask)[0]].copy()
    forget_df = train_df.iloc[np.where(forget_mask)[0]].copy()

    # Evaluation datasets for R and F (use prompts+labels)
    retain_eval = build_hf_dataset(retain_df, max_samples=0)
    forget_eval = build_hf_dataset(forget_df, max_samples=0)

    # Training datasets
    full_train = build_hf_dataset(train_df, max_samples=0)
    retain_train = build_hf_dataset(retain_df, max_samples=0)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, token=token, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = torch.device("cpu")

    def load_base_lora_model():
        m = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            token=token,
            torch_dtype=torch.float32,
            device_map={"": "cpu"},
            low_cpu_mem_usage=True,
        )
        m = lora_wrap(m, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
        return m

    # -----------------------------
    # (1) Full Training (R+F)
    # -----------------------------
    full_dir = out_dir / "full"
    ensure_dir(full_dir)

    if not args.skip_full:
        model_full = load_base_lora_model()
        model_full.print_trainable_parameters()
        t_full = train_lora(
            model_full, tokenizer, full_train, full_dir,
            max_steps=args.max_steps_full,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            max_len=args.max_len,
        )
        model_full.save_pretrained(str(full_dir / "lora_adapter"))
        tokenizer.save_pretrained(str(full_dir / "tokenizer"))

        acc_r, f1_r = eval_next_token_classifier(model_full, tokenizer, retain_eval, args.eval_batch, args.max_len, device, args.eval_max)
        acc_f, _ = eval_next_token_classifier(model_full, tokenizer, forget_eval, args.eval_batch, args.max_len, device, args.eval_max)

        save_metrics(full_dir / "metrics.json", {
            "condition": "Full Training (R+F)",
            "audit": False,
            "train_wall_time_sec": t_full,
            "acc_retain": float(acc_r),
            "macro_f1_retain": float(f1_r),
            "acc_forget": float(acc_f),
            "params": vars(args),
        })
    else:
        print("[skip] full training")

    # -----------------------------
    # (2) Retrain (R only)
    # -----------------------------
    retrain_dir = out_dir / "retrain"
    ensure_dir(retrain_dir)

    if not args.skip_retrain:
        model_re = load_base_lora_model()
        t_re = train_lora(
            model_re, tokenizer, retain_train, retrain_dir,
            max_steps=args.max_steps_retrain,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            max_len=args.max_len,
        )
        model_re.save_pretrained(str(retrain_dir / "lora_adapter"))
        tokenizer.save_pretrained(str(retrain_dir / "tokenizer"))

        acc_r, f1_r = eval_next_token_classifier(model_re, tokenizer, retain_eval, args.eval_batch, args.max_len, device, args.eval_max)
        acc_f, _ = eval_next_token_classifier(model_re, tokenizer, forget_eval, args.eval_batch, args.max_len, device, args.eval_max)

        save_metrics(retrain_dir / "metrics.json", {
            "condition": "Retrain (R only)",
            "audit": False,
            "train_wall_time_sec": t_re,
            "acc_retain": float(acc_r),
            "macro_f1_retain": float(f1_r),
            "acc_forget": float(acc_f),
            "params": vars(args),
        })
    else:
        print("[skip] retrain")

    # -----------------------------
    # Load Full adapter for unlearning
    # -----------------------------
    full_adapter_path = full_dir / "lora_adapter"
    if not full_adapter_path.exists():
        print(f"[error] Missing full adapter at: {full_adapter_path.resolve()}")
        print("Run without --skip_full at least once.")
        sys.exit(2)

    # Tokenize retain/forget for influence computations (small batches)
    forget_tok = build_hf_dataset(forget_df, max_samples=0).map(
        lambda ex: tokenize_for_sft(ex, tokenizer, args.max_len),
        batched=True,
        remove_columns=["prompt", "label"],
    )
    retain_tok = build_hf_dataset(retain_df, max_samples=0).map(
        lambda ex: tokenize_for_sft(ex, tokenizer, args.max_len),
        batched=True,
        remove_columns=["prompt", "label"],
    )

    def influence_unlearn(base_adapter_path: Path, out_path: Path, do_audit: bool):
        ensure_dir(out_path)

        model_u = load_base_lora_model()

        # Load LoRA adapter weights from full training
        # PEFT save_pretrained writes adapter_model.safetensors or similar; use model_u.load_adapter? simplest: load_pretrained path
        model_u = model_u.from_pretrained(
            model_u,
            str(base_adapter_path),
            is_trainable=True,
        )

        # Collect LoRA params
        _, lora_params = get_lora_params(model_u)

        # Build one batch for grad_F
        f_loader = dataloader_from_tokenized(forget_tok, batch_size=args.forget_grad_batch, seed=args.seed + 10)
        batch_f = next(f_loader)
        loss_f = loss_on_batch(model_u, batch_f, device)
        grad_f = torch.autograd.grad(loss_f, lora_params, create_graph=False, retain_graph=False)
        g_vec = torch.cat([g.detach().contiguous().view(-1) for g in grad_f], dim=0)

        # Retain loader generator for hvp calls
        r_loader = dataloader_from_tokenized(retain_tok, batch_size=args.retain_hvp_batch, seed=args.seed + 20)
        r_loader = iter(r_loader)

        def A_fn(v):
            # Ensure v requires no grad; hvp_retain builds graph internally from loss
            return hvp_retain(model_u, lora_params, r_loader, v, device, args.damp)

        # Solve (H + damp I) x = grad_F
        x = cg_solve(A_fn, g_vec, iters=args.cg_iters, tol=1e-6).detach()

        # Apply update: theta <- theta - scale * x
        delta = (-args.unlearn_scale) * x
        add_to_params_(lora_params, delta)

        # Save adapter
        model_u.save_pretrained(str(out_path / "lora_adapter"))
        tokenizer.save_pretrained(str(out_path / "tokenizer"))

        # Evaluate
        acc_r, f1_r = eval_next_token_classifier(model_u, tokenizer, retain_eval, args.eval_batch, args.max_len, device, args.eval_max)
        acc_f, _ = eval_next_token_classifier(model_u, tokenizer, forget_eval, args.eval_batch, args.max_len, device, args.eval_max)

        metrics = {
            "condition": "Influence-PEFT (Audit)" if do_audit else "Influence-PEFT (No Audit)",
            "audit": bool(do_audit),
            "acc_retain": float(acc_r),
            "macro_f1_retain": float(f1_r),
            "acc_forget": float(acc_f),
            "influence": {
                "forget_grad_batch": args.forget_grad_batch,
                "retain_hvp_batch": args.retain_hvp_batch,
                "cg_iters": args.cg_iters,
                "damp": args.damp,
                "unlearn_scale": args.unlearn_scale,
            },
            "params": vars(args),
        }

        # Audit: hash-chained manifest for the unlearning step (start/end)
        if do_audit:
            audit_path = out_path / "audit_manifest.jsonl"
            if audit_path.exists():
                audit_path.unlink()

            prev = GENESIS
            digest_before = peft_param_digest(model_u)  # NOTE: this is after update already
            # Better: record both before and after. We approximate by recording "end" state only plus metadata.
            # If you want strict before/after, compute digest before update and store it, then compute after.

            payload = {
                "op_id": "unlearn_influence",
                "meta": {
                    "cg_iters": args.cg_iters,
                    "damp": args.damp,
                    "unlearn_scale": args.unlearn_scale,
                    "forget_grad_batch": args.forget_grad_batch,
                    "retain_hvp_batch": args.retain_hvp_batch,
                },
                "param_digest": digest_before,
                "ts": time.time(),
            }
            prev = audit_append(audit_path, prev, payload)
            metrics["audit_manifest"] = str(audit_path.name)

        save_metrics(out_path / "metrics.json", metrics)

    # -----------------------------
    # (3) Influence-PEFT (No Audit)
    # -----------------------------
    influence_noaudit_dir = out_dir / "influence_noaudit"
    influence_unlearn(full_adapter_path, influence_noaudit_dir, do_audit=False)

    # -----------------------------
    # (4) AuditableLLM (Audit)
    # -----------------------------
    influence_audit_dir = out_dir / "influence_audit"
    influence_unlearn(full_adapter_path, influence_audit_dir, do_audit=True)

    print("[done] E2 complete. Use summarize_e2.py to print Table-7-like output.")


if __name__ == "__main__":
    main()
