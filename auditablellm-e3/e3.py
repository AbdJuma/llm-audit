# -*- coding: utf-8 -*-
# E3 - Loss-based Membership Inference Robustness
# Members: forget set F (10% of train)
# Non-members: equal-sized sample from held-out test split
# Score: negative per-example loss (-loss)
# Threshold: calibrated on a disjoint calibration subset by maximizing attack accuracy
# Report: ROC-AUC, attack accuracy, membership advantage (TPR - FPR), averaged over runs

import argparse
import hashlib
import json
import os
import random
import time
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from peft import LoraConfig, get_peft_model


MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def download_movielens(data_dir: Path) -> Path:
    ensure_dir(data_dir)
    zip_path = data_dir / "ml-latest-small.zip"
    target_folder = data_dir / "ml-latest-small"
    ratings_path = target_folder / "ratings.csv"

    if not zip_path.exists():
        print("[data] downloading MovieLens-small")
        urlretrieve(MOVIELENS_URL, zip_path)

    if not ratings_path.exists():
        print("[data] extracting zip")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)

    if not ratings_path.exists():
        raise FileNotFoundError(f"ratings.csv not found at {ratings_path.resolve()}")

    return ratings_path


def load_ratings(ratings_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(ratings_csv)
    req = {"userId", "movieId", "rating", "timestamp"}
    if not req.issubset(df.columns):
        raise ValueError(f"ratings.csv missing columns: {req - set(df.columns)}")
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


def load_model_with_adapter(model_id: str, adapter_dir: Path, token: str | None, lora_r: int, lora_alpha: int, lora_dropout: float):
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Missing adapter dir: {adapter_dir.resolve()}")

    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        token=token,
        torch_dtype=torch.float32,
        device_map={"": "cpu"},
        low_cpu_mem_usage=True,
    )
    base = lora_wrap(base, r=lora_r, alpha=lora_alpha, dropout=lora_dropout)

    # PEFT supports loading adapters via from_pretrained on the PEFT model object
    peft_model = base.from_pretrained(base, str(adapter_dir), is_trainable=False)
    peft_model.eval()
    return peft_model


def build_examples(df: pd.DataFrame):
    # returns list of (prompt, label_int)
    out = []
    for _, row in df.iterrows():
        y = rating_to_class(float(row["rating"]))
        p = make_prompt(int(row["userId"]), int(row["movieId"]))
        out.append((p, y))
    return out


def encode_batch(tokenizer, prompts, labels, max_len: int):
    # Completion SFT style: prompt + answer + eos, labels masked on prompt
    input_ids_list = []
    attn_list = []
    labels_list = []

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
        lab = [-100] * min(prompt_len, len(input_ids))
        for tid in input_ids[len(lab):]:
            lab.append(tid)

        if len(input_ids) < max_len:
            pad = max_len - len(input_ids)
            input_ids = input_ids + [tokenizer.pad_token_id] * pad
            attn = attn + [0] * pad
            lab = lab + [-100] * pad
        else:
            input_ids = input_ids[:max_len]
            attn = attn[:max_len]
            lab = lab[:max_len]

        input_ids_list.append(input_ids)
        attn_list.append(attn)
        labels_list.append(lab)

    return (
        torch.tensor(input_ids_list, dtype=torch.long),
        torch.tensor(attn_list, dtype=torch.long),
        torch.tensor(labels_list, dtype=torch.long),
    )


@torch.no_grad()
def per_example_loss(model, tokenizer, examples, batch_size: int, max_len: int):
    # returns numpy array of per-example losses
    device = torch.device("cpu")
    losses = []

    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        prompts = [x[0] for x in batch]
        labels = [x[1] for x in batch]

        input_ids, attn, lab = encode_batch(tokenizer, prompts, labels, max_len)
        input_ids = input_ids.to(device)
        attn = attn.to(device)
        lab = lab.to(device)

        out = model(input_ids=input_ids, attention_mask=attn)
        logits = out.logits  # [B,T,V]

        # Shift for next-token prediction
        shift_logits = logits[:, :-1, :]
        shift_labels = lab[:, 1:]  # align with shift_logits
        # mask for labeled positions
        mask = shift_labels.ne(-100)

        # log softmax
        logp = torch.log_softmax(shift_logits, dim=-1)

        # gather logp for true labels (set dummy 0 where masked to avoid gather error)
        safe_labels = shift_labels.clone()
        safe_labels[~mask] = 0
        picked = logp.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)  # [B,T-1]

        nll = -picked
        nll = nll * mask.float()

        denom = mask.sum(dim=1).clamp(min=1)
        per = nll.sum(dim=1) / denom  # [B]
        losses.extend(per.detach().cpu().numpy().tolist())

    return np.array(losses, dtype=np.float64)


def split_calib_eval(scores, labels, calib_frac: float, rng: np.random.Generator):
    n = len(scores)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_cal = int(n * calib_frac)
    cal_idx = idx[:n_cal]
    ev_idx = idx[n_cal:]
    return (scores[cal_idx], labels[cal_idx]), (scores[ev_idx], labels[ev_idx])


def best_threshold_max_accuracy(scores, labels):
    # scores higher => member
    order = np.argsort(-scores)  # desc
    s = scores[order]
    y = labels[order].astype(np.int32)

    P = int(y.sum())
    N = int(len(y) - P)

    tp_prefix = np.cumsum(y)
    fp_prefix = np.cumsum(1 - y)

    # predict top k as member, rest as non-member
    # k ranges 0..len(y)
    # for k=0: tp=0, fp=0
    # for k=len: tp=P, fp=N
    best_acc = -1.0
    best_k = 0

    # k=0
    tn = N
    acc0 = (0 + tn) / (P + N + 1e-12)
    best_acc = acc0
    best_k = 0

    for k in range(1, len(y) + 1):
        tp = int(tp_prefix[k - 1])
        fp = int(fp_prefix[k - 1])
        fn = P - tp
        tn = N - fp
        acc = (tp + tn) / (P + N + 1e-12)
        if acc > best_acc:
            best_acc = acc
            best_k = k

    if best_k == 0:
        thr = float("inf")
    else:
        thr = s[best_k - 1]  # predict member if score >= thr
    return thr, float(best_acc)


def eval_attack(scores, labels, thr):
    pred = (scores >= thr).astype(np.int32)
    y = labels.astype(np.int32)

    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    acc = (tp + tn) / (tp + tn + fp + fn + 1e-12)
    tpr = tp / (tp + fn + 1e-12)
    fpr = fp / (fp + tn + 1e-12)
    adv = tpr - fpr

    # AUC expects labels in {0,1}
    auc = roc_auc_score(y, scores)

    return float(auc), float(acc), float(adv)


def save_json(p: Path, obj: dict):
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--out_dir", type=str, default="outputs_e3")
    ap.add_argument("--download_data", action="store_true")

    ap.add_argument("--e2_out_dir", type=str, required=True)

    ap.add_argument("--model_id", type=str, default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--seed", type=int, default=1234)

    ap.add_argument("--forget_frac", type=float, default=0.10)
    ap.add_argument("--mia_samples", type=int, default=0)  # 0 = use all possible
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--calib_frac", type=float, default=0.5)

    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=192)

    # LoRA shape must match E2
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--lora_dropout", type=float, default=0.05)

    args = ap.parse_args()
    set_seed(args.seed)

    base_dir = Path(__file__).resolve().parent
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    e2_dir = Path(args.e2_out_dir)

    if not data_dir.is_absolute():
        data_dir = base_dir / data_dir
    if not out_dir.is_absolute():
        out_dir = base_dir / out_dir
    if not e2_dir.is_absolute():
        e2_dir = base_dir / e2_dir

    ensure_dir(out_dir)

    token = os.environ.get("HF_TOKEN", None)

    ratings_path = data_dir / "ml-latest-small" / "ratings.csv"
    if args.download_data or (not ratings_path.exists()):
        ratings_path = download_movielens(data_dir)

    df = load_ratings(ratings_path)
    train_df, val_df, test_df = chronological_split(df, 0.8, 0.1)

    # build forget set F from train (seeded, same definition as E2)
    n_train = len(train_df)
    idx = np.arange(n_train)
    rng0 = np.random.default_rng(args.seed)
    rng0.shuffle(idx)
    n_forget = int(n_train * args.forget_frac)
    forget_idx = set(idx[:n_forget].tolist())

    forget_df = train_df.iloc[list(forget_idx)].copy()

    # members: F, non-members: sampled from test split
    members_all = build_examples(forget_df)
    nonmembers_all = build_examples(test_df)

    # size n per run
    max_n = min(len(members_all), len(nonmembers_all))
    if args.mia_samples and args.mia_samples > 0:
        max_n = min(max_n, args.mia_samples)
    if max_n < 50:
        raise ValueError(f"Too few MIA samples available: {max_n}")

    configs = [
        ("Full Training", e2_dir / "full" / "lora_adapter"),
        ("Retrain (R only)", e2_dir / "retrain" / "lora_adapter"),
        ("Influence-PEFT (No Audit)", e2_dir / "influence_noaudit" / "lora_adapter"),
        ("AuditableLLM (Audit)", e2_dir / "influence_audit" / "lora_adapter"),
    ]

    # tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, token=token, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    all_results = {}

    for name, adapter_path in configs:
        print(f"\n[model] {name}")
        model = load_model_with_adapter(
            args.model_id, adapter_path, token,
            lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout
        )

        run_metrics = []
        for r in range(args.runs):
            rng = np.random.default_rng(args.seed + 1000 + r)

            mem_idx = rng.choice(len(members_all), size=max_n, replace=False)
            non_idx = rng.choice(len(nonmembers_all), size=max_n, replace=False)

            members = [members_all[i] for i in mem_idx]
            nonmembers = [nonmembers_all[i] for i in non_idx]

            # compute per-example losses
            mem_loss = per_example_loss(model, tokenizer, members, args.batch_size, args.max_len)
            non_loss = per_example_loss(model, tokenizer, nonmembers, args.batch_size, args.max_len)

            # membership score = -loss (higher => more likely member)
            scores = np.concatenate([-mem_loss, -non_loss], axis=0)
            labels = np.concatenate([np.ones_like(mem_loss), np.zeros_like(non_loss)], axis=0)

            (sc_cal, y_cal), (sc_ev, y_ev) = split_calib_eval(scores, labels, args.calib_frac, rng)
            thr, cal_acc = best_threshold_max_accuracy(sc_cal, y_cal)
            auc, acc, adv = eval_attack(sc_ev, y_ev, thr)

            run_metrics.append({
                "run": int(r),
                "n_members": int(max_n),
                "n_nonmembers": int(max_n),
                "calib_acc": float(cal_acc),
                "threshold": float(thr) if np.isfinite(thr) else "inf",
                "auc": float(auc),
                "attack_acc": float(acc),
                "advantage": float(adv),
            })

            print(f"[run {r}] auc={auc:.4f} acc={acc:.4f} adv={adv:.4f}")

        # aggregate
        aucs = np.array([m["auc"] for m in run_metrics], dtype=np.float64)
        accs = np.array([m["attack_acc"] for m in run_metrics], dtype=np.float64)
        advs = np.array([m["advantage"] for m in run_metrics], dtype=np.float64)

        summary = {
            "condition": name,
            "adapter": str(adapter_path.resolve()),
            "runs": args.runs,
            "mia_samples_per_class": int(max_n),
            "mean": {
                "auc": float(aucs.mean()),
                "attack_acc": float(accs.mean()),
                "advantage": float(advs.mean()),
            },
            "std": {
                "auc": float(aucs.std(ddof=1)) if args.runs > 1 else 0.0,
                "attack_acc": float(accs.std(ddof=1)) if args.runs > 1 else 0.0,
                "advantage": float(advs.std(ddof=1)) if args.runs > 1 else 0.0,
            },
            "per_run": run_metrics,
            "params": vars(args),
        }

        all_results[name] = summary

        out_path = out_dir / safe_name(name) / "metrics.json"
        ensure_dir(out_path.parent)
        save_json(out_path, summary)
        print(f"[saved] {out_path.resolve()}")

    # combined
    save_json(out_dir / "all_metrics.json", all_results)
    print(f"\n[done] combined saved: {(out_dir / 'all_metrics.json').resolve()}")


def safe_name(s: str) -> str:
    return (
        s.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("-", "_")
        .replace("__", "_")
    )


if __name__ == "__main__":
    main()

