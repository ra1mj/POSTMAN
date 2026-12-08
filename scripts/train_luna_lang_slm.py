"""Train LunaLangSLM: Offline ~8M-param Small Language-to-Motion Transformer on GPU."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from postman.tasks.industrial_cell.lang_slm import (
    DEFAULT_SLM_CHECKPOINT,
    BilingualMotionTokenizer,
    LunaLangMotionTransformer,
    LunaLangSLMConfig,
    LunaSLMRuntime,
    compute_slm_loss,
)
from postman.tasks.industrial_cell.lang_slm_dataset import (
    MAX_KEYFRAMES,
    OOD_EVAL_PROMPTS,
    LunaSLMDataset,
    collate_slm_batch,
    generate_slm_samples,
)


def evaluate_epoch(
    model: LunaLangMotionTransformer,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    sums = {"loss": 0.0, "cmd_mae": 0.0, "dur_loss": 0.0, "stop_acc": 0.0, "tag_loss": 0.0}
    n_batches = 0
    with torch.no_grad():
        for batch in loader:
            tokens = batch["tokens"].to(device, non_blocking=True)
            pad_mask = batch["pad_mask"].to(device, non_blocking=True)
            cmd = batch["cmd"].to(device, non_blocking=True)
            dur = batch["dur"].to(device, non_blocking=True)
            blend = batch["blend"].to(device, non_blocking=True)
            length = batch["length"].to(device, non_blocking=True)
            tags = batch["tags"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = model(tokens, pad_mask, cmd, dur, blend, input_noise_std=0.0)
                _, m = compute_slm_loss(pred, cmd, dur, blend, length, tags)
            for k in sums:
                sums[k] += m[k]
            n_batches += 1
    return {k: v / max(1, n_batches) for k, v in sums.items()}


def evaluate_autoregressive_rollout(
    runtime: LunaSLMRuntime,
    val_samples: list[Any],
    *,
    max_check: int = 400,
) -> dict[str, float]:
    """Measure true free-running autoregressive keyframe error (no teacher forcing)."""
    exact_len_ok = 0
    within_1_len = 0
    cmd_maes: list[float] = []
    dur_maes: list[float] = []
    t0 = time.perf_counter()

    subset = val_samples[:max_check]
    for s in subset:
        out = runtime.predict_keyframes(s.text)
        pred_cmd = out["cmds"].numpy()
        pred_dur = out["durs"]
        gt_k = len(s.cmds)
        pr_k = len(pred_cmd)
        if pr_k == gt_k:
            exact_len_ok += 1
        if abs(pr_k - gt_k) <= 1:
            within_1_len += 1
        k_cmp = min(gt_k, pr_k)
        cmd_maes.append(float(abs(pred_cmd[:k_cmp] - s.cmds[:k_cmp]).mean()))
        dur_maes.append(
            float(sum(abs(pred_dur[i] - float(s.durs[i])) for i in range(k_cmp)) / k_cmp)
        )

    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(subset))
    return {
        "ar_exact_len_acc": round(exact_len_ok / max(1, len(subset)), 4),
        "ar_within1_len_acc": round(within_1_len / max(1, len(subset)), 4),
        "ar_cmd_mae": round(sum(cmd_maes) / max(1, len(cmd_maes)), 4),
        "ar_dur_mae_s": round(sum(dur_maes) / max(1, len(dur_maes)), 4),
        "mean_inference_ms": round(dt_ms, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LunaLangSLM Small Language-to-Motion Model")
    parser.add_argument("--train-samples", type=int, default=64000)
    parser.add_argument("--val-samples", type=int, default=3200)
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--enc-layers", type=int, default=4)
    parser.add_argument("--dec-layers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output", type=Path, default=DEFAULT_SLM_CHECKPOINT)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("outputs/luna_industrial_cell/luna_lang_slm_report.json"),
    )
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)

    t_start = time.perf_counter()
    print(
        f"[SLM] Generating {args.train_samples} train + {args.val_samples} val bilingual samples..."
    )
    train_samples = generate_slm_samples(args.train_samples, seed=20261207)
    val_samples = generate_slm_samples(args.val_samples, seed=99887766)

    tokenizer = BilingualMotionTokenizer.build_from_texts(
        [s.text for s in train_samples], min_freq=2, max_vocab=3200, max_len=128
    )
    print(
        f"[SLM] Built BilingualMotionTokenizer: vocab_size={tokenizer.vocab_size} "
        f"(incl. 256 UTF-8 byte fallback)"
    )

    train_ds = LunaSLMDataset(train_samples, tokenizer, max_keyframes=MAX_KEYFRAMES)
    val_ds = LunaSLMDataset(val_samples, tokenizer, max_keyframes=MAX_KEYFRAMES)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_slm_batch,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_slm_batch,
    )

    cfg = LunaLangSLMConfig(
        vocab_size=tokenizer.vocab_size,
        max_text_len=tokenizer.max_len,
        max_keyframes=MAX_KEYFRAMES,
        d_model=args.d_model,
        nhead=8,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        dim_feedforward=args.d_model * 4,
        dropout=0.10,
    )
    model = LunaLangMotionTransformer(cfg).to(device)
    n_params = model.count_parameters()
    print(
        f"[SLM] LunaLangMotionTransformer initialized on {device}: "
        f"{n_params / 1e6:.2f}M parameters ({n_params:,})"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.98)
    )
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(100, int(0.06 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1.0, float(total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    best_val_loss = float("inf")
    best_metrics: dict[str, float] = {}
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tr_sums = {"loss": 0.0, "cmd_mae": 0.0, "stop_acc": 0.0}
        n_tr = 0
        # Ramp decoder input noise gently to eliminate autoregressive exposure bias
        noise_std = 0.015 + 0.025 * min(1.0, epoch / max(1, args.epochs * 0.5))

        for batch in train_loader:
            tokens = batch["tokens"].to(device, non_blocking=True)
            pad_mask = batch["pad_mask"].to(device, non_blocking=True)
            cmd = batch["cmd"].to(device, non_blocking=True)
            dur = batch["dur"].to(device, non_blocking=True)
            blend = batch["blend"].to(device, non_blocking=True)
            length = batch["length"].to(device, non_blocking=True)
            tags = batch["tags"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = model(tokens, pad_mask, cmd, dur, blend, input_noise_std=noise_std)
                loss, m = compute_slm_loss(pred, cmd, dur, blend, length, tags)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            tr_sums["loss"] += m["loss"]
            tr_sums["cmd_mae"] += m["cmd_mae"]
            tr_sums["stop_acc"] += m["stop_acc"]
            n_tr += 1

        val_m = evaluate_epoch(model, val_loader, device)
        ep_sec = time.perf_counter() - ep_t0
        tr_loss = tr_sums["loss"] / max(1, n_tr)
        tr_mae = tr_sums["cmd_mae"] / max(1, n_tr)

        row = {
            "epoch": epoch,
            "train_loss": round(tr_loss, 4),
            "train_cmd_mae": round(tr_mae, 4),
            "val_loss": round(val_m["loss"], 4),
            "val_cmd_mae": round(val_m["cmd_mae"], 4),
            "val_stop_acc": round(val_m["stop_acc"], 4),
            "lr": round(optimizer.param_groups[0]["lr"], 6),
        }
        history.append(row)

        saved_mark = ""
        if val_m["loss"] < best_val_loss:
            best_val_loss = val_m["loss"]
            best_metrics = dict(val_m)
            rt = LunaSLMRuntime(
                model,
                tokenizer,
                device=device,
                metadata={
                    "params": n_params,
                    "train_samples": args.train_samples,
                    "val_samples": args.val_samples,
                    "best_epoch": epoch,
                    "val_metrics": best_metrics,
                },
            )
            rt.save(args.output)
            saved_mark = " *BEST*"

        if epoch == 1 or epoch % 4 == 0 or epoch == args.epochs or saved_mark:
            print(
                f"[SLM] Ep {epoch:02d}/{args.epochs} ({ep_sec:.1f}s) | "
                f"tr_loss={tr_loss:.4f} tr_mae={tr_mae:.4f} | "
                f"val_loss={val_m['loss']:.4f} val_mae={val_m['cmd_mae']:.4f} "
                f"stop_acc={val_m['stop_acc'] * 100:.2f}%{saved_mark}"
            )

    # Load best checkpoint and run true autoregressive + OOD paraphrase evaluation
    best_rt = LunaSLMRuntime.load(args.output, device=device)
    ar_metrics = evaluate_autoregressive_rollout(best_rt, val_samples, max_check=400)
    print(f"[SLM] Free-running Autoregressive Val Metrics: {ar_metrics}")

    ood_results: list[dict[str, Any]] = []
    ood_tag_hits = 0
    for prompt, expected_tags in OOD_EVAL_PROMPTS:
        out = best_rt.predict_keyframes(prompt)
        pred_tags = out["predicted_tags"]
        hit = any(t in pred_tags for t in expected_tags)
        if hit:
            ood_tag_hits += 1
        ood_results.append(
            {
                "prompt": prompt,
                "expected_tags": list(expected_tags),
                "predicted_tags": pred_tags,
                "num_keyframes": int(out["cmds"].shape[0]),
                "total_dur_s": round(sum(out["durs"]), 2),
                "hit": hit,
            }
        )
        print(
            f"  [OOD {'OK' if hit else 'MISS'}] {prompt} -> "
            f"K={out['cmds'].shape[0]} ({sum(out['durs']):.1f}s), tags={pred_tags}"
        )

    ood_acc = ood_tag_hits / max(1, len(OOD_EVAL_PROMPTS))
    total_sec = time.perf_counter() - t_start
    best_rt.metadata["ar_val_metrics"] = ar_metrics
    best_rt.metadata["ood_tag_hit_rate"] = round(ood_acc, 4)
    best_rt.save(args.output)

    report = {
        "checkpoint": str(args.output),
        "params": n_params,
        "vocab_size": tokenizer.vocab_size,
        "train_time_s": round(total_sec, 1),
        "best_val_metrics": best_metrics,
        "autoregressive_val": ar_metrics,
        "ood_tag_hit_rate": round(ood_acc, 4),
        "ood_samples": ood_results,
        "history": history,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(
        f"[SLM] Training complete in {total_sec:.1f}s! "
        f"OOD hit={ood_tag_hits}/{len(OOD_EVAL_PROMPTS)} ({ood_acc * 100:.1f}%) | "
        f"Saved -> {args.output}"
    )


if __name__ == "__main__":
    main()
