"""Training loop. Every step uses brand new random data."""
import copy
import math
import time

import numpy as np
import torch

from data.dataloader import generate_batch, to_tensors, SnapshotDataset
from models.network import select_head
from training.utils import (Config, set_seed, compute_loss, source_mask,
                            count_parameters, build_model)


@torch.no_grad()
def validate(model, val, cfg):
    """Check the model on the fixed validation set."""
    model.eval()
    logits, angles = model(val.x)
    loss, ce, mse = compute_loss(logits, angles, val.k_idx, val.angles, cfg.angle_weight, cfg.loss_type)

    # how often the number of sources is correct
    acc = (logits.argmax(dim=1) == val.k_idx).float().mean().item()

    # angle error in degrees (number of sources known)
    pred = select_head(angles, val.k_idx)
    mask = source_mask(val.k_idx)
    error = ((pred - val.angles) ** 2 * mask).sum(dim=1) / mask.sum(dim=1)
    rmse_deg = error.mean().sqrt().item() * cfg.half_fov

    return {"val_loss": loss.item(), "val_ce": ce.item(), "val_acc": acc, "val_rmse_deg": rmse_deg}


def train(cfg: Config, log=print):
    """Train a network. Returns (best model, history)."""
    set_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = build_model(cfg)
    log(f"parameters: {count_parameters(model):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def lr_factor(step):
        """Learning rate: rise slowly at the start, then go down smoothly to 0."""
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    # fixed validation set (different seed from the training data)
    val = SnapshotDataset.generate(cfg.val_size, cfg.m_elems, cfg.snr_range, cfg.fov,
                                   seed=cfg.seed + 1, spectrum=cfg.spectrum_features,
                                   paper_amplitudes=cfg.paper_amplitudes)
    val.x = val.x.to(cfg.device)
    val.k_idx = val.k_idx.to(cfg.device)
    val.angles = val.angles.to(cfg.device)

    history = []
    best_loss = float("inf")
    best_weights = None
    totals = {"loss": 0.0, "ce": 0.0, "mse": 0.0, "n": 0}   # sums since the last check
    start_time = time.time()

    for step in range(1, cfg.steps + 1):
        # 1. make a new batch
        model.train()
        batch = generate_batch(rng, cfg.batch_size, cfg.m_elems, cfg.snr_range, cfg.fov,
                               spectrum=cfg.spectrum_features,
                               paper_amplitudes=cfg.paper_amplitudes)
        x, k_idx, target, _ = to_tensors(batch, cfg.device)

        # 2. let the network guess, 3. measure the error
        logits, angles = model(x)
        loss, ce, mse = compute_loss(logits, angles, k_idx, target, cfg.angle_weight, cfg.loss_type)

        # 4. change the weights a little
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)   # avoid too big jumps
        optimizer.step()
        scheduler.step()

        totals["loss"] += loss.item()
        totals["ce"] += ce.item()
        totals["mse"] += mse.item()
        totals["n"] += 1

        # every eval_every steps: write down the progress and check validation
        if step % cfg.eval_every == 0 or step == cfg.steps:
            n = totals["n"]
            record = {"step": step,
                      "samples_seen": step * cfg.batch_size,
                      "train_loss": totals["loss"] / n,
                      "train_ce": totals["ce"] / n,
                      "train_rmse_deg": math.sqrt(totals["mse"] / n) * cfg.half_fov,
                      "lr": optimizer.param_groups[0]["lr"],
                      "minutes": (time.time() - start_time) / 60}
            record.update(validate(model, val, cfg))
            history.append(record)
            totals = {"loss": 0.0, "ce": 0.0, "mse": 0.0, "n": 0}

            # keep the best model so far
            if record["val_loss"] < best_loss:
                best_loss = record["val_loss"]
                best_weights = copy.deepcopy(model.state_dict())

            log(f"step {step:6d} | train {record['train_loss']:.4f} | val {record['val_loss']:.4f} | "
                f"val acc {record['val_acc']:.3f} | val rmse {record['val_rmse_deg']:.2f} deg | "
                f"{record['minutes']:.1f} min")

    model.load_state_dict(best_weights)
    model.eval()
    return model, history
