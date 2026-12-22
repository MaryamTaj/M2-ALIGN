"""Train the mapping for one stage.

launch.py submits one job per stage and passes every path as a flag.
The job loads the previous stage's mapping (--load-from), trains it, and
saves the checkpoint with the lowest validation loss (--save-to).

One GPU:    python -m src.train --stage 2 ...
Many GPUs:  torchrun --nproc-per-node 4 -m src.train --stage 1 ...
"""
from __future__ import annotations

import argparse
import os
import random

import torch
import torch.distributed as dist

from src.loaders import make_replay_loader, make_train_loaders
from src.model import MappedVLM

SEED = 42
LEARNING_RATE = 2e-5
EPOCHS = 3
GRAD_CLIP = 1.0
# Rows per GPU per batch, and batches per update. Stage 1 runs on 4 GPUs
# (2 x 3 x 4 = 24 rows per update). Stages 2 and 3 run on 1 GPU (4 x 8 = 32).
BATCH_SIZE = {1: 2, 2: 4, 3: 4}
GRAD_ACCUM = {1: 3, 2: 8, 3: 8}
REPLAY_STAGE = 3
REPLAY_EVERY = 3
LOG_EVERY = 50

def main() -> None:
    parser = argparse.ArgumentParser(description="Train the mapping for one stage.")
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--stage", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--load-from", default="", help="Mapping checkpoint to start from. Empty: start fresh.")
    parser.add_argument("--save-to", required=True, help="Where to save the best mapping checkpoint (.pt).")
    parser.add_argument("--cg50", action="store_true", help="Use cultural replacement in stage 3.")
    parser.add_argument("--no-replay", action="store_true", help="Disable all stage-3 replay for the plain and CG50 comparison.")
    parser.add_argument("--translation-replay", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-steps", type=int, default=0, help="Smoke test: stop each epoch after this many updates.")
    parser.add_argument("--single-epoch", type=int, choices=range(1, EPOCHS + 1),
                        help="Run one numbered Stage 3 epoch, continuing the preceding optimizer state.")
    train(parser.parse_args())


def train(args) -> None:
    rank, world_size, device = init_distributed()
    single = getattr(args, "single_epoch", None)
    if single and (args.stage != 3 or not args.no_replay or world_size != 1 or args.max_steps):
        raise ValueError("--single-epoch requires single GPU Stage 3 without replay or step limits")
    set_seed(args.seed)
    model = build_model(args.backbone, args.encoder, device)
    if args.load_from:
        load_mapping(model, args.load_from)
    if world_size > 1:
        # Every GPU must start from the same mapping.
        for p in model.mapping.parameters():
            dist.broadcast(p.data, src=0)
    # Recompute activations in the backward pass to save memory. Every
    # backbone needs it in Stage 3 (replay's 512-token math targets);
    # Gemma 3 also needs it in Stage 2. See backbone.checkpoint_stages.
    if args.stage in model.backbone.checkpoint_stages:
        model.backbone.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.backbone.model.config.use_cache = False

    batch_size = BATCH_SIZE[args.stage]
    train_loader, val_loader = make_train_loaders(args.stage, model, batch_size, args.seed, rank, world_size, cg50=args.cg50)
    replay = None
    if args.stage == REPLAY_STAGE and not args.no_replay:
        replay = replay_batches(make_replay_loader(model, args.translation_replay, batch_size))
    optimizer = torch.optim.AdamW(model.mapping.parameters(), lr=LEARNING_RATE)

    best_val, step = float("inf"), 0
    epochs = range(EPOCHS)
    if single:
        epochs = [single - 1]
        state_path = args.save_to + ".resume"
        if single > 1:
            step, best_val = restore_epoch(state_path, model, optimizer, args.seed, single - 1)
    for epoch in epochs:
        step = train_epoch(model, train_loader, replay, optimizer, args, rank, world_size, step)
        val_loss = validate(model, val_loader, world_size, args.max_steps)
        if rank == 0:
            print(f"epoch {epoch} | step {step} | val_loss {val_loss:.4f}", flush=True)
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(args.save_to, model, val_loss)
                print(f"saved best checkpoint -> {args.save_to}", flush=True)

        if single and single < EPOCHS:
            store_epoch(state_path, model, optimizer, args.seed, single, step, best_val)
    if single and (not os.path.isfile(args.save_to) or best_val == float("inf")):
        raise RuntimeError("No valid best checkpoint after epoch")
    if world_size > 1:
        dist.destroy_process_group()


def store_epoch(path, model, optimizer, seed, epoch, step, best_val):
    # The best validation mapping is for evaluation. Continue from the latest weights.
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(dict(mapping=model.mapping.state_dict(), optimizer=optimizer.state_dict(),
                    seed=seed, epoch=epoch, step=step, best_val=best_val,
                    python=random.getstate(), cpu=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None), path + ".tmp")
    os.replace(path + ".tmp", path)


def restore_epoch(path, model, optimizer, seed, previous):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["seed"] != seed or state["epoch"] != previous:
        raise ValueError(f"Expected epoch {previous} of seed {seed} in {path}")
    model.mapping.load_state_dict(state["mapping"])
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
    return state["step"], state["best_val"]


def init_distributed() -> tuple[int, int, torch.device]:
    """Return (rank, world_size, device). torchrun sets LOCAL_RANK; a plain python run uses one GPU."""
    if "LOCAL_RANK" not in os.environ:
        return 0, 1, torch.device("cuda")
    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return dist.get_rank(), dist.get_world_size(), torch.device("cuda", local_rank)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(backbone: str, encoder: str, device: torch.device) -> MappedVLM:
    return MappedVLM(backbone, encoder).to(device)


def load_mapping(model: MappedVLM, path: str) -> None:
    model.mapping.load_state_dict(torch.load(path, map_location="cpu")["mapping"])


def save_checkpoint(path: str, model: MappedVLM, val_loss: float) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"mapping": model.mapping.state_dict(), "val_loss": val_loss}, path)


def replay_batches(loader):
    """Replay batches without end. The loader reshuffles on every pass."""
    while True:
        yield from loader


def train_epoch(model, loader, replay, optimizer, args, rank, world_size, step) -> int:
    """One pass over the training rows. Returns the update count so far. Only rank 0 prints."""
    model.train()
    accum = GRAD_ACCUM[args.stage]
    optimizer.zero_grad(set_to_none=True)
    for i, batch in enumerate(loader):
        loss = model(batch)
        (loss / accum).backward()
        logs = {"train/loss": loss.item()}
        if replay is not None and i % REPLAY_EVERY == 0:
            replay_loss = model(next(replay))
            (replay_loss / accum).backward()
            logs["train/replay_loss"] = replay_loss.item()

        if (i + 1) % accum == 0:
            update(model, optimizer, world_size)
            step += 1
            if rank == 0 and step % LOG_EVERY == 0:
                print(f"step {step} | " + " | ".join(f"{k} {v:.4f}" for k, v in logs.items()), flush=True)
            if args.max_steps and step % args.max_steps == 0:
                break
    return step


def update(model, optimizer, world_size: int) -> None:
    """Average the mapping's gradients across GPUs, clip them, and take one optimizer step."""
    params = list(model.mapping.parameters())
    if world_size > 1:
        for p in params:
            dist.all_reduce(p.grad)
            p.grad /= world_size
    torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


@torch.no_grad()
def validate(model, loader, world_size: int, max_steps: int) -> float:
    """Mean loss over the validation rows. Each GPU scores its own slice, then the totals are combined."""
    model.eval()
    totals = torch.zeros(2, device=model.backbone.device)  # [sum of batch losses, number of batches]
    for i, batch in enumerate(loader):
        totals += torch.stack([model(batch).float(), torch.ones((), device=totals.device)])
        if max_steps and i + 1 >= max_steps:
            break
    if world_size > 1:
        dist.all_reduce(totals)
    return (totals[0] / totals[1]).item()

if __name__ == "__main__":
    main()
