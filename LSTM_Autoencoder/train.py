"""
train.py
Model3 CAN simulation project -- LSTM Autoencoder, Step 3: training

Deliberately NOT a one-click black box: this script trains for a fixed
number of epochs you specify, then STOPS and shows you the loss curve
(saved as a PNG) plus a printed summary, so you can look at it and decide
whether to continue training (re-run with --resume and more epochs),
change hyperparameters, or move on to evaluation. It does not attempt any
automatic early-stopping heuristic -- that judgment call belongs to you,
per the project's stated preference for interactive, non-black-box
training.

Usage
-----
First run (trains from scratch):
    python train.py --data-dir windows_out --epochs 50

If the loss curve looks like it's still improving and you want to keep
training the SAME model further (rather than restarting from scratch):
    python train.py --data-dir windows_out --epochs 30 --resume checkpoints/model_latest.pt

Output (written to --outdir, default "checkpoints")
------------------------------------------------------
    checkpoints/model_latest.pt   model weights (state_dict) + optimizer
                                   state + epoch count, for --resume
    checkpoints/loss_curve.png    train loss (and val loss, if --val-split
                                   used) vs epoch -- THIS is what you should
                                   look at to judge convergence
    checkpoints/loss_history.csv  the same loss numbers as CSV, in case you
                                   want to re-plot or inspect them yourself
"""

import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")  # no display available on the training machine by
                        # default; PNG output is what gets inspected
import matplotlib.pyplot as plt

from model import LSTMAutoencoder


def load_train_windows(data_dir: str) -> np.ndarray:
    path = os.path.join(data_dir, "train_windows.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found -- run prepare_windows.py first (Step 1)."
        )
    return np.load(path)


def split_train_val(windows, val_fraction, seed=0, block_size=20):
    """Optional held-out validation split, carved out of the Phase0
    training windows themselves. See project notes: an earlier version
    took the LAST val_fraction of windows as one contiguous block, which
    diagnosis showed produces a systematic train/val distribution
    mismatch (Phase0's slow thermal drift means the tail of the log is
    not representative of the whole log) that looks like overfitting but
    isn't. Fixed by splitting into many small blocks scattered across the
    full log and randomly assigning whole blocks to train/val -- blocks
    stay whole to preserve the overlap-leakage protection (windows within
    a block overlap heavily and must stay on one side of the split), but
    many blocks spread across all ~78 minutes means val now sees a
    representative mix instead of whatever the last few minutes looked
    like.
    """
    n = len(windows)
    n_val = int(n * val_fraction)
    if n_val == 0:
        return windows, None

    n_blocks = int(np.ceil(n / block_size))
    block_ids = np.arange(n_blocks)
    rng = np.random.RandomState(seed)
    rng.shuffle(block_ids)

    n_val_blocks = max(1, int(np.ceil(n_blocks * val_fraction)))
    val_block_ids = set(block_ids[:n_val_blocks].tolist())

    train_idx, val_idx = [], []
    for i in range(n):
        block = i // block_size
        if block in val_block_ids:
            val_idx.append(i)
        else:
            train_idx.append(i)

    train_windows = windows[train_idx]
    val_windows = windows[val_idx]
    return train_windows, val_windows


def run_epoch(model, loader, optimizer, criterion, device, train_mode: bool):
    if train_mode:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_count = 0
    for (batch_x,) in loader:
        batch_x = batch_x.to(device)

        if train_mode:
            optimizer.zero_grad()
            recon = model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                recon = model(batch_x)
                loss = criterion(recon, batch_x)

        total_loss += loss.item() * batch_x.size(0)
        total_count += batch_x.size(0)

    return total_loss / total_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="windows_out",
                         help="Directory containing train_windows.npy (from Step 1)")
    parser.add_argument("--outdir", default="checkpoints",
                         help="Directory to write model checkpoint + loss curve")
    parser.add_argument("--epochs", type=int, default=50,
                         help="Number of epochs to train THIS run (see --resume "
                              "to continue training an existing checkpoint)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-fraction", type=float, default=0.15,
                         help="Fraction of Phase0 train windows held out as a "
                              "validation split (0 to disable)")
    parser.add_argument("--resume", default=None,
                         help="Path to an existing checkpoint (.pt) to continue "
                              "training from, instead of starting fresh")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device: {device} "
          f"({'GPU available, but CPU is expected/sufficient for this data size' if device.type=='cuda' else 'CPU (expected -- this data size does not need a GPU)'})")

    # ---------------- data ----------------
    windows = load_train_windows(args.data_dir)
    print(f"[train] loaded train_windows: {windows.shape}")

    train_windows, val_windows = split_train_val(windows, args.val_fraction, args.seed)
    print(f"[train] train split: {train_windows.shape}")
    if val_windows is not None:
        print(f"[train] val split (held-out, contiguous block, still Phase0/normal): {val_windows.shape}")
    else:
        print(f"[train] no validation split (--val-fraction=0)")

    train_tensor = torch.from_numpy(train_windows).float()
    train_loader = DataLoader(TensorDataset(train_tensor), batch_size=args.batch_size, shuffle=True)

    val_loader = None
    if val_windows is not None:
        val_tensor = torch.from_numpy(val_windows).float()
        val_loader = DataLoader(TensorDataset(val_tensor), batch_size=args.batch_size, shuffle=False)

    feature_size = windows.shape[2]

    # ---------------- model ----------------
    model = LSTMAutoencoder(feature_size=feature_size, hidden_size=args.hidden_size,
                             num_layers=args.num_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    start_epoch = 0
    history = {"epoch": [], "train_loss": [], "val_loss": []}

    if args.resume is not None:
        if not os.path.exists(args.resume):
            raise FileNotFoundError(f"--resume checkpoint not found: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"]
        # Reload prior loss history if present, so loss_curve.png accumulates
        # across resumed runs instead of restarting the x-axis at 0 each time.
        history_path = os.path.join(args.outdir, "loss_history.csv")
        if os.path.exists(history_path):
            prior = pd.read_csv(history_path)
            history["epoch"] = prior["epoch"].tolist()
            history["train_loss"] = prior["train_loss"].tolist()
            history["val_loss"] = prior["val_loss"].tolist()
        print(f"[train] resumed from {args.resume} at epoch {start_epoch}, "
              f"training {args.epochs} more epochs "
              f"({start_epoch} -> {start_epoch + args.epochs})")
    else:
        print(f"[train] starting fresh: hidden_size={args.hidden_size}, "
              f"num_layers={args.num_layers}, lr={args.lr}, "
              f"batch_size={args.batch_size}, training {args.epochs} epochs")

    # ---------------- training loop ----------------
    for epoch in range(start_epoch, start_epoch + args.epochs):
        train_loss = run_epoch(model, train_loader, optimizer, criterion, device, train_mode=True)

        val_loss = None
        if val_loader is not None:
            val_loss = run_epoch(model, val_loader, optimizer, criterion, device, train_mode=False)

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss if val_loss is not None else float("nan"))

        if val_loss is not None:
            print(f"[train] epoch {epoch+1:4d}  train_loss={train_loss:.6f}  val_loss={val_loss:.6f}")
        else:
            print(f"[train] epoch {epoch+1:4d}  train_loss={train_loss:.6f}")

    final_epoch = start_epoch + args.epochs

    # ---------------- save checkpoint ----------------
    checkpoint_path = os.path.join(args.outdir, "model_latest.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": final_epoch,
        "feature_size": feature_size,
        "hidden_size": args.hidden_size,
        "num_layers": args.num_layers,
    }, checkpoint_path)
    print(f"[train] checkpoint saved: {checkpoint_path} (epoch={final_epoch})")

    # ---------------- save loss history + plot ----------------
    history_df = pd.DataFrame(history)
    history_path = os.path.join(args.outdir, "loss_history.csv")
    history_df.to_csv(history_path, index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(history_df["epoch"], history_df["train_loss"], label="train_loss")
    if val_loader is not None:
        ax.plot(history_df["epoch"], history_df["val_loss"], label="val_loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE loss (normalized feature space)")
    ax.set_title("LSTM Autoencoder training loss (Phase0 / normal data only)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plot_path = os.path.join(args.outdir, "loss_curve.png")
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)

    print(f"[train] loss history saved: {history_path}")
    print(f"[train] loss curve saved: {plot_path}")
    print(f"\n[train] === STOPPED after {args.epochs} epoch(s) this run (total so far: {final_epoch}) ===")
    print(f"[train] Please look at {plot_path} and decide:")
    print(f"[train]   - still dropping steadily -> resume with more epochs:")
    print(f"[train]       python train.py --data-dir {args.data_dir} --outdir {args.outdir} "
          f"--epochs 30 --resume {checkpoint_path}")
    print(f"[train]   - flattened out / val_loss rising while train_loss falls (overfitting) -> "
          f"stop here, move on to Step 4 evaluation")
    print(f"[train]   - loss not moving at all / erratic -> something likely needs adjusting "
          f"(lr, hidden_size) before continuing -- flag this back for a look")


if __name__ == "__main__":
    main()