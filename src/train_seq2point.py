"""Train and evaluate a small Seq2Point NILM model on cleaned UK-DALE data.

Expected HDF5 layout: /house_1/fridge_freezer with columns ``mains`` and
``appliance`` (the format written by notebooks/03_fundamental_data_cleaning.ipynb).

Example:
    python src/train_seq2point.py \
      --data data/processed/ukdale_fundamental_cleaned_6s.h5 \
      --house 1 --appliance fridge_freezer --epochs 10

The final chronological 20% is held out as test data. The preceding 20% of
the training portion is used for validation; scaling is fit on training only.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.cluster import KMeans


class WindowDataset(Dataset):
    def __init__(self, mains: np.ndarray, target: np.ndarray, indices: np.ndarray,
                 radius: int, mean: float, std: float):
        self.mains = mains.astype(np.float32, copy=False)
        self.target = target.astype(np.float32, copy=False)
        self.indices = indices
        self.radius = radius
        self.mean = mean
        self.std = max(std, 1e-6)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        center = int(self.indices[i])
        start, end = center - self.radius, center + self.radius + 1
        x = (self.mains[start:end] - self.mean) / self.std
        y = self.target[center]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)


class Seq2Point(nn.Module):
    def __init__(self, window: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 30, kernel_size=10), nn.ReLU(),
            nn.Conv1d(30, 30, kernel_size=8), nn.ReLU(),
            nn.Conv1d(30, 40, kernel_size=6), nn.ReLU(),
            nn.Conv1d(40, 50, kernel_size=5), nn.ReLU(),
            nn.Conv1d(50, 50, kernel_size=5), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(50 * (window - 9 - 7 - 5 - 4 - 4), 1024), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(1024, 512), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(512, 1),
        )

    def forward(self, x):
        return self.net(x.unsqueeze(1)).squeeze(1)


def metrics(y: np.ndarray, pred: np.ndarray, sample_period: int,
            on_threshold: float) -> dict:
    pred = np.maximum(pred, 0)
    mae = float(np.mean(np.abs(y - pred)))
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    denom = float(np.sum(y))
    sae = float(abs(np.sum(pred) - denom) / denom) if denom > 0 else None
    yt, pt = y >= on_threshold, pred >= on_threshold
    tp = int(np.sum(yt & pt)); fp = int(np.sum(~yt & pt)); fn = int(np.sum(yt & ~pt))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    # Disaggregation energy in kWh for equally spaced samples and power in W.
    actual_kwh = float(np.sum(y) * sample_period / 3_600_000)
    pred_kwh = float(np.sum(pred) * sample_period / 3_600_000)
    nde = float(np.sum((y - pred) ** 2) / np.sum(y ** 2)) if np.sum(y ** 2) > 0 else None
    return {"MAE_W": mae, "RMSE_W": rmse, "F1": f1,
            "precision": precision, "recall": recall, "on_threshold_W": on_threshold,
            "actual_on_samples": int(yt.sum()), "predicted_on_samples": int(pt.sum()),
            "test_samples": int(len(y)),
            "SAE_ratio": sae, "NDE": nde, "actual_energy_kWh": actual_kwh,
            "predicted_energy_kWh": pred_kwh}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed/ukdale_fundamental_cleaned_6s.h5")
    p.add_argument("--house", type=int, default=1)
    p.add_argument("--appliance", default="fridge_freezer")
    p.add_argument("--sample-period", type=int, default=6)
    p.add_argument("--window", type=int, default=599)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--max-train-samples", type=int, default=200000,
                   help="Evenly sample this many training targets across the full training period; 0 uses all")
    p.add_argument("--max-samples", type=int, default=500000,
                   help="Limit to the first N chronological rows for a manageable pilot; 0 uses all rows")
    p.add_argument("--row-start", type=int, default=0,
                   help="Starting HDF5 table row; use to select a known continuous interval")
    p.add_argument("--start-date", default=None, help="Inclusive UTC timestamp; overrides row-based selection")
    p.add_argument("--end-date", default=None, help="Inclusive UTC timestamp; use with --start-date")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--on-threshold", type=float, default=50.0)
    p.add_argument("--evaluate-only", action="store_true",
                   help="Load an existing checkpoint and evaluate it without retraining")
    p.add_argument("--checkpoint-epoch", type=int, default=0,
                   help="Epoch number for a checkpoint loaded with --evaluate-only")
    p.add_argument("--output", default="results/seq2point")
    args = p.parse_args()
    if args.window % 2 != 1 or args.window < 41:
        p.error("--window must be odd and at least 41")

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    key = f"/house_{args.house}/{args.appliance}"
    with pd.HDFStore(args.data, mode="r") as store:
        if key not in store.keys():
            raise KeyError(f"Missing {key!r}; available keys: {store.keys()[:20]}")
        if args.start_date:
            lo = pd.Timestamp(args.start_date)
            hi = pd.Timestamp(args.end_date) if args.end_date else None
            where = f'index >= Timestamp("{lo}")'
            if hi is not None:
                where += f' & index <= Timestamp("{hi}")'
            df = store.select(key, where=where)
        elif args.max_samples > 0:
            df = store.select(key, start=args.row_start, stop=args.row_start + args.max_samples)
        else:
            df = store.select(key, start=args.row_start)
    if not {"mains", "appliance"}.issubset(df.columns):
        raise ValueError(f"{key} needs mains and appliance columns; found {list(df.columns)}")
    # Require complete, nonnegative paired samples and strictly regular 6 s spacing.
    df = df[["mains", "appliance"]].replace([np.inf, -np.inf], np.nan).dropna()
    if (df < 0).any().any():
        raise ValueError("Negative power values remain; resolve in cleaning before training")
    gaps = df.index.to_series().diff().dropna()
    if not gaps.empty and not (gaps == pd.Timedelta(seconds=args.sample_period)).all():
        # Windows must never cross a missing/irregular interval. For this pilot,
        # retain the longest continuous segment within the selected chronological span.
        breaks = df.index.to_series().diff().ne(pd.Timedelta(seconds=args.sample_period)).fillna(False)
        segment_ids = breaks.cumsum()
        segment_lengths = df.groupby(segment_ids, sort=False).size()
        longest_id = segment_lengths.idxmax()
        df = df.loc[segment_ids == longest_id].copy()
        print(f"Selected longest continuous segment: {len(df):,} rows "
              f"({df.index[0]} to {df.index[-1]})")
    x = df["mains"].to_numpy(np.float32); y = df["appliance"].to_numpy(np.float32)
    radius = args.window // 2
    usable = np.arange(radius, len(df) - radius)
    if len(usable) < 1000:
        raise ValueError(f"Too few usable samples ({len(usable)}); check dataset/key")
    split = int(len(usable) * 0.8)
    trainval, test = usable[:split], usable[split:]
    val_start = int(len(trainval) * 0.8)
    train, val = trainval[:val_start], trainval[val_start:]
    full_train_count = len(train)
    if args.max_train_samples > 0 and len(train) > args.max_train_samples:
        train = np.linspace(train[0], train[-1], args.max_train_samples, dtype=np.int64)
    mean, std = float(x[train].mean()), float(x[train].std())
    train_ds = WindowDataset(x, y, train, radius, mean, std)
    val_ds = WindowDataset(x, y, val, radius, mean, std)
    test_ds = WindowDataset(x, y, test, radius, mean, std)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    model = Seq2Point(args.window).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.MSELoss()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    best_val, best_epoch = float("inf"), 0
    checkpoint = out / f"house{args.house}_{args.appliance}.pt"
    if args.evaluate_only:
        if not checkpoint.exists():
            raise FileNotFoundError(f"No checkpoint to evaluate: {checkpoint}")
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        best_val = None
        best_epoch = args.checkpoint_epoch
    else:
        for epoch in range(1, args.epochs + 1):
            model.train(); train_loss = 0.0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad(); loss = loss_fn(model(xb), yb)
                loss.backward(); optimizer.step(); train_loss += loss.item() * len(yb)
            model.eval(); val_loss = 0.0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    val_loss += loss_fn(model(xb), yb).item() * len(yb)
            train_loss /= len(train_ds); val_loss /= len(val_ds)
            print(f"epoch {epoch:02d}: train MSE={train_loss:.2f}, val MSE={val_loss:.2f}")
            if val_loss < best_val:
                best_val, best_epoch = val_loss, epoch
                torch.save(model.state_dict(), checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)); model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in DataLoader(test_ds, batch_size=args.batch_size):
            preds.append(model(xb.to(device)).cpu().numpy())
    pred = np.concatenate(preds).astype(np.float64)
    truth = y[test].astype(np.float64)
    # Same-segment, same-split single-target CO comparator. It is deliberately
    # labelled separately from the repository's multi-appliance CO experiment.
    on_train = y[train][y[train] > 1.0]
    if len(on_train) > 200000:
        on_train = on_train[np.linspace(0, len(on_train) - 1, 200000, dtype=np.int64)]
    if len(on_train) < 3:
        active_states = np.array([], dtype=np.float32)
    else:
        k = min(3, len(on_train))
        km = KMeans(n_clusters=k, random_state=args.seed, n_init=10)
        active_states = np.sort(km.fit(on_train.reshape(-1, 1)).cluster_centers_.ravel())
    co_states = np.concatenate(([0.0], active_states)).astype(np.float32)
    co_test_mains = x[test]
    co_pred = co_states[np.abs(co_test_mains[:, None] - co_states[None, :]).argmin(axis=1)].astype(np.float64)
    multi_co_metrics = None
    multi_co_pred = None
    if args.house == 1 and args.appliance in {"dishwasher", "television", "fridge_freezer", "microwave", "oven"}:
        house1_apps = ["dishwasher", "television", "fridge_freezer", "microwave", "oven"]
        co_frame = pd.DataFrame(index=df.index)
        co_frame["mains"] = df["mains"]
        lo, hi = df.index[0], df.index[-1]
        where = f'index >= Timestamp("{lo}") & index <= Timestamp("{hi}")'
        with pd.HDFStore(args.data, mode="r") as store:
            for appliance in house1_apps:
                part = store.select(f"/house_1/{appliance}", where=where,
                                    columns=["appliance"])["appliance"].rename(appliance)
                co_frame = co_frame.join(part, how="inner")
        co_train = co_frame.loc[co_frame.index <= df.index[train[-1]]]
        state_lists = []
        for appliance in house1_apps:
            vals = co_train[appliance].to_numpy(dtype=np.float32)
            vals = vals[vals > 1.0]
            if len(vals) > 200000:
                vals = vals[np.linspace(0, len(vals) - 1, 200000, dtype=np.int64)]
            if len(vals) < 3:
                active = np.array([], dtype=np.float32)
            else:
                km = KMeans(n_clusters=min(3, len(vals)), random_state=args.seed, n_init=10)
                active = np.sort(km.fit(vals.reshape(-1, 1)).cluster_centers_.ravel())
            state_lists.append(np.concatenate(([0.0], active)).astype(np.float32))
        from itertools import product
        state_combos = np.asarray(list(product(*state_lists)), dtype=np.float32)
        total_combo_power = state_combos.sum(axis=1)
        # CO decisions use the same mains samples as the Seq2Point test rows.
        mains_test = x[test]
        combo_choices = np.empty(len(test), dtype=np.int32)
        for start in range(0, len(test), 20000):
            stop = min(start + 20000, len(test))
            combo_choices[start:stop] = np.abs(
                mains_test[start:stop, None] - total_combo_power[None, :]
            ).argmin(axis=1)
        target_col = house1_apps.index(args.appliance)
        multi_co_pred = state_combos[combo_choices, target_col].astype(np.float64)
        multi_co_metrics = {"states_by_appliance_W": {
            app: state.tolist() for app, state in zip(house1_apps, state_lists)},
            **metrics(truth, multi_co_pred, args.sample_period, args.on_threshold)}
    result = {"house": args.house, "appliance": args.appliance,
              "data": str(args.data), "sample_period_s": args.sample_period,
              "window_samples": args.window, "window_seconds": (args.window - 1) * args.sample_period,
              "rows_loaded": len(df), "max_samples_setting": args.max_samples,
              "full_training_targets": full_train_count,
              "training_targets_used": len(train),
              "training_sampling": "evenly spaced over chronological training interval",
              "row_start": args.row_start,
              "chronological_split": "64% train / 16% validation / 20% test",
              "train_end": str(df.index[train[-1]]), "validation_end": str(df.index[val[-1]]),
              "test_start": str(df.index[test[0]]), "test_end": str(df.index[test[-1]]),
              "seed": args.seed, "best_epoch": best_epoch, "best_validation_MSE": best_val,
              "device": str(device),
              "seq2point": metrics(truth, pred, args.sample_period, args.on_threshold),
              "single_target_CO": {"states_W": co_states.tolist(),
                                   **metrics(truth, co_pred, args.sample_period, args.on_threshold)}}
    if multi_co_metrics is not None:
        result["multi_appliance_CO_original_method"] = multi_co_metrics
    with open(out / f"house{args.house}_{args.appliance}_metrics.json", "w") as f:
        json.dump(result, f, indent=2)
    pd.DataFrame({"timestamp": df.index[test], "actual_W": truth,
                  "seq2point_prediction_raw_W": pred, "seq2point_prediction_W": np.maximum(pred, 0),
                  "single_target_CO_prediction_W": co_pred,
                  **({"multi_appliance_CO_prediction_W": multi_co_pred}
                     if multi_co_pred is not None else {})}).to_csv(
                      out / f"house{args.house}_{args.appliance}_predictions.csv", index=False)
    print(json.dumps(result, indent=2))
    print(f"Saved checkpoint and outputs under {out}")


if __name__ == "__main__":
    main()
