"""Unified per-individual pre-processing for `experiments/cf_simple.py` runs.

The raw logs (`log-*.parquet`, one row per agent per step) and the position
snapshots (`state-*.npz`, one xy per slot per step) are far too large to copy
off the cluster.  This script scans them once and writes a small
`individual_stats.parquet` (one row per `unique_id`) plus the per-step tables
that the analysis notebooks need, so only a few MB have to be transferred.

Outputs (written into `--out-dir`, which defaults to the run directory):

- `individual_stats.parquet`: one row per individual with lifetime, slot,
  energy / food / reward aggregates, travel distance, and -- when
  `profile_and_rewards.parquet` is available -- reward weights, parent,
  birthtime and number of children.  This replaces the manual
  `profile_and_rewards + age + avgd + n_ate` joins in the notebooks.
- `popl.parquet`: population per step.
- `avgd_per_<unit>step.parquet`: per-individual mean travel distance per
  `unit`-step window (skipped when `--unit 0`).
- `xyrange.parquet`: grid visiting probability per individual
  (skipped with `--no-xyrange`).
- `nfoods.parquet`: number of active food items per step
  (skipped with `--no-nfoods`).

Column definitions follow the scripts this replaces (`age.py`, `avgd.py`,
`avgd_per_time.py`, `popl.py`, `xyrange.py`, `n_ate_foods.py`,
`birth_energy.py`, `last_energy.py`):

- `start` / `end` are the first / last logged step of the individual, with
  `Age = end - start + 1` (as in `age.py`) and `Lifetime = end - start`.
- `Birth Energy` / `Last Energy` are the `energy` values at those steps.
- `Total Distance` / `Avg. Distances` use the same step-to-step distances as
  `avgd.py` (the transitions between `start + 1` and `end - 1`).
  `Avg. Distances` is null for individuals with fewer than 3 logged steps.
- `Num. Children` counts `profile_and_rewards.parquet` rows per `parent`.
- `xyrange.parquet` matches `xyrange.py`; `nfoods.parquet` counts the active
  entries of `static_circle_is_active` per step.
- energy / food / reward columns are averaged or summed over the logged steps
  (`n_steps` is their count, `energy_sum` the summed energy).

`--unit > 0` holds one accumulator per individual-window in memory (~20M
windows for a 10M-step run, a few GB).  Pass `--unit 0` when that is too much
and compute the per-window table separately.

Typical HPC usage (late stage only, e.g. the last 2 of 10 shards):

    python scripts/preprocess_cf_simple_data.py \\
        /data/emevo-data/cfevo-26th-clip100-seed-1 --first-log-idx 9

Memory: the per-shard xy array of one `state-*.npz` (1024000 x n_slots x 2,
float16 upstream) dominates, ~1.6 GB for 200 slots, plus a float64
cumulative path-length array of the same shape and a chunk buffer.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import typer
from numpy.typing import NDArray

LOG_BATCH_SIZE = 2_000_000
STATE_CHUNK_SIZE = 100_000
ENERGY_COLUMNS = ("consumed_energy", "energy_gain")
FOOD_COLUMNS = ("n_got_food",)


def _shard_paths(
    logd: Path,
    prefix: str,
    first_idx: int,
    n_states: int,
) -> list[tuple[int, Path]]:
    suffix = ".npz" if prefix == "state" else ".parquet"
    paths = []
    for idx in range(first_idx, first_idx + n_states):
        path = logd / f"{prefix}-{idx}{suffix}"
        if path.exists():
            paths.append((idx, path))
    return paths


def _iter_log_batches(
    path: Path,
    batch_size: int = LOG_BATCH_SIZE,
) -> Iterable[pl.DataFrame]:
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=batch_size):
        yield pl.from_arrow(batch)


def _available_columns(path: Path) -> set[str]:
    return set(pq.ParquetFile(path).schema_arrow.names)


@dataclasses.dataclass(frozen=True)
class LogColumns:
    food: tuple[str, ...]
    energy: tuple[str, ...]
    actions: tuple[str, ...]
    has_rewards: bool

    @classmethod
    def from_path(cls, path: Path) -> LogColumns:
        available = _available_columns(path)
        return cls(
            food=tuple(c for c in FOOD_COLUMNS if c in available),
            energy=tuple(c for c in ENERGY_COLUMNS if c in available),
            actions=tuple(
                sorted(c for c in available if c.startswith("action_vector_"))
            ),
            has_rewards="rewards" in available,
        )


def _aggregate_batch(df: pl.DataFrame, columns: LogColumns) -> pl.DataFrame:
    df = df.with_columns(pl.col("unique_id").cast(pl.Int64))
    energy = pl.col("energy").cast(pl.Float64)
    aggs: list[pl.Expr] = [
        pl.len().cast(pl.Int32).alias("n_steps"),
        pl.col("step").min().alias("min_step"),
        pl.col("step").max().alias("max_step"),
        pl.col("slots").first().alias("slots"),
        energy.sum().alias("energy_sum"),
        energy.min().alias("energy_min"),
        energy.max().alias("energy_max"),
        energy.sort_by("step").first().alias("birth_energy"),
        energy.sort_by("step").last().alias("last_energy"),
    ]
    for name in columns.food:
        aggs.append(pl.col(name).sum().alias(f"{name}_sum"))
    for name in columns.energy:
        aggs.append(pl.col(name).cast(pl.Float64).sum().alias(f"{name}_sum"))
    for name in columns.actions:
        aggs.append(pl.col(name).cast(pl.Float64).sum().alias(f"{name}_sum"))
    if columns.has_rewards:
        aggs.append(pl.col("rewards").cast(pl.Float64).sum().alias("reward_sum"))
    return df.group_by("unique_id").agg(*aggs)


def _merge_aggregates(frames: list[pl.DataFrame]) -> pl.DataFrame:
    if len(frames) == 1:
        return frames[0]
    df = pl.concat(frames)
    special = {
        "unique_id",
        "min_step",
        "max_step",
        "slots",
        "birth_energy",
        "last_energy",
        "energy_min",
        "energy_max",
    }
    sum_columns = [c for c in df.columns if c not in special]
    return df.group_by("unique_id").agg(
        pl.col("min_step").min(),
        pl.col("max_step").max(),
        pl.col("slots").first(),
        pl.col("birth_energy").sort_by("min_step").first(),
        pl.col("last_energy").sort_by("max_step").last(),
        pl.col("energy_min").min(),
        pl.col("energy_max").max(),
        *[pl.col(c).sum() for c in sum_columns],
    )


def aggregate_logs(
    log_paths: list[tuple[int, Path]],
    batch_size: int = LOG_BATCH_SIZE,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[int, tuple[int, int]]]:
    """Aggregate all log shards into per-individual, per-step-count tables.

    Returns the per-individual table, the population per step and the
    (first, last) step logged in each shard, which is used to map global
    steps onto `state-*.npz` row indices.
    """
    columns = LogColumns.from_path(log_paths[0][1])
    shard_frames: list[pl.DataFrame] = []
    pop_frames: list[pl.DataFrame] = []
    shard_ranges: dict[int, tuple[int, int]] = {}
    for idx, path in log_paths:
        batch_frames = []
        first_step: int | None = None
        last_step: int | None = None
        for df in _iter_log_batches(path, batch_size):
            if len(df) == 0:
                continue
            batch_first = int(df["step"].min())
            batch_last = int(df["step"].max())
            first_step = (
                batch_first if first_step is None else min(first_step, batch_first)
            )
            last_step = batch_last if last_step is None else max(last_step, batch_last)
            batch_frames.append(_aggregate_batch(df, columns))
            pop_frames.append(
                df.group_by("step").agg(pl.len().cast(pl.Int32).alias("Population"))
            )
        if not batch_frames or first_step is None or last_step is None:
            continue
        merged = _merge_aggregates(batch_frames)
        shard_ranges[idx] = (first_step, last_step)
        shard_frames.append(merged)
        print(f"  log-{idx}.parquet: {merged.height} individuals")
    indiv = _merge_aggregates(shard_frames)
    pop = (
        pl.concat(pop_frames)
        .group_by("step")
        .agg(pl.col("Population").sum().cast(pl.Int32))
        .sort("step")
    )
    return indiv, pop, shard_ranges


def _cumulative_path_length(
    xy: NDArray[np.float32],
    prev_last: NDArray[np.float32] | None = None,
    chunk_size: int = STATE_CHUNK_SIZE,
) -> NDArray[np.float64]:
    """Travelled distance up to each step of the shard.

    `cum[t]` is the length of the transitions entering the steps `0..t-1` of
    the shard (step 0 is the shard's first step), so the path over the
    transitions entering the steps `[p, q]` is `cum[q + 1] - cum[p]`.
    `prev_last` is the last xy row of the preceding shard; passing it keeps
    the distance continuous across shard boundaries (the old `avgd.py`
    concatenated all shards, so it did too).
    """
    n_steps, n_slots, _ = xy.shape
    cum = np.zeros((n_steps + 1, n_slots), dtype=np.float64)
    if prev_last is not None:
        diff = xy[0].astype(np.float64) - prev_last.astype(np.float64)
        cum[1] = np.sqrt(np.einsum("sc,sc->s", diff, diff))
    for start in range(0, n_steps - 1, chunk_size):
        end = min(start + chunk_size, n_steps - 1)
        diff = xy[start + 1 : end + 1].astype(np.float64)
        diff -= xy[start:end].astype(np.float64)
        dist = np.sqrt(np.einsum("tsc,tsc->ts", diff, diff))
        cum[start + 2 : end + 2] = cum[start + 1] + np.cumsum(dist, axis=0)
    return cum


@dataclasses.dataclass
class StateMetrics:
    total_distance: dict[int, float] = dataclasses.field(
        default_factory=lambda: defaultdict(float)
    )
    window_distance: dict[tuple[int, int], float] = dataclasses.field(
        default_factory=lambda: defaultdict(float)
    )
    grid_counts: dict[int, NDArray[np.int64]] = dataclasses.field(default_factory=dict)
    grid_steps: dict[int, int] = dataclasses.field(default_factory=dict)
    food_steps: list[NDArray[np.int64]] = dataclasses.field(default_factory=list)
    food_counts: list[NDArray[np.int32]] = dataclasses.field(default_factory=list)
    has_positions: bool = False


def compute_state_metrics(
    state_paths: list[tuple[int, Path]],
    shard_ranges: dict[int, tuple[int, int]],
    life_df: pl.DataFrame,
    unit: int = 100,
    xyrange: bool = True,
    nfoods: bool = True,
    x_grid: int = 60,
    y_grid: int = 60,
    max_x: int = 480,
    max_y: int = 480,
) -> StateMetrics:
    metrics = StateMetrics()
    uids = life_df["unique_id"].to_numpy()
    slots = life_df["slots"].to_numpy()
    starts = life_df["start"].to_numpy()
    ends = life_df["end"].to_numpy()
    edges_x = np.arange(0, max_x + 1, x_grid)
    edges_y = np.arange(0, max_y + 1, y_grid)
    prev_last: NDArray[np.float32] | None = None
    prev_shard_end: int | None = None
    prev_idx: int | None = None
    next_offset: int | None = None
    for idx, path in state_paths:
        if idx not in shard_ranges:
            print(f"  state-{idx}.npz: no matching log shard, skipping")
            next_offset = None
            continue
        if prev_idx is not None and idx != prev_idx + 1:
            # A shard is missing in between: re-anchor from the log range.
            next_offset = None
            prev_last = None
            prev_shard_end = None
        prev_idx = idx
        metrics.has_positions = True
        with np.load(path) as npz:
            xy = npz["circle_axy"][:, :, 1:].astype(np.float32)
            static_active = (
                npz["static_circle_is_active"].astype(bool) if nfoods else None
            )
        n_shard_steps = xy.shape[0]
        if next_offset is None:
            # Anchor the first shard on its last logged step: the first steps
            # of a run can be empty, but the population does not go extinct
            # at the end of a shard in practice.
            first_step, last_step = shard_ranges[idx]
            if last_step - first_step + 1 == n_shard_steps:
                offset = first_step
            else:
                offset = last_step - n_shard_steps + 1
        else:
            offset = next_offset
        next_offset = offset + n_shard_steps
        first_step, last_step = shard_ranges[idx]
        if first_step < offset or last_step > offset + n_shard_steps - 1:
            print(
                f"  warning: state-{idx}.npz covers steps "
                f"{offset}..{offset + n_shard_steps - 1} but log steps are "
                f"{first_step}..{last_step}"
            )
        if static_active is not None:
            metrics.food_counts.append(static_active.sum(axis=1).astype(np.int32))
            metrics.food_steps.append(
                np.arange(offset, offset + n_shard_steps, dtype=np.int64)
            )
            del static_active
        shard_end = offset + n_shard_steps - 1
        if prev_shard_end is None or prev_shard_end + 1 != offset:
            prev_last = None
        cum = _cumulative_path_length(xy, prev_last)
        active = np.nonzero((starts <= shard_end) & (ends >= offset))[0]
        for k in active:
            uid = int(uids[k])
            slot = int(slots[k])
            start = int(starts[k])
            end = int(ends[k])
            # `avgd.py` averages the pairs in xy[start+1:end], i.e. the
            # transitions entering the steps start+2 .. end-1.
            p0 = max(start + 2, offset) - offset
            p1 = min(end - 1, shard_end) - offset
            if p1 >= p0:
                metrics.total_distance[uid] += float(cum[p1 + 1, slot] - cum[p0, slot])
            if unit > 0:
                _accumulate_windows(
                    metrics,
                    cum,
                    uid,
                    slot,
                    start,
                    end,
                    offset,
                    shard_end,
                    unit,
                )
            if xyrange:
                la = max(start + 1, offset) - offset
                lb = min(end - 1, shard_end) - offset
                if lb >= la:
                    xy_seg = xy[la : lb + 1, slot]
                    hist, _, _ = np.histogram2d(
                        xy_seg[:, 0],
                        xy_seg[:, 1],
                        bins=[edges_x, edges_y],
                    )
                    hist = hist.astype(np.int64)
                    if uid in metrics.grid_counts:
                        metrics.grid_counts[uid] += hist
                    else:
                        metrics.grid_counts[uid] = hist
                    metrics.grid_steps[uid] = metrics.grid_steps.get(uid, 0) + int(
                        xy_seg.shape[0]
                    )
        print(f"  state-{idx}.npz: {active.size} individuals")
        prev_last = xy[-1].copy()
        prev_shard_end = shard_end
        del xy, cum
    return metrics


def _accumulate_windows(
    metrics: StateMetrics,
    cum: NDArray[np.float64],
    uid: int,
    slot: int,
    start: int,
    end: int,
    offset: int,
    shard_end: int,
    unit: int,
) -> None:
    """Same windows as `scripts/avgd_per_time.py`.

    Window `i` starts at step `start + 1 + unit * i` and averages the pairs
    in `xy[w0:w1]` with `w1 = min(start + 1 + unit * (i + 1), end)`, i.e.
    the transitions entering the steps `w0 + 1 .. w1 - 1`.
    """
    if end - start < 4:
        return
    lo = max(start + 1, offset)
    hi = min(end, shard_end)
    i0 = max(0, (lo - start - 1) // unit - 1)
    i1 = min((hi - start - 1) // unit, (end - start - 4) // unit)
    for i in range(i0, i1 + 1):
        w0 = start + 1 + unit * i
        w1 = min(start + 1 + unit * (i + 1), end)
        if w1 - w0 < 2:
            continue
        p0 = max(w0 + 1, offset) - offset
        p1 = min(w1 - 1, shard_end) - offset
        if p1 >= p0:
            metrics.window_distance[(uid, i)] += float(
                cum[p1 + 1, slot] - cum[p0, slot]
            )


def build_distance_df(
    life_df: pl.DataFrame,
    metrics: StateMetrics,
) -> pl.DataFrame:
    uids = life_df["unique_id"].to_numpy()
    totals = np.array(
        [metrics.total_distance.get(int(u), 0.0) for u in uids],
        dtype=np.float64,
    )
    n_distance_steps = np.maximum(
        life_df["end"].to_numpy() - life_df["start"].to_numpy() - 2, 0
    )
    avg = np.divide(
        totals,
        n_distance_steps,
        out=np.full_like(totals, np.nan),
        where=n_distance_steps > 0,
    )
    df = pl.DataFrame(
        {
            "unique_id": uids,
            "Total Distance": totals,
            "Avg. Distances": avg,
            "n_distance_steps": n_distance_steps,
        }
    ).with_columns(pl.col("Avg. Distances").fill_nan(None))
    if not metrics.has_positions:
        # No state-*.npz: positions are unknown rather than zero.
        df = df.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("Total Distance"),
            pl.lit(None, dtype=pl.Float64).alias("Avg. Distances"),
        )
    return df


def build_window_df(
    life_df: pl.DataFrame,
    metrics: StateMetrics,
    unit: int,
) -> pl.DataFrame | None:
    if len(metrics.window_distance) == 0:
        return None
    keys = list(metrics.window_distance)
    df = pl.DataFrame(
        {
            "unique_id": [k[0] for k in keys],
            "window": [k[1] for k in keys],
            "distance": [metrics.window_distance[k] for k in keys],
        }
    )
    df = df.join(
        life_df.select("unique_id", "slots", "start", "end"),
        on="unique_id",
        how="left",
    )
    w0 = pl.col("start") + 1 + unit * pl.col("window")
    w1 = pl.min_horizontal(
        pl.col("start") + 1 + unit * (pl.col("window") + 1),
        pl.col("end"),
    )
    df = df.with_columns(w0.alias("w0"), w1.alias("w1")).with_columns(
        (pl.col("w1") - pl.col("w0") - 1).alias("n_transitions"),
    )
    df = (
        df.filter(pl.col("n_transitions") > 0)
        .with_columns(
            (pl.col("distance") / pl.col("n_transitions")).alias("Avg. Distances"),
            ((pl.col("window") + 1) * unit).cast(pl.Int64).alias("Step"),
        )
        .select(
            "unique_id",
            "Avg. Distances",
            "Step",
            "slots",
            "start",
            "end",
        )
        .sort("unique_id", "Step")
    )
    return df


def build_xyrange_df(metrics: StateMetrics) -> pl.DataFrame | None:
    if len(metrics.grid_counts) == 0:
        return None
    uids = sorted(metrics.grid_counts)
    counts = np.stack([metrics.grid_counts[u] for u in uids])
    t = np.array([metrics.grid_steps[u] for u in uids], dtype=np.int64)
    prob = counts / np.maximum(t, 1)[:, None, None]
    data: dict[str, NDArray] = {"unique_id": np.array(uids), "t": t}
    n_x, n_y = counts.shape[1:]
    for r in range(n_x):
        for c in range(n_y):
            data[f"({r + 1}, {c + 1})"] = prob[:, r, c].astype(np.float32)
    return pl.DataFrame(data)


def build_nfoods_df(metrics: StateMetrics) -> pl.DataFrame | None:
    if len(metrics.food_counts) == 0:
        return None
    return pl.DataFrame(
        {
            "Step": np.concatenate(metrics.food_steps),
            "Num. Foods": np.concatenate(metrics.food_counts),
        }
    ).sort("Step")


def load_profile(logd: Path) -> pl.DataFrame | None:
    path = logd / "profile_and_rewards.parquet"
    if not path.exists():
        print("  profile_and_rewards.parquet not found; skipping reward weights")
        return None
    profile = pl.read_parquet(path).with_columns(
        pl.col("unique_id").cast(pl.Int64),
    )
    if "parent" in profile.columns:
        profile = profile.with_columns(pl.col("parent").cast(pl.Int64))
        n_children = profile.group_by("parent").agg(
            pl.len().cast(pl.Int32).alias("Num. Children")
        )
        profile = profile.join(
            n_children, left_on="unique_id", right_on="parent", how="left"
        ).with_columns(pl.col("Num. Children").fill_null(0))
    return profile


def build_individual_stats(
    log_df: pl.DataFrame,
    distance_df: pl.DataFrame,
    profile: pl.DataFrame | None,
    run: str,
) -> pl.DataFrame:
    df = (
        log_df.with_columns(
            pl.col("min_step").alias("start"),
            pl.col("max_step").alias("end"),
        )
        .with_columns(
            (pl.col("end") - pl.col("start") + 1).alias("Age"),
            (pl.col("end") - pl.col("start")).alias("Lifetime"),
            (pl.col("energy_sum") / pl.col("n_steps")).alias("energy_mean"),
        )
        .drop("min_step", "max_step")
    )
    renames = {
        "n_got_food_sum": "Num. Ate Foods",
        "birth_energy": "Birth Energy",
        "last_energy": "Last Energy",
    }
    df = df.rename({k: v for k, v in renames.items() if k in df.columns})
    action_sums = [c for c in df.columns if c.startswith("action_vector_")]
    df = df.with_columns(
        *[
            (pl.col(c) / pl.col("n_steps")).alias(c.removesuffix("_sum") + "_mean")
            for c in action_sums
        ],
        *[
            (pl.col(c) / pl.col("n_steps")).alias(c.removesuffix("_sum") + "_mean")
            for c in (
                "consumed_energy_sum",
                "energy_gain_sum",
                "reward_sum",
            )
            if c in df.columns
        ],
    ).drop(*action_sums)
    df = df.with_columns(pl.lit(run).alias("run"))
    df = df.join(distance_df, on="unique_id", how="left")
    if profile is not None:
        df = df.join(profile, on="unique_id", how="left")
    ordered = [
        "run",
        "unique_id",
        "parent",
        "birthtime",
        "slots",
        "start",
        "end",
        "Age",
        "Lifetime",
        "Num. Children",
        "Num. Ate Foods",
        "Birth Energy",
        "Last Energy",
        "energy_mean",
        "energy_min",
        "energy_max",
        "consumed_energy_sum",
        "consumed_energy_mean",
        "energy_gain_sum",
        "energy_gain_mean",
        "reward_sum",
        "reward_mean",
        "Total Distance",
        "Avg. Distances",
        "n_distance_steps",
    ]
    ordered = [c for c in ordered if c in df.columns]
    rest = [c for c in df.columns if c not in ordered]
    return df.select(ordered + rest).sort("unique_id")


def main(
    logd: Path,
    out_dir: Path | None = None,
    first_log_idx: int = 1,
    n_states: int = 10,
    unit: int = 100,
    xyrange: bool = True,
    nfoods: bool = True,
    x_grid: int = 60,
    y_grid: int = 60,
    max_x: int = 480,
    max_y: int = 480,
    log_batch_size: int = LOG_BATCH_SIZE,
) -> None:
    """Pre-process one cf_simple run directory (see module docstring)."""
    if out_dir is None:
        out_dir = logd
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_paths = _shard_paths(logd, "log", first_log_idx, n_states)
    if not log_paths:
        raise FileNotFoundError(f"No log-*.parquet found in {logd}")
    print(f"Aggregating {len(log_paths)} log shards in {logd}")
    log_df, pop_df, shard_ranges = aggregate_logs(log_paths, log_batch_size)
    pop_df.write_parquet(out_dir / "popl.parquet")
    print(f"  popl.parquet: {pop_df.height} steps")

    life_df = log_df.with_columns(
        pl.col("min_step").alias("start"),
        pl.col("max_step").alias("end"),
    )
    state_paths = _shard_paths(logd, "state", first_log_idx, n_states)
    if state_paths:
        print(f"Reading {len(state_paths)} state shards")
        metrics = compute_state_metrics(
            state_paths,
            shard_ranges,
            life_df,
            unit=unit,
            xyrange=xyrange,
            nfoods=nfoods,
            x_grid=x_grid,
            y_grid=y_grid,
            max_x=max_x,
            max_y=max_y,
        )
    else:
        print("No state-*.npz found; skipping position-based metrics")
        metrics = StateMetrics()
    distance_df = build_distance_df(life_df, metrics)
    window_df = build_window_df(life_df, metrics, unit) if unit > 0 else None
    if window_df is not None:
        window_df.write_parquet(out_dir / f"avgd_per_{unit}step.parquet")
        print(f"  avgd_per_{unit}step.parquet: {window_df.height} windows")
    range_df = build_xyrange_df(metrics) if xyrange else None
    if range_df is not None:
        range_df.write_parquet(out_dir / "xyrange.parquet")
        print(f"  xyrange.parquet: {range_df.height} individuals")
    nfoods_df = build_nfoods_df(metrics) if nfoods else None
    if nfoods_df is not None:
        nfoods_df.write_parquet(out_dir / "nfoods.parquet")
        print(f"  nfoods.parquet: {nfoods_df.height} steps")

    profile = load_profile(logd)
    stats = build_individual_stats(log_df, distance_df, profile, logd.name)
    stats.write_parquet(out_dir / "individual_stats.parquet")
    print(
        f"  individual_stats.parquet: {stats.height} individuals, "
        f"steps {int(stats['start'].min())}..{int(stats['end'].max())}"
    )


if __name__ == "__main__":
    typer.run(main)
