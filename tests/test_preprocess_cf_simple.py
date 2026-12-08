import importlib.util
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "preprocess_cf_simple_data.py"

# unique_id, slot, birth step, last step (inclusive)
AGENTS = [(1, 0, 0, 7), (2, 1, 4, 19), (3, 2, 11, 19)]


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "preprocess_cf_simple_data", SCRIPT_PATH
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_run(
    logd: Path,
    shard_steps: int = 10,
    n_shards: int = 2,
    n_slots: int = 4,
    n_static: int = 3,
) -> None:
    logd.mkdir(parents=True, exist_ok=True)
    for i in range(n_shards):
        first = i * shard_steps
        last = (i + 1) * shard_steps - 1
        steps = np.arange(first, last + 1, dtype=np.float16) + 1
        xy = np.zeros((shard_steps, n_slots, 3), dtype=np.float16)
        for slot in range(n_slots):
            xy[:, slot, 0] = slot
            xy[:, slot, 1] = steps
        static = np.zeros((shard_steps, n_static), dtype=bool)
        static[:, 0] = True
        static[::2, 1] = True
        np.savez_compressed(
            logd / f"state-{i + 1}.npz",
            circle_axy=xy,
            static_circle_is_active=static,
        )

        rows: dict[str, list] = {
            "unique_id": [],
            "step": [],
            "slots": [],
        }
        for uid, slot, birth, death in AGENTS:
            for step in range(max(birth, first), min(death, last) + 1):
                rows["unique_id"].append(uid)
                rows["step"].append(step)
                rows["slots"].append(slot)
        n = len(rows["unique_id"])
        step = np.array(rows["step"], dtype=np.int64)
        rows.update(
            {
                "energy": (0.1 * (step + 1)).astype(np.float32),
                "n_got_food": np.ones(n, dtype=np.int32),
                "consumed_energy": np.full(n, 0.5, dtype=np.float32),
                "energy_gain": np.ones(n, dtype=np.float32),
                "rewards": np.full(n, 0.25, dtype=np.float32),
                "action_vector_1": np.full(n, 0.5, dtype=np.float32),
                "action_vector_2": np.full(n, -0.5, dtype=np.float32),
            }
        )
        df = pl.DataFrame(
            {
                "unique_id": np.array(rows["unique_id"], dtype=np.int32),
                "step": step,
                "slots": np.array(rows["slots"], dtype=np.int32),
                **{
                    k: v
                    for k, v in rows.items()
                    if k not in ("unique_id", "step", "slots")
                },
            }
        )
        df.write_parquet(logd / f"log-{i + 1}.parquet")

    pl.DataFrame(
        {
            "unique_id": pl.Series([1, 2, 3], dtype=pl.Int64),
            "parent": pl.Series([0, 1, 2], dtype=pl.Int64),
            "birthtime": pl.Series([0, 4, 11], dtype=pl.Int64),
            "action": pl.Series([0.0, 1.0, 2.0], dtype=pl.Float64),
            "food_1": pl.Series([1.0, 2.0, 3.0], dtype=pl.Float64),
            "food_2": pl.Series([4.0, 5.0, 6.0], dtype=pl.Float64),
        }
    ).write_parquet(logd / "profile_and_rewards.parquet")


def test_preprocess_cf_simple_data(tmp_path: Path) -> None:
    module = _load_module()
    logd = tmp_path / "cfevo-27th-test-seed-1"
    out_dir = tmp_path / "out"
    _write_run(logd)
    module.main(logd, out_dir=out_dir, unit=5)

    stats = pl.read_parquet(out_dir / "individual_stats.parquet")
    assert stats.height == 3
    assert stats["run"].unique().to_list() == [logd.name]
    stats = stats.sort("unique_id").to_dicts()
    by_uid = {row["unique_id"]: row for row in stats}

    for uid, _, birth, death in AGENTS:
        row = by_uid[uid]
        assert row["start"] == birth
        assert row["end"] == death
        assert row["Age"] == death - birth + 1
        assert row["Lifetime"] == death - birth
        assert row["Num. Ate Foods"] == pytest.approx(row["Age"])
        assert row["Birth Energy"] == pytest.approx(0.1 * (birth + 1), rel=1e-5)
        assert row["Last Energy"] == pytest.approx(0.1 * (death + 1), rel=1e-5)
        assert row["energy_mean"] == pytest.approx(
            0.1 * (birth + death + 2) / 2, rel=1e-5
        )
        n_distance_steps = max(death - birth - 2, 0)
        assert row["n_distance_steps"] == n_distance_steps
        assert row["Total Distance"] == pytest.approx(n_distance_steps)
        if n_distance_steps > 0:
            assert row["Avg. Distances"] == pytest.approx(1.0)

    assert by_uid[1]["Num. Children"] == 1
    assert by_uid[2]["Num. Children"] == 1
    assert by_uid[3]["Num. Children"] == 0
    assert by_uid[1]["action"] == pytest.approx(0.0)
    assert by_uid[1]["food_1"] == pytest.approx(1.0)

    pop = pl.read_parquet(out_dir / "popl.parquet")
    pop_by_step = dict(pop.iter_rows())
    assert pop_by_step[0] == 1
    assert pop_by_step[4] == 2
    assert pop_by_step[8] == 1
    assert pop_by_step[11] == 2
    assert pop.height == 20

    windows = pl.read_parquet(out_dir / "avgd_per_5step.parquet")
    uid2 = windows.filter(pl.col("unique_id") == 2).sort("Step")
    # 5, 5 and 4 steps of life left after each window start (unit=5)
    assert uid2["Step"].to_list() == [5, 10, 15]
    assert uid2["Avg. Distances"].to_list() == pytest.approx([1.0, 1.0, 1.0])

    grid = pl.read_parquet(out_dir / "xyrange.parquet")
    grid_row = grid.filter(pl.col("unique_id") == 1).to_dicts()[0]
    assert grid_row["t"] == 6  # end - start - 1
    assert grid_row["(1, 1)"] == pytest.approx(1.0)
    total_prob = sum(v for k, v in grid_row.items() if k.startswith("("))
    assert total_prob == pytest.approx(1.0)

    foods = pl.read_parquet(out_dir / "nfoods.parquet")
    assert foods.height == 20
    foods_by_step = dict(foods.iter_rows())
    assert foods_by_step[0] == 2
    assert foods_by_step[1] == 1


def test_preprocess_without_positions(tmp_path: Path) -> None:
    module = _load_module()
    logd = tmp_path / "run"
    out_dir = tmp_path / "out"
    _write_run(logd)
    for path in logd.glob("state-*.npz"):
        path.unlink()
    module.main(logd, out_dir=out_dir, unit=0, xyrange=False, nfoods=False)

    stats = pl.read_parquet(out_dir / "individual_stats.parquet")
    assert stats.height == 3
    assert "Avg. Distances" in stats.columns
    assert stats["Avg. Distances"].null_count() == 3
    assert not (out_dir / "avgd_per_0step.parquet").exists()
    assert not (out_dir / "xyrange.parquet").exists()
    assert not (out_dir / "nfoods.parquet").exists()
    assert (out_dir / "popl.parquet").exists()
