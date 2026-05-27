import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_ROOT = (
    REPO_ROOT / "dataset" / "Put_the_dish_into_the_oven_to_heat_it_up"
)

LEFT_JOINT_KEY = "actions.left_joint.position"
LEFT_GRIPPER_KEY = "actions.left_gripper.position"
RIGHT_JOINT_KEY = "actions.right_joint.position"
RIGHT_GRIPPER_KEY = "actions.right_gripper.position"

DEFAULT_ACTION_KEYS = (
    LEFT_JOINT_KEY,
    LEFT_GRIPPER_KEY,
    RIGHT_JOINT_KEY,
    RIGHT_GRIPPER_KEY,
)


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _as_float_list(value) -> list[float]:
    if isinstance(value, np.ndarray):
        return [float(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [float(v) for v in value]
    return [float(value)]


def _pad(values: list[float], size: int) -> list[float]:
    if len(values) > size:
        return values[:size]
    return values + [0.0] * (size - len(values))


def build_action_vector(row: pd.Series, action_keys=DEFAULT_ACTION_KEYS) -> list[float]:
    for key in action_keys:
        if key not in row:
            raise KeyError(f"Missing action column: {key}")

    left_joints = _pad(_as_float_list(row[LEFT_JOINT_KEY]), 7)
    right_joints = _pad(_as_float_list(row[RIGHT_JOINT_KEY]), 7)
    left_gripper = _as_float_list(row[LEFT_GRIPPER_KEY])[:1] or [0.0]
    right_gripper = _as_float_list(row[RIGHT_GRIPPER_KEY])[:1] or [0.0]

    return (
        [0.0] * 7
        + [0.0] * 7
        + left_joints
        + right_joints
        + left_gripper
        + right_gripper
    )


def add_action_column_to_parquet(
    parquet_path: Path,
    action_keys=DEFAULT_ACTION_KEYS,
    overwrite: bool = False,
) -> bool:
    df = pd.read_parquet(parquet_path)
    if "action" in df.columns and not overwrite:
        return False

    missing = [key for key in action_keys if key not in df.columns]
    if missing:
        raise KeyError(f"{parquet_path} missing action source columns: {missing}")

    df["action"] = df.apply(lambda row: build_action_vector(row, action_keys), axis=1)
    df.to_parquet(parquet_path, index=False)
    return True


def _default_action_text(episode: dict, action_text: str | None) -> str:
    if action_text is not None:
        return action_text
    tasks = episode.get("tasks") or []
    if tasks:
        return str(tasks[0])
    return ""


def add_action_config_to_episodes(
    episodes_path: Path,
    action_text: str | None = None,
    overwrite: bool = False,
) -> int:
    episodes = _read_jsonl(episodes_path)
    updated = 0
    for episode in episodes:
        if episode.get("action_config") and not overwrite:
            continue
        length = int(episode["length"])
        episode["action_config"] = [
            {
                "start_frame": 0,
                "end_frame": length,
                "action_text": _default_action_text(episode, action_text),
            }
        ]
        updated += 1

    if updated:
        _write_jsonl(episodes_path, episodes)
    return updated


def update_info_action_feature(
    info_path: Path,
    action_dim: int,
    overwrite: bool = False,
) -> bool:
    info = _read_json(info_path)
    features = info.setdefault("features", {})
    if "action" in features and not overwrite:
        return False

    features["action"] = {
        "dtype": "float32",
        "shape": [action_dim],
        "names": [f"action_{idx}" for idx in range(action_dim)],
    }
    _write_json(info_path, info)
    return True


def compute_action_dim(dataset_root: Path, action_keys=DEFAULT_ACTION_KEYS) -> int:
    parquet_paths = sorted((dataset_root / "data").glob("chunk-*/episode_*.parquet"))
    if not parquet_paths:
        raise FileNotFoundError(f"No parquet episodes found under {dataset_root / 'data'}")
    df = pd.read_parquet(parquet_paths[0])
    return len(build_action_vector(df.iloc[0], action_keys))


def prepare_lingbot_dataset(
    dataset_root: str | Path = DEFAULT_DATASET_ROOT,
    action_text: str | None = None,
    action_keys=DEFAULT_ACTION_KEYS,
    overwrite_action: bool = False,
    overwrite_action_config: bool = False,
) -> dict:
    dataset_root = Path(dataset_root)
    episodes_path = dataset_root / "meta" / "episodes.jsonl"
    info_path = dataset_root / "meta" / "info.json"
    if not episodes_path.exists():
        raise FileNotFoundError(f"Missing episodes metadata: {episodes_path}")
    if not info_path.exists():
        raise FileNotFoundError(f"Missing dataset info: {info_path}")

    action_dim = compute_action_dim(dataset_root, action_keys)
    parquets_updated = 0
    for parquet_path in sorted((dataset_root / "data").glob("chunk-*/episode_*.parquet")):
        if add_action_column_to_parquet(
            parquet_path,
            action_keys=action_keys,
            overwrite=overwrite_action,
        ):
            parquets_updated += 1

    episodes_updated = add_action_config_to_episodes(
        episodes_path,
        action_text=action_text,
        overwrite=overwrite_action_config,
    )
    info_updated = update_info_action_feature(
        info_path,
        action_dim=action_dim,
        overwrite=overwrite_action,
    )
    return {
        "dataset_root": str(dataset_root),
        "action_dim": action_dim,
        "parquets_updated": parquets_updated,
        "episodes_updated": episodes_updated,
        "info_updated": int(info_updated),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a LeRobot dataset for LingBot-VA post-training."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument(
        "--action-text",
        default=None,
        help="Override action_config.action_text for every episode.",
    )
    parser.add_argument("--overwrite-action", action="store_true")
    parser.add_argument("--overwrite-action-config", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = prepare_lingbot_dataset(
        dataset_root=args.dataset_root,
        action_text=args.action_text,
        overwrite_action=args.overwrite_action,
        overwrite_action_config=args.overwrite_action_config,
    )
    print(json.dumps(summary, indent=2))
