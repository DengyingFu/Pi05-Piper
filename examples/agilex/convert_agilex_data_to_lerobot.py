"""Convert synced AgileX/Piper episodes to LeRobot format for OpenPi.

The converter expects each episode to already contain sync.txt files produced by
the Piper data synchronization tools. By default it uses two RGB cameras:

  - camera/color/thirdPersonCamera
  - camera/color/pikaGripperDepthCamera

State is 7 arm joint positions plus 1 gripper distance. Action is the next
synced state's absolute target, using the final state for the last frame.

Example:
  .venv/bin/python examples/agilex/convert_agilex_data_to_lerobot.py \
      --dataset-dir /groups/2/fdy/OpenPi/agilex/data \
      --repo-id zty_group/agilex_piper_blocks
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
from PIL import Image
from tqdm import tqdm


DEFAULT_CAMERAS = {
    "third_person": Path("camera/color/thirdPersonCamera"),
    "gripper_rgb": Path("camera/color/pikaGripperDepthCamera"),
}

FISHEYE_CAMERA = {"gripper_fisheye": Path("camera/color/pikaGripperFisheyeCamera")}


def read_sync_names(topic_dir: Path) -> list[str]:
    sync_path = topic_dir / "sync.txt"
    if not sync_path.exists():
        raise FileNotFoundError(f"Missing sync file: {sync_path}")
    return [line.strip() for line in sync_path.read_text().splitlines() if line.strip()]


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_image(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))


def load_instruction(episode_dir: Path) -> str:
    instruction_path = episode_dir / "instructions.json"
    if not instruction_path.exists():
        return "perform the task"
    data = read_json(instruction_path)
    full_instructions = data.get("full-instructions") or data.get("full_instructions") or []
    if full_instructions:
        return str(full_instructions[0])
    segment_instructions = data.get("segment-instructions") or data.get("segment_instructions") or []
    if segment_instructions:
        return str(segment_instructions[0])
    return "perform the task"


def load_state(episode_dir: Path, arm_name: str, gripper_name: str) -> np.ndarray:
    arm = read_json(episode_dir / "arm/jointState/armJointState" / arm_name)
    gripper = read_json(episode_dir / "gripper/encoder/pikaGripper" / gripper_name)
    joints = np.asarray(arm["position"], dtype=np.float32)
    gripper_distance = np.asarray([gripper["distance"]], dtype=np.float32)
    return np.concatenate([joints, gripper_distance]).astype(np.float32)


def validate_equal_lengths(episode_dir: Path, streams: dict[str, list[str]]) -> int:
    lengths = {name: len(items) for name, items in streams.items()}
    unique_lengths = set(lengths.values())
    if len(unique_lengths) != 1:
        raise ValueError(f"Sync lengths differ in {episode_dir}: {lengths}")
    return unique_lengths.pop()


def iter_episode_dirs(dataset_dir: Path, max_episodes: int | None) -> list[Path]:
    episodes = sorted(
        [path for path in dataset_dir.iterdir() if path.is_dir() and path.name.startswith("episode")],
        key=lambda path: int(path.name.removeprefix("episode")) if path.name.removeprefix("episode").isdigit() else path.name,
    )
    if max_episodes is not None:
        episodes = episodes[:max_episodes]
    return episodes


def create_dataset(repo_id: str, fps: int, cameras: dict[str, Path], *, overwrite: bool) -> LeRobotDataset:
    output_path = HF_LEROBOT_HOME / repo_id
    if output_path.exists():
        if not overwrite:
            raise FileExistsError(f"{output_path} already exists. Pass --overwrite to replace it.")
        shutil.rmtree(output_path)

    features = {
        camera_name: {
            "dtype": "image",
            "shape": (480, 640, 3),
            "names": ["height", "width", "channel"],
        }
        for camera_name in cameras
    }
    features.update(
        {
            "state": {
                "dtype": "float32",
                "shape": (8,),
                "names": ["state"],
            },
            "actions": {
                "dtype": "float32",
                "shape": (8,),
                "names": ["actions"],
            },
        }
    )

    return LeRobotDataset.create(
        repo_id=repo_id,
        robot_type="agilex_piper",
        fps=fps,
        features=features,
        image_writer_threads=10,
        image_writer_processes=5,
    )


def convert(
    dataset_dir: Path,
    repo_id: str,
    *,
    fps: int,
    include_fisheye: bool,
    max_episodes: int | None,
    overwrite: bool,
) -> None:
    cameras = dict(DEFAULT_CAMERAS)
    if include_fisheye:
        cameras.update(FISHEYE_CAMERA)

    dataset = create_dataset(repo_id, fps, cameras, overwrite=overwrite)
    episode_dirs = iter_episode_dirs(dataset_dir, max_episodes)
    if not episode_dirs:
        raise FileNotFoundError(f"No episode* directories found under {dataset_dir}")

    for episode_dir in tqdm(episode_dirs, desc="Converting episodes"):
        streams = {
            "arm": read_sync_names(episode_dir / "arm/jointState/armJointState"),
            "gripper": read_sync_names(episode_dir / "gripper/encoder/pikaGripper"),
        }
        for camera_name, camera_dir in cameras.items():
            streams[camera_name] = read_sync_names(episode_dir / camera_dir)

        num_frames = validate_equal_lengths(episode_dir, streams)
        task = load_instruction(episode_dir)

        states = [
            load_state(episode_dir, streams["arm"][idx], streams["gripper"][idx])
            for idx in range(num_frames)
        ]

        for idx in range(num_frames):
            next_idx = min(idx + 1, num_frames - 1)
            frame = {
                "state": states[idx],
                "actions": states[next_idx],
                "task": task,
            }
            for camera_name, camera_dir in cameras.items():
                frame[camera_name] = read_image(episode_dir / camera_dir / streams[camera_name][idx])
            dataset.add_frame(frame)

        dataset.save_episode()

    print(f"Saved LeRobot dataset to: {HF_LEROBOT_HOME / repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--include-fisheye", action="store_true")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    convert(
        args.dataset_dir,
        args.repo_id,
        fps=args.fps,
        include_fisheye=args.include_fisheye,
        max_episodes=args.max_episodes,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
