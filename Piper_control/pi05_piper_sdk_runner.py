#!/usr/bin/env python3
"""Run a pi0.5 policy on a Piper arm with a serial Pika Gripper.

Hardware split:
- Piper six joints: pyAgxArm over SocketCAN (for example, can0)
- Pika Gripper: official pika_sdk over a serial device (for example, /dev/ttyUSB0)
- Two RealSense RGB cameras: pyrealsense2

The default mode captures one live observation and performs one inference without
motor enable or motion commands. Use --enable-motion only after stopping Pika
teleoperation, verifying camera roles, and testing the gripper independently.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


PROMPT = "pick up the red block and place it on the green block"
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
CAMERA_FPS = 30
ACTION_HORIZON = 10
JOINT_LOW = np.array(
    [-2.617994, 0.0, -2.967060, -1.745330, -1.221730, -2.094396],
    dtype=np.float32,
)
JOINT_HIGH = np.array(
    [2.617994, 3.141593, 0.0, 1.745330, 1.221730, 2.094396],
    dtype=np.float32,
)
GRIPPER_LOW_M = 0.0
MODEL_GRIPPER_HIGH_M = 0.1


@dataclass
class Frame:
    rgb: np.ndarray
    received_at: float


def make_state(joints: object, gripper_width_m: float) -> np.ndarray:
    joints_array = np.asarray(joints, dtype=np.float32)
    if joints_array.shape != (6,) or not np.isfinite(joints_array).all():
        raise ValueError("joint feedback must contain six finite positions")
    if (
        not np.isfinite(gripper_width_m)
        or not GRIPPER_LOW_M <= gripper_width_m <= MODEL_GRIPPER_HIGH_M
    ):
        raise ValueError("gripper feedback must be a finite opening in [0, 0.1] metres")
    return np.r_[
        joints_array,
        np.float32(0.0),
        np.float32(gripper_width_m),
    ].astype(np.float32)


def validate_actions(actions: object) -> np.ndarray:
    actions_array = np.asarray(actions, dtype=np.float32)
    if actions_array.shape != (ACTION_HORIZON, 8):
        raise ValueError(
            f"policy must return ({ACTION_HORIZON}, 8) actions, got {actions_array.shape}"
        )
    if not np.isfinite(actions_array).all():
        raise ValueError("policy returned a non-finite action")
    return actions_array


def safe_target(
    action: object,
    joints: object,
    gripper_width_m: float,
    max_joint_step: float,
    max_gripper_step_m: float,
    pika_max_width_m: float,
) -> tuple[list[float], float]:
    """Validate absolute pi0.5 actions and limit one command step."""
    action_array = np.asarray(action, dtype=np.float32)
    joints_array = np.asarray(joints, dtype=np.float32)
    if action_array.shape != (8,) or not np.isfinite(action_array).all():
        raise ValueError("action must be eight finite values")
    if np.any(
        action_array[:6] < JOINT_LOW - max_joint_step
    ) or np.any(action_array[:6] > JOINT_HIGH + max_joint_step):
        raise ValueError("policy action exceeds Piper joint limits")

    requested_width_m = float(action_array[7])
    if not GRIPPER_LOW_M <= requested_width_m <= MODEL_GRIPPER_HIGH_M:
        raise ValueError(
            "policy action requests an invalid gripper opening: "
            f"{requested_width_m:.4f} m; model range is [0, 0.1] m"
        )
    # The official Pika docs call 0-90 mm the typical range, but the current
    # SDK's linkage model accepts a geometric range of about 0-109 mm.  pi0.5
    # encodes at most 0.1 m, so this runner caps commands at the configured
    # limit (100 mm by default).
    requested_width_m = min(requested_width_m, pika_max_width_m)

    target_joints = np.clip(
        np.clip(action_array[:6], JOINT_LOW, JOINT_HIGH),
        joints_array - max_joint_step,
        joints_array + max_joint_step,
    )
    target_width_m = float(
        np.clip(
            requested_width_m,
            gripper_width_m - max_gripper_step_m,
            gripper_width_m + max_gripper_step_m,
        )
    )
    target_width_m = float(np.clip(target_width_m, GRIPPER_LOW_M, pika_max_width_m))
    return [*map(float, target_joints)], target_width_m


def self_test() -> None:
    state = make_state(np.arange(6, dtype=np.float32), 0.04)
    assert state.shape == (8,) and state[6] == 0.0 and state[7] == np.float32(0.04)
    actions = validate_actions(np.zeros((10, 8), dtype=np.float32))
    assert actions.shape == (10, 8)
    joints, width = safe_target(
        np.zeros(8, dtype=np.float32),
        np.zeros(6),
        0.04,
        0.02,
        0.005,
        0.09,
    )
    assert joints == [0.0] * 6 and np.isclose(width, 0.035)
    joints, _ = safe_target(
        np.array([0.0, 0.0, 0.006, 0.0, 0.0, 0.0, 0.0, 0.04]),
        np.array([0.0, 0.0, 0.012, 0.0, 0.0, 0.0]),
        0.04,
        0.02,
        0.005,
        0.09,
    )
    assert joints[2] == 0.0
    try:
        validate_actions(np.zeros((9, 8), dtype=np.float32))
    except ValueError:
        pass
    else:
        raise AssertionError("short action chunks must be rejected")
    print("self-test passed")


class RealSensePair:
    """Two RGB pipelines read concurrently for more reliable multicamera capture."""

    def __init__(
        self,
        third_serial: str,
        wrist_serial: str,
        *,
        fps: int = CAMERA_FPS,
        timeout_ms: int = 10_000,
        warmup_frames: int = 5,
    ) -> None:
        try:
            import pyrealsense2 as rs
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "pyrealsense2 is required; install it in the pi05-client environment"
            ) from error

        self._rs = rs
        self._fps = fps
        self._timeout_ms = timeout_ms
        self._executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="realsense"
        )
        self._third_serial = third_serial
        self._wrist_serial = wrist_serial
        self._third = None
        self._wrist = None

        try:
            self._third = self._start(third_serial, role="third")
            self._wrist = self._start(wrist_serial, role="wrist")
            for _ in range(warmup_frames):
                self.read()
            print(
                f"RealSense pair ready: third={third_serial} wrist={wrist_serial} "
                f"stream={IMAGE_WIDTH}x{IMAGE_HEIGHT}@{fps}"
            )
        except Exception:
            self.close()
            raise

    def _start(self, serial: str, *, role: str) -> Any:
        pipeline = self._rs.pipeline()
        config = self._rs.config()
        config.enable_device(serial)
        config.enable_stream(
            self._rs.stream.color,
            IMAGE_WIDTH,
            IMAGE_HEIGHT,
            self._rs.format.rgb8,
            self._fps,
        )
        profile = pipeline.start(config)
        device = profile.get_device()
        usb_type = "unknown"
        try:
            info = self._rs.camera_info.usb_type_descriptor
            if device.supports(info):
                usb_type = device.get_info(info)
        except Exception:
            pass
        print(
            f"started RealSense role={role} serial={serial} "
            f"usb={usb_type} stream={IMAGE_WIDTH}x{IMAGE_HEIGHT}@{self._fps}"
        )
        return pipeline

    def _frame(self, pipeline: Any, serial: str, role: str) -> Frame:
        try:
            frames = pipeline.wait_for_frames(timeout_ms=self._timeout_ms)
        except RuntimeError as error:
            raise RuntimeError(
                f"RealSense {role} camera {serial} did not produce a frame within "
                f"{self._timeout_ms} ms. Check its USB cable/port with `lsusb -t`, "
                "test the camera alone, and avoid sharing a USB 2.0 hub."
            ) from error
        frame = frames.get_color_frame()
        if not frame:
            raise RuntimeError(
                f"RealSense {role} camera {serial} returned a frameset without colour"
            )
        rgb = np.ascontiguousarray(np.asanyarray(frame.get_data()))
        if rgb.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3) or rgb.dtype != np.uint8:
            raise ValueError(
                f"unexpected {role} camera frame from {serial}: "
                f"shape={rgb.shape}, dtype={rgb.dtype}"
            )
        return Frame(rgb, time.monotonic())

    def read(self) -> tuple[Frame, Frame]:
        if self._third is None or self._wrist is None:
            raise RuntimeError("RealSense pair is not fully initialized")
        third_future = self._executor.submit(
            self._frame, self._third, self._third_serial, "third"
        )
        wrist_future = self._executor.submit(
            self._frame, self._wrist, self._wrist_serial, "wrist"
        )
        return third_future.result(), wrist_future.result()

    def close(self) -> None:
        for pipeline in (self._third, self._wrist):
            if pipeline is not None:
                try:
                    pipeline.stop()
                except Exception:
                    pass
        self._third = None
        self._wrist = None
        executor = getattr(self, "_executor", None)
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None


def list_cameras() -> None:
    try:
        import pyrealsense2 as rs
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "pyrealsense2 is required; install it in the pi05-client environment"
        ) from error
    devices = list(rs.context().query_devices())
    if not devices:
        raise RuntimeError("no RealSense devices found")
    for device in devices:
        print(
            f"serial={device.get_info(rs.camera_info.serial_number)} "
            f"name={device.get_info(rs.camera_info.name)}"
        )


class PikaGripperSerial:
    """Small safety wrapper around the official pika_sdk Gripper class."""

    def __init__(
        self,
        port: str,
        max_width_m: float,
        feedback_max_width_m: float,
    ) -> None:
        try:
            from pika.gripper import Gripper
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "Pika SDK is required. In this environment run: "
                "pip install agx-pypika"
            ) from error

        self.port = port
        self.max_width_m = max_width_m
        self.feedback_max_width_m = feedback_max_width_m
        self._device = Gripper(port)
        self._connected = False

        if not self._device.connect():
            raise RuntimeError(
                f"could not connect to Pika Gripper at {port}; check the serial path "
                "and dialout permission"
            )
        self._connected = True
        time.sleep(0.25)
        raw_width_mm = self.read_raw_width_mm()
        state_width_m = self._state_width_m(raw_width_mm)
        print(
            f"connected to Pika Gripper port={port} "
            f"raw_width={raw_width_mm:.2f} mm state_width={state_width_m * 1000.0:.2f} mm"
        )

    def read_raw_width_mm(self) -> float:
        value = self._device.get_gripper_distance()
        if value is None:
            raise RuntimeError("Pika Gripper returned no opening-distance feedback")
        width_mm = float(value)
        feedback_max_mm = self.feedback_max_width_m * 1000.0
        if not np.isfinite(width_mm) or not -0.5 <= width_mm <= feedback_max_mm + 0.5:
            raise RuntimeError(
                f"invalid Pika Gripper feedback: {width_mm!r} mm; "
                f"sanity range is 0-{feedback_max_mm:.1f} mm"
            )
        return width_mm

    def _state_width_m(self, raw_width_mm: float) -> float:
        # pi0.5's state channel is defined on [0, 0.1] m.  Small calibration
        # overshoots are accepted as feedback and clipped only for the model.
        return float(
            np.clip(raw_width_mm / 1000.0, GRIPPER_LOW_M, self.max_width_m)
        )

    def read_width_m(self) -> float:
        return self._state_width_m(self.read_raw_width_mm())

    def enable_at_current_width(self) -> float:
        raw_width_mm = self.read_raw_width_mm()
        max_command_mm = self.max_width_m * 1000.0
        if raw_width_mm > max_command_mm + 0.5:
            raise RuntimeError(
                f"motion blocked: Pika feedback is {raw_width_mm:.2f} mm, above the "
                f"configured command limit {max_command_mm:.1f} mm. Close the gripper "
                "below the command limit first, or verify its zero calibration."
            )
        current_width_m = self._state_width_m(raw_width_mm)
        if not self._device.enable():
            raise RuntimeError("Pika Gripper motor enable failed")
        time.sleep(0.2)
        # Command the current measured opening so enable does not intentionally
        # request a sudden position change.
        self.move_width_m(current_width_m)
        return current_width_m

    def move_width_m(self, width_m: float) -> None:
        if not np.isfinite(width_m) or not 0.0 <= width_m <= self.max_width_m:
            raise ValueError(
                f"Pika target width must be within 0-{self.max_width_m * 1000.0:.1f} mm"
            )
        width_mm = float(width_m * 1000.0)
        if not self._device.set_gripper_distance(width_mm):
            raise RuntimeError(f"Pika Gripper rejected target opening {width_mm:.2f} mm")

    def print_status(self) -> None:
        raw_width_mm = self.read_raw_width_mm()
        state_width_mm = self._state_width_m(raw_width_mm) * 1000.0
        print(f"Pika raw opening feedback: {raw_width_mm:.2f} mm")
        print(f"Pika width sent to pi0.5 state: {state_width_mm:.2f} mm")
        if raw_width_mm > self.max_width_m * 1000.0:
            print(
                "WARNING: feedback exceeds the configured command/model limit; "
                "read-only check is allowed, but motion enable will be blocked."
            )
        try:
            print(f"Pika motor data: {self._device.get_motor_data()}")
        except Exception as error:  # Status is diagnostic only.
            print(f"Pika motor data unavailable: {error}")
        try:
            print(f"Pika motor status: {self._device.get_motor_status()}")
        except Exception as error:  # Status is diagnostic only.
            print(f"Pika motor status unavailable: {error}")

    def close(self) -> None:
        if self._connected:
            self._device.disconnect()
            self._connected = False


def pika_check(args: argparse.Namespace) -> None:
    gripper = PikaGripperSerial(
        args.pika_port,
        args.pika_max_width_mm / 1000.0,
        args.pika_feedback_max_width_mm / 1000.0,
    )
    try:
        gripper.print_status()
        print("read-only Pika check passed; no enable or motion command was sent")
    finally:
        gripper.close()


def select_firmware(version: str, piper_fw: Any) -> Any:
    if version >= "S-V1.8-8":
        return piper_fw.V188
    if version >= "S-V1.8-3":
        return piper_fw.V183
    return piper_fw.DEFAULT


def connect_robot(can_channel: str) -> Any:
    try:
        from pyAgxArm import AgxArmFactory, ArmModel, PiperFW, create_agx_arm_config
    except ModuleNotFoundError as error:
        raise RuntimeError("pyAgxArm is required in the pi05-client environment") from error

    def build(firmware: Any) -> Any:
        config = create_agx_arm_config(
            robot=ArmModel.PIPER,
            firmeware_version=firmware,
            interface="socketcan",
            channel=can_channel,
            auto_connect=False,
        )
        robot_instance = AgxArmFactory.create_arm(config)
        robot_instance.connect()
        return robot_instance

    robot = build(PiperFW.DEFAULT)
    deadline = time.monotonic() + 5.0
    firmware = None
    while time.monotonic() < deadline:
        firmware = robot.get_firmware()
        if firmware is not None:
            break
        time.sleep(0.05)
    if firmware is None:
        robot.disconnect()
        raise RuntimeError("Piper firmware feedback was unavailable")

    version = firmware["software_version"]
    selected = select_firmware(version, PiperFW)
    if selected != PiperFW.DEFAULT:
        robot.disconnect()
        robot = build(selected)
    print(f"connected to Piper firmware={version} channel={can_channel}")
    return robot


def read_feedback(
    robot: Any,
    pika_gripper: PikaGripperSerial,
) -> tuple[np.ndarray, float]:
    joint = robot.get_joint_angles()
    if joint is None:
        raise RuntimeError("waiting for Piper joint feedback")
    joints = np.asarray(joint.msg, dtype=np.float32)
    width_m = pika_gripper.read_width_m()
    return make_state(joints, width_m), width_m


def motion_ready(robot: Any) -> str | None:
    if hasattr(robot, "has_comm_error") and robot.has_comm_error():
        return f"Piper communication error: {robot.get_comm_error()}"
    return None


def enable_piper(robot: Any, timeout: float = 2.0) -> None:
    """Retry enable while the Piper publishes its post-command status."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if robot.enable():
            return
        time.sleep(0.05)
    raise RuntimeError("Piper joints could not be enabled within 2 seconds")


def get_policy(host: str, port: int) -> Any:
    try:
        from openpi_client import websocket_client_policy
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "openpi_client is required in the pi05-client environment"
        ) from error
    return websocket_client_policy.WebsocketClientPolicy(host=host, port=port)


def run(args: argparse.Namespace) -> None:
    cameras = RealSensePair(
        args.third_serial,
        args.wrist_serial,
        fps=args.camera_fps,
        timeout_ms=args.camera_timeout_ms,
        warmup_frames=args.camera_warmup_frames,
    )
    robot = None
    pika_gripper = None
    try:
        robot = connect_robot(args.can_channel)
        pika_gripper = PikaGripperSerial(
            args.pika_port,
            args.pika_max_width_mm / 1000.0,
            args.pika_feedback_max_width_mm / 1000.0,
        )
        policy = get_policy(args.host, args.port)

        state, width_m = read_feedback(robot, pika_gripper)
        print(
            "initial state: "
            f"joints={state[:6].tolist()} pika_width={width_m * 1000.0:.2f} mm"
        )

        if args.enable_motion:
            error = motion_ready(robot)
            if error:
                raise RuntimeError(f"motion blocked: {error}")
            held_width_m = pika_gripper.enable_at_current_width()
            print(f"Pika Gripper enabled at {held_width_m * 1000.0:.2f} mm")
            enable_piper(robot)
            print("MOTION ENABLED: stop all other Piper/Pika command sources")
        else:
            print("inference only: no motor enable or motion command will be sent")

        actions: deque[np.ndarray] = deque()
        while True:
            third, wrist = cameras.read()
            if abs(third.received_at - wrist.received_at) > args.max_image_skew:
                raise RuntimeError(
                    "camera frames are too far apart; check USB bandwidth and camera ownership"
                )

            state, width_m = read_feedback(robot, pika_gripper)
            if args.enable_motion:
                error = motion_ready(robot)
                if error:
                    actions.clear()
                    raise RuntimeError(f"motion blocked: {error}")

            if not actions:
                observation = {
                    "observation/image": third.rgb,
                    "observation/wrist_image": wrist.rgb,
                    "observation/state": state,
                    "prompt": PROMPT,
                }
                response = policy.infer(observation)
                if "actions" not in response:
                    raise KeyError("policy response does not contain 'actions'")
                chunk = validate_actions(response["actions"])
                print(f"policy action[0]={chunk[0].tolist()}")
                if not args.enable_motion:
                    return
                actions.extend(chunk[: args.chunk_steps])

            action = actions.popleft()
            joints, width_target_m = safe_target(
                action,
                state[:6],
                width_m,
                args.max_joint_step,
                args.max_gripper_step,
                args.pika_max_width_mm / 1000.0,
            )
            robot.move_j(joints)
            pika_gripper.move_width_m(width_target_m)
            time.sleep(1.0 / args.camera_fps)
    finally:
        cameras.close()
        if pika_gripper is not None:
            pika_gripper.close()
        if robot is not None:
            robot.disconnect()


def preview(args: argparse.Namespace) -> None:
    cameras = RealSensePair(
        args.third_serial,
        args.wrist_serial,
        fps=args.camera_fps,
        timeout_ms=args.camera_timeout_ms,
        warmup_frames=args.camera_warmup_frames,
    )
    try:
        if args.preview_dir:
            from PIL import Image

            directory = Path(args.preview_dir)
            directory.mkdir(parents=True, exist_ok=True)
            third, wrist = cameras.read()
            third_path = directory / f"third_{args.third_serial}.png"
            wrist_path = directory / f"wrist_{args.wrist_serial}.png"
            Image.fromarray(third.rgb).save(third_path)
            Image.fromarray(wrist.rgb).save(wrist_path)
            print(f"saved third preview: {third_path}")
            print(f"saved wrist preview: {wrist_path}")
            return

        if not os.environ.get("DISPLAY"):
            raise RuntimeError(
                "no graphical display; rerun with --preview-dir /tmp/pi05-preview"
            )
        import tkinter as tk
        from PIL import Image, ImageTk

        window = tk.Tk()
        window.title("Piper RealSense preview")
        third_label = tk.Label(window)
        wrist_label = tk.Label(window)
        third_label.pack(side="left")
        wrist_label.pack(side="left")
        running = True

        def stop_preview() -> None:
            nonlocal running
            running = False

        window.protocol("WM_DELETE_WINDOW", stop_preview)

        deadline = time.monotonic() + args.preview_seconds
        while running and time.monotonic() < deadline:
            third, wrist = cameras.read()
            third_image = ImageTk.PhotoImage(Image.fromarray(third.rgb))
            wrist_image = ImageTk.PhotoImage(Image.fromarray(wrist.rgb))
            third_label.configure(image=third_image)
            wrist_label.configure(image=wrist_image)
            third_label.image = third_image
            wrist_label.image = wrist_image
            window.update()
        window.destroy()
    finally:
        cameras.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="10.105.0.3")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--can-channel", default="can0")
    parser.add_argument("--pika-port", default="/dev/ttyUSB0")
    parser.add_argument(
        "--pika-max-width-mm",
        type=float,
        default=100.0,
        help="maximum Pika command/model width in mm (default: 100)",
    )
    parser.add_argument(
        "--pika-feedback-max-width-mm",
        type=float,
        default=110.0,
        help="read-feedback sanity limit in mm (default: 110)",
    )
    parser.add_argument("--third-serial")
    parser.add_argument("--wrist-serial")
    parser.add_argument(
        "--camera-fps",
        type=int,
        choices=(15, 30),
        default=30,
        help="RGB frame rate for both RealSense cameras (default: 30)",
    )
    parser.add_argument(
        "--camera-timeout-ms",
        type=int,
        default=10_000,
        help="per-camera frame timeout in milliseconds (default: 10000)",
    )
    parser.add_argument(
        "--camera-warmup-frames",
        type=int,
        default=5,
        help="discard this many startup frame pairs (default: 5)",
    )
    parser.add_argument("--enable-motion", action="store_true")
    parser.add_argument(
        "--chunk-steps",
        type=int,
        default=1,
        help="execute this many actions from each 10-step policy chunk (default: 1)",
    )
    parser.add_argument("--max-joint-step", type=float, default=0.02)
    parser.add_argument("--max-gripper-step", type=float, default=0.005)
    parser.add_argument("--max-image-skew", type=float, default=0.05)
    parser.add_argument("--list-cameras", action="store_true")
    parser.add_argument("--pika-check", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--preview-seconds", type=float, default=20.0)
    parser.add_argument(
        "--preview-dir",
        help="save one third/wrist PNG pair instead of opening GUI windows",
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.pika_max_width_mm <= 0 or args.pika_max_width_mm > 100:
        parser.error("--pika-max-width-mm must be in (0, 100]")
    if (
        args.pika_feedback_max_width_mm < args.pika_max_width_mm
        or args.pika_feedback_max_width_mm > 120
    ):
        parser.error(
            "--pika-feedback-max-width-mm must be >= --pika-max-width-mm and <= 120"
        )
    if args.self_test or args.list_cameras or args.pika_check:
        return args
    if not args.third_serial or not args.wrist_serial:
        parser.error("--third-serial and --wrist-serial are required")
    if args.third_serial == args.wrist_serial:
        parser.error("third and wrist cameras must use different serial numbers")
    if args.max_joint_step <= 0 or args.max_gripper_step <= 0:
        parser.error("step limits must be positive")
    if args.camera_timeout_ms < 1_000:
        parser.error("--camera-timeout-ms must be at least 1000")
    if not 0 <= args.camera_warmup_frames <= 100:
        parser.error("--camera-warmup-frames must be in [0, 100]")
    if not 1 <= args.chunk_steps <= ACTION_HORIZON:
        parser.error(f"--chunk-steps must be in [1, {ACTION_HORIZON}]")
    if args.max_image_skew <= 0 or args.preview_seconds <= 0:
        parser.error("image skew and preview duration must be positive")
    return args


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
    elif args.list_cameras:
        list_cameras()
    elif args.pika_check:
        pika_check(args)
    elif args.preview:
        preview(args)
    else:
        run(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(
            "stopped; no automatic Piper disable or emergency stop was sent",
            file=sys.stderr,
        )
