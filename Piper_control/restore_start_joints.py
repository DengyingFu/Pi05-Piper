#!/usr/bin/env python3
"""Move Piper to the known start pose and open the Pika gripper."""

from __future__ import annotations

import argparse
import time

import numpy as np

from pi05_piper_sdk_runner import (
    PikaGripperSerial,
    connect_robot,
    enable_piper,
    motion_ready,
)


START_JOINTS = np.array(
    [-0.186348804, 0.390168354, -0.382837971, -0.089884456, 0.793793197, -0.014084807],
    dtype=np.float32,
)
TOLERANCE = 0.02
TIMEOUT_S = 30.0
PIKA_SDK_MAX_M = 0.09
PIKA_STATE_MAX_M = 0.11
PIKA_ENABLE_SETTLE_S = 1.0
PIKA_TOLERANCE_M = 0.002


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--can-channel", default="can0")
    parser.add_argument("--pika-port", default="/dev/ttyUSB0")
    parser.add_argument("--yes", action="store_true", help="skip the MOVE confirmation")
    args = parser.parse_args()

    robot = connect_robot(args.can_channel)
    pika_gripper = None
    try:
        deadline = time.monotonic() + 5.0
        feedback = None
        while feedback is None and time.monotonic() < deadline:
            feedback = robot.get_joint_angles()
            if feedback is None:
                time.sleep(0.05)
        if feedback is None:
            raise RuntimeError("Piper joint feedback was unavailable for 5 seconds")
        current = np.asarray(feedback.msg, dtype=np.float32)
        if current.shape != (6,) or not np.isfinite(current).all():
            raise RuntimeError(f"invalid Piper joint feedback: {current}")

        print(f"current joints: {current.tolist()}")
        print(f"target joints:  {START_JOINTS.tolist()}")
        print(f"maximum delta: {np.max(np.abs(START_JOINTS - current)):.4f} rad")
        if not args.yes and input("Clear the arm path, then type MOVE to continue: ") != "MOVE":
            print("cancelled; no enable or motion command was sent")
            return

        pika_gripper = PikaGripperSerial(
            args.pika_port, PIKA_STATE_MAX_M, PIKA_STATE_MAX_M
        )
        enable_piper(robot)
        robot.move_j(START_JOINTS.tolist())
        deadline = time.monotonic() + TIMEOUT_S
        while time.monotonic() < deadline:
            error = motion_ready(robot)
            if error:
                raise RuntimeError(error)
            feedback = robot.get_joint_angles()
            if feedback is not None:
                current = np.asarray(feedback.msg, dtype=np.float32)
                if np.max(np.abs(START_JOINTS - current)) <= TOLERANCE:
                    print(f"start pose reached: {current.tolist()}")
                    break
            time.sleep(0.05)
        else:
            raise RuntimeError(
                f"start pose was not reached within {TIMEOUT_S:.0f} seconds; "
                f"last feedback={current.tolist()}"
            )

        pika_gripper.enable_at_current_width()
        time.sleep(PIKA_ENABLE_SETTLE_S)
        pika_gripper.move_width_m(PIKA_SDK_MAX_M)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            width_m = pika_gripper.read_width_m()
            if abs(width_m - PIKA_SDK_MAX_M) <= PIKA_TOLERANCE_M:
                print(f"Pika gripper opened to {width_m * 1000.0:.2f} mm")
                return
            time.sleep(0.05)
        raise RuntimeError(
            f"Pika gripper did not open within 10 seconds; "
            f"last width={width_m * 1000.0:.2f} mm"
        )
    finally:
        if pika_gripper is not None:
            pika_gripper.close()
        robot.disconnect()


if __name__ == "__main__":
    main()
