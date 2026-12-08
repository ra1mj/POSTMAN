#!/usr/bin/env python3
"""Measure held-out flange accuracy through the native Gento MuJoCo DDS loop."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from contextlib import closing
from pathlib import Path

import numpy as np

from postman.luna.control import LunaPolicy
from postman.luna.dds import DdsBridge, Limits
from postman.luna.model import BASE_RATE, DT, GROUP_SLICES, JOINT_RATE, LunaModel, default_urdf
from postman.luna.precision_workspace import load_workspace
from postman.luna.teleop import Teleop, sdk_sim_model
from postman.luna.web import Jog

DDS_CONFIG = ('<CycloneDDS><Domain Id="any"><General><Interfaces>'
              '<NetworkInterface name="lo"/></Interfaces><AllowMulticast>false</AllowMulticast>'
              '</General><Discovery><ParticipantIndex>auto</ParticipantIndex>'
              '<Peers><Peer Address="127.0.0.1"/></Peers></Discovery></Domain></CycloneDDS>')


class Input:
    command = Jog(np.zeros(17), 0., 0)

    def jog(self):
        return self.command

    def status(self, **fields):
        self.fields = fields


def select_cases(bank):
    rng = np.random.default_rng(68049)
    distance = bank["distance"]
    for name, region in (("near", distance < .18), ("medium", (distance >= .18) & (distance < .32)),
                         ("wide", distance >= .32)):
        for kind, hand in enumerate(("both", "left", "right")):
            indices = np.flatnonzero(region & (bank["kind"] == kind) & (bank["split"] == 2))
            if not len(indices):
                raise ValueError(f"missing test bin {name}/{hand}")
            yield f"{name}/{hand}", int(rng.choice(indices))


def rpy(matrix):
    pitch = np.arcsin(np.clip(-matrix[..., 2, 0], -1, 1))
    return np.stack((np.arctan2(matrix[..., 2, 1], matrix[..., 2, 2]), pitch,
                     np.arctan2(matrix[..., 1, 0], matrix[..., 0, 0])), axis=-1)


def run_case(robot, policy, bridge, q_goal, tcp_goal):
    operator = Input()
    limits = Limits(robot.bounds, JOINT_RATE, BASE_RATE)
    control = Teleop(bridge, robot, policy, limits, operator, "sim", tuple(GROUP_SLICES), 19.)
    control.feedback = bridge.feedback(hardware=False, command=True, wait=4.)
    control.step()
    q_start = control.feedback.q.copy()
    anchor = control.anchor
    values = np.zeros(17, dtype=float)
    trace = []
    settling = []
    reached_final_at = None
    start = time.monotonic()
    try:
        for t in range(205):
            time.sleep(max(0., start + t * DT - time.monotonic()))
            phase = np.clip((t - 3) / 92, 0., 1.)
            blend = phase**2 * (3. - 2. * phase)
            # Use FK of a joint-space waypoint to avoid forcing a direct sweep across the torso.
            posture = q_start + blend * (q_goal - q_start)
            desired, rotation, _ = robot.kinematics(posture[None])
            offset = values[:12].reshape(2, 6)
            offset[:, :3] = desired[0] - anchor.hands[0]
            offset[:, 3:] = rpy(rotation[0] @ anchor.rotations[0].transpose(0, 2, 1))
            operator.command = Jog(values.copy(), time.monotonic() + .20, 0)
            control.step()
            if t >= 95:
                actual, _, _ = robot.kinematics(control.feedback.q[None])
                error = 1000 * np.linalg.norm(actual[0] - tcp_goal, axis=-1)
                measured_at = time.monotonic()
                if reached_final_at is None:
                    reached_final_at = measured_at
                settling.append((measured_at - reached_final_at, float(error.max())))
                if t >= 185:
                    trace.append(error)
        control.pause(control.read(wait=.15))
    except (OSError, ValueError, RuntimeError) as error:
        measured = control.feedback.q if control.feedback is not None else q_start
        limit_distance = np.minimum(measured - robot.bounds[:, 0], robot.bounds[:, 1] - measured)
        nearest = int(np.argmin(limit_distance))
        control.abort()
        return {"complete": False, "error": str(error), "frame": t,
                "nearest_limit_index": nearest, "nearest_limit_rad": float(limit_distance[nearest])}
    samples = np.array(trace)
    times = {}
    for limit in (5, 10):
        successful = (round(settling[i][0], 3) for i in range(len(settling) - 19)
                      if max(v for _, v in settling[i:i + 20]) <= limit)
        times[f"sustained_{limit}mm_seconds"] = next(successful, None)
    return {"complete": len(samples) == 20, "held_wrist_mm": samples.mean(0).tolist(),
            "held_max_mm": float(samples.max()), "both_5mm": bool(samples.max() <= 5.),
            "both_10mm": bool(samples.max() <= 10.), **times}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--sdk-build", type=Path, default=Path("build/gento"))
    parser.add_argument("--urdf", type=Path, default=default_urdf())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", help="rerun a bin, e.g. wide/both")
    parser.add_argument("--domain", type=int, help="isolated simulation DDS domain")
    args = parser.parse_args()
    robot = LunaModel(args.urdf)
    policy = LunaPolicy(args.policy, robot)
    bank = load_workspace(args.workspace, robot)
    targets = dict(select_cases(bank))
    if args.case:
        if any(label not in targets for label in args.case):
            parser.error("unknown endpoint case")
        targets = {label: targets[label] for label in args.case}
    run = args.sdk_build.resolve()
    domain = args.domain if args.domain is not None else 110 + os.getpid() % 40
    cases = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="luna-endpoint-dds-") as temporary:
        model = Path(temporary) / "luna.xml"
        profile = Path(temporary) / "loopback.xml"
        sdk_sim_model(robot, model)
        profile.write_text(DDS_CONFIG)
        os.environ["CYCLONEDDS_URI"] = profile.as_uri()
        env = {**os.environ, "GENTO_DDS_DOMAIN": str(domain)}
        bridge = run / "gento_sdk_dds_ui_bridge"
        for label, index in targets.items():
            sim_args = [str(run / "gento_sdk_dds_sim_node"), "--model", "luna",
                        "--scope", "luna_sim", "--mjcf", str(model)]
            with subprocess.Popen(sim_args, env=env, stdout=subprocess.DEVNULL) as sim:
                try:
                    with closing(DdsBridge(bridge, "luna_sim", domain)) as b:
                        row = run_case(robot, policy, b, bank["q"][index], bank["hands"][index])
                finally:
                    sim.terminate()
                    sim.wait(timeout=4)
            cases.append({"name": label, "target_index": index, **row})
            evidence = {"policy": str(args.policy), "profile": policy.profile.name, "cases": cases}
            args.output.write_text(json.dumps(evidence, indent=2) + "\n")
            print(json.dumps(cases[-1]), flush=True)


if __name__ == "__main__":
    main()
