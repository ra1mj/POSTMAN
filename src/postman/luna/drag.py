"""Drag Luna's wrist targets in a local MuJoCo simulation."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import tempfile
import threading
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import viser
from viser.transforms import SO3

from .control import LEAD_TIME, LunaPolicy, Target, decode, tracking
from .dds import DdsBridge, Feedback, Limits, UnchangedMotionState
from .model import DT, GROUP_SLICES, HANDS, HOME, LunaModel, default_urdf
from .mujoco_viewer import LunaView
from .teleop import Teleop, sdk_sim_model
from .web import COMMAND_SCALE, DEADMAN_SECONDS, Jog

DDS_LOOPBACK = """<CycloneDDS><Domain Id="any"><General><Interfaces>
<NetworkInterface name="lo"/></Interfaces><AllowMulticast>false</AllowMulticast></General>
<Discovery><ParticipantIndex>auto</ParticipantIndex><Peers><Peer Address="127.0.0.1"/>
</Peers></Discovery></Domain></CycloneDDS>"""
COLORS = ((33, 178, 255), (255, 147, 39))
TARGET_SPEED = 0.75
TARGET_ACCELERATION = 3.2
MAX_TARGET_HEIGHT = 1.70
WAIST = GROUP_SLICES["waist"]
WAIST_SPEED = 0.125
DRAG_JOINT_RATE = np.repeat([WAIST_SPEED, 1.60, 1.60, 0.40], [6, 7, 7, 2])
WAIST_TARGET_BLEND = DT / (0.09 + DT)
COM_DEADBAND = 0.010
COM_WEIGHT = 3.0
COM_RETURN_SPEED = 0.012


def advance_setpoints(points: np.ndarray, velocity: np.ndarray, targets: np.ndarray) -> None:
    """Advance each Cartesian goal with bounded speed and acceleration."""
    delta = targets - points
    distance = np.linalg.norm(delta, axis=1, keepdims=True)
    speed = np.minimum(TARGET_SPEED, np.sqrt(2 * TARGET_ACCELERATION * distance))
    speed = np.minimum(speed, distance / (3 * DT))
    change = speed * delta / np.maximum(distance, 1e-12) - velocity
    acceleration_step = DT * TARGET_ACCELERATION
    can_stop = np.linalg.norm(velocity, axis=1, keepdims=True) <= acceleration_step
    done = (distance < .0002) & can_stop
    velocity += change * np.minimum(
        1., acceleration_step / np.maximum(np.linalg.norm(change, axis=1, keepdims=True), 1e-12),
    )
    points += np.where(done, delta, DT * velocity)
    velocity[done[:, 0]] = 0.


class DragTeleop(Teleop):
    def __init__(self, bridge: DdsBridge, robot: LunaModel, policy: LunaPolicy,
                 limits: Limits, operator):
        super().__init__(bridge, robot, policy, limits, operator, "sim",
                         ("waist", "left_arm", "right_arm"), 100.)
        self.drag_profile = replace(policy.profile, xyz_gain=8.0,
                                    rotation_weight=0.06, residual_gain=.10)
        self.home_com = robot.center_of_mass(HOME)[0][:2]

    def prepare_speed(self, group: str) -> float:
        return 52. if group == "waist" else self.speed

    def balance_task(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        com, jacobian = self.robot.center_of_mass(q)
        shift = com[:2] - self.home_com
        distance = np.linalg.norm(shift)
        excess = max(0., distance - COM_DEADBAND)
        weight = COM_WEIGHT * min(1., excess / COM_DEADBAND)
        outward = shift / max(distance, 1e-12)
        return_speed = min(excess, COM_RETURN_SPEED)
        return (weight * outward @ jacobian[:2])[None, None], np.array([[-weight * return_speed]])

    def operator_targets(self, feedback: Feedback, jog: Jog):
        hand_offsets = jog.values[:12].reshape(2, 6)[:, :3]
        goal = replace(self.anchor, hands=self.anchor.hands + hand_offsets)
        q = feedback.q[None]
        hands, _, _ = self.robot.kinematics(q)
        error = np.linalg.norm(goal.hands - hands, axis=-1).max()
        # Let the arms dominate small corrections. Bring in the waist on large reaches.
        assist = np.clip((error - 0.035) / 0.115, 0., 1.)
        waist_freedom = 0.0016 + 0.009 * assist**2
        control = tracking(self.robot, q, self.qd[None], feedback.velocity[None], goal,
                           self.drag_profile, self.limits.position, waist_freedom=waist_freedom,
                           position_only=True, joint_rate=self.limits.rate,
                           balance=self.balance_task(q[0]))
        _, angles = decode(control, self.policy(control.observation), q, self.limits.position,
                           self.limits.base, self.drag_profile, joint_rate=self.limits.rate)
        # The waist follows the slower WBC reference, with no learned residual.
        rate = control.reference[0, 3:][WAIST] * self.limits.rate[WAIST]
        desired = feedback.q[WAIST] + LEAD_TIME * rate
        previous = self.previous_target[WAIST]
        increment = np.clip(WAIST_TARGET_BLEND * (desired - previous),
                            -WAIST_SPEED * DT, WAIST_SPEED * DT)
        angles[0, WAIST] = np.clip(previous + increment, *self.limits.position[WAIST].T)
        errors = np.linalg.norm(control.position_error[0], axis=1)
        return np.zeros(3), angles[0], errors.tolist()


class DragView:
    def __init__(self, server: viser.ViserServer, scene: LunaView, frame: Feedback):
        self.server, self.scene = server, scene
        self.wrists = [scene.model.body(name).id for name in HANDS]
        self.base = scene.model.body("base_link").id
        scene.update(frame)
        self.home_com = self.horizontal_com()
        self.actual = scene.data.xpos[self.wrists].copy()
        self.targets = self.actual.copy()
        self.setpoints = self.actual.copy()
        self.setpoint_velocity = np.zeros_like(self.setpoints)
        self.values = np.zeros_like(COMMAND_SCALE)
        self.lock = threading.Lock()
        self.owner: int | None = None
        self.sequence = 0
        self.message = ""
        self.reset_requested = threading.Event()

        server.scene.set_up_direction("+z")
        server.scene.add_grid("/地面", width=2.8, height=2.8, cell_size=0.1,
                              section_size=0.5, cell_color=(192, 202, 214),
                              section_color=(139, 159, 180))
        self.meshes = {}
        model = scene.model
        for geom in np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_MESH):
            mesh = model.geom_dataid[geom]
            v, f = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
            self.meshes[geom] = server.scene.add_mesh_simple(
                f"/Luna/{geom}", model.mesh_vert[v:v + model.mesh_vertnum[mesh]],
                model.mesh_face[f:f + model.mesh_facenum[mesh]],
                color=tuple(np.rint(255 * model.geom_rgba[geom, :3]).astype(int)),
            )

        self.markers, self.lines = [], []
        for i, (name, color) in enumerate(zip(HANDS, COLORS)):
            marker = server.scene.add_icosphere(f"/目标/{name}", radius=0.041,
                                                color=color, position=self.targets[i],
                                                cast_shadow=False)
            self.markers.append(marker)
            self.lines.append(server.scene.add_line_segments(
                f"/误差/{name}", np.array([[self.actual[i], self.targets[i]]]), color,
                thickness=2., thickness_units="screen",
            ))
            self.bind_drag(i, marker)

        server.gui.add_markdown(
            "## 末端拖动\n"
            "拖蓝球移动左手，拖橙球移动右手。松开后继续追踪目标。\n\n"
            "按住 **Shift** 上下拖球，可前伸或收回。拖空白处旋转视角，滚轮缩放。"
        )
        self.readout = server.gui.add_markdown("")
        home = server.gui.add_button("回零位", icon=viser.Icon.HOME)
        button = server.gui.add_button("停止并对齐目标", icon=viser.Icon.PLAYER_STOP)

        @home.on_click
        async def _(_event):
            self.request_reset()

        @button.on_click
        async def _(_event):
            self.stop()

        @server.on_client_connect
        async def _(client):
            client.camera.position = (2.51, -1.17, 1.43)
            client.camera.look_at = (0.14, 0., 0.78)
            client.camera.up_direction = (0., 0., 1.)

        @server.on_client_disconnect
        async def _(client):
            self.stop(owner=client.client_id)

        self.update(frame, None)

    def bind_drag(self, index: int, marker: viser.IcosphereHandle) -> None:
        start = np.zeros(3)
        target = np.zeros(3)
        gesture: tuple[int, int] | None = None

        @marker.on_drag("left", modifier="shift")
        @marker.on_drag
        async def _(event):
            nonlocal start, target, gesture
            point = np.asarray(event.end_position)
            if not np.isfinite(point).all():
                return
            with self.lock:
                if event.phase == "start":
                    if self.reset_requested.is_set() or self.owner not in (None, event.client_id):
                        return
                    gesture = (event.client_id, self.sequence)
                    self.owner, self.message = event.client_id, ""
                    start = np.asarray(event.start_position)
                    target = self.targets[index].copy()
                if gesture != (event.client_id, self.sequence) or self.owner != event.client_id:
                    return
                delta = point - start
                if event.modifier == "shift":
                    down = SO3(event.client.camera.wxyz).as_matrix()[:, 1]
                    delta = np.array([-delta @ down, 0., 0.])
                # Leave joint range and collision checks to the controller as well.
                self.targets[index] = np.clip(
                    target + delta, [0.07, -0.66, 0.50], [0.88, 0.66, MAX_TARGET_HEIGHT],
                )
                marker.position = self.targets[index]
                if event.phase == "end":
                    gesture = None

    def request_reset(self) -> None:
        with self.lock:
            if self.reset_requested.is_set():
                return
            self._align_targets("正在回零")
            self.readout.content = "**MuJoCo 仿真 · 正在回零**"
            self.reset_requested.set()

    def stop(self, message: str = "", *, owner: int | None = None) -> None:
        with self.lock:
            if self.reset_requested.is_set() or (owner is not None and owner != self.owner):
                return
            self._align_targets(message)

    def _align_targets(self, message: str) -> None:
        # Called with the operator lock held.
        self.owner, self.message = None, message
        self.sequence += 1
        self.targets[:] = self.actual
        self.setpoints[:] = self.actual
        self.setpoint_velocity.fill(0.)
        self.values.fill(0.)
        for marker, position in zip(self.markers, self.targets):
            marker.position = position

    def jog(self) -> Jog:
        with self.lock:
            expires = time.monotonic() + DEADMAN_SECONDS if self.owner is not None else 0.
            return Jog(self.values.copy(), expires, self.sequence)

    def status(self, **_fields) -> None:
        # The display below uses DDS feedback and the requested world-space position.
        pass

    def horizontal_com(self) -> np.ndarray:
        data = self.scene.data
        relative = data.subtree_com[self.base] - data.xpos[self.base]
        return (relative @ data.xmat[self.base].reshape(3, 3))[:2]

    def update(self, frame: Feedback, anchor: Target | None, *, reset: bool = False) -> None:
        if reset and frame.base_pose is None:
            frame = replace(frame, base_pose=np.zeros(3))
        self.scene.update(frame)
        data = self.scene.data
        with self.server.atomic(), self.lock:
            self.actual = data.xpos[self.wrists].copy()
            if reset:
                self.home_com = self.horizontal_com()
                self._align_targets("已回零")
                self.reset_requested.clear()
            elif self.owner is None:
                self.targets[:] = self.actual
                self.setpoints[:] = self.actual
                for marker, position in zip(self.markers, self.targets):
                    marker.position = position
            elif anchor is not None:
                advance_setpoints(self.setpoints, self.setpoint_velocity, self.targets)
                hands = self.setpoints.copy()
                if frame.base_pose is not None:
                    x, y, yaw = frame.base_pose
                    c, s = np.cos(yaw), np.sin(yaw)
                    hands[:, :2] = (hands[:, :2] - [x, y]) @ [[c, -s], [s, c]]
                self.values[:12].reshape(2, 6)[:, :3] = hands - anchor.hands[0]
            for i, line in enumerate(self.lines):
                line.points = np.array([[self.actual[i], self.targets[i]]])
            left, right = np.linalg.norm(self.actual - self.targets, axis=1) * 1000.
            com_shift = np.linalg.norm(self.horizontal_com() - self.home_com) * 1000.
            state = self.message or ("已就绪" if self.owner is None else "追踪目标")
            self.readout.content = (
                f"**MuJoCo 仿真 · {state}**\n\n"
                f"左手高度 {self.actual[0, 2]:.2f} / {self.targets[0, 2]:.2f} m · {left:.1f} mm\n\n"
                f"右手高度 {self.actual[1, 2]:.2f} / {self.targets[1, 2]:.2f} m · {right:.1f} mm\n"
                f"\n重心水平偏移 **{com_shift:.1f} mm**"
            )
            quat = np.empty(4)
            for geom, handle in self.meshes.items():
                mujoco.mju_mat2Quat(quat, data.geom_xmat[geom])
                handle.wxyz = tuple(quat)
                handle.position = tuple(data.geom_xpos[geom])


def run(args, robot: LunaModel, policy: LunaPolicy, stopping: threading.Event) -> None:
    sdk = args.sdk_build.resolve()
    simulator = sdk / "gento_sdk_dds_sim_node"
    executable = sdk / "gento_sdk_dds_ui_bridge"
    with tempfile.TemporaryDirectory(prefix="postman-luna-drag-") as directory:
        tmp = Path(directory)
        mjcf = tmp / "luna.xml"
        sdk_sim_model(robot, mjcf)
        config = tmp / "cyclonedds.xml"
        config.write_text(DDS_LOOPBACK)
        os.environ["CYCLONEDDS_URI"] = config.as_uri()
        env = {**os.environ, "GENTO_DDS_DOMAIN": str(args.domain)}
        command = [str(simulator), "--model", "luna", "--scope", "luna_sim", "--mjcf", str(mjcf)]
        server = drag = None
        limits = Limits(robot.bounds, DRAG_JOINT_RATE, np.zeros(3))
        try:
            while not stopping.is_set():
                started = time.time_ns()
                sim = subprocess.Popen(command, env=env)
                try:
                    with closing(DdsBridge(executable, "luna_sim", args.domain)) as bridge:
                        frame = bridge.feedback(hardware=False, command=True, wait=4.,
                                                after=started)
                        resetting = drag is not None
                        if resetting:
                            if not np.allclose(frame.q, HOME, rtol=0., atol=0.001):
                                raise ValueError("Luna simulator did not restart at its home pose")
                        else:
                            server = viser.ViserServer(host="127.0.0.1", port=args.port,
                                                       label="Luna 680", verbose=False)
                            drag = DragView(server, LunaView(robot.urdf), frame)
                            url = f"http://127.0.0.1:{server.get_port()}/"
                            print(f"Luna 末端拖动 · {url}", flush=True)
                        control = DragTeleop(bridge, robot, policy, limits, drag)
                        if resetting:
                            drag.update(frame, None, reset=True)
                            print("Luna 已回零", flush=True)
                        try:
                            while not (stopping.is_set() or drag.reset_requested.is_set()):
                                before = time.monotonic()
                                try:
                                    control.step(wait=0.15)
                                except UnchangedMotionState:
                                    # Retry a duplicate while feedback is within its age budget.
                                    continue
                                except (ValueError, RuntimeError, OSError) as error:
                                    control.abort()
                                    drag.stop(f"已停止 · {error}")
                                    if bridge.failure or sim.poll() is not None:
                                        raise
                                drag.update(control.feedback or frame, control.anchor)
                                drag.reset_requested.wait(max(0., DT - (time.monotonic() - before)))
                        finally:
                            control.abort()
                finally:
                    sim.terminate()
                    try:
                        sim.wait(timeout=4.)
                    except subprocess.TimeoutExpired:
                        sim.kill()
                        sim.wait()
        finally:
            if server is not None:
                server.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--sdk-build", type=Path, default=Path("build/gento"))
    parser.add_argument("--urdf", type=Path, default=default_urdf())
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--domain", type=int, default=223)
    args = parser.parse_args()
    robot = LunaModel(args.urdf)
    policy = LunaPolicy(args.policy, robot)
    stopping = threading.Event()

    def stop(_signal, _frame):
        stopping.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    run(args, robot, policy, stopping)


if __name__ == "__main__":
    main()
