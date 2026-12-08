"""Batched MuJoCo Warp physics for Luna supermimic training."""

from __future__ import annotations

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

from .model import BASE_RATE, DT, HOME, JOINT_RATE, JOINTS, LunaModel
from .supermimic_motion import JOINT_SCALE

BASE_JOINTS = ("mimic_base_x", "mimic_base_y", "mimic_base_yaw")
STATE_SIZE = 47
CONTROL_SIZE = 25
SUBSTEPS = 5


def planar_model(robot: LunaModel) -> mujoco.MjModel:
    spec = robot.spec.copy()
    spec.option.timestep = DT / SUBSTEPS
    # The bare URDF has fixed caster geometry. Planar velocity servos model the RDK interface.
    chassis = spec.body("base_link")
    for index, name in enumerate(BASE_JOINTS):
        axis = [0., 0., 0.]
        axis[index] = 1.
        joint_type = mujoco.mjtJoint.mjJNT_SLIDE if index < 2 else mujoco.mjtJoint.mjJNT_HINGE
        chassis.add_joint(name=name, type=joint_type, axis=axis)
        gain = 1000. if index < 2 else 220.
        actuator = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        actuator.set_to_velocity(gain)
    return spec.compile()


class WarpLuna:
    def __init__(self, robot: LunaModel, count: int, device: torch.device):
        if device.type != "cuda":
            raise ValueError("Luna SuperMimic requires a CUDA device for parallel MuJoCo Warp")
        self.device = device
        self.count = count
        self.cpu_model = model = planar_model(robot)
        self.wp_device = str(device)
        wp.init()
        if not torch.cuda.current_stream(device).cuda_stream:
            torch.cuda.set_stream(torch.cuda.Stream(device=device))
        self.torch_stream = torch.cuda.current_stream(device)
        self.stream = wp.stream_from_torch(self.torch_stream)
        self.home = torch.as_tensor(HOME, dtype=torch.float32, device=device)
        self.base_rate = torch.as_tensor(BASE_RATE, dtype=torch.float32, device=device)
        self.joint_rate = torch.as_tensor(JOINT_RATE, dtype=torch.float32, device=device)
        self.bounds = torch.as_tensor(robot.bounds, dtype=torch.float32, device=device)
        with wp.ScopedDevice(self.wp_device), wp.ScopedStream(self.stream):
            self.model = mjw.put_model(model)
            self.data = mjw.put_data(model, mujoco.MjData(model), nworld=count, nconmax=0, njmax=64)
            self.qpos = wp.to_torch(self.data.qpos)
            self.qvel = wp.to_torch(self.data.qvel)
            self.control = wp.to_torch(self.data.ctrl)
            self.reset_mask = torch.ones(count, dtype=torch.bool, device=device)
            self.wp_reset_mask = wp.from_torch(self.reset_mask, dtype=wp.bool)
            self.joint_q = self._slots(JOINTS, "qposadr")
            self.joint_v = self._slots(JOINTS, "dofadr")
            self.base_v = self._slots(BASE_JOINTS, "dofadr")
            self.yaw_qpos = int(model.joint(BASE_JOINTS[-1]).qposadr[0])
            self.joint_act = self._actuator_slots(JOINTS)
            self.base_act = self._actuator_slots(BASE_JOINTS)
            # Initialize all kernels on this stream before capturing the repeated physics step.
            self.qpos[:, self.joint_q] = self.home
            self.control[:, self.joint_act] = self.home
            mjw.step(self.model, self.data)
            mjw.reset_data(self.model, self.data, self.wp_reset_mask)
            wp.synchronize()
            with wp.ScopedCapture(stream=self.stream) as capture:
                for _ in range(SUBSTEPS):
                    mjw.step(self.model, self.data)
            self.graph = capture.graph

    def _slots(self, names, attribute):
        return torch.tensor([int(getattr(self.cpu_model.joint(n), attribute)[0]) for n in names],
                            device=self.device)

    def _actuator_slots(self, names):
        ids = [self.cpu_model.actuator(name).id for name in names]
        return torch.tensor(ids, device=self.device)

    @staticmethod
    def _rotate(xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        x, y = xy.unbind(-1)
        c, s = torch.cos(yaw), torch.sin(yaw)
        return torch.stack((c * x - s * y, s * x + c * y), -1)

    def state(self) -> torch.Tensor:
        q = self.qpos[:, self.joint_q]
        velocity = self.qvel[:, self.joint_v]
        base = self.qvel[:, self.base_v]
        body_xy = self._rotate(base[:, :2], -self.qpos[:, self.yaw_qpos])
        twist = torch.cat((body_xy, base[:, 2:]), dim=-1)
        return torch.cat(((q - self.home) / JOINT_SCALE, velocity / self.joint_rate,
                          twist / self.base_rate), dim=-1)

    def reset(self, mask: torch.Tensor, motion: torch.Tensor, perturb: bool) -> None:
        # reset_data also resets MuJoCo's acceleration warm-start and other hidden buffers.
        self.reset_mask.copy_(mask)
        with wp.ScopedStream(self.stream):
            mjw.reset_data(self.model, self.data, self.wp_reset_mask)
        q = motion[:, :22] * JOINT_SCALE + self.home
        if perturb:
            q = q + .023 * torch.randn_like(q)
        q = q.clamp(self.bounds[:, 0], self.bounds[:, 1])
        self.qpos[:, self.joint_q] = torch.where(mask[:, None], q, self.qpos[:, self.joint_q])
        self.control[:, self.joint_act] = torch.where(mask[:, None], q,
                                                      self.control[:, self.joint_act])
        base_velocity = motion[:, 22:] * self.base_rate
        self.qvel[:, self.base_v] = torch.where(mask[:, None], base_velocity,
                                                self.qvel[:, self.base_v])

    def step(self, control: torch.Tensor) -> torch.Tensor:
        self.control[:, self.joint_act] = control[:, :22] * JOINT_SCALE + self.home
        body_twist = control[:, 22:] * self.base_rate
        world_xy = self._rotate(body_twist[:, :2], self.qpos[:, self.yaw_qpos])
        self.control[:, self.base_act] = torch.cat((world_xy, body_twist[:, 2:]), dim=-1)
        with wp.ScopedStream(self.stream):
            wp.capture_launch(self.graph)
        return self.state()
