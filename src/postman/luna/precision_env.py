"""CUDA endpoint tracking environment with the deployable PPO/WBC contract."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from .control import LEAD_TIME, PRECISION_WBC, WbcProfile
from .model import DT, HANDS, JOINTS, LunaModel
from .supermimic_motion import JOINT_SCALE
from .supermimic_sim import WarpLuna

EPISODE = 160


@dataclass
class Observation:
    state: torch.Tensor
    base_and_joint_rate: torch.Tensor
    position_error: torch.Tensor
    rotation_error: torch.Tensor
    head_error: torch.Tensor


def anisotropic_angle_error(goal, actual):
    relative = goal @ actual.transpose(-1, -2)
    return .5 * torch.stack((relative[..., 2, 1] - relative[..., 1, 2],
                             relative[..., 0, 2] - relative[..., 2, 0],
                             relative[..., 1, 0] - relative[..., 0, 1]), dim=-1)


class PrecisionEnv:
    def __init__(self, robot: LunaModel, workspace: dict, count: int, device: torch.device,
                 profile: WbcProfile = PRECISION_WBC):
        self.sim = sim = WarpLuna(robot, count, device)
        self.device = device
        self.count = count
        self.profile = profile
        self.hands = self._ids([sim.cpu_model.body(name).id for name in HANDS])
        self.joints = self._ids([sim.cpu_model.joint(name).id for name in JOINTS])
        self.chassis = sim.cpu_model.body("base_link").id
        self.position = wp.to_torch(sim.data.xpos)
        self.rotation = wp.to_torch(sim.data.xmat).reshape(count, -1, 3, 3)
        self.axis = wp.to_torch(sim.data.xaxis)
        self.anchor = wp.to_torch(sim.data.xanchor)
        self.chain = self._tensor(robot.chain.astype(np.float32))[None, :, :, None]
        w = profile.rotation_weight
        self.weights = self._tensor([1, 1, 1, w, w, w] * 2)
        self.regularization = torch.eye(12, device=device) * profile.damping
        self.freedom = self._tensor([.14] * 6 + [1.] * 14 + [0.] * 2)[None, :, None]
        self.q_mat = self._tensor(workspace["q"])
        self.target_xyz = self._tensor(workspace["hands"])
        self.target_rotation = self._tensor(workspace["rotations"])
        self.target_distance = self._tensor(workspace["distance"])
        self.zero_base = torch.zeros((count, 3), device=device)
        self.zero_action = torch.zeros((count, 25), device=device)
        self.ones = torch.ones(count, dtype=torch.bool, device=device)
        train = workspace["split"] == 0
        distance = workspace["distance"]
        self.samples = [self._ids(np.flatnonzero(train & selection)) for selection in (
            distance < .18, (distance >= .18) & (distance < .32), distance >= .32
        )]
        if any(len(ids) == 0 for ids in self.samples):
            raise ValueError("workspace must include near, medium and wide targets")
        with wp.ScopedStream(sim.stream):
            mjw.kinematics(sim.model, sim.data)
            with wp.ScopedCapture(stream=sim.stream) as captured:
                mjw.kinematics(sim.model, sim.data)
        self.geometry_graph = captured.graph

    def _tensor(self, data):
        return torch.as_tensor(data, dtype=torch.float32, device=self.device)

    def _ids(self, data):
        return torch.as_tensor(data, dtype=torch.long, device=self.device)

    def geometry(self):
        with wp.ScopedStream(self.sim.stream):
            wp.capture_launch(self.geometry_graph)
        root = self.position[:, self.chassis, None, :]
        rotation = self.rotation[:, self.chassis]
        hands = (self.position[:, self.hands] - root) @ rotation
        axes = self.axis[:, self.joints] @ rotation
        anchors = (self.anchor[:, self.joints] - root) @ rotation
        rotations = rotation.transpose(-1, -2)[:, None] @ self.rotation[:, self.hands]
        return hands, rotations, axes, anchors

    def sample(self, fraction: float) -> torch.Tensor:
        # Increase the wide-target share from 22% to 51%, retaining a near-goal subset.
        choice = torch.rand(self.count, device=self.device)
        near_cut = .38 - .19 * fraction
        medium_cut = .78 - .29 * fraction
        draws = [bank[torch.randint(len(bank), (self.count,), device=self.device)]
                 for bank in self.samples]
        return torch.where(choice < near_cut, draws[0],
                           torch.where(choice < medium_cut, draws[1], draws[2]))

    def reset(self, indices: torch.Tensor, train: bool):
        sim = self.sim
        self.indices = indices
        self.age = 0
        self.goal_xyz = self.target_xyz[indices]
        self.goal_rot = self.target_rotation[indices]
        self.goal_q = self.q_mat[indices]
        self.ramp = (28 + 105 * self.target_distance[indices]).clamp(32, 74)[:, None]
        self.t_goal = self.zero_base
        self.gain = torch.ones((self.count, 1), device=self.device)
        self.delay = torch.zeros((self.count, 1), dtype=torch.bool, device=self.device)
        q = torch.broadcast_to(sim.home, (self.count, 22)).clone()
        if train:
            selector = torch.rand((self.count, 1), device=self.device)
            weight = torch.where(selector < .55, 0., .55 * torch.rand_like(selector))
            q += weight * (self.goal_q - q)
            moving = torch.rand((self.count, 1), device=self.device) < .16
            self.t_goal = .36 * (2 * torch.rand_like(self.zero_base) - 1.) * sim.base_rate * moving
            self.gain = .85 + .30 * torch.rand_like(self.gain)
            self.delay = torch.rand((self.count, 1), device=self.device) < .14
        commands = torch.cat(((q - sim.home) / JOINT_SCALE, self.zero_base), dim=1)
        sim.reset(self.ones, commands, perturb=False)
        self.q = q
        self.qd = torch.zeros_like(q)
        self.q_start = q
        self.base = self.zero_base
        self.previous_target = q
        self.previous_base = self.zero_base
        self.previous_action = self.zero_action
        self.start_xyz, self.start_rotation, _, _ = self.geometry()
        self.current = self.observe()
        return self.current.state

    def observe(self) -> Observation:
        sim = self.sim
        fraction = (self.age / self.ramp).clamp(0., 1.)
        blend = fraction.square() * (3. - 2. * fraction)
        hands, rotations, axis, anchor = self.geometry()
        xyz = torch.lerp(self.start_xyz, self.goal_xyz, blend[:, :, None]) - hands
        rotation = torch.lerp(self.start_rotation, self.goal_rot, blend[:, :, None, None])
        rpy = anisotropic_angle_error(rotation, rotations)
        head = torch.lerp(self.q_start[:, -2:], self.goal_q[:, -2:], blend) - self.q[:, -2:]
        velocity = torch.cat((self.profile.xyz_gain * xyz, self.profile.rotation_gain * rpy), -1)
        velocity = velocity.reshape(self.count, 12) * self.weights
        direction = hands[:, :, None] - anchor[:, None]
        jac_pos = torch.linalg.cross(axis[:, None].expand_as(direction), direction)
        jac_rot = axis[:, None].expand_as(jac_pos)
        jacobian = torch.cat((jac_pos, jac_rot), -1) * self.chain
        weighted = jacobian.transpose(-1, -2).reshape(self.count, 12, 22) * self.weights[:, None]
        transpose = weighted.transpose(1, 2) * self.freedom
        if self.profile.position_margin:
            low, high = self.sim.bounds.T
            pull = (transpose @ velocity[..., None]).squeeze(-1)
            room = torch.where(pull >= 0., high - self.q, self.q - low)
            limit_weight = ((room - self.profile.position_margin) / .055).clamp(.08, 1.)
            transpose = transpose * limit_weight[..., None]
        normal = weighted @ transpose + self.regularization
        solution = torch.linalg.solve_ex(normal, velocity[..., None], check_errors=False).result
        rates = (transpose @ solution).squeeze(-1)
        rates[:, -2:] = 2 * head
        ratio = rates / sim.joint_rate
        ratio = ratio / ratio.abs().amax(dim=1, keepdim=True).clamp(min=1.)
        base = self.t_goal * blend / sim.base_rate
        reference = torch.cat((base, ratio), dim=1).clamp(-1., 1.)
        state = torch.cat((self.q, self.qd / sim.joint_rate, self.base / sim.base_rate,
                           base, xyz.flatten(1) * 5., rpy.flatten(1) * 2., head * 4., reference), 1)
        return Observation(state.clamp(-5., 5.), reference, xyz, rpy, head)

    def command(self, action):
        sim = self.sim
        c = self.current
        p = self.profile
        action = action.clamp(-1., 1.)
        ref = c.base_and_joint_rate
        base = (ref[:, :3] * (1. + .18 * action[:, :3]) * sim.base_rate)
        base = base.clamp(-sim.base_rate, sim.base_rate)
        error = c.position_error.norm(dim=-1) + p.residual_rotation_weight * c.rotation_error.norm(
            dim=-1,
        )
        gate = torch.cat((error.amax(1, keepdim=True).expand(-1, 6),
                          error.repeat_interleave(7, dim=1), .35 * c.head_error.abs()), 1)
        gate = (gate / p.residual_width).clamp(0., 1.)
        rate = ref[:, 3:] + p.residual_gain * action[:, 3:] * gate
        lead = LEAD_TIME * sim.joint_rate
        target = self.q + lead * rate.clamp(-1., 1.)
        low, high = sim.bounds.T
        margin = (.05 * (high - low)).clamp(max=p.position_margin)
        target = target.clamp(low, high)
        target = torch.where(rate.abs() > 1e-7, target.clamp(low + margin, high - margin), target)
        slew = DT * sim.joint_rate
        target = target.clamp(self.previous_target - slew, self.previous_target + slew)
        target = target.clamp(self.q - lead, self.q + lead).clamp(low, high)
        return target, base

    def step(self, action):
        sim = self.sim
        target, base = self.command(action)
        applied = torch.where(self.delay, self.previous_target, target)
        applied = (self.q + self.gain * (applied - self.q)).clamp(*sim.bounds.T)
        twist = torch.where(self.delay, self.previous_base, base)
        command = torch.cat(((applied - sim.home) / JOINT_SCALE, twist / sim.base_rate), 1)
        state = sim.step(command)
        q = state[:, :22] * JOINT_SCALE + sim.home
        self.qd = .55 * self.qd + .45 * (q - self.q) / DT
        self.q = q
        self.base = state[:, -3:] * sim.base_rate
        self.age += 1
        self.current = c = self.observe()
        distance = c.position_error.norm(dim=-1)
        fine = torch.exp(-.5 * (distance / .008).square())
        coarse = torch.exp(-distance / .060)
        settled = (self.age > self.ramp[:, 0]).float()
        # Worst-hand accuracy prevents the controller from favouring the easier endpoint.
        smooth = (action.clamp(-1., 1.) - self.previous_action).square().mean(dim=1)
        reward = (1.45 * coarse.mean(1) + (1.0 + settled) * fine.mean(1)
                  + .8 * settled * fine.amin(1) + .12 * torch.exp(-3 * c.rotation_error.norm(
                      dim=-1).mean(1)) - .035 * smooth - .007 * action.square().mean(1))
        self.previous_target = target
        self.previous_base = base
        self.previous_action = action.clamp(-1., 1.)
        return c.state, reward
