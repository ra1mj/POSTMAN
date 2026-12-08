"""Bilingual Natural Language & Unified Tri-Anchor Control Interface for Luna 680.

Architecture grounded in:
- SuperMimic (CoRL 2026): shared low-level motor execution + 1-step forward dynamics feedback
- HOVER / MaskedMimic (2024-2025): unified multi-mode sparse anchor command masking
- LangWBC (RSS 2025) / SONIC / HoloMotion-2 (2026): hierarchical language-to-motion program
  compilation with C2 minimum-jerk trajectory interpolation over a single RL-WBC policy.
"""

from __future__ import annotations

import json
import math
import os
import re
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .ego_bridge import (
    IND_BASE_RATE,
    build_ego_feedback,
    parse_ego_message,
)
from .self_collision import check_exact_mujoco_self_collision

DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[4] / "outputs/luna_industrial_cell/flashsac_best.pt"
)


@dataclass
class OscillationSpec:
    """Optional smooth C2-windowed periodic overlay on normalized ego_cmd channels."""

    # Mapping from ego_cmd index (0..13) -> (amplitude, frequency_hz, phase_rad)
    channels: dict[int, tuple[float, float, float]] = field(default_factory=dict)


@dataclass
class MotionSegment:
    """Single timed phase in a whole-body MotionProgram."""

    label: str
    duration_s: float
    payload: dict[str, Any]
    blend_s: float = 0.85
    oscillation: OscillationSpec | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "label": self.label,
            "duration_s": round(float(self.duration_s), 3),
            "blend_s": round(float(self.blend_s), 3),
            "payload": self.payload,
        }
        if self.oscillation is not None and self.oscillation.channels:
            out["oscillation"] = {
                str(k): [round(float(x), 4) for x in v]
                for k, v in self.oscillation.channels.items()
            }
        return out


@dataclass
class MotionProgram:
    """Ordered sequence of smooth Tri-Anchor segments compiled from language or JSON."""

    source_text: str
    segments: list[MotionSegment]
    planner_backend: str = "bilingual_compiler"

    @property
    def total_duration_s(self) -> float:
        return sum(max(0.1, s.duration_s) for s in self.segments)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_text": self.source_text,
            "planner_backend": self.planner_backend,
            "total_duration_s": round(self.total_duration_s, 3),
            "segments": [s.to_dict() for s in self.segments],
        }


def min_jerk_poly(tau: float) -> float:
    """Flash & Hogan (1985) C2 quintic minimum-jerk interpolation scalar s(tau) in [0, 1]."""
    t = max(0.0, min(1.0, float(tau)))
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def _c2_window(elapsed_s: float, duration_s: float, ramp_s: float = 0.45) -> float:
    """Smooth C2 fade-in / fade-out envelope for periodic motion overlays."""
    ramp = min(ramp_s, 0.35 * max(duration_s, 0.2))
    if ramp <= 1e-4:
        return 1.0
    if elapsed_s < ramp:
        return min_jerk_poly(elapsed_s / ramp)
    rem = duration_s - elapsed_s
    if rem < ramp:
        return min_jerk_poly(rem / ramp)
    return 1.0


class MinimumJerkInterpolator:
    """Generates C2-smooth 20 Hz Tri-Anchor command streams across MotionProgram segments."""

    def __init__(self, *, dt: float = 0.05, device: str | torch.device = "cpu"):
        self.dt = float(dt)
        self.device = torch.device(device)
        self.current_cmd = torch.zeros((1, 14), device=self.device, dtype=torch.float32)
        self.current_mask = torch.tensor(
            [[1.0, 1.0, 1.0, 1.0, 0.0]], device=self.device, dtype=torch.float32
        )

    def sync_state(self, cmd: torch.Tensor, mask: torch.Tensor) -> None:
        self.current_cmd = cmd[:1].to(device=self.device, dtype=torch.float32).clone()
        self.current_mask = mask[:1].to(device=self.device, dtype=torch.float32).clone()

    def sample_segment(self, segment: MotionSegment) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Compile one MotionSegment into a sequence of C2-smooth ``(cmd [1,14], mask [1,5])``."""
        if "raw_cmd" in segment.payload:
            raw_cmd = segment.payload["raw_cmd"]
            raw_mask = segment.payload.get("raw_mask", [1.0, 1.0, 1.0, 1.0, 0.0])
            target_cmd = torch.tensor(raw_cmd, device=self.device, dtype=torch.float32).reshape(
                1, 14
            )
            target_mask = torch.tensor(raw_mask, device=self.device, dtype=torch.float32).reshape(
                1, 5
            )
        else:
            target_cmd, target_mask, _ = parse_ego_message(
                segment.payload, num_envs=1, device=self.device
            )
        start_cmd = self.current_cmd.clone()
        steps = max(2, int(round(segment.duration_s / self.dt)))
        blend_s = max(self.dt, min(segment.blend_s, segment.duration_s))

        # Preserve prior target pose on anchors that are explicitly omitted when staying in ego mode
        effective_mask = target_mask.clone()
        if effective_mask[0, 4].item() < 0.5:
            # Keep non-base anchors anchored smoothly instead of snapping back to zero
            for a_idx, sl in ((1, slice(3, 6)), (2, slice(6, 10)), (3, slice(10, 14))):
                if effective_mask[0, a_idx].item() < 0.5:
                    target_cmd[:, sl] = start_cmd[:, sl]
                    effective_mask[:, a_idx] = 1.0
            if effective_mask[0, 0].item() < 0.5:
                target_cmd[:, 0:3] = 0.0
                effective_mask[:, 0] = 1.0

        frames: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i in range(steps):
            t_s = (i + 1) * self.dt
            alpha = min_jerk_poly(t_s / blend_s)
            cmd_t = start_cmd + alpha * (target_cmd - start_cmd)

            # Smooth C2 deceleration ramp at the end of a base-velocity displacement segment
            if effective_mask[0, 4].item() < 0.5 and target_cmd[0, :3].abs().max().item() > 1e-3:
                decel_s = min(0.45, 0.25 * segment.duration_s)
                rem_s = (steps - 1 - i) * self.dt
                if rem_s < decel_s and decel_s > 1e-4:
                    cmd_t[:, :3] = cmd_t[:, :3] * min_jerk_poly(rem_s / decel_s)

            if segment.oscillation is not None and segment.oscillation.channels:
                env_w = _c2_window(t_s, segment.duration_s)
                for ch, (amp, freq_hz, phase) in segment.oscillation.channels.items():
                    if 0 <= ch < 14:
                        cmd_t[:, ch] = cmd_t[:, ch] + env_w * float(amp) * math.sin(
                            2.0 * math.pi * float(freq_hz) * t_s + float(phase)
                        )
            cmd_t = cmd_t.clamp(-1.0, 1.0)
            frames.append((cmd_t, effective_mask.clone()))

        self.current_cmd = frames[-1][0].clone()
        self.current_mask = frames[-1][1].clone()
        return frames


# ---------------------------------------------------------------------------
# Bilingual (Chinese & English) Compositional Natural Language Motion Planner
# ---------------------------------------------------------------------------

_SPLIT_RE = re.compile(
    r"(?:然后|接着|随后|之后|最后|并且再|然后再|再把|[，,]\s*再|;\s*|；"
    r"|\band\s+then\b|\bfollowed\s+by\b|\bthen\b|->)",
    flags=re.IGNORECASE,
)

_NUM_UNIT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(厘米|公分|cm|毫米|mm|米|m|度|°|deg|弧度|rad|秒|s)?",
    flags=re.IGNORECASE,
)


def _extract_distance_m(clause: str, default_m: float) -> float:
    for m in _NUM_UNIT_RE.finditer(clause):
        val = float(m.group(1))
        unit = (m.group(2) or "").lower()
        if unit in ("厘米", "公分", "cm"):
            return val / 100.0
        if unit in ("毫米", "mm"):
            return val / 1000.0
        if unit in ("米", "m"):
            return val
    return default_m


def _extract_angle_rad(clause: str, default_rad: float) -> float:
    for m in _NUM_UNIT_RE.finditer(clause):
        val = float(m.group(1))
        unit = (m.group(2) or "").lower()
        if unit in ("度", "°", "deg"):
            return math.radians(val)
        if unit in ("弧度", "rad"):
            return val
    return default_rad


def _extract_duration_s(clause: str) -> float | None:
    for m in _NUM_UNIT_RE.finditer(clause):
        val = float(m.group(1))
        unit = (m.group(2) or "").lower()
        if unit in ("秒", "s"):
            return max(0.4, min(20.0, val))
    return None


def _contains_any(text: str, keywords: tuple[str, ...]) -> bool:
    return any(k in text for k in keywords)


class LanguageMotionPlanner:
    """Compiles Chinese/English natural language via local LunaLangSLM, rules, or optional LLM."""

    def __init__(
        self,
        *,
        slm_checkpoint: Path | str | None = None,
        slm_device: str = "cpu",
        use_slm: bool = True,
        llm_base_url: str | None = None,
        llm_model: str | None = None,
        llm_api_key: str | None = None,
    ):
        from .lang_slm import DEFAULT_SLM_CHECKPOINT, LunaSLMRuntime

        self.llm_base_url = llm_base_url or os.environ.get("POSTMAN_LLM_BASE_URL")
        self.llm_model = llm_model or os.environ.get("POSTMAN_LLM_MODEL", "gpt-4o-mini")
        self.llm_api_key = llm_api_key or os.environ.get("OPENAI_API_KEY")

        self.slm: LunaSLMRuntime | None = None
        if use_slm:
            ckpt_path = (
                Path(slm_checkpoint) if slm_checkpoint is not None else DEFAULT_SLM_CHECKPOINT
            )
            if ckpt_path.is_file():
                self.slm = LunaSLMRuntime.load(ckpt_path, device=slm_device)

    @property
    def has_slm(self) -> bool:
        return self.slm is not None

    def compile(
        self,
        instruction: str,
        *,
        use_llm: bool | None = None,
        backend: str = "auto",
    ) -> MotionProgram:
        """Compile natural language (ZH/EN) or raw JSON into a smooth C2 MotionProgram.

        ``backend`` may be ``"auto"`` (prefers local trained ``luna_slm`` when available),
        ``"slm"`` (force local neural Small Language Model), ``"rules"`` (offline bilingual
        regex compiler), or ``"llm"`` (external OpenAI-compatible LLM).
        """
        text = instruction.strip()
        if not text:
            return MotionProgram(
                source_text=instruction,
                segments=[MotionSegment("stand_home", 1.5, {"preset": "stand_home"})],
            )

        # Direct JSON passthrough
        if text.startswith("{") or text.startswith("["):
            parsed = json.loads(text)
            items = parsed if isinstance(parsed, list) else [parsed]
            segs = [
                MotionSegment(
                    label=str(it.get("label", it.get("preset", f"json_step_{i}"))),
                    duration_s=float(it.get("duration_s", 2.5)),
                    blend_s=float(it.get("blend_s", 0.85)),
                    payload={k: v for k, v in it.items() if k not in ("duration_s", "blend_s")},
                )
                for i, it in enumerate(items)
            ]
            return MotionProgram(source_text=instruction, segments=segs, planner_backend="json_api")

        if backend == "rules":
            return self._compile_bilingual(text)

        should_try_llm = (
            bool(self.llm_base_url and self.llm_api_key) if use_llm is None else bool(use_llm)
        )
        if (backend == "llm" or (backend == "auto" and should_try_llm)) and self.llm_base_url:
            try:
                return self._compile_via_llm(text)
            except Exception:
                pass

        if (backend in ("auto", "slm")) and self.slm is not None:
            return self._compile_via_slm(text)

        return self._compile_bilingual(text)

    def _compile_via_slm(self, instruction: str) -> MotionProgram:
        """Run our trained local LunaLangSLM Transformer -> continuous Tri-Anchor MotionProgram."""
        assert self.slm is not None
        pred = self.slm.predict_keyframes(instruction)
        cmds = pred["cmds"]  # [K, 14]
        durs = pred["durs"]
        blends = pred["blends"]
        tags = pred["predicted_tags"]
        tag_prefix = "+".join(tags[:2]) if tags else "motion"

        segs: list[MotionSegment] = []
        for idx in range(int(cmds.shape[0])):
            dur_s = max(0.35, min(5.5, float(durs[idx])))
            blend_s = max(0.15, min(dur_s, float(blends[idx]) * dur_s))
            segs.append(
                MotionSegment(
                    label=f"slm:{tag_prefix}#{idx + 1}",
                    duration_s=dur_s,
                    blend_s=blend_s,
                    payload={
                        "raw_cmd": [round(float(x), 4) for x in cmds[idx].tolist()],
                        "raw_mask": [1.0, 1.0, 1.0, 1.0, 0.0],
                        "predicted_tags": tags,
                    },
                )
            )
        return MotionProgram(
            source_text=instruction,
            segments=segs,
            planner_backend="luna_slm",
        )

    def _compile_via_llm(self, instruction: str) -> MotionProgram:
        """Optional OpenAI-compatible LLM planner emitting strict MotionProgram JSON."""
        sys_prompt = (
            "You are a whole-body motion planner for the 25-DoF Gento Luna V3 680 robot. "
            "Translate the user's instruction into a JSON array of motion segments. Each item "
            "must be a JSON object with keys: label (str), duration_s (float 0.8..12.0), "
            "blend_s (float 0.5..1.5), and payload (dict with optional keys: "
            "base=[vx,vy,wz] in m/s & rad/s, thorax={dz,pitch,yaw}, "
            "left_ee={delta_thorax:[dx,dy,dz], yaw}, right_ee={delta_thorax:[dx,dy,dz], yaw}, "
            "task_active=bool, or preset in "
            "['auto_dock','stand_home','crouch_traverse','thorax_lean_reach',"
            "'bimanual_pocket_seat','twist_inspect_left','twist_inspect_right']). "
            "Respond ONLY with valid JSON array."
        )
        url = self.llm_base_url.rstrip("/") + "/chat/completions"
        req_body = json.dumps(
            {
                "model": self.llm_model,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": instruction},
                ],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.llm_api_key:
            headers["Authorization"] = f"Bearer {self.llm_api_key}"
        req = urllib.request.Request(url, data=req_body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"].strip()
        content = re.sub(r"^```(?:json)?|```$", "", content, flags=re.MULTILINE).strip()
        items = json.loads(content)
        if not isinstance(items, list) or not items:
            raise ValueError("empty LLM segment list")
        segs = [
            MotionSegment(
                label=str(it.get("label", f"llm_step_{i}")),
                duration_s=max(0.5, min(15.0, float(it.get("duration_s", 2.5)))),
                blend_s=max(0.3, min(2.0, float(it.get("blend_s", 0.85)))),
                payload=dict(it["payload"]) if "payload" in it else dict(it),
            )
            for i, it in enumerate(items)
        ]
        return MotionProgram(
            source_text=instruction, segments=segs, planner_backend=f"llm:{self.llm_model}"
        )

    def _compile_bilingual(self, text: str) -> MotionProgram:
        raw_clauses = [
            c.strip(" ,，。!！?") for c in _SPLIT_RE.split(text) if c.strip(" ,，。!！?")
        ]
        if not raw_clauses:
            raw_clauses = [text]

        segments: list[MotionSegment] = []
        # Maintain cumulative posture memory across clauses so compound commands flow naturally
        cur_th = {"dz": 0.0, "pitch": 0.0, "yaw": 0.0}
        cur_l = {"delta_thorax": [0.0, 0.0, 0.0], "yaw": 0.0}
        cur_r = {"delta_thorax": [0.0, 0.0, 0.0], "yaw": 0.0}

        for idx, clause in enumerate(raw_clauses):
            cl = clause.lower()

            # Speed / smoothness modifier
            speed_scale = 1.0
            blend_s = 0.85
            if _contains_any(
                cl, ("慢", "缓慢", "轻柔", "顺滑", "slow", "gentle", "smooth", "careful")
            ):
                speed_scale = 0.58
                blend_s = 1.20
            elif _contains_any(cl, ("快", "迅速", "fast", "quick", "brisk")):
                speed_scale = 1.25
                blend_s = 0.55

            explicit_dur = _extract_duration_s(clause)

            # --- High-level Skill Macros ---
            if _contains_any(
                cl,
                (
                    "自动搬",
                    "自动推",
                    "自动对接",
                    "搬箱",
                    "推箱",
                    "料箱",
                    "工位任务",
                    "auto dock",
                    "auto_dock",
                    "dock tote",
                    "push tote",
                    "autonomous",
                ),
            ):
                dur = explicit_dur or 12.0
                segments.append(
                    MotionSegment(
                        label="autonomous_tote_dock",
                        duration_s=dur,
                        blend_s=0.6,
                        payload={"mode": "task", "task_active": True},
                    )
                )
                continue

            if _contains_any(
                cl, ("回零", "复位", "初始", "归位", "还原", "home", "reset pose", "stand_home")
            ):
                cur_th = {"dz": 0.0, "pitch": 0.0, "yaw": 0.0}
                cur_l = {"delta_thorax": [0.0, 0.0, 0.0], "yaw": 0.0}
                cur_r = {"delta_thorax": [0.0, 0.0, 0.0], "yaw": 0.0}
                segments.append(
                    MotionSegment(
                        label="return_home",
                        duration_s=explicit_dur or 2.2,
                        blend_s=blend_s,
                        payload={
                            "base": [0.0, 0.0, 0.0],
                            "thorax": dict(cur_th),
                            "left_ee": {"delta_thorax": list(cur_l["delta_thorax"]), "yaw": 0.0},
                            "right_ee": {"delta_thorax": list(cur_r["delta_thorax"]), "yaw": 0.0},
                            "task_active": False,
                        },
                    )
                )
                continue

            if _contains_any(
                cl, ("停止", "停下", "急停", "别动", "原地", "stop", "halt", "freeze")
            ):
                segments.append(
                    MotionSegment(
                        label="smooth_stop",
                        duration_s=explicit_dur or 1.2,
                        blend_s=0.55,
                        payload={
                            "base": [0.0, 0.0, 0.0],
                            "thorax": dict(cur_th),
                            "left_ee": {
                                "delta_thorax": list(cur_l["delta_thorax"]),
                                "yaw": cur_l["yaw"],
                            },
                            "right_ee": {
                                "delta_thorax": list(cur_r["delta_thorax"]),
                                "yaw": cur_r["yaw"],
                            },
                            "task_active": False,
                        },
                    )
                )
                continue

            if _contains_any(cl, ("挥手", "打招呼", "挥挥", "招手", "wave", "say hello", "greet")):
                use_left = _contains_any(cl, ("左手", "左臂", "left"))
                use_right = _contains_any(cl, ("右手", "右臂", "right")) or not use_left
                if _contains_any(cl, ("双手", "两手", "both")):
                    use_left = use_right = True
                osc_ch: dict[int, tuple[float, float, float]] = {}
                if use_left:
                    cur_l = {"delta_thorax": [0.04, 0.10, 0.22], "yaw": 0.15}
                    osc_ch[7] = (0.26, 0.75 * speed_scale, 0.0)
                    osc_ch[9] = (0.35, 0.75 * speed_scale, 0.4)
                if use_right:
                    cur_r = {"delta_thorax": [0.04, -0.10, 0.22], "yaw": -0.15}
                    osc_ch[11] = (0.26, 0.75 * speed_scale, math.pi)
                    osc_ch[13] = (0.35, 0.75 * speed_scale, math.pi + 0.4)
                segments.append(
                    MotionSegment(
                        label="wave_greeting",
                        duration_s=explicit_dur or 3.6,
                        blend_s=blend_s,
                        payload={
                            "base": [0.0, 0.0, 0.0],
                            "thorax": dict(cur_th),
                            "left_ee": {
                                "delta_thorax": list(cur_l["delta_thorax"]),
                                "yaw": cur_l["yaw"],
                            },
                            "right_ee": {
                                "delta_thorax": list(cur_r["delta_thorax"]),
                                "yaw": cur_r["yaw"],
                            },
                            "task_active": False,
                        },
                        oscillation=OscillationSpec(channels=osc_ch),
                    )
                )
                continue

            if _contains_any(cl, ("画圆", "画圈", "擦拭", "搅拌", "circle", "wipe", "stir")):
                use_left = _contains_any(cl, ("左手", "左臂", "left"))
                use_right = _contains_any(cl, ("右手", "右臂", "right"))
                if not use_left and not use_right:
                    use_left = use_right = True
                osc_ch = {}
                if use_left:
                    cur_l = {"delta_thorax": [0.10, 0.02, 0.06], "yaw": 0.0}
                    osc_ch[7] = (0.20, 0.45 * speed_scale, 0.0)
                    osc_ch[8] = (0.24, 0.45 * speed_scale, 0.5 * math.pi)
                if use_right:
                    cur_r = {"delta_thorax": [0.10, -0.02, 0.06], "yaw": 0.0}
                    osc_ch[11] = (0.20, 0.45 * speed_scale, math.pi)
                    osc_ch[12] = (0.24, 0.45 * speed_scale, 1.5 * math.pi)
                segments.append(
                    MotionSegment(
                        label="smooth_circle_motion",
                        duration_s=explicit_dur or 4.5,
                        blend_s=blend_s,
                        payload={
                            "base": [0.0, 0.0, 0.0],
                            "thorax": dict(cur_th),
                            "left_ee": {
                                "delta_thorax": list(cur_l["delta_thorax"]),
                                "yaw": cur_l["yaw"],
                            },
                            "right_ee": {
                                "delta_thorax": list(cur_r["delta_thorax"]),
                                "yaw": cur_r["yaw"],
                            },
                            "task_active": False,
                        },
                        oscillation=OscillationSpec(channels=osc_ch),
                    )
                )
                continue

            if _contains_any(
                cl, ("巡检", "环顾", "左右看", "inspect", "scan around", "look around")
            ):
                segments.append(
                    MotionSegment(
                        label="inspect_left",
                        duration_s=2.4,
                        blend_s=1.0,
                        payload={"preset": "twist_inspect_left", "base": [0.0, 0.0, 0.0]},
                    )
                )
                segments.append(
                    MotionSegment(
                        label="inspect_right",
                        duration_s=2.8,
                        blend_s=1.1,
                        payload={"preset": "twist_inspect_right", "base": [0.0, 0.0, 0.0]},
                    )
                )
                segments.append(
                    MotionSegment(
                        label="inspect_center",
                        duration_s=1.8,
                        blend_s=0.9,
                        payload={"preset": "stand_home"},
                    )
                )
                cur_th = {"dz": 0.0, "pitch": 0.0, "yaw": 0.0}
                cur_l = {"delta_thorax": [0.0, 0.0, 0.0], "yaw": 0.0}
                cur_r = {"delta_thorax": [0.0, 0.0, 0.0], "yaw": 0.0}
                continue

            if _contains_any(cl, ("鞠躬", "致敬", "bow")):
                bow_th = {"dz": -0.05, "pitch": 0.30, "yaw": 0.0}
                segments.append(
                    MotionSegment(
                        label="bow_down",
                        duration_s=2.2,
                        blend_s=1.1,
                        payload={
                            "base": [0.0, 0.0, 0.0],
                            "thorax": bow_th,
                            "left_ee": {"delta_thorax": [-0.04, 0.04, -0.04], "yaw": 0.0},
                            "right_ee": {"delta_thorax": [-0.04, -0.04, -0.04], "yaw": 0.0},
                            "task_active": False,
                        },
                    )
                )
                segments.append(
                    MotionSegment(
                        label="bow_return",
                        duration_s=2.0,
                        blend_s=1.0,
                        payload={"preset": "stand_home"},
                    )
                )
                cur_th = {"dz": 0.0, "pitch": 0.0, "yaw": 0.0}
                continue

            # --- Compositional Tri-Anchor Parsing (Base + Thorax + Dual-EE in one clause!) ---
            base_vel = [0.0, 0.0, 0.0]
            dur_candidates: list[float] = []
            tags: list[str] = []

            # 1) Base locomotion
            if _contains_any(
                cl,
                (
                    "前进",
                    "向前走",
                    "往前走",
                    "向前移动",
                    "往前",
                    "forward",
                    "walk ahead",
                    "move ahead",
                ),
            ):
                dist = _extract_distance_m(clause, 0.45)
                vx = min(IND_BASE_RATE[0] * 0.78, 0.28 * speed_scale)
                base_vel[0] = vx
                dur_candidates.append(max(1.2, dist / max(vx, 0.08) + 0.5))
                tags.append("fwd")
            elif _contains_any(
                cl, ("后退", "向后退", "往后退", "向后走", "backward", "move back", "step back")
            ):
                dist = _extract_distance_m(clause, 0.35)
                vx = min(IND_BASE_RATE[0] * 0.60, 0.22 * speed_scale)
                base_vel[0] = -vx
                dur_candidates.append(max(1.2, dist / max(vx, 0.08) + 0.5))
                tags.append("back")

            if _contains_any(
                cl, ("左移", "向左平移", "向左移动", "左平移", "strafe left", "move left")
            ):
                dist = _extract_distance_m(clause, 0.30)
                vy = min(IND_BASE_RATE[1] * 0.70, 0.22 * speed_scale)
                base_vel[1] = vy
                dur_candidates.append(max(1.2, dist / max(vy, 0.08) + 0.5))
                tags.append("strafe_l")
            elif _contains_any(
                cl, ("右移", "向右平移", "向右移动", "右平移", "strafe right", "move right")
            ):
                dist = _extract_distance_m(clause, 0.30)
                vy = min(IND_BASE_RATE[1] * 0.70, 0.22 * speed_scale)
                base_vel[1] = -vy
                dur_candidates.append(max(1.2, dist / max(vy, 0.08) + 0.5))
                tags.append("strafe_r")

            if _contains_any(cl, ("左转", "向左转", "turn left", "rotate left")):
                ang = _extract_angle_rad(clause, math.radians(30.0))
                wz = min(IND_BASE_RATE[2] * 0.70, 0.40 * speed_scale)
                base_vel[2] = wz
                dur_candidates.append(max(1.2, ang / max(wz, 0.10) + 0.4))
                tags.append("turn_l")
            elif _contains_any(cl, ("右转", "向右转", "turn right", "rotate right")):
                ang = _extract_angle_rad(clause, math.radians(30.0))
                wz = min(IND_BASE_RATE[2] * 0.70, 0.40 * speed_scale)
                base_vel[2] = -wz
                dur_candidates.append(max(1.2, ang / max(wz, 0.10) + 0.4))
                tags.append("turn_r")

            # 2) Thorax / Waist posture
            if _contains_any(
                cl, ("蹲", "下蹲", "屈膝", "低姿态", "弯腿", "crouch", "squat", "duck")
            ):
                drop = min(0.24, max(0.05, _extract_distance_m(clause, 0.18)))
                cur_th["dz"] = -drop
                cur_th["pitch"] = max(cur_th["pitch"], 0.10)
                dur_candidates.append(2.2 / speed_scale)
                tags.append(f"crouch_{int(round(drop * 100))}cm")
            elif _contains_any(
                cl,
                ("站直", "站起来", "站立", "起身", "挺直", "stand up", "stand upright", "upright"),
            ):
                cur_th["dz"] = 0.0
                cur_th["pitch"] = 0.0
                cur_th["yaw"] = 0.0
                dur_candidates.append(2.0 / speed_scale)
                tags.append("stand")

            if _contains_any(cl, ("前倾", "弯腰", "探身", "lean forward", "bend forward")):
                cur_th["pitch"] = min(0.32, _extract_angle_rad(clause, 0.22))
                dur_candidates.append(2.0 / speed_scale)
                tags.append("lean_fwd")
            elif _contains_any(cl, ("后仰", "lean back")):
                cur_th["pitch"] = -min(0.15, _extract_angle_rad(clause, 0.12))
                dur_candidates.append(2.0 / speed_scale)
                tags.append("lean_back")

            if _contains_any(
                cl, ("左转腰", "向左转身", "扭腰向左", "向左看", "twist left", "torso left")
            ):
                cur_th["yaw"] = min(0.48, _extract_angle_rad(clause, 0.32))
                dur_candidates.append(2.0 / speed_scale)
                tags.append("twist_l")
            elif _contains_any(
                cl, ("右转腰", "向右转身", "扭腰向右", "向右看", "twist right", "torso right")
            ):
                cur_th["yaw"] = -min(0.48, _extract_angle_rad(clause, 0.32))
                dur_candidates.append(2.0 / speed_scale)
                tags.append("twist_r")

            # 3) Dual-Arm / End-Effector commands (in Thorax frame)
            has_left_kw = _contains_any(cl, ("左手", "左臂", "left hand", "left arm"))
            has_right_kw = _contains_any(cl, ("右手", "右臂", "right hand", "right arm"))
            has_both_kw = _contains_any(
                cl, ("双手", "双臂", "两手", "两臂", "both hands", "both arms", "arms", "hands")
            )
            arm_action = False
            sel_l = has_left_kw or has_both_kw or (not has_right_kw)
            sel_r = has_right_kw or has_both_kw or (not has_left_kw)

            # Vertical raise / lower
            if _contains_any(cl, ("抬", "举", "升高", "向上", "raise", "lift", "high")):
                dz_arm = min(0.24, _extract_distance_m(clause, 0.16))
                if sel_l:
                    cur_l["delta_thorax"][2] = dz_arm
                if sel_r:
                    cur_r["delta_thorax"][2] = dz_arm
                arm_action = True
                tags.append("raise")
            elif _contains_any(cl, ("放下", "放低", "向下", "垂下", "lower", "drop hand")):
                dz_arm = -min(0.16, _extract_distance_m(clause, 0.12))
                if sel_l:
                    cur_l["delta_thorax"][2] = dz_arm
                if sel_r:
                    cur_r["delta_thorax"][2] = dz_arm
                arm_action = True
                tags.append("lower")

            # Forward reach / retract
            if _contains_any(cl, ("前伸", "伸出", "向前伸", "伸直", "reach", "extend")):
                dx_arm = min(0.22, _extract_distance_m(clause, 0.15))
                if sel_l:
                    cur_l["delta_thorax"][0] = dx_arm
                if sel_r:
                    cur_r["delta_thorax"][0] = dx_arm
                arm_action = True
                tags.append("reach")
            elif _contains_any(cl, ("收回", "收拢", "往回", "retract", "pull back", "tuck")):
                dx_arm = -min(0.14, _extract_distance_m(clause, 0.10))
                if sel_l:
                    cur_l["delta_thorax"][0] = dx_arm
                if sel_r:
                    cur_r["delta_thorax"][0] = dx_arm
                arm_action = True
                tags.append("retract")

            # Lateral spread / close / cross (even "cross arms" stays 0% self-collision via CBF!)
            if _contains_any(
                cl, ("张开", "打开", "外展", "展开", "spread", "open arms", "outward")
            ):
                dy_arm = min(0.22, _extract_distance_m(clause, 0.16))
                if sel_l:
                    cur_l["delta_thorax"][1] = dy_arm
                if sel_r:
                    cur_r["delta_thorax"][1] = -dy_arm
                arm_action = True
                tags.append("spread")
            elif _contains_any(
                cl, ("靠拢", "合拢", "抱胸", "交叉", "cross", "hug", "bring together", "inward")
            ):
                # Intentionally maps inward; CBF-QP + hard shield guarantees 0% self-collision!
                dy_arm = 0.24 if _contains_any(cl, ("交叉", "抱胸", "cross", "hug")) else 0.10
                if sel_l:
                    cur_l["delta_thorax"][1] = -dy_arm
                if sel_r:
                    cur_r["delta_thorax"][1] = dy_arm
                arm_action = True
                tags.append("inward_safe")

            if arm_action:
                dur_candidates.append(2.2 / speed_scale)

            # Fallback if clause matched a known preset name or was unrecognized
            if not tags:
                if cl in (
                    "auto_dock",
                    "stand_home",
                    "crouch_traverse",
                    "thorax_lean_reach",
                    "bimanual_pocket_seat",
                    "twist_inspect_left",
                    "twist_inspect_right",
                ):
                    segments.append(
                        MotionSegment(
                            label=cl,
                            duration_s=explicit_dur or 2.8,
                            blend_s=blend_s,
                            payload={"preset": cl},
                        )
                    )
                    continue
                tags.append(f"hold_{idx}")
                dur_candidates.append(1.8)

            dur_s = explicit_dur if explicit_dur is not None else max(dur_candidates)
            segments.append(
                MotionSegment(
                    label="_".join(tags),
                    duration_s=dur_s,
                    blend_s=blend_s,
                    payload={
                        "base": base_vel,
                        "thorax": dict(cur_th),
                        "left_ee": {
                            "delta_thorax": list(cur_l["delta_thorax"]),
                            "yaw": float(cur_l["yaw"]),
                        },
                        "right_ee": {
                            "delta_thorax": list(cur_r["delta_thorax"]),
                            "yaw": float(cur_r["yaw"]),
                        },
                        "task_active": False,
                    },
                )
            )

        return MotionProgram(
            source_text=text, segments=segments, planner_backend="bilingual_compiler"
        )


class LunaController:
    """Unified high-level Python SDK for controlling Luna 680 via Language, JSON, or Anchors."""

    def __init__(
        self,
        *,
        checkpoint: Path | str = DEFAULT_CHECKPOINT,
        slm_checkpoint: Path | str | None = None,
        device: str = "cuda:0",
        visual_meshes: bool = False,
        solo_robot: bool = False,
        llm_base_url: str | None = None,
        llm_model: str | None = None,
        llm_api_key: str | None = None,
    ):
        from mjlab.envs import ManagerBasedRlEnv

        import postman.tasks  # noqa: F401

        from .env_cfgs import luna680_industrial_cell_env_cfg
        from .flash_sac import FlashSACAgent
        from .mdp import sample_industrial_scenarios

        self.device = device if (device != "cuda:0" or torch.cuda.is_available()) else "cpu"
        self.checkpoint = Path(checkpoint)
        self.solo_robot = bool(solo_robot)
        self.planner = LanguageMotionPlanner(
            slm_checkpoint=slm_checkpoint,
            slm_device=self.device,
            use_slm=True,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
            llm_api_key=llm_api_key,
        )
        self.interpolator = MinimumJerkInterpolator(dt=0.05, device=self.device)

        cfg = luna680_industrial_cell_env_cfg(
            play=True, stress_mode=False, prior_only=False, visual_meshes=visual_meshes
        )
        cfg.scene.num_envs = 1
        self.env = ManagerBasedRlEnv(cfg=cfg, device=self.device)
        sc = sample_industrial_scenarios(
            1, device=self.device, stress_mode=False, rng_seed=20261207
        )
        if self.solo_robot:
            # Pure standalone robot at origin; park all scene obstacles far away and invisible
            sc["init_base"][0] = torch.tensor([0.0, 0.0, 0.0], device=self.device)
            sc["obs1_xy"][0] = torch.tensor([45.0, 45.0], device=self.device)
            sc["obs2_xy"][0] = torch.tensor([45.0, -45.0], device=self.device)
            sc["oh_pose"][0] = torch.tensor([45.0, 0.0, 0.0, 2.80], device=self.device)
            sc["tote_init"][0] = torch.tensor([45.0, 10.0, 0.0], device=self.device)
            sc["goal_pose"][0] = torch.tensor([45.0, 10.0, 0.0], device=self.device)
            self._configure_solo_scene()
        else:
            # Clear open bay position so language navigation/gestures/docking all work seamlessly
            sc["init_base"][0] = torch.tensor([1.25, 0.0, 0.0], device=self.device)
            sc["obs1_xy"][0] = torch.tensor([0.35, 0.65], device=self.device)
            sc["obs2_xy"][0] = torch.tensor([2.15, -0.65], device=self.device)
            sc["oh_pose"][0] = torch.tensor([2.55, 0.0, 0.0, 1.54], device=self.device)
            sc["tote_init"][0] = torch.tensor([3.46, 0.0, 0.0], device=self.device)
            sc["goal_pose"][0] = torch.tensor([3.70, 0.05, 0.0], device=self.device)
        self._default_scenario = sc
        self.env._scenario_override = sc

        init_cmd, init_mask, _ = parse_ego_message("stand_home", num_envs=1, device=self.device)
        self.env._ego_override = (init_cmd, init_mask)
        self.obs, _ = self.env.reset()
        self.interpolator.sync_state(init_cmd, init_mask)

        self.agent = (
            FlashSACAgent.load(self.checkpoint, num_envs=1, device=self.device)
            if self.checkpoint.is_file()
            else None
        )
        self._last_action = torch.zeros((1, 14), device=self.device)
        self._last_obs = self.obs["actor"].clone()
        self._active_label = "stand_home"
        self._renderer: Any = None
        self._render_data: Any = None

    def _configure_solo_scene(self) -> None:
        """Hide all industrial workcell props so only the single Luna 680 robot and floor exist."""
        import mujoco

        m = self.env.sim.mj_model
        hide_ids: list[int] = []
        for g in range(m.ngeom):
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
            root = bname.split("/")[0]
            if root not in ("robot", "terrain"):
                m.geom_matid[g] = -1
                m.geom_rgba[g, 3] = 0.0
                m.geom_group[g] = 5
                m.geom_contype[g] = 0
                m.geom_conaffinity[g] = 0
                hide_ids.append(g)
        # Also remove hidden site markers (goal ring, etc.)
        for s in range(m.nsite):
            sname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, s) or ""
            if not sname.startswith("robot/"):
                m.site_rgba[s, 3] = 0.0
                m.site_group[s] = 5
        # Sync disabled collision masks to mujoco_warp model if exposed
        if hide_ids and hasattr(self.env.sim, "wp_model"):
            try:
                wp_m = self.env.sim.wp_model
                for attr in ("geom_contype", "geom_conaffinity"):
                    if hasattr(wp_m, attr):
                        arr = getattr(wp_m, attr).numpy()
                        arr[..., hide_ids] = 0
                        getattr(wp_m, attr).assign(arr)
            except Exception:
                pass

    def reset(self, *, bay_mode: bool = True) -> dict[str, Any]:
        """Reset simulation cleanly to stand_home."""
        if bay_mode:
            self.env._scenario_override = self._default_scenario
        init_cmd, init_mask, _ = parse_ego_message("stand_home", num_envs=1, device=self.device)
        self.env._ego_override = (init_cmd, init_mask)
        self.obs, _ = self.env.reset()
        self.interpolator.sync_state(init_cmd, init_mask)
        self._last_action.zero_()
        self._last_obs = self.obs["actor"].clone()
        self._active_label = "stand_home"
        return self.get_state()

    def step_command(self, cmd: torch.Tensor, mask: torch.Tensor) -> dict[str, Any]:
        """Advance one 50 ms (20 Hz) control step under the given Tri-Anchor ``(cmd, mask)``."""
        cmd_d = cmd.to(device=self.device, dtype=torch.float32)
        mask_d = mask.to(device=self.device, dtype=torch.float32)
        self.env._industrial_state["ego_cmd"].copy_(cmd_d)
        self.env._industrial_state["ego_mask"].copy_(mask_d)
        with torch.no_grad():
            actor_in = self.obs["actor"].clone()
            actor_in[:, 118:132] = cmd_d
            actor_in[:, 132:137] = mask_d
            act = (
                self.agent.act_inference(actor_in)
                if self.agent is not None
                else torch.zeros((1, 14), device=self.device)
            )
            next_obs, _, _, _, _ = self.env.step(act)
        self._last_obs = actor_in
        self._last_action = act
        self.obs = next_obs
        return self.get_state()

    def get_state(self) -> dict[str, Any]:
        """Return live Tri-Anchor, tactile, smoothness, and self-collision telemetry."""
        fb = build_ego_feedback(
            self.env,
            agent=self.agent,
            actor_obs=self._last_obs,
            next_actor_obs=self.obs["actor"],
            action=self._last_action,
            env_id=0,
        )
        fb["active_command"] = self._active_label
        fb["slm_loaded"] = self.planner.has_slm
        if self.planner.slm is not None:
            fb["slm_params"] = self.planner.slm.model.count_parameters()
        return fb

    def execute_program(
        self,
        program: MotionProgram,
        *,
        on_step: Callable[[int, str, dict[str, Any]], None] | None = None,
        verify_exact_self_collision: bool = True,
    ) -> dict[str, Any]:
        """Execute a C2-interpolated MotionProgram and return full safety/smoothness telemetry."""
        wbc = self.env.action_manager.get_term("whole_body")
        q_trace: list[np.ndarray] = []
        act_trace: list[np.ndarray] = []
        min_cap_mm = 1e9
        cbf_hits = 0
        shield_hits = 0
        stage_reports: list[dict[str, Any]] = []
        total_steps = 0

        for seg_idx, seg in enumerate(program.segments):
            self._active_label = seg.label
            frames = self.interpolator.sample_segment(seg)
            last_fb: dict[str, Any] = {}
            for cmd_t, mask_t in frames:
                last_fb = self.step_command(cmd_t, mask_t)
                q_now = self.env.scene["robot"].data.joint_pos[0, wbc._joint_ids].cpu().numpy()
                q_trace.append(q_now)
                act_trace.append(self._last_action[0].cpu().numpy())
                sc = wbc.latest_self_collision
                min_cap_mm = min(min_cap_mm, float(sc["min_clearance"][0].item() * 1000.0))
                if bool(sc["cbf_active"][0].item()):
                    cbf_hits += 1
                if bool(sc["shield_triggered"][0].item()):
                    shield_hits += 1
                if on_step is not None:
                    on_step(total_steps, seg.label, last_fb)
                total_steps += 1
            stage_reports.append(
                {
                    "stage_index": seg_idx,
                    "label": seg.label,
                    "duration_s": seg.duration_s,
                    "end_state": last_fb,
                }
            )

        q_arr = np.stack(q_trace, axis=0) if q_trace else np.zeros((1, 22))
        a_arr = np.stack(act_trace, axis=0) if act_trace else np.zeros((1, 14))
        qd = np.diff(q_arr, axis=0) / 0.05 if len(q_arr) >= 2 else np.zeros((1, 22))
        qdd = np.diff(qd, axis=0) / 0.05 if len(qd) >= 2 else np.zeros((1, 22))
        qddd = np.diff(qdd, axis=0) / 0.05 if len(qdd) >= 2 else np.zeros((1, 22))
        da = np.diff(a_arr, axis=0) if len(a_arr) >= 2 else np.zeros((1, 14))
        d2a = np.diff(da, axis=0) if len(da) >= 2 else np.zeros((1, 14))

        exact_sc = (
            check_exact_mujoco_self_collision(q_arr)
            if verify_exact_self_collision and len(q_arr) > 0
            else {
                "checked_poses": 0,
                "colliding_poses": 0,
                "collision_rate": 0.0,
                "max_penetration_mm": 0.0,
            }
        )

        return {
            "program": program.to_dict(),
            "total_steps": int(total_steps),
            "sim_duration_s": round(total_steps * 0.05, 2),
            "self_collision": {
                "min_capsule_clearance_mm": round(min_cap_mm, 2),
                "cbf_active_steps": int(cbf_hits),
                "shield_interventions": int(shield_hits),
                "exact_mujoco": exact_sc,
            },
            "smoothness": {
                "action_rate_rms": round(float(np.sqrt(np.mean(da**2))), 4),
                "action_jerk_rms": round(float(np.sqrt(np.mean(d2a**2))), 4),
                "joint_acc_rms_rad_s2": round(float(np.sqrt(np.mean(qdd**2))), 3),
                "joint_jerk_rms_rad_s3": round(float(np.sqrt(np.mean(qddd**2))), 2),
            },
            "stages": stage_reports,
        }

    def execute_language(
        self,
        instruction: str,
        *,
        use_llm: bool | None = None,
        backend: str = "auto",
        on_step: Callable[[int, str, dict[str, Any]], None] | None = None,
        verify_exact_self_collision: bool = True,
    ) -> dict[str, Any]:
        """Compile a Chinese/English natural language command and execute smoothly."""
        program = self.planner.compile(instruction, use_llm=use_llm, backend=backend)
        return self.execute_program(
            program, on_step=on_step, verify_exact_self_collision=verify_exact_self_collision
        )

    def execute_json(
        self,
        payload: dict[str, Any] | list[dict[str, Any]] | str,
        *,
        duration_s: float = 2.5,
        blend_s: float = 0.85,
        on_step: Callable[[int, str, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Execute structured Tri-Anchor / HoloMotion / VR JSON or preset command(s)."""
        if isinstance(payload, str):
            return self.execute_language(payload, use_llm=False, on_step=on_step)
        items = payload if isinstance(payload, list) else [payload]
        segs = [
            MotionSegment(
                label=str(it.get("label", it.get("preset", f"api_step_{i}"))),
                duration_s=float(it.get("duration_s", duration_s)),
                blend_s=float(it.get("blend_s", blend_s)),
                payload={k: v for k, v in it.items() if k not in ("duration_s", "blend_s")},
            )
            for i, it in enumerate(items)
        ]
        return self.execute_program(
            MotionProgram(source_text="<json_api>", segments=segs, planner_backend="json_api"),
            on_step=on_step,
        )

    def set_anchors(
        self,
        *,
        base: list[float] | tuple[float, float, float] | None = None,
        thorax: dict[str, float] | None = None,
        left_ee: dict[str, Any] | None = None,
        right_ee: dict[str, Any] | None = None,
        task_active: bool = False,
        duration_s: float = 2.2,
        blend_s: float = 0.85,
    ) -> dict[str, Any]:
        """Pythonic API to smoothly command any subset of Base, Thorax, and Left/Right EE."""
        payload: dict[str, Any] = {"task_active": bool(task_active)}
        if base is not None:
            payload["base"] = list(base)
        if thorax is not None:
            payload["thorax"] = dict(thorax)
        if left_ee is not None:
            payload["left_ee"] = dict(left_ee)
        if right_ee is not None:
            payload["right_ee"] = dict(right_ee)
        return self.execute_json(payload, duration_s=duration_s, blend_s=blend_s)

    def stop(self, duration_s: float = 1.0) -> dict[str, Any]:
        """Smoothly decelerate base velocity to zero while holding current safe posture."""
        return self.execute_language("停止", use_llm=False)

    def render_frame(
        self, *, camera: str = "wide_bay_cam", width: int = 800, height: int = 450
    ) -> np.ndarray | None:
        """Render an RGB frame from the live MuJoCo scene (requires EGL/OSMesa/GLFW)."""
        import mujoco

        solo_presets: dict[str, tuple[float, float, float]] = {
            "front34": (138.0, -13.0, 2.75),
            "front": (180.0, -10.0, 2.75),
            "side": (90.0, -10.0, 2.85),
            "top34": (142.0, -32.0, 2.95),
        }

        try:
            if self._renderer is None or (
                self._renderer.width != width or self._renderer.height != height
            ):
                if self._renderer is not None:
                    self._renderer.close()
                self._renderer = mujoco.Renderer(self.env.sim.mj_model, height=height, width=width)
                self._render_data = mujoco.MjData(self.env.sim.mj_model)
            self._render_data.qpos[:] = self.env.sim.wp_data.qpos.numpy()[0]
            self._render_data.qvel[:] = self.env.sim.wp_data.qvel.numpy()[0]
            self._render_data.mocap_pos[:] = self.env.sim.wp_data.mocap_pos.numpy()[0]
            self._render_data.mocap_quat[:] = self.env.sim.wp_data.mocap_quat.numpy()[0]
            mujoco.mj_forward(self.env.sim.mj_model, self._render_data)

            if self.solo_robot or camera in solo_presets:
                az, el, dist = solo_presets.get(camera, solo_presets["front34"])
                base_xy = self.env.scene["robot"].data.root_link_pos_w[0, :2].cpu().numpy()
                cam = mujoco.MjvCamera()
                mujoco.mjv_defaultCamera(cam)
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:] = [float(base_xy[0]), float(base_xy[1]), 0.98]
                cam.azimuth = az
                cam.elevation = el
                cam.distance = dist
                self._renderer.update_scene(self._render_data, camera=cam)
            else:
                cam_id = mujoco.mj_name2id(
                    self.env.sim.mj_model, mujoco.mjtObj.mjOBJ_CAMERA, camera
                )
                if cam_id >= 0:
                    self._renderer.update_scene(self._render_data, camera=cam_id)
                else:
                    self._renderer.update_scene(self._render_data)
            return self._renderer.render()
        except Exception:
            return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self.env.close()
