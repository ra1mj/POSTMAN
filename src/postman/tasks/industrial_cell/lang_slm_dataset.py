"""Compositional bilingual Chinese/English text-to-motion dataset generator for LunaLangSLM.

Generates diverse paired ``(natural_language_prompt, keyframe_trajectory)`` samples where each
keyframe specifies continuous normalized Tri-Anchor targets ``cmd[14]``, ``duration_s``, and
``blend_ratio`` inside Luna 680's smooth workspace. Covers 28 atomic & everyday multi-step skills,
continuous parametric distances/heights/angles/speeds, simultaneous multi-anchor compositions,
2-to-4 stage chains, colloquial wrappers, and typo/perturbation augmentation.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from .ego_bridge import EE_THORAX_OFFSET, EE_YAW_MAX, IND_BASE_RATE
from .lang_slm import SKILL_TO_IDX, BilingualMotionTokenizer

MAX_KEYFRAMES = 14


@dataclass
class KeyframeSample:
    text: str
    cmds: np.ndarray  # [K, 14] float32 in [-1, 1]
    durs: np.ndarray  # [K] float32 in [0.35, 5.2]
    blends: np.ndarray  # [K] float32 in [0.22, 0.95]
    tags: list[str]


def _clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(v)))


def _make_cmd(
    *,
    base: tuple[float, float, float] = (0.0, 0.0, 0.0),
    dz_m: float = 0.0,
    pitch_rad: float = 0.0,
    yaw_rad: float = 0.0,
    l_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    l_yaw: float = 0.0,
    r_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    r_yaw: float = 0.0,
) -> np.ndarray:
    """Encode physical Tri-Anchor targets into normalized ``cmd[14]`` matching ``ego_bridge.py``."""
    cmd = np.zeros(14, dtype=np.float32)
    cmd[0] = _clamp(base[0] / IND_BASE_RATE[0], -0.85, 0.85)
    cmd[1] = _clamp(base[1] / IND_BASE_RATE[1], -0.85, 0.85)
    cmd[2] = _clamp(base[2] / IND_BASE_RATE[2], -0.85, 0.85)

    cmd[3] = _clamp(dz_m / 0.30 if dz_m <= 0.0 else dz_m / 0.04, -0.92, 0.90)
    cmd[4] = _clamp(pitch_rad / 0.36 if pitch_rad >= 0.0 else pitch_rad / 0.18, -0.90, 0.92)
    cmd[5] = _clamp(yaw_rad / 0.55, -0.92, 0.92)

    cmd[6] = _clamp(l_xyz[0] / EE_THORAX_OFFSET[0], -0.92, 0.92)
    cmd[7] = _clamp(l_xyz[1] / EE_THORAX_OFFSET[1], -0.92, 0.92)
    cmd[8] = _clamp(l_xyz[2] / EE_THORAX_OFFSET[2], -0.92, 0.95)
    cmd[9] = _clamp(l_yaw / EE_YAW_MAX, -0.92, 0.92)

    cmd[10] = _clamp(r_xyz[0] / EE_THORAX_OFFSET[0], -0.92, 0.92)
    cmd[11] = _clamp(r_xyz[1] / EE_THORAX_OFFSET[1], -0.92, 0.92)
    cmd[12] = _clamp(r_xyz[2] / EE_THORAX_OFFSET[2], -0.92, 0.95)
    cmd[13] = _clamp(r_yaw / EE_YAW_MAX, -0.92, 0.92)
    return cmd


def _fmt_cm(rng: random.Random, cm: float, zh: bool) -> str:
    val = int(round(cm))
    if zh:
        return rng.choice([f"{val}厘米", f"{val}公分", f"{val}cm", f"{val / 100.0:.2f}米"])
    return rng.choice([f"{val}cm", f"{val} cm", f"{val / 100.0:.2f}m"])


def _fmt_dist_m(rng: random.Random, dist_m: float, zh: bool) -> str:
    if zh:
        if rng.random() < 0.25 and dist_m < 1.0:
            return f"{int(round(dist_m * 100))}厘米"
        return rng.choice([f"{dist_m:.1f}米", f"{dist_m:.2f}米", f"{dist_m:.1f}m"])
    return rng.choice([f"{dist_m:.1f}m", f"{dist_m:.2f} meters", f"{dist_m:.1f} m"])


def _fmt_deg(rng: random.Random, deg: float, zh: bool) -> str:
    val = int(round(deg))
    if zh:
        return rng.choice([f"{val}度", f"{val}°"])
    return rng.choice([f"{val} degrees", f"{val} deg", f"{val}°"])


def _sample_speed(rng: random.Random, zh: bool) -> tuple[str, float, float]:
    """Return ``(speed_phrase, speed_scale, blend_ratio)``."""
    r = rng.random()
    if r < 0.28:
        phrase = (
            rng.choice(["缓慢", "慢慢", "轻柔地", "平稳地", "缓缓", "小心地"])
            if zh
            else rng.choice(["slowly", "gently", "smoothly", "carefully"])
        )
        return phrase, rng.uniform(0.58, 0.78), rng.uniform(0.68, 0.88)
    if r < 0.44:
        phrase = (
            rng.choice(["快速", "迅速", "快一点", "敏捷地"])
            if zh
            else rng.choice(["quickly", "fast", "briskly"])
        )
        return phrase, rng.uniform(1.18, 1.42), rng.uniform(0.32, 0.50)
    return "", 1.0, rng.uniform(0.45, 0.68)


def _sample_atomic_clause(
    rng: random.Random,
    zh: bool,
    state: dict[str, float | list[float]],
    *,
    allow_multi_kf: bool = True,
) -> tuple[str, list[tuple[np.ndarray, float, float]], list[str]]:
    """Generate one rich bilingual clause and its continuous keyframe sequence."""
    # Choose between rich everyday multi-keyframe skills and compositional Tri-Anchor actions
    if allow_multi_kf and rng.random() < 0.54:
        return _sample_skill_clause(rng, zh, state)
    return _sample_compositional_clause(rng, zh, state)


def _sample_skill_clause(
    rng: random.Random, zh: bool, state: dict[str, float | list[float]]
) -> tuple[str, list[tuple[np.ndarray, float, float]], list[str]]:
    sp_txt, sp_scale, blend = _sample_speed(rng, zh)
    t_mul = 1.0 / sp_scale

    skill = rng.choice(
        [
            "wave_r",
            "wave_l",
            "wave_both",
            "circle",
            "wipe_table",
            "conduct",
            "clap",
            "carry_box",
            "push_forward",
            "pick_l_place_r",
            "pick_r_place_l",
            "pickup_floor",
            "stretch",
            "bow",
            "inspect_lr",
            "guard",
            "salute",
            "beckon",
            "handshake",
            "cheer",
            "duck_transit",
            "cross_arms",
            "spin_around",
            "return_home",
            "stop",
        ]
    )

    kfs: list[tuple[np.ndarray, float, float]] = []
    tags: list[str] = []

    if skill in ("wave_r", "wave_l", "wave_both"):
        tags = ["wave", "arm_raise"]
        if skill == "wave_r":
            txt = (
                rng.choice(
                    [
                        "抬起右手挥手打招呼",
                        "挥挥右手",
                        "用右手打个招呼",
                        "右手挥一挥说再见",
                        "右手摆手致意",
                        "举起右手摇一摇",
                    ]
                )
                if zh
                else rng.choice(
                    [
                        "wave your right hand",
                        "say hello with your right hand",
                        "wave goodbye with right hand",
                        "raise right hand and wave",
                    ]
                )
            )
            kfs = [
                (_make_cmd(r_xyz=(0.06, -0.09, 0.21), r_yaw=0.28), 0.85 * t_mul, 0.65),
                (_make_cmd(r_xyz=(0.06, 0.04, 0.22), r_yaw=-0.26), 0.60 * t_mul, 0.72),
                (_make_cmd(r_xyz=(0.06, -0.09, 0.21), r_yaw=0.28), 0.60 * t_mul, 0.72),
                (_make_cmd(r_xyz=(0.06, 0.03, 0.21), r_yaw=-0.20), 0.60 * t_mul, 0.72),
            ]
        elif skill == "wave_l":
            txt = (
                rng.choice(
                    [
                        "抬起左手挥手打招呼",
                        "挥挥左手",
                        "用左手打个招呼",
                        "左手摇手说拜拜",
                        "举左手挥一挥",
                    ]
                )
                if zh
                else rng.choice(
                    [
                        "wave your left hand",
                        "say hi with your left hand",
                        "wave goodbye using left hand",
                        "lift left hand and wave",
                    ]
                )
            )
            kfs = [
                (_make_cmd(l_xyz=(0.06, 0.09, 0.21), l_yaw=-0.28), 0.85 * t_mul, 0.65),
                (_make_cmd(l_xyz=(0.06, -0.04, 0.22), l_yaw=0.26), 0.60 * t_mul, 0.72),
                (_make_cmd(l_xyz=(0.06, 0.09, 0.21), l_yaw=-0.28), 0.60 * t_mul, 0.72),
                (_make_cmd(l_xyz=(0.06, -0.03, 0.21), l_yaw=0.20), 0.60 * t_mul, 0.72),
            ]
        else:
            txt = (
                rng.choice(
                    [
                        "双手挥手打招呼",
                        "举起双手一起挥手",
                        "两只手一起说再见",
                        "双手摇晃打招呼",
                        "挥手致意",
                        "打个招呼",
                    ]
                )
                if zh
                else rng.choice(
                    [
                        "wave both hands",
                        "say hello and wave",
                        "wave goodbye with both hands",
                        "greet with both hands",
                    ]
                )
            )
            kfs = [
                (
                    _make_cmd(
                        l_xyz=(0.06, 0.09, 0.20),
                        l_yaw=-0.25,
                        r_xyz=(0.06, -0.09, 0.20),
                        r_yaw=0.25,
                    ),
                    0.85 * t_mul,
                    0.65,
                ),
                (
                    _make_cmd(
                        l_xyz=(0.06, -0.02, 0.22),
                        l_yaw=0.22,
                        r_xyz=(0.06, 0.02, 0.22),
                        r_yaw=-0.22,
                    ),
                    0.62 * t_mul,
                    0.72,
                ),
                (
                    _make_cmd(
                        l_xyz=(0.06, 0.09, 0.20),
                        l_yaw=-0.25,
                        r_xyz=(0.06, -0.09, 0.20),
                        r_yaw=0.25,
                    ),
                    0.62 * t_mul,
                    0.72,
                ),
            ]

    elif skill == "circle":
        tags = ["circle"]
        txt = (
            rng.choice(
                [
                    "双手在身前顺滑画圆",
                    "双手画圈",
                    "两只手绕个大圈",
                    "顺滑画圆",
                    "在胸前画一个圆圈",
                    "双手做画圆动作",
                ]
            )
            if zh
            else rng.choice(
                [
                    "circle both hands smoothly",
                    "draw a circle in front with both hands",
                    "move hands in a smooth circle",
                    "make circular motions with your arms",
                ]
            )
        )
        kfs = [
            (_make_cmd(l_xyz=(0.08, 0.02, 0.14), r_xyz=(0.08, -0.02, 0.14)), 0.72 * t_mul, 0.75),
            (_make_cmd(l_xyz=(0.08, 0.12, 0.04), r_xyz=(0.08, -0.12, 0.04)), 0.72 * t_mul, 0.75),
            (_make_cmd(l_xyz=(0.08, 0.02, -0.06), r_xyz=(0.08, -0.02, -0.06)), 0.72 * t_mul, 0.75),
            (_make_cmd(l_xyz=(0.08, -0.02, 0.06), r_xyz=(0.08, 0.02, 0.06)), 0.72 * t_mul, 0.75),
        ]

    elif skill == "wipe_table":
        tags = ["wipe_clean", "bow_lean"]
        txt = (
            rng.choice(
                [
                    "擦桌子",
                    "假装在擦桌子",
                    "用双手清理桌面",
                    "抹一抹前面的桌子",
                    "擦玻璃",
                    "清洁一下前面",
                    "来回擦拭桌面",
                ]
            )
            if zh
            else rng.choice(
                [
                    "wipe the table in front of you",
                    "clean the desk surface",
                    "wipe the table left and right",
                    "pretend to clean the table",
                ]
            )
        )
        kfs = [
            (
                _make_cmd(
                    dz_m=-0.06,
                    pitch_rad=0.14,
                    l_xyz=(0.14, 0.10, -0.08),
                    r_xyz=(0.14, 0.00, -0.08),
                ),
                0.80 * t_mul,
                0.68,
            ),
            (
                _make_cmd(
                    dz_m=-0.06,
                    pitch_rad=0.14,
                    l_xyz=(0.16, 0.00, -0.08),
                    r_xyz=(0.16, -0.10, -0.08),
                ),
                0.68 * t_mul,
                0.75,
            ),
            (
                _make_cmd(
                    dz_m=-0.06,
                    pitch_rad=0.14,
                    l_xyz=(0.14, 0.10, -0.08),
                    r_xyz=(0.14, 0.00, -0.08),
                ),
                0.68 * t_mul,
                0.75,
            ),
            (
                _make_cmd(
                    dz_m=-0.06,
                    pitch_rad=0.14,
                    l_xyz=(0.16, 0.00, -0.08),
                    r_xyz=(0.16, -0.10, -0.08),
                ),
                0.68 * t_mul,
                0.75,
            ),
        ]

    elif skill == "conduct":
        tags = ["conduct", "arm_raise"]
        txt = (
            rng.choice(
                [
                    "像指挥家一样指挥交响乐",
                    "挥舞双手指挥音乐",
                    "打拍子指挥",
                    "双手上下交替挥动指挥",
                    "模仿乐队指挥",
                ]
            )
            if zh
            else rng.choice(
                [
                    "conduct an orchestra",
                    "wave your arms like a music conductor",
                    "conduct music smoothly with both hands",
                    "lead a symphony with expressive arm motions",
                ]
            )
        )
        kfs = [
            (
                _make_cmd(
                    yaw_rad=0.12,
                    l_xyz=(0.08, 0.10, 0.20),
                    r_xyz=(0.08, -0.04, 0.02),
                ),
                0.72 * t_mul,
                0.74,
            ),
            (
                _make_cmd(
                    yaw_rad=-0.12,
                    l_xyz=(0.08, 0.04, 0.02),
                    r_xyz=(0.08, -0.10, 0.20),
                ),
                0.72 * t_mul,
                0.74,
            ),
            (
                _make_cmd(
                    yaw_rad=0.0,
                    l_xyz=(0.10, 0.14, 0.18),
                    r_xyz=(0.10, -0.14, 0.18),
                ),
                0.76 * t_mul,
                0.74,
            ),
            (
                _make_cmd(
                    yaw_rad=0.0,
                    l_xyz=(0.08, 0.06, 0.06),
                    r_xyz=(0.08, -0.06, 0.06),
                ),
                0.72 * t_mul,
                0.74,
            ),
        ]

    elif skill == "clap":
        tags = ["clap"]
        txt = (
            rng.choice(
                [
                    "鼓掌",
                    "拍拍手",
                    "双手鼓掌欢迎",
                    "鼓掌庆祝",
                    "拍手叫好",
                ]
            )
            if zh
            else rng.choice(
                [
                    "clap your hands",
                    "applaud warmly",
                    "give a round of applause",
                    "clap hands together",
                ]
            )
        )
        # Keep safe separation y >= 0.14m in thorax frame so zero self-collision is preserved
        kfs = [
            (_make_cmd(l_xyz=(0.08, 0.07, 0.08), r_xyz=(0.08, -0.07, 0.08)), 0.62 * t_mul, 0.65),
            (
                _make_cmd(
                    l_xyz=(0.10, -0.05, 0.08),
                    l_yaw=-0.25,
                    r_xyz=(0.10, 0.05, 0.08),
                    r_yaw=0.25,
                ),
                0.50 * t_mul,
                0.65,
            ),
            (_make_cmd(l_xyz=(0.08, 0.07, 0.08), r_xyz=(0.08, -0.07, 0.08)), 0.50 * t_mul, 0.65),
            (
                _make_cmd(
                    l_xyz=(0.10, -0.05, 0.08),
                    l_yaw=-0.25,
                    r_xyz=(0.10, 0.05, 0.08),
                    r_yaw=0.25,
                ),
                0.50 * t_mul,
                0.65,
            ),
        ]

    elif skill == "carry_box":
        tags = ["carry_push", "locomotion_fwd"]
        dist = rng.uniform(0.30, 0.70)
        vx = min(0.28 * sp_scale, 0.34)
        walk_dur = max(1.3, dist / max(vx, 0.08) + 0.5)
        txt = (
            rng.choice(
                [
                    f"双手抱起箱子向前走{_fmt_dist_m(rng, dist, True)}",
                    f"端着盘子往前走{_fmt_dist_m(rng, dist, True)}",
                    "双手端起东西向前搬运",
                    "做出搬箱子前进的动作",
                    "抱着箱子稳稳向前走",
                ]
            )
            if zh
            else rng.choice(
                [
                    f"carry a box forward {_fmt_dist_m(rng, dist, False)}",
                    "hold a tray with both hands and walk forward",
                    "lift and carry a box ahead smoothly",
                    "carry something carefully forward",
                ]
            )
        )
        kfs = [
            (
                _make_cmd(
                    l_xyz=(0.10, -0.02, 0.05),
                    l_yaw=-0.12,
                    r_xyz=(0.10, 0.02, 0.05),
                    r_yaw=0.12,
                ),
                0.95 * t_mul,
                0.70,
            ),
            (
                _make_cmd(
                    base=(vx, 0.0, 0.0),
                    l_xyz=(0.10, -0.02, 0.06),
                    l_yaw=-0.12,
                    r_xyz=(0.10, 0.02, 0.06),
                    r_yaw=0.12,
                ),
                walk_dur,
                0.50,
            ),
        ]

    elif skill == "push_forward":
        tags = ["carry_push", "arm_reach"]
        txt = (
            rng.choice(
                [
                    "双手用力往前推",
                    "把前面的箱子推开",
                    "双臂前推",
                    "向前推一下物体",
                    "微微前倾双手前推",
                ]
            )
            if zh
            else rng.choice(
                [
                    "push forward with both hands",
                    "push the box ahead",
                    "lean in and push forward",
                    "extend both arms to push",
                ]
            )
        )
        kfs = [
            (
                _make_cmd(
                    dz_m=-0.06,
                    pitch_rad=0.10,
                    l_xyz=(-0.04, 0.02, 0.04),
                    r_xyz=(-0.04, -0.02, 0.04),
                ),
                0.85 * t_mul,
                0.65,
            ),
            (
                _make_cmd(
                    base=(0.14 * sp_scale, 0.0, 0.0),
                    dz_m=-0.08,
                    pitch_rad=0.18,
                    l_xyz=(0.24, 0.02, 0.05),
                    r_xyz=(0.24, -0.02, 0.05),
                ),
                1.45 * t_mul,
                0.60,
            ),
        ]

    elif skill in ("pick_l_place_r", "pick_r_place_l"):
        tags = ["pick_place", "twist_look"]
        sgn = 1.0 if skill == "pick_l_place_r" else -1.0
        if sgn > 0:
            txt = (
                rng.choice(
                    [
                        "把左边的东西拿到右边",
                        "从左侧抓起物体放到右侧",
                        "左拿右放",
                        "把左侧物品搬到右边放下",
                        "转身从左边拿起东西移到右边",
                    ]
                )
                if zh
                else rng.choice(
                    [
                        "pick up from the left and place on the right",
                        "move an object from left to right",
                        "grab on the left side and put it on the right",
                        "transfer item from left to right",
                    ]
                )
            )
        else:
            txt = (
                rng.choice(
                    [
                        "把右边的东西拿到左边",
                        "从右侧抓起物体放到左侧",
                        "右拿左放",
                        "把右侧物品搬到左边放下",
                        "转身从右边拿起东西移到左边",
                    ]
                )
                if zh
                else rng.choice(
                    [
                        "pick up from the right and place on the left",
                        "move an object from right to left",
                        "grab on the right side and put it on the left",
                        "transfer item from right to left",
                    ]
                )
            )
        kfs = [
            (
                _make_cmd(
                    dz_m=-0.08,
                    pitch_rad=0.12,
                    yaw_rad=0.40 * sgn,
                    l_xyz=(0.16, 0.02, -0.06),
                    r_xyz=(0.16, -0.02, -0.06),
                ),
                1.10 * t_mul,
                0.70,
            ),
            (
                _make_cmd(
                    dz_m=0.0,
                    pitch_rad=0.04,
                    yaw_rad=0.35 * sgn,
                    l_xyz=(0.10, -0.01, 0.10),
                    r_xyz=(0.10, 0.01, 0.10),
                ),
                0.85 * t_mul,
                0.70,
            ),
            (
                _make_cmd(
                    dz_m=0.0,
                    pitch_rad=0.04,
                    yaw_rad=-0.40 * sgn,
                    l_xyz=(0.10, -0.01, 0.10),
                    r_xyz=(0.10, 0.01, 0.10),
                ),
                1.15 * t_mul,
                0.72,
            ),
            (
                _make_cmd(
                    dz_m=-0.08,
                    pitch_rad=0.12,
                    yaw_rad=-0.40 * sgn,
                    l_xyz=(0.16, 0.02, -0.06),
                    r_xyz=(0.16, -0.02, -0.06),
                ),
                0.95 * t_mul,
                0.70,
            ),
        ]

    elif skill == "pickup_floor":
        tags = ["pickup_floor", "crouch", "bow_lean"]
        txt = (
            rng.choice(
                [
                    "蹲下去捡起地上的东西再站起来",
                    "弯腰捡东西",
                    "低身把地面的物品拿起来",
                    "下蹲拾取物体然后起身",
                    "弯腰低头捡一下东西",
                ]
            )
            if zh
            else rng.choice(
                [
                    "squat down to pick up something from the floor and stand up",
                    "bend down and pick up an item",
                    "crouch low, grab off the floor, and rise",
                    "pick something up from down low",
                ]
            )
        )
        kfs = [
            (
                _make_cmd(
                    dz_m=-0.24,
                    pitch_rad=0.20,
                    l_xyz=(0.14, 0.01, -0.14),
                    r_xyz=(0.14, -0.01, -0.14),
                ),
                1.45 * t_mul,
                0.72,
            ),
            (
                _make_cmd(
                    dz_m=-0.04,
                    pitch_rad=0.04,
                    l_xyz=(0.08, 0.0, 0.06),
                    r_xyz=(0.08, 0.0, 0.06),
                ),
                1.25 * t_mul,
                0.72,
            ),
        ]

    elif skill == "stretch":
        tags = ["stretch", "arm_raise", "arm_spread"]
        txt = (
            rng.choice(
                [
                    "伸个懒腰",
                    "双手举高拉伸放松一下",
                    "做一下全身拉伸运动",
                    "展开双臂伸展身体",
                    "舒展一下筋骨",
                ]
            )
            if zh
            else rng.choice(
                [
                    "stretch your arms up and relax",
                    "do a morning stretch",
                    "stretch wide and tall",
                    "raise arms high for a big stretch",
                ]
            )
        )
        kfs = [
            (
                _make_cmd(
                    dz_m=0.03,
                    pitch_rad=-0.08,
                    l_xyz=(0.02, 0.14, 0.22),
                    r_xyz=(0.02, -0.14, 0.22),
                ),
                1.45 * t_mul,
                0.76,
            ),
            (_make_cmd(), 1.25 * t_mul, 0.72),
        ]

    elif skill == "bow":
        tags = ["bow_lean"]
        txt = (
            rng.choice(
                [
                    "鞠躬致敬",
                    "礼貌地鞠个躬",
                    "弯腰鞠躬感谢",
                    "向前深鞠一躬再站直",
                    "敬个礼鞠躬",
                ]
            )
            if zh
            else rng.choice(
                [
                    "bow politely",
                    "take a respectful bow",
                    "bow forward and stand back up",
                    "give a polite bow",
                ]
            )
        )
        kfs = [
            (
                _make_cmd(
                    dz_m=-0.06,
                    pitch_rad=0.30,
                    l_xyz=(-0.04, 0.04, -0.04),
                    r_xyz=(-0.04, -0.04, -0.04),
                ),
                1.45 * t_mul,
                0.72,
            ),
            (_make_cmd(), 1.25 * t_mul, 0.72),
        ]

    elif skill == "inspect_lr":
        tags = ["twist_look"]
        txt = (
            rng.choice(
                [
                    "左右巡检",
                    "向左右两边张望观察",
                    "四处看看周围环境",
                    "向左看一眼再向右看一眼",
                    "左右环顾四周",
                ]
            )
            if zh
            else rng.choice(
                [
                    "look around left and right",
                    "inspect both sides carefully",
                    "scan the room left then right",
                    "check left and right surroundings",
                ]
            )
        )
        kfs = [
            (
                _make_cmd(
                    yaw_rad=0.45,
                    l_xyz=(0.06, 0.04, 0.04),
                    r_xyz=(0.06, -0.04, 0.04),
                ),
                1.25 * t_mul,
                0.70,
            ),
            (
                _make_cmd(
                    yaw_rad=-0.45,
                    l_xyz=(0.06, 0.04, 0.04),
                    r_xyz=(0.06, -0.04, 0.04),
                ),
                1.45 * t_mul,
                0.70,
            ),
            (_make_cmd(), 1.05 * t_mul, 0.68),
        ]

    elif skill == "guard":
        tags = ["guard", "crouch"]
        txt = (
            rng.choice(
                [
                    "摆出防御姿势",
                    "双手护胸格挡",
                    "进入防卫姿态",
                    "微蹲举拳防卫",
                    "保护胸口做好防备",
                ]
            )
            if zh
            else rng.choice(
                [
                    "take a defensive guard stance",
                    "put your hands up to guard",
                    "defensive boxing posture",
                    "guard your chest and crouch slightly",
                ]
            )
        )
        kfs = [
            (
                _make_cmd(
                    dz_m=-0.08,
                    yaw_rad=0.20,
                    l_xyz=(0.12, -0.02, 0.14),
                    l_yaw=-0.20,
                    r_xyz=(0.02, 0.02, 0.16),
                    r_yaw=0.20,
                ),
                1.45 * t_mul,
                0.65,
            )
        ]

    elif skill == "salute":
        tags = ["salute", "arm_raise"]
        txt = (
            rng.choice(
                [
                    "敬礼",
                    "行个军礼",
                    "立正敬礼",
                    "抬起右手敬礼",
                ]
            )
            if zh
            else rng.choice(
                [
                    "salute",
                    "stand tall and salute",
                    "give a crisp salute with right hand",
                ]
            )
        )
        kfs = [
            (
                _make_cmd(
                    dz_m=0.02,
                    r_xyz=(0.02, 0.01, 0.23),
                    r_yaw=0.35,
                ),
                1.45 * t_mul,
                0.62,
            ),
            (_make_cmd(), 1.10 * t_mul, 0.65),
        ]

    elif skill == "beckon":
        tags = ["beckon", "arm_reach"]
        txt = (
            rng.choice(
                [
                    "朝前面招招手让人过来",
                    "招手示意过来",
                    "向我招手",
                    "右手招一招叫人过来",
                ]
            )
            if zh
            else rng.choice(
                [
                    "beckon someone to come here",
                    "motion for me to come closer",
                    "wave someone over with your right hand",
                ]
            )
        )
        kfs = [
            (_make_cmd(r_xyz=(0.18, -0.02, 0.10), r_yaw=0.10), 0.72 * t_mul, 0.68),
            (_make_cmd(r_xyz=(0.04, 0.02, 0.14), r_yaw=0.32), 0.58 * t_mul, 0.70),
            (_make_cmd(r_xyz=(0.18, -0.02, 0.10), r_yaw=0.10), 0.58 * t_mul, 0.70),
            (_make_cmd(r_xyz=(0.04, 0.02, 0.14), r_yaw=0.32), 0.58 * t_mul, 0.70),
        ]

    elif skill == "handshake":
        tags = ["handshake", "arm_reach"]
        txt = (
            rng.choice(
                [
                    "伸出右手握手",
                    "和我握个手",
                    "向前伸出右手递东西",
                    "礼貌握手",
                ]
            )
            if zh
            else rng.choice(
                [
                    "extend your right hand for a handshake",
                    "shake my hand",
                    "reach out right hand to hand something over",
                ]
            )
        )
        kfs = [
            (_make_cmd(pitch_rad=0.05, r_xyz=(0.24, 0.0, 0.02)), 0.95 * t_mul, 0.65),
            (_make_cmd(pitch_rad=0.05, r_xyz=(0.24, 0.0, 0.08)), 0.52 * t_mul, 0.70),
            (_make_cmd(pitch_rad=0.05, r_xyz=(0.24, 0.0, -0.02)), 0.52 * t_mul, 0.70),
        ]

    elif skill == "cheer":
        tags = ["cheer", "arm_raise"]
        txt = (
            rng.choice(
                [
                    "双手高举欢呼庆祝",
                    "举起双手投降",
                    "举手欢呼胜利",
                    "高举双臂庆祝一下",
                    "双手举过头顶",
                ]
            )
            if zh
            else rng.choice(
                [
                    "raise both hands up and cheer",
                    "put your hands up in celebration",
                    "hands up high",
                    "celebrate with arms raised",
                ]
            )
        )
        kfs = [
            (
                _make_cmd(
                    dz_m=0.03,
                    l_xyz=(0.04, 0.08, 0.23),
                    r_xyz=(0.04, -0.08, 0.23),
                ),
                1.10 * t_mul,
                0.68,
            ),
            (
                _make_cmd(
                    dz_m=0.03,
                    l_xyz=(0.06, 0.13, 0.24),
                    r_xyz=(0.06, -0.13, 0.24),
                ),
                0.70 * t_mul,
                0.72,
            ),
        ]

    elif skill == "duck_transit":
        tags = ["duck_transit", "crouch", "locomotion_fwd"]
        depth = rng.uniform(16.0, 26.0)
        dist = rng.uniform(0.35, 0.75)
        vx = min(0.28 * sp_scale, 0.34)
        walk_dur = max(1.3, dist / max(vx, 0.08) + 0.5)
        d_cm_zh = _fmt_cm(rng, depth, True)
        d_m_zh = _fmt_dist_m(rng, dist, True)
        d_cm_en = _fmt_cm(rng, depth, False)
        d_m_en = _fmt_dist_m(rng, dist, False)
        txt = (
            rng.choice(
                [
                    f"低头蹲下{d_cm_zh}钻过障碍向前走{d_m_zh}再站直",
                    "猫腰潜行通过上方横梁然后站起来",
                    "蹲低身体往前穿过障碍物后起身",
                    "低姿前进躲避上方横梁再恢复站立",
                ]
            )
            if zh
            else rng.choice(
                [
                    f"duck down {d_cm_en} and sneak forward {d_m_en} then stand up",
                    "crouch low under the beam, walk through, and stand tall",
                    "duck beneath an overhead obstacle and walk ahead",
                ]
            )
        )
        kfs = [
            (
                _make_cmd(
                    dz_m=-depth / 100.0,
                    pitch_rad=0.14,
                    l_xyz=(-0.05, -0.02, 0.0),
                    r_xyz=(-0.05, 0.02, 0.0),
                ),
                1.05 * t_mul,
                0.70,
            ),
            (
                _make_cmd(
                    base=(vx, 0.0, 0.0),
                    dz_m=-depth / 100.0,
                    pitch_rad=0.14,
                    l_xyz=(-0.05, -0.02, 0.0),
                    r_xyz=(-0.05, 0.02, 0.0),
                ),
                walk_dur,
                0.50,
            ),
            (_make_cmd(), 1.15 * t_mul, 0.72),
        ]

    elif skill == "cross_arms":
        tags = ["arm_inward_cross"]
        txt = (
            rng.choice(
                [
                    "双手交叉抱胸",
                    "把两只手臂在胸前交叉抱紧",
                    "双手合拢抱胸",
                    "双臂交叉",
                    "抱臂站在原地",
                ]
            )
            if zh
            else rng.choice(
                [
                    "cross your arms over your chest",
                    "fold arms across chest",
                    "hug yourself tightly with both arms",
                    "bring both hands inward across chest",
                ]
            )
        )
        kfs = [
            (
                _make_cmd(
                    l_xyz=(0.04, -0.10, 0.06),
                    l_yaw=-0.38,
                    r_xyz=(0.04, 0.10, 0.06),
                    r_yaw=0.38,
                ),
                1.55 * t_mul,
                0.72,
            )
        ]

    elif skill == "spin_around":
        tags = ["locomotion_turn"]
        sgn = rng.choice([1.0, -1.0])
        wz = 0.52 * sp_scale * sgn
        txt = (
            rng.choice(
                [
                    "原地转半圈",
                    "向后转",
                    "转身回头",
                    "原地转个圈看看后面",
                ]
            )
            if zh
            else rng.choice(
                [
                    "turn around 180 degrees",
                    "spin around in place",
                    "rotate halfway around",
                ]
            )
        )
        kfs = [(_make_cmd(base=(0.0, 0.0, wz)), min(4.2, math.pi / abs(wz) + 0.3), 0.35)]

    elif skill == "return_home":
        tags = ["home_stop"]
        txt = (
            rng.choice(
                [
                    "回到初始姿态",
                    "复位回零",
                    "恢复标准站姿",
                    "归位站好",
                    "立正站好",
                    "回到原位姿态",
                ]
            )
            if zh
            else rng.choice(
                [
                    "return to home posture",
                    "reset back to neutral pose",
                    "go back to stand home",
                    "return home",
                ]
            )
        )
        kfs = [(_make_cmd(), 1.45 * t_mul, 0.72)]

    else:  # stop
        tags = ["home_stop"]
        txt = (
            rng.choice(["平滑停止", "停下", "站住别动", "原地停住", "暂停运动"])
            if zh
            else rng.choice(["stop smoothly", "halt", "freeze in place", "stop moving"])
        )
        kfs = [
            (
                _make_cmd(
                    dz_m=float(state["dz"]),
                    pitch_rad=float(state["pitch"]),
                    yaw_rad=float(state["yaw"]),
                    l_xyz=tuple(state["l_xyz"]),  # type: ignore[arg-type]
                    r_xyz=tuple(state["r_xyz"]),  # type: ignore[arg-type]
                ),
                0.95,
                0.65,
            )
        ]

    # Reset tracked posture to final keyframe state
    last_cmd = kfs[-1][0]
    state["dz"] = float(last_cmd[3] * (0.30 if last_cmd[3] <= 0 else 0.04))
    state["pitch"] = float(last_cmd[4] * (0.36 if last_cmd[4] >= 0 else 0.18))
    state["yaw"] = float(last_cmd[5] * 0.55)
    state["l_xyz"] = [float(last_cmd[6 + i] * EE_THORAX_OFFSET[i]) for i in range(3)]
    state["r_xyz"] = [float(last_cmd[10 + i] * EE_THORAX_OFFSET[i]) for i in range(3)]

    full_txt = (f"{sp_txt}{txt}" if zh else f"{sp_txt} {txt}".strip()) if sp_txt else txt
    return full_txt, kfs, tags


def _sample_compositional_clause(
    rng: random.Random, zh: bool, state: dict[str, float | list[float]]
) -> tuple[str, list[tuple[np.ndarray, float, float]], list[str]]:
    """Generate a compositional clause combining 1..3 simultaneous anchors with exact numbers."""
    sp_txt, sp_scale, blend = _sample_speed(rng, zh)
    parts: list[str] = []
    tags: list[str] = []

    base = [0.0, 0.0, 0.0]
    dz_m = float(state["dz"])
    pitch_rad = float(state["pitch"])
    yaw_rad = float(state["yaw"])
    l_xyz = list(state["l_xyz"])  # type: ignore[arg-type]
    r_xyz = list(state["r_xyz"])  # type: ignore[arg-type]
    l_yaw = 0.0
    r_yaw = 0.0
    durs: list[float] = []

    # Choose which anchors to command (at least 1, often 2 simultaneously)
    use_base = rng.random() < 0.52
    use_thorax = rng.random() < 0.55
    use_arms = rng.random() < 0.58
    if not (use_base or use_thorax or use_arms):
        use_thorax = True

    if use_base:
        mode = rng.choice(["fwd", "back", "left", "right", "turn_l", "turn_r", "diag"])
        if mode == "fwd":
            dist = rng.uniform(0.18, 1.25)
            vx = min(0.32 * sp_scale, IND_BASE_RATE[0] * 0.80)
            base[0] = vx
            durs.append(max(1.0, dist / max(vx, 0.08) + 0.45))
            tags.append("locomotion_fwd")
            d_str = _fmt_dist_m(rng, dist, zh) if rng.random() < 0.78 else ""
            parts.append(
                rng.choice([f"向前走{d_str}", f"前进{d_str}", f"往前移动{d_str}"])
                if zh
                else rng.choice([f"walk forward {d_str}", f"move forward {d_str}"]).strip()
            )
        elif mode == "back":
            dist = rng.uniform(0.15, 0.90)
            vx = min(0.24 * sp_scale, IND_BASE_RATE[0] * 0.65)
            base[0] = -vx
            durs.append(max(1.0, dist / max(vx, 0.08) + 0.45))
            tags.append("locomotion_back")
            d_str = _fmt_dist_m(rng, dist, zh) if rng.random() < 0.78 else ""
            parts.append(
                rng.choice([f"后退{d_str}", f"向后退{d_str}", f"往后走{d_str}"])
                if zh
                else rng.choice([f"step back {d_str}", f"move backward {d_str}"]).strip()
            )
        elif mode in ("left", "right"):
            sgn = 1.0 if mode == "left" else -1.0
            dist = rng.uniform(0.15, 0.80)
            vy = min(0.24 * sp_scale, IND_BASE_RATE[1] * 0.75)
            base[1] = sgn * vy
            durs.append(max(1.0, dist / max(vy, 0.08) + 0.45))
            tags.append("locomotion_strafe")
            d_str = _fmt_dist_m(rng, dist, zh) if rng.random() < 0.78 else ""
            if sgn > 0:
                parts.append(
                    rng.choice([f"向左平移{d_str}", f"左移{d_str}", f"往左边挪{d_str}"])
                    if zh
                    else rng.choice([f"strafe left {d_str}", f"sidestep left {d_str}"]).strip()
                )
            else:
                parts.append(
                    rng.choice([f"向右平移{d_str}", f"右移{d_str}", f"往右边挪{d_str}"])
                    if zh
                    else rng.choice([f"strafe right {d_str}", f"sidestep right {d_str}"]).strip()
                )
        elif mode in ("turn_l", "turn_r"):
            sgn = 1.0 if mode == "turn_l" else -1.0
            deg = rng.uniform(15.0, 95.0)
            wz = min(0.42 * sp_scale, IND_BASE_RATE[2] * 0.75)
            base[2] = sgn * wz
            durs.append(max(0.95, math.radians(deg) / max(wz, 0.10) + 0.40))
            tags.append("locomotion_turn")
            a_str = _fmt_deg(rng, deg, zh) if rng.random() < 0.78 else ""
            if sgn > 0:
                parts.append(
                    rng.choice([f"左转{a_str}", f"向左旋转{a_str}", f"往左拐{a_str}"])
                    if zh
                    else rng.choice([f"turn left {a_str}", f"rotate left {a_str}"]).strip()
                )
            else:
                parts.append(
                    rng.choice([f"右转{a_str}", f"向右旋转{a_str}", f"往右拐{a_str}"])
                    if zh
                    else rng.choice([f"turn right {a_str}", f"rotate right {a_str}"]).strip()
                )
        else:  # diagonal walk
            sy = rng.choice([1.0, -1.0])
            dist = rng.uniform(0.25, 0.75)
            vx = 0.24 * sp_scale
            vy = 0.18 * sp_scale * sy
            base[0] = vx
            base[1] = vy
            durs.append(max(1.2, dist / 0.28 + 0.45))
            tags.extend(["locomotion_fwd", "locomotion_strafe"])
            if sy > 0:
                parts.append("向左前方斜走" if zh else "walk diagonally forward left")
            else:
                parts.append("向右前方斜走" if zh else "walk diagonally forward right")

    if use_thorax:
        tmode = rng.choice(["crouch", "stand", "lean_fwd", "lean_back", "twist_l", "twist_r"])
        if tmode == "crouch":
            cm = rng.uniform(6.0, 28.0)
            dz_m = -cm / 100.0
            durs.append(max(1.1, 1.55 / sp_scale))
            tags.append("crouch")
            c_str = _fmt_cm(rng, cm, zh) if rng.random() < 0.80 else ""
            parts.append(
                rng.choice([f"蹲下{c_str}", f"下蹲{c_str}", f"降低身体{c_str}", f"矮下身子{c_str}"])
                if zh
                else rng.choice([f"crouch {c_str}", f"squat down {c_str}", f"duck {c_str}"]).strip()
            )
        elif tmode == "stand":
            dz_m = 0.0
            pitch_rad = 0.0
            durs.append(max(1.0, 1.35 / sp_scale))
            tags.append("stand_tall")
            parts.append(
                rng.choice(["站直", "起身站立", "挺直腰板", "站起来"])
                if zh
                else rng.choice(["stand upright", "stand tall", "rise up"])
            )
        elif tmode == "lean_fwd":
            deg = rng.uniform(8.0, 20.0)
            pitch_rad = math.radians(deg)
            durs.append(max(1.1, 1.45 / sp_scale))
            tags.append("bow_lean")
            a_str = _fmt_deg(rng, deg, zh) if rng.random() < 0.65 else ""
            parts.append(
                rng.choice([f"上身前倾{a_str}", f"弯腰{a_str}", f"身体向前探{a_str}"])
                if zh
                else rng.choice([f"lean forward {a_str}", f"bend torso forward {a_str}"]).strip()
            )
        elif tmode == "lean_back":
            deg = rng.uniform(5.0, 10.0)
            pitch_rad = -math.radians(deg)
            durs.append(max(1.1, 1.40 / sp_scale))
            tags.append("bow_lean")
            parts.append(
                rng.choice(["上身后仰", "微微后仰", "向后挺胸"])
                if zh
                else rng.choice(["lean back slightly", "tilt torso backward"])
            )
        else:
            sgn = 1.0 if tmode == "twist_l" else -1.0
            deg = rng.uniform(12.0, 30.0)
            yaw_rad = sgn * math.radians(deg)
            durs.append(max(1.1, 1.40 / sp_scale))
            tags.append("twist_look")
            a_str = _fmt_deg(rng, deg, zh) if rng.random() < 0.65 else ""
            if sgn > 0:
                parts.append(
                    rng.choice([f"向左转腰{a_str}", f"上身左扭{a_str}", f"扭腰看左边{a_str}"])
                    if zh
                    else rng.choice(
                        [f"twist waist left {a_str}", f"turn torso left {a_str}"]
                    ).strip()
                )
            else:
                parts.append(
                    rng.choice([f"向右转腰{a_str}", f"上身右扭{a_str}", f"扭腰看右边{a_str}"])
                    if zh
                    else rng.choice(
                        [f"twist waist right {a_str}", f"turn torso right {a_str}"]
                    ).strip()
                )

    if use_arms:
        side = rng.choice(["left", "right", "both"])
        amode = rng.choice(["raise", "lower", "reach", "pull", "spread", "inward"])
        mag_cm = rng.uniform(8.0, 22.0)
        mag_m = mag_cm / 100.0
        durs.append(max(1.0, 1.40 / sp_scale))

        side_zh = {"left": "左手", "right": "右手", "both": "双手"}[side]
        side_en = {"left": "left hand", "right": "right hand", "both": "both hands"}[side]
        m_str = _fmt_cm(rng, mag_cm, zh) if rng.random() < 0.65 else ""

        if amode == "raise":
            tags.append("arm_raise")
            if side in ("left", "both"):
                l_xyz[2] = _clamp(mag_m, 0.06, 0.23)
            if side in ("right", "both"):
                r_xyz[2] = _clamp(mag_m, 0.06, 0.23)
            parts.append(
                rng.choice(
                    [f"抬起{side_zh}{m_str}", f"{side_zh}举高{m_str}", f"{side_zh}上抬{m_str}"]
                )
                if zh
                else rng.choice([f"raise {side_en} {m_str}", f"lift {side_en} up {m_str}"]).strip()
            )
        elif amode == "lower":
            tags.append("arm_raise")
            if side in ("left", "both"):
                l_xyz[2] = -_clamp(mag_m * 0.75, 0.05, 0.16)
            if side in ("right", "both"):
                r_xyz[2] = -_clamp(mag_m * 0.75, 0.05, 0.16)
            parts.append(
                rng.choice([f"放下{side_zh}{m_str}", f"{side_zh}放低{m_str}"])
                if zh
                else rng.choice(
                    [f"lower {side_en} {m_str}", f"drop {side_en} down {m_str}"]
                ).strip()
            )
        elif amode == "reach":
            tags.append("arm_reach")
            if side in ("left", "both"):
                l_xyz[0] = _clamp(mag_m, 0.08, 0.28)
            if side in ("right", "both"):
                r_xyz[0] = _clamp(mag_m, 0.08, 0.28)
            parts.append(
                rng.choice([f"{side_zh}前伸{m_str}", f"向前伸出{side_zh}{m_str}"])
                if zh
                else rng.choice(
                    [f"reach {side_en} forward {m_str}", f"extend {side_en} ahead {m_str}"]
                ).strip()
            )
        elif amode == "pull":
            tags.append("arm_reach")
            if side in ("left", "both"):
                l_xyz[0] = -_clamp(mag_m * 0.65, 0.05, 0.14)
            if side in ("right", "both"):
                r_xyz[0] = -_clamp(mag_m * 0.65, 0.05, 0.14)
            parts.append(
                rng.choice([f"收回{side_zh}", f"{side_zh}向后收拢"])
                if zh
                else rng.choice([f"pull {side_en} back", f"retract {side_en}"])
            )
        elif amode == "spread":
            tags.append("arm_spread")
            if side in ("left", "both"):
                l_xyz[1] = _clamp(mag_m * 0.85, 0.08, 0.20)
            if side in ("right", "both"):
                r_xyz[1] = -_clamp(mag_m * 0.85, 0.08, 0.20)
            parts.append(
                rng.choice([f"张开{side_zh}", f"{side_zh}向外展开"])
                if zh
                else rng.choice([f"spread {side_en} wide", f"open {side_en} outward"])
            )
        else:
            tags.append("arm_inward_cross")
            if side in ("left", "both"):
                l_xyz[1] = -0.07
                l_yaw = -0.22
            if side in ("right", "both"):
                r_xyz[1] = 0.07
                r_yaw = 0.22
            parts.append(
                rng.choice([f"{side_zh}向内收拢", f"合拢{side_zh}"])
                if zh
                else rng.choice([f"bring {side_en} inward", f"close {side_en} together"])
            )

    joiner = (
        rng.choice(["并", "同时", "并且", "，一边"]) if zh else rng.choice([" and ", " while "])
    )
    body_txt = joiner.join(parts)
    if sp_txt:
        body_txt = f"{sp_txt}{body_txt}" if zh else f"{sp_txt} {body_txt}"

    cmd = _make_cmd(
        base=(base[0], base[1], base[2]),
        dz_m=dz_m,
        pitch_rad=pitch_rad,
        yaw_rad=yaw_rad,
        l_xyz=(l_xyz[0], l_xyz[1], l_xyz[2]),
        l_yaw=l_yaw,
        r_xyz=(r_xyz[0], r_xyz[1], r_xyz[2]),
        r_yaw=r_yaw,
    )
    state["dz"] = dz_m
    state["pitch"] = pitch_rad
    state["yaw"] = yaw_rad
    state["l_xyz"] = list(l_xyz)
    state["r_xyz"] = list(r_xyz)

    return body_txt, [(cmd, min(4.8, max(durs)), blend)], tags


def _wrap_colloquial(rng: random.Random, text: str, zh: bool) -> str:
    """Wrap prompt with realistic conversational prefixes/suffixes and mild typo noise."""
    if zh:
        if rng.random() < 0.34:
            prefix = rng.choice(
                ["请", "帮我", "能不能", "小机器人", "Luna，", "试着", "我想让你", "现在", "请帮我"]
            )
            text = f"{prefix}{text}"
        if rng.random() < 0.26:
            suffix = rng.choice(["一下", "看看", "好吗", "谢谢", "吧", "！", "。"])
            text = f"{text}{suffix}"
    else:
        if rng.random() < 0.34:
            prefix = rng.choice(
                ["please ", "can you ", "hey luna, ", "try to ", "could you ", "now "]
            )
            text = f"{prefix}{text}"
        if rng.random() < 0.20:
            suffix = rng.choice([" please", " now", ".", "!"])
            text = f"{text}{suffix}"
    # Mild character/space perturbation (6%) for robustness against typos
    if rng.random() < 0.06 and len(text) > 6:
        idx = rng.randint(1, len(text) - 2)
        if rng.random() < 0.5:
            text = text[:idx] + " " + text[idx:]
        elif not text[idx].isdigit():
            text = text[:idx] + text[idx + 1 :]
    return text


def generate_slm_samples(count: int, *, seed: int = 2026) -> list[KeyframeSample]:
    """Generate ``count`` diverse bilingual text-to-keyframe training/validation samples."""
    rng = random.Random(seed)
    samples: list[KeyframeSample] = []

    zh_conns = ["，然后", "，接着", "，再", "，之后", "，最后"]
    en_conns = [", then ", ", and then ", ", after that ", ", finally "]

    for _ in range(count):
        zh = rng.random() < 0.65  # 65% Chinese, 35% English
        # Choose chain length: 42% single, 36% 2-step, 17% 3-step, 5% 4-step
        r_len = rng.random()
        n_clauses = 1 if r_len < 0.42 else (2 if r_len < 0.78 else (3 if r_len < 0.95 else 4))

        state: dict[str, float | list[float]] = {
            "dz": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
            "l_xyz": [0.0, 0.0, 0.0],
            "r_xyz": [0.0, 0.0, 0.0],
        }
        clauses: list[str] = []
        all_kfs: list[tuple[np.ndarray, float, float]] = []
        all_tags: set[str] = set()

        for ci in range(n_clauses):
            remain_kf = MAX_KEYFRAMES - len(all_kfs)
            if remain_kf <= 0:
                break
            c_txt, c_kfs, c_tags = _sample_atomic_clause(
                rng, zh, state, allow_multi_kf=(remain_kf >= 4)
            )
            if len(all_kfs) + len(c_kfs) > MAX_KEYFRAMES:
                c_kfs = c_kfs[:remain_kf]
            clauses.append(c_txt)
            all_kfs.extend(c_kfs)
            all_tags.update(c_tags)

        if not all_kfs:
            continue

        # Join clauses naturally
        if len(clauses) == 1:
            prompt = clauses[0]
        else:
            prompt = (
                ("先" + clauses[0])
                if (zh and rng.random() < 0.55)
                else (("first " + clauses[0]) if (not zh and rng.random() < 0.45) else clauses[0])
            )
            for idx in range(1, len(clauses)):
                is_last = idx == len(clauses) - 1
                if zh:
                    conn = (
                        "，最后" if (is_last and rng.random() < 0.55) else rng.choice(zh_conns[:4])
                    )
                else:
                    conn = (
                        ", finally "
                        if (is_last and rng.random() < 0.55)
                        else rng.choice(en_conns[:3])
                    )
                prompt += conn + clauses[idx]

        prompt = _wrap_colloquial(rng, prompt, zh)

        cmds = np.stack([kf[0] for kf in all_kfs], axis=0).astype(np.float32)
        durs = np.array([kf[1] for kf in all_kfs], dtype=np.float32)
        blends = np.array([kf[2] for kf in all_kfs], dtype=np.float32)
        samples.append(
            KeyframeSample(
                text=prompt,
                cmds=cmds,
                durs=durs,
                blends=blends,
                tags=sorted(all_tags),
            )
        )

    return samples


class LunaSLMDataset(Dataset):
    """PyTorch Dataset returning padded tokenized text and padded continuous keyframe targets."""

    def __init__(
        self,
        samples: list[KeyframeSample],
        tokenizer: BilingualMotionTokenizer,
        *,
        max_keyframes: int = MAX_KEYFRAMES,
    ):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_keyframes = int(max_keyframes)
        self.encoded = [tokenizer.encode(s.text) for s in samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.samples[idx]
        seq = self.encoded[idx]
        k = min(len(s.cmds), self.max_keyframes)

        cmd_pad = np.zeros((self.max_keyframes, 14), dtype=np.float32)
        dur_pad = np.ones((self.max_keyframes,), dtype=np.float32)
        blend_pad = np.full((self.max_keyframes,), 0.65, dtype=np.float32)
        cmd_pad[:k] = s.cmds[:k]
        dur_pad[:k] = s.durs[:k]
        blend_pad[:k] = s.blends[:k]

        tag_vec = np.zeros((len(SKILL_TO_IDX),), dtype=np.float32)
        for t in s.tags:
            if t in SKILL_TO_IDX:
                tag_vec[SKILL_TO_IDX[t]] = 1.0

        return {
            "tokens": torch.tensor(seq, dtype=torch.long),
            "cmd": torch.from_numpy(cmd_pad),
            "dur": torch.from_numpy(dur_pad),
            "blend": torch.from_numpy(blend_pad),
            "length": torch.tensor(k, dtype=torch.long),
            "tags": torch.from_numpy(tag_vec),
        }


def collate_slm_batch(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    max_t = max(item["tokens"].shape[0] for item in batch)
    bsz = len(batch)
    tokens = torch.full((bsz, max_t), BilingualMotionTokenizer.PAD_ID, dtype=torch.long)
    pad_mask = torch.ones((bsz, max_t), dtype=torch.bool)
    for i, item in enumerate(batch):
        n = item["tokens"].shape[0]
        tokens[i, :n] = item["tokens"]
        pad_mask[i, :n] = False
    return {
        "tokens": tokens,
        "pad_mask": pad_mask,
        "cmd": torch.stack([b["cmd"] for b in batch], dim=0),
        "dur": torch.stack([b["dur"] for b in batch], dim=0),
        "blend": torch.stack([b["blend"] for b in batch], dim=0),
        "length": torch.stack([b["length"] for b in batch], dim=0),
        "tags": torch.stack([b["tags"] for b in batch], dim=0),
    }


# Held-out novel colloquial prompts (NOT copied verbatim from training templates) for OOD testing
OOD_EVAL_PROMPTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "帮我先稍微蹲低15厘米，顺便朝前面走半米，然后站直挥挥右手",
        ("crouch", "locomotion_fwd", "wave"),
    ),
    ("假装面前有张脏桌子，用两只手擦干净", ("wipe_clean",)),
    ("像交响乐指挥一样优雅地挥舞双臂", ("conduct",)),
    ("把左手边的箱子拿起来搬到右边放好", ("pick_place",)),
    ("弯下腰把地板上的东西捡起来再站稳", ("pickup_floor",)),
    ("拍手鼓掌欢迎一下", ("clap",)),
    ("双手紧紧交叉抱在胸前测试防自碰撞", ("arm_inward_cross",)),
    ("礼貌地鞠一个躬然后立正敬礼", ("bow_lean", "salute")),
    ("蹲低身子钻过矮横梁前进0.5米后起身", ("duck_transit",)),
    ("高举双手欢呼庆祝，接着伸个懒腰", ("cheer", "stretch")),
    (
        "crouch down 18cm while sidestepping left, then wave goodbye",
        ("crouch", "locomotion_strafe", "wave"),
    ),
    ("wipe the desk clean and then take a polite bow", ("wipe_clean", "bow_lean")),
    ("pick up an object from the right side and put it on the left", ("pick_place",)),
    (
        "cross your arms over your chest and look around left and right",
        ("arm_inward_cross", "twist_look"),
    ),
)
