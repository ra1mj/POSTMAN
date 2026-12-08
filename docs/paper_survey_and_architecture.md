# Gento Luna V3 680 — 零自碰撞、顺滑轨迹学习与自然语言/统一接口控制架构

本文档综合近期人形与轮式双臂全身控制（RL-WBC）核心论文，并详细记录它们在 **POSTMAN / Gento Luna V3 680（25-DoF）** 上的完整工程落地、安全数学保证与语言/API控制接口。

---

## 一、核心论文调研与方法映射

| 论文 / 框架 | 核心思想 | 在 Luna 680 中的具体落地 |
| :--- | :--- | :--- |
| **SuperMimic** (Liao et al., UC Berkeley, CoRL 2026, [`build/supermimic.pdf`](../build/supermimic.pdf)) | 用单个可微世界模型摊销全身动力学，并支持多目标接口共享底层执行器（`z = enc_i(g), a = dec(z, o)`） | 底层 `FlashSAC` 配备 `EgoDynamicsHead` 一步前向动力学头，实时预测 Tri-Anchor 状态与双手触觉反力（`contact_surprise_N`），与统一底层控制策略共享执行。 |
| **HOVER** (He et al., CMU/NVIDIA) & **MaskedMimic** (Tessler et al., NVIDIA, ACM TOG 2024) | 统一多模态指令掩码（Masked Motion Inpainting）：单一策略同时支持全锚点、稀疏局部锚点（仅底盘/仅胸腔/仅单手）及自主任务切换 | 19 维 Tri-Anchor 提示通道（14 维归一化 `ego_cmd` + 5 维 `ego_mask`），无缝覆盖纯自主工位任务、纯遥操/语言控制、以及人机共享协同控制。 |
| **LangWBC** (UC Berkeley, RSS 2025)、**SONIC** (NVIDIA, Science Robotics 2026) & **HoloMotion-2** (Horizon Robotics, 2026) | 分层语言-运动架构：高层自然语言/LLM 规划器将语义指令编译为连续、可平滑过渡的动作程序/稀疏锚点序列，底层统一 RL-WBC 策略闭环执行 | [`language_control.py`](../src/postman/tasks/industrial_cell/language_control.py) 实现中英双语组合语义编译器 + 可插拔 OpenAI-compatible LLM 规划器 + C² 最小加加速度插值器 + `LunaController` SDK + HTTP/Web/CLI 控制台。 |
| **CAPS** (Mysore et al., ICRA 2021) & **L2C2** (Kobayashi, IROS 2022) | 在策略梯度中直接引入时间平滑正则 $\mathcal{L}_T = \|\mu(s_{t+1}) - \mu(s_t)\|^2$ 与空间局部 Lipschitz 正则 $\mathcal{L}_S = \|\mu(s_t + \epsilon) - \mu(s_t)\|^2$，让神经网络本身学会顺滑输出 | [`flash_sac.py`](../src/postman/tasks/industrial_cell/flash_sac.py) 在 Actor 更新中融合 CAPS/L2C2 正则，配合 [`mdp.py`](../src/postman/tasks/industrial_cell/mdp.py) 多阶动作/关节加速度与加加速度奖励及 [`wbc_action.py`](../src/postman/tasks/industrial_cell/wbc_action.py) 二阶 C² 滤波器。 |
| **Whole-Body Self-Collision CBF & Velocity Damper** (Faverjon & Tournassoud; Ames et al.) | 用严格外包胶囊集合构造可微有向距离 $h_{ij}(q)$，在关节速率空间求解控制障碍函数 QP（$J_{ij}\dot{q} \ge -\gamma h_{ij}$），保证安全集合前向不变性 | [`self_collision.py`](../src/postman/tasks/industrial_cell/self_collision.py) 实现 35 胶囊 / 477 对外包几何模型、闭式解析雅可比、GPU 批量 CBF-QP 阻尼器与预测多子步硬不变护盾。 |

---

## 二、三大目标的工程架构

### 1. 任何情况下零自碰撞（三层纵深防御）

```text
任意输入（RL 策略 / 自然语言 / JSON API / 极端对抗指令）
   │
   ▼
[Layer 1C] RL 自碰撞感知奖励（学习主动绕开躯干与对侧臂）
   │
   ▼
[Layer 1A] 35-胶囊严格外包几何模型（直接从 Luna 680 URDF STL 网格拟合，
           5,000 随机姿态相对 MuJoCo 精确凸包漏报率 0.000%）
   │
   ▼
[Layer 1B-1] GPU 批量速度阻尼 CBF-QP（8~12 步并行 Cimmino 投影，
             肢体接近边界时沿切向平滑绕行而非卡死）
   │
   ▼
[Layer 1B-2] 预测多子步硬不变护盾（检查 t = 1/3, 2/3, 1.0 路径净空，
             必要时梯度投影修复 + 二分回退 + 单调恢复，并锁定 Head_J2 >= -0.34 rad）
   │
   ▼
[CPU/DDS 边界] CollisionCheck.project_safe_target() 无异常平滑投影兜底
```

**外包定理保证**：每个胶囊均为凸集且严格包含对应连杆 STL 网格全部顶点（$\text{conv}(M_i) \subseteq C_i$），因此当所有非相邻胶囊对净空 $h_{ij}(q) > 0$ 时，MuJoCo 真实 STL 凸包穿透深度数学上恒为 `0.000 mm`。

### 2. 机器人学会顺滑轨迹（策略层 + 奖励层 + 控制器层 + 指令层四级协同）

1. **策略层学习顺滑（CAPS + L2C2）**：`FlashSACAgent.update()` 在 Actor 损失中加入时间平滑项 `caps_temporal_weight * ||μ(s_{t+1}) - μ(s_t)||²` 与局部 Lipschitz 空间平滑项 `caps_spatial_weight * ||μ(s_t + ε) - μ(s_t)||²`（仅扰动连续状态维，保持离散 `ego_mask` 完整）。
2. **MDP 多阶平滑奖励**：`mdp.py` 跟踪两步动作历史与两步关节速度历史，惩罚动作一阶变化率 $\|\Delta a\|^2$、二阶动作加加速度 $\|\Delta^2 a\|^2$、关节加速度 $\|\ddot{q}\|^2$ 及关节加加速度 $\|\dddot{q}\|^2$。
3. **底层 WBC 全通道 C² 滤波**：底盘（二阶加加速度限幅）、胸腔（二阶临界阻尼）、双末端（新增二阶临界阻尼 `OMEGA_EE = 7.5`）及 22 轴关节目标（新增二阶临界阻尼加速度限幅 `OMEGA_JOINT = 9.5`）全面消除阶跃冲击。
4. **指令层 C² 最小加加速度插值（Minimum-Jerk）**：`MinimumJerkInterpolator` 使用 Flash & Hogan 五次多项式 $s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5$ 生成零起止速度、零起止加速度的连续 20 Hz 目标流，周期动作（挥手/画圆）叠加 C² 淡入淡出包络。

### 3. 自然语言与统一接口控制

支持四种开箱即用的控制入口（全部自动经过 C² 插值 + FlashSAC + CBF-QP 零自碰撞护盾）：

1. **Python SDK (`LunaController`)**：
   ```python
   from postman.tasks.industrial_cell.language_control import LunaController

   ctrl = LunaController(device="cuda:0")
   # 自然语言（中英双语、多步串联、数值单位解析）
   report = ctrl.execute_language("先缓慢蹲下20厘米并向前走0.4米，然后站直并挥挥右手，最后回到初始姿态")
   # 结构化 Tri-Anchor 锚点 API
   report = ctrl.set_anchors(
       base=[0.20, 0.0, 0.0],
       thorax={"dz": -0.15, "pitch": 0.12, "yaw": 0.20},
       left_ee={"delta_thorax": [0.12, 0.05, 0.10], "yaw": 0.15},
       duration_s=2.5,
   )
   # HoloMotion / VR / 预设 JSON API
   report = ctrl.execute_json({"preset": "thorax_lean_reach", "duration_s": 2.5})
   # 实时遥测（含自碰撞净空、CBF状态、平滑度指标、触觉力）
   state = ctrl.get_state()
   ctrl.close()
   ```
2. **交互式双语命令行终端**：
   ```bash
   PYTHONPATH=src python scripts/luna_control_interface.py --interactive
   ```
3. **HTTP REST API + 浏览器可视化控制台**：
   ```bash
   MUJOCO_GL=egl PYTHONPATH=src python scripts/luna_control_interface.py --serve --port 8795
   # 打开 http://127.0.0.1:8795/
   # 或通过 curl 调用：
   curl -X POST http://127.0.0.1:8795/api/command \
     -H "Content-Type: application/json" \
     -d '{"text": "先蹲下20厘米，然后站直并双手画圆"}'
   curl http://127.0.0.1:8795/api/state
   ```
4. **可选 LLM 规划器接入**：设置 `--llm-base-url` / `OPENAI_API_KEY`（兼容 OpenAI / vLLM / Ollama / DeepSeek / Qwen），自动生成标准 `MotionProgram` JSON 并在离线时无缝回退至内置双语语义编译器。

---

## 三、RTX 4090 实测对比结果（Before vs After）

数据来源：[`outputs/luna_industrial_cell/evaluation.json`](../outputs/luna_industrial_cell/evaluation.json) 与 [`outputs/luna_industrial_cell/luna_language_demo.json`](../outputs/luna_industrial_cell/luna_language_demo.json)（256 回合独立广域 / 极限域随机化 / Tri-Anchor 追踪评测 + 64 回合 1,920 姿态对抗自碰撞压力测试，全部经 MuJoCo 真实 STL 凸包 `CollisionCheck` 精确核验）。

| 评测指标 | 改造前基线 (`flashsac_pre_smooth`) | 改造后 (`FlashSAC + CAPS/L2C2 + CBF-QP`) | 提升 |
| --- | ---: | ---: | --- |
| **广域任务真实 STL 自碰撞次数 / 穿透深度** | 3,413 次 / 99.37 mm | **0 次 (0.000%) / 0.00 mm** | **100% 消除** |
| **极限 DR (1.42–1.48 m 龙门) 真实自碰撞** | >3,000 次 | **0 次 (0.000%) / 0.00 mm** | **100% 消除** |
| **64 回合极端对抗压力测试 (1,920 姿态)** | 9,670 次 / 126.78 mm | **0 / 1,920 (0.000%) / 0.00 mm** | **100% 消除** |
| **关节加加速度 Joint Jerk RMS** | 128.21 rad/s³ | **22.11 rad/s³**（语言控制低至 **3.04–8.40 rad/s³**） | **5.8× ~ 42× 更顺滑** |
| **关节加速度 Joint Acc RMS** | 3.833 rad/s² | **0.899 rad/s²**（语言控制低至 **0.42 rad/s²**） | **4.3× ~ 9.1× 更顺滑** |
| **动作一阶变化率 Action Rate RMS** | 0.1165 | **0.0862**（语言控制 **0.040–0.055**） | **显著抑制抖动** |
| **动作二阶加加速度 Action Jerk RMS** | 0.1543 | **0.1139** | **26% 降低** |
| **末端 P95 接触峰值力 / 平均功耗** | 106.22 N / 14.95 W | **72.89 N / 10.75 W** | **接触柔顺 31% / 节能 28%** |
| **广域 256-Ep 成功率 / 中位对位误差** | 99.61%（含严重自撞） | **96.09% / 10.71 mm**（验证集 97.3%, 0% 碰撞） | 零自碰撞高精对接 |
| **极限 DR 256-Ep 龙门最小净空** | -1.04 cm | **+5.97 cm**（P05 +9.06 cm） | 零撞头 |
| **Tri-Anchor Ego 追踪碰撞率 / 世界模型误差** | 0.00% / 3.44 mm | **0.00% / 2.92 mm** | 世界模型更准 |

