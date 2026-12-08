# Gento Luna V3 680 强化学习遥操作

控制链路为浏览器或参考轨迹目标 → POSTMAN PPO/WBC 或 SuperMimic → `gento_sdk_dds_ui_bridge`
→ Cyclone DDS → FX 和 RDK。
`luna_control` 使用 Thor 本机的 DDS domain `226`。Gateway 通过 FX 控制上身，通过原生 RDK DDS
控制底盘。手部 XYZ 和 RPY 是相对锚点的 `base_link` 坐标。底盘指令是车体系
`[vx, vy, wz]`，不依赖 RDK 提供有效的全局航向。

| 接口 | 顺序与单位 |
| --- | --- |
| FX `waist` | `Leg_J1_Joint` 到 `Leg_J6_Joint`，rad |
| FX `left_arm` / `right_arm` | 左右臂各按 1 到 7 排列，rad |
| FX `head` | `Head_J1_joint`、`Head_J2_Joint`，rad。按交付 `joint_signs.json` 转换第二轴符号。 |
| RDK `base` | 车体系前后 m/s、左右 m/s、转向 rad/s |
| 策略末端 | URDF 的 `flange_L` 和 `flange_R` |

此版本使用 680 无夹爪模型。[天机官方 Luna 模型下载](https://docs.gentorobotics.ai/zh-CN/resources/downloads/#仿真模型urdf-2)

## 安装与训练

保留 URDF 和同一交付包的 `marvin_description/meshes` 目录。默认模型位置和
Gento 控制台一致，可用环境变量或 `--urdf` 指定。随包 PPO 权重对应 URDF SHA-256
`5d7042aae5372321a7fb784f83ba4c7d6c5b229b3915fec2d7bef7f04d38b75b`。
如果使用不同版本的 URDF，用该版本重新训练并通过 `--policy` 指定导出的权重。

```bash
pip install -e '.[luna]'
export POSTMAN_LUNA_URDF=/path/to/marvin_description/urdf/Gento_Luna_v3_680/Gento_Luna_v3_680.urdf
```

训练使用交付 URDF 的关节动力学、FX 位置伺服近似和 RDK 车体系速度响应近似。
随机化初始姿态、伺服增益、阻尼和一拍动作延迟。PPO 预测有界残差，WBC 提供笛卡尔
任务参考。部署使用与训练一致的观测和动作解码，可用 NumPy 推理。

```bash
pip install -e '.[luna-train]'
OPENBLAS_NUM_THREADS=1 postman-luna-train --seed 680 --iterations 520 \
  --num-envs 384 --workers 12 --output outputs/luna_680_policy.npz
OPENBLAS_NUM_THREADS=1 postman-luna-train --evaluate-only --seed 1680 \
  --output outputs/luna_680_policy.npz
```

随包权重在 seed 680 上训练了 6,389,760 步。用独立 seed 1680 的 128 个仿真任务评估，
后 41 帧双手平均位置误差从 WBC 的 30.2 mm 降至 PPO/WBC 的 16.5 mm，旋转误差从
0.0694 rad 降至 0.0532 rad。训练的底盘响应是速度层近似，真机伺服和停止距离需要单独验收。
第二组 128 个任务（seed 2680）的平均位置误差从 33.9 mm 降至 17.7 mm。

## PPO 末端位置精度训练

保留初版 PPO 的 89 维观测、25 维残差和 WBC 架构，用五步 MuJoCo Warp 子步模拟每次
50 ms 控制周期。工作空间库用 Luna URDF 的 FK 生成目标位置和姿态，利用碰撞模型筛除有
冲突的目标和中点，再按 35 mm 的双手位置组合格划分训练、选模与独立测试。训练混合双手、
左手和右手任务，并逐渐提高 32 cm 以上目标的采样率。

```bash
pip install -e '.[luna-precision]'
RUN=outputs/luna_endpoint_ppo
postman-luna-precision-workspace --output "$RUN/workspace.npz"
postman-luna-precision-train --workspace "$RUN/workspace.npz" --run "$RUN" \
  --iterations 30000 --num-envs 2048 --rollout-steps 8
postman-luna-precision-eval --workspace "$RUN/workspace.npz" --run "$RUN" --stride 500
```

使用 CUDA 版 PyTorch。目标奖励兼顾厘米级接近和毫米级稳定，记录单手末端误差分布、
双手同时在 5 / 10 / 20 mm 内保持最后 20 帧的比例，以及近、中、远目标和新位置格。
训练每轮包含 2,048 × 8 步和 4 次 PPO minibatch 更新，可按原训练参数加 `--resume`，
恢复优化器和随机状态后，从当前课程阶段采样新 episode。
`actor.npz` 是最后一轮权重，`best_actor.npz` 是验证集选出的部署权重。

新权重携带 `endpoint_precision` WBC 配置。控制端保持原 DDS 接口，使用权重指定的 WBC
关注末端位置，并在关节外推目标处预留至多 0.015 rad 的制动余量。接近外侧限位时降低该轴
的求解权重，让其余关节继续跟踪末端。实测位姿按硬限位检查。选模和独立测试均应用部署制动配置。
可用相同工作空间对 Gento SDK 的 MuJoCo 节点复测九组近、中、远双手及单手目标。

本次训练完成 30,000 轮，共 491,520,000 个仿真步。26,052 对几何筛查目标中，
22,980 对用于训练，其余两组各 1,536 对分别用于选模和测试。部署选中第 27,500 轮。

| 独立测试 | 单手中位数 | 单手 P90 | 双手保持 ≤5 mm | 双手保持 ≤10 mm |
| --- | ---: | ---: | ---: | ---: |
| 初版 520 轮 PPO | 3.29 mm | 8.28 mm | 55.4% | 88.5% |
| 选中第 27,500 轮 | 1.39 mm | 4.69 mm | 83.6% | 96.8% |
| 最后第 30,000 轮 | 1.48 mm | 5.00 mm | 82.1% | 96.9% |

在 32 cm 及以上的远目标上，选中权重将 P90 从 10.87 mm 降至 6.84 mm。独立测试中左、右手
分别有 123 和 131 个训练集未见的位置格，对应目标的 10 mm 达标率为 96.0% 和 90.4%。
原生 DDS 仿真单独运行九个代表点，初版权重完成六个。选中权重全部完成，九个点的双手
在末段 20 帧保持 10 mm 内，其中八个保持 5 mm 内。最远双手用例的末段最大误差为 5.45 mm。

```bash
postman-luna-teleop sim --bridge "$GENTO_BIN/gento_sdk_dds_ui_bridge" \
  --policy "$RUN/best_actor.npz"
python scripts/check_luna_endpoint_dds.py --workspace "$RUN/workspace.npz" \
  --policy "$RUN/best_actor.npz" --sdk-build "$GENTO_BIN" --output "$RUN/dds_eval.json"
```

## 浏览器末端拖动仿真

```bash
pip install -e '.[luna-drag]'
OPENBLAS_NUM_THREADS=1 postman-luna-drag --sdk-build "$GENTO_BIN" --policy "$RUN/best_actor.npz"
```

打开 [本机拖动界面](http://127.0.0.1:8790/)。拖蓝球控制左手，拖橙球控制右手。
直接拖动沿当前视图平面移动，按住 Shift 上下拖动可前伸或收回。松开鼠标后继续追踪，
点「停止并对齐目标」可停下并把目标贴回实测末端。界面显示实际位置与目标的距离。
点「回零位」可恢复本地 MuJoCo 的启动姿态和底盘原点。页面保持打开，回零完成后可继续拖动。
面板同时显示实测高度与目标高度，目标最高可拖至 1.70 m。实际可达高度取决于前伸、侧伸和关节姿态。
拖动目标最高速度为 0.75 m/s，仿真手臂关节速度上限为 1.60 rad/s。
WBC 优先用手臂追踪位置，末端追踪误差较大时逐步增强腰部辅助，腰部指令限速为 0.125 rad/s。
整机重心相对初始姿态的水平偏移超过 10 mm 后，求解器逐步增加回中代价，面板显示实测偏移。
PPO 残差用于手臂，腰部由限速、平滑后的 WBC 指令辅助。DDS 只使用本机回环。

## SuperMimic 多动作训练

Luna 适配复用交付 URDF 的 22 轴刚体模型，并用平面速度伺服模拟 RDK。每轮从 2,048 个
MuJoCo Warp 环境各采集 4 步，拟合共享可微动力学的 8 步回放窗口。Actor 从真实回放状态
出发，沿冻结的世界模型做 12 步想象轨迹反传，Critic 用 λ-return 训练并提供末端回报。
关节目标使用参考轨迹加有界残差的参数化方式。训练流程依据 [SuperMimic 论文](https://arxiv.org/abs/2610.28480)，
采样、奖励和模型宽度按 Luna 位置伺服任务配置。

内置 24 个动作类别，每类默认生成 256 条振幅、相位和初始姿态不同的 20 Hz 轨迹。
类别覆盖双臂抬举、外展、前伸、双臂异步、头部点头与转向、腰部俯仰与扭转、底盘平移、
绕弧、S 形和移动中操作。评测用独立随机种子生成的 768 条轨迹。可多次传入 `--motion-file`
加入额外重定向动作。每个 NPZ 包含 `frames[N,160,25]`、`joints` 和 `dt`，每帧依次为
22 个模型关节角（rad）和 3 个车体系底盘速度（m/s、m/s、rad/s）。加载时检查关节顺序、
角度限位、速度和采样周期。

```bash
pip install -e '.[luna-supermimic]'
postman-luna-supermimic --iterations 30000 --num-envs 2048 --run outputs/luna_supermimic
postman-luna-supermimic --iterations 30000 --num-envs 2048 --run outputs/luna_supermimic --resume
postman-luna-supermimic-eval --run outputs/luna_supermimic
```

使用支持 CUDA 的 PyTorch。`status.json` 记录实际更新轮数和仿真步数，`latest.pt` 可恢复网络、
优化器、回放和随机数状态。`actor.npz` 是仅包含推理权重的导出，最后一轮生成 `evaluation.json`。
可传 `--cuda-graphs` 复用固定尺寸的学习器更新。它不改变仿真环境或训练采样数。
选模入口对每 1,000 轮的权重计算关节、底盘平移及底盘转向的归一化误差，权重比例为 7:2:1。
`checkpoint_selection.json` 保留各候选比较和另一组独立测试，`best_actor.npz` 是选出的部署权重。
`actor.npz` 始终保留达到指定轮数时的权重。

在 Luna 680 的 30,000 轮运行中，正式训练采集 245,760,000 个仿真步，世界模型预热采集
786,432 步。按验证集选中的第 3,000 轮，在另一组 768 条动作上的关节 RMSE 为 0.353°，
参考跟踪基线为 0.372°，第 30,000 轮为 0.491°。部署版通过 24 类各一条代表轨迹的原生 DDS
仿真回放。其中双手前伸、左手前伸和右手前伸经过模型几何检查后的关节振幅为原参考的
80%、65% 和 80%。

在前述本地 DDS 仿真已经启动时，可单独选择新的 actor。省略 `--motion` 时，浏览器 XYZ/RPY
目标经 WBC 转成短程关节参考，由 SuperMimic 跟踪。指定 `--motion` 时，按住运行跟踪该动作。
两种用法都沿用 DDS 回执、限位、自碰撞检查和松手停止逻辑。内置动作回放先用交付模型检查
参考姿态，遇到可能自碰撞的轨迹会减小关节振幅。`reference_amplitude` 字段报告实际比例。
回放中的关节增量也经过自碰撞检查，必要时缩短当前步，累计次数见 `collision_limited_frames`。
`--motion-file` 和 `--motion-index` 可以回放自带 NPZ 的指定轨迹。

```bash
postman-luna-teleop sim --bridge "$GENTO_BIN/gento_sdk_dds_ui_bridge" \
  --mimic-policy outputs/luna_supermimic/actor.npz --motion reach_while_moving

MUJOCO_GL=egl python scripts/luna_mujoco_actions.py --sdk-build "$GENTO_BIN" \
  --mimic-policy outputs/luna_supermimic/actor.npz --output outputs/luna_supermimic_preview.mp4
```

## 本地原生 DDS 验证

使用包含 `gento_sdk_dds_ui_bridge` 和 `gento_sdk_dds_sim_node` 的 Gento SDK 构建。
SDK build 可参考 `gento-luna-runtime/gento_sdk/docs/native-dds.md`。回归测试会启动隔离的
loopback DDS 域，通过浏览器接口送入手部、头部和底盘目标，检查仿真关节变化、底盘速度
和输入断开后的停车。

硬件网关回归使用同一 Gento SDK 构建中的 `gento_sdk_dds_hardware_node` 和
`libgento_sdk_fx_test_stub.so`。该用例通过 loopback RDK DDS 和 FX ABI 测试件运行 `live`，
检查真实网关的 Position 模式确认、命令回执、实测字段回传和停车。两个用例都只使用本机流量。

```bash
pip install -e '.[luna,dev]'
POSTMAN_GENTO_TEST_BUILD=/path/to/gento-sdk-build python -m pytest -q tests/test_luna_680.py
```

交互运行时可用 `postman-luna-teleop make-sdk-model --output outputs/luna_sdk_scene.xml`
生成 SDK 所需的 MJCF。用相同的 loopback Cyclone DDS 环境分别启动以下进程。

```bash
GENTO_DDS_DOMAIN=225 "$GENTO_BIN/gento_sdk_dds_sim_node" \
  --model luna --scope luna_sim --mjcf outputs/luna_sdk_scene.xml
postman-luna-teleop sim --bridge "$GENTO_BIN/gento_sdk_dds_ui_bridge"
```

在有图形桌面的机器上另开一个终端，使用相同的 DDS 环境打开 MuJoCo 3D 查看器。
查看器订阅仿真的关节和底盘位姿，遥操面板位于 `http://127.0.0.1:8768`。

```bash
postman-luna-teleop view --bridge "$GENTO_BIN/gento_sdk_dds_ui_bridge"
```

`scripts/luna_mujoco_actions.py` 会通过隔离的本地 DDS 仿真录制双臂高抬外展、单臂外展和
底盘绕弧三组动作。绕弧时根据底盘里程计，将固定的地面坐标目标转换到 `base_link`，供 PPO/WBC
做腰臂补偿。彩色圆点标出手部目标，底部显示仿真实测关节和底盘变化。一次录制中，底盘绕弧
位移约 37 cm、转向约 42°。录制需要 Pillow、`imageio-ffmpeg` 和中文字体。

```bash
MUJOCO_GL=egl python scripts/luna_mujoco_actions.py --sdk-build "$GENTO_BIN"
```

## Thor 真机

当前验证覆盖仿真和隔离的原生硬件网关回归。实体 Luna 680 的动作验收待完成。

在 Thor 上运行 POSTMAN，桥接程序连接本机 DDS `226`。使用当前控制服务已部署的校准 JSON、
Cyclone DDS XML 和环境文件，跟随 `gento-luna-runtime/gento_sdk/docs/luna-control-runtime.md`
检查 FX/RDK 反馈与控制所有权。观察服务运行时可用 `probe` 或 `shadow`，控制服务运行时可用
`live`。`shadow` 计算并显示目标。`live` 发送 FX `prepare`、完整 `joint` 目标和 RDK 速度，
按每次 SDK 回执推进。

在当前控制阶段目录已知时，在 Thor 上执行以下命令。`GENTO_STAGE` 是实际部署目录，
`GENTO_BIN` 指向包含 DDS bridge 的已验证 SDK 构建。

```bash
set -a
. "$(cat "$GENTO_STAGE/control-env.path")"
set +a
export CYCLONEDDS_URI="file://$GENTO_STAGE/dds-luna-control.xml"
GENTO_LIMITS_JSON=$(python3 -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["limits"])' \
  "$GENTO_STAGE/control-profile.json")

postman-luna-teleop probe --scope luna_control --limits "$GENTO_LIMITS_JSON" \
  --bridge "$GENTO_BIN/gento_sdk_dds_ui_bridge"
postman-luna-teleop shadow --scope luna_control --limits "$GENTO_LIMITS_JSON" \
  --bridge "$GENTO_BIN/gento_sdk_dds_ui_bridge"
postman-luna-teleop live --limits "$GENTO_LIMITS_JSON" \
  --bridge "$GENTO_BIN/gento_sdk_dds_ui_bridge"
```

`probe` 的 JSON 包含实测 FX 角度、限位检查、底盘速度与配置上限、DDS 命令端点，
以及收到时的 RDK 模式。若报告有越限或底盘上限为零，先复核当前控制器状态和已部署的校准文件。

`shadow` 结束后再用同一端口启动 `live`。如只联调选定上身分组，可用
`--groups left_arm head`。底盘仍独立受校准上限和浏览器输入控制。

在工作站转发网页，然后打开 `http://127.0.0.1:8768`。

```bash
ssh -N -L 127.0.0.1:8768:127.0.0.1:8768 gento-thor
```

点击「以当前姿态为零点」捕获实测锚点。输入目标后按住「运行」或空格。松开时发送底盘停止
和实测关节保持。浏览器输入超过 240 ms 会失效，须释放再按住。FX 故障、反馈中断或命令拒绝
会退出运动并尝试通过 SDK 停止已准备的分组。底盘失去速度刷新时由 Gateway 的 watchdog
兜底。凸包检查覆盖短步自碰撞预测，使用无夹爪机身模型。

## PICO USB 遥操

头显内的 PICO 浏览器使用 WebXR 获取双手柄位姿。USB ADB 将头显的 `localhost:8786`
转发到控制电脑的同一端口。PICO 服务绑定电脑本机回环地址。

仿真时先启动上面的 `luna_sim` 节点，再用同一 DDS 域和 Cyclone 配置运行遥操。`--policy`
可指定 PPO 末端精度选模权重，省略时使用包内 PPO。

```bash
postman-luna-teleop sim --pico --port 8786 --bridge "$GENTO_BIN/gento_sdk_dds_ui_bridge" \
  --policy outputs/luna_precision_ppo_30k_2048/best_actor.npz
postman-luna-pico-usb --port 8786
```

在头显内开启 USB 调试并确认电脑授权。`adb devices -l` 应列出状态为 `device` 的头显。
若 ADB 不在 PATH，用 `--adb` 提供 Android platform-tools 的 `adb` 路径。转发成功后，
启动器会在头显打开 `http://localhost:8786/`。也可加 `--no-open` 后在 PICO 浏览器手动打开。

进入 VR 后，面向机器人、松开双握把并让摇杆归中。同时按住两手柄的握把捕获相对零点。
手柄位置和旋转分别驱动对应末端，坐标系为前、左、上。勾选底盘后，左摇杆平移，右摇杆
转向。头部跟随单独勾选。松开任一握把、手柄失去追踪、页面失焦或输入超时会停止，
重新启用前须先松开双握把。头显显示抓握状态、DDS 状态和跟踪误差。

真机采用同一 `--pico` 入口，现场按前述校准和安全流程启动 `live`，两手轨迹仍通过
Gento DDS 的限位、自碰撞和命令回执检查。

## Meta Quest USB 遥操

Quest 复用 WebXR 坐标映射和双握把停止机制。在手机 Meta Horizon App 的设备设置打开开发者
模式，用 USB 数据线接电脑，在头显中确认调试授权。`adb devices -l` 应显示头显状态为 `device`。
启动器会识别 USB Quest，并将头显浏览器里的 `http://localhost:8786/` 转发到电脑。
[Meta USB 调试说明](https://developers.meta.com/vr/documentation/native/android/mobile-device-setup/)

```bash
postman-luna-teleop sim --quest --bridge "$GENTO_BIN/gento_sdk_dds_ui_bridge" \
  --policy outputs/luna_precision_ppo_30k_2048/best_actor.npz
postman-luna-quest-usb --port 8786 --stay-awake
```

`--stay-awake` 设置并回读校验 USB 供电时保持唤醒，同时保留其他供电方式的既有设置。
Touch 手柄在 Meta Horizon App 的头显设置中配对。左手柄按菜单键和 Y，右手柄按 Meta 键
和 B，直到指示灯闪烁。[Meta 手柄配对指南](https://www.meta.com/help/quest/967070027432609/)

## 全身 MBRL（防横摇 25 自由度协同 + 3D 连续避障，`postman-luna-tdmpc-v3`）

`src/postman/luna/mbrl_env.py`、`tdmpc.py`、`tdmpc_policy.py` 与 `mbrl_eval.py` 面向
Luna 680 的 25 自由度（3 自由度全向底盘 + 22 自由度上身关节）提供基于物理残差世界模型
的 **TD-MPC + C1 样条节点插值 MPPI** 全身规划与控制实现，面向三类全身协调任务（20 Hz，
`DT = 0.05 s`，回合长度 `EPISODE = 280`，即 `14.0 s`）：

1. **`gauntlet`（连续三维 S 弯避障 + 过头顶限高龙门架下蹲）**：连续绕行两根交错地面障碍柱
   （半径 `OBS_RADIUS = 0.12 m`，柱间距 `>= 0.62 m`），并在穿越下沿高度 `1.50–1.55 m`
   的头顶限高横梁时驱动矢状面腿-腰缩放连杆与低头动作主动下蹲约 `25 cm`（头顶由站立 `1.6891 m`
   降至约 `1.44 m`），穿过后平滑起立停靠目标以降低屈膝保持功耗。
2. **`navigation`（单障碍全身避障导航）**：绕过圆柱障碍物，协调双臂收拢与底盘转向并精准平滑
   停靠目标 `(x, y, yaw)`。
3. **`push`（双臂协同推箱）**：绕过侧向障碍物并双臂接触推动 `3.0 kg` 阻尼平动箱体
   （`0.28 × 0.44 × 0.44 m`，中心高度 `BOX_Z = 0.90 m`）至目标位置，同时抑制底盘抖动、
   质心/ZMP 偏移与峰值功耗。

### 防抖抗横摇、耦合全身 WBC、3D 世界模型与平滑规划架构

- **临界阻尼伺服与二阶加加速度限制防抖**：`mbrl_model` 对 22 个上身关节配置临界阻尼位置伺服
  （`Leg_J1..J3` `kp=1100, kv=110`、`Leg_J4..J6` `800/80`、双臂与头部 `160/16`，底盘速度增益
  `450/140`），不改动 `model.py` 全局默认值。`wbc_decode` 锁定腰部侧倾自由度
  （`WAIST_FREEDOM_VEC = (0, 0, 0, 0, 0, 0.02)`），对底盘与下蹲指令均采用二阶临界阻尼
  加加速度限制滤波器（`OMEGA_BASE = 6.5`、`BASE_JERK = [2.20, 2.00, 3.20]`、`BASE_ACCEL = [0.42, 0.38, 0.65]`、
  `OMEGA_CROUCH = 6.5`、`MAX_CROUCH = 0.68`），并加入双手内收防自撞保护（`sep_y >= 0.16 m`、
  `x >= 0.22 m`）与分肌群 IK 速率缩放，将全任务峰值横摇从 `17.17°` 压低至 `1.015°`。
- **接口、3D 下蹲运动学与耦合 25 自由度 WBC**：77 维本体系观测（`OBS_DIM = 77`，在原 68 维
  基础上增加第二障碍柱、头顶横梁相对位置/偏航/限高参考与当前头顶下压量 `head_drop_norm`、
  `is_gauntlet`）与 10 维动作（`ACTION_DIM = 10`，第 10 维 `u_crouch ∈ [0, 1]` 控制 `Leg_J2, J3, J4`
  矢状面零质心偏移下蹲与 `Head_J2` 低头以及双臂 `Z` 高度补偿）。`14 × 25` 耦合雅可比阻尼最小二乘
  WBC 在双臂伸展时通过 `assist_gate` 自动引入底盘随动行（`BASE_ASSIST_FREEDOM = (0.24, 0.24, 0.16)`）
  与 2 行子树质心 XY 平衡行（`COM_WBC_WEIGHT = 2.4`、`COM_WBC_GAIN = 2.8`）。
- **稳定性、抗抖动与功耗惩罚**：单步奖励与前瞻代价同时包含 MuJoCo 实测功耗与屈膝保持损耗
  （`power_watts`）、整机质心水平偏移（`com_shift_m`）、惯性 ZMP 偏移（`zmp_shift_m`）、
  底盘惯性加速度（`a_inert`）、动作速率（`slew_cost`）、二阶动作加加速度（`jerk_cost`）、
  侧倾横摇角（`roll_pen`）、3D 柱+头顶安全栅栏与就位静止奖励（`settle_idle`）。
- **物理残差世界模型 (`PhysicsResidualWorldModel`)**：结合解析 SE(2) 平流（覆盖 `obs2_rel`
  与 `oh_rel_xy / oh_rot`）、双臂耦合辅助先验、下蹲先验及关节积分，叠加双残差集成网络
  （`RESIDUAL_DIM = 61`）预测接触与动力学残差，并由 `reward_head` 修正单步奖励。
- **价值学习、先验与 C1 样条 MPPI 规划**：采用双 Q 价值网络 (`TwinQCritic`)、带安全栅栏与
  不确定性约束想象蒸馏的策略先验 (`PolicyPrior`) 与 C1 Catmull-Rom 样条节点插值 `MppiPlanner`
  （`horizon = 30`、`knots = 6`、`iterations = 3`、`temperature = 0.15`、`safety_weight = 0.55`，
  结合 `prev_action` 与 `prev2_action` 约束加加速度）。部署时可通过无 PyTorch 依赖的
  [`TdMpcPolicy`](../src/postman/luna/tdmpc_policy.py) 在 CPU 上执行推理与耦合 25 自由度 `targets(...)` 映射。

### 训练与评估命令

在安装 `.[luna-mbrl]`（或具备 PyTorch + `mujoco_warp` CUDA 的环境）后执行：

```bash
# 训练 TD-MPC 世界模型、Critic 与 Prior（800 轮 / 约 343 万步，checkpoints 输出到 outputs/luna_mbrl_tdmpc）
PYTHONPATH=src python -m postman.luna.tdmpc \
  --run outputs/luna_mbrl_tdmpc --num-envs 512 --collect-steps 8 --iterations 800

# 训练同预算 PPO 基线并执行 4 种控制器 + 样本效率 + 伺服偏移/延迟压力对比
PYTHONPATH=src python -m postman.luna.mbrl_eval \
  --tdmpc-run outputs/luna_mbrl_tdmpc --ppo-run outputs/luna_mbrl_ppo \
  --num-envs 512 --rollout-steps 8 --iterations 800
```

安装控制台入口后也可直接使用 `postman-luna-mbrl` 与 `postman-luna-mbrl-eval`。展示视频可通过
`MUJOCO_GL=egl PYTHONPATH=src python scripts/luna_mbrl_video.py` 渲染至 `outputs/luna_mbrl_tdmpc/luna_mbrl_showcase.mp4`。

### RTX 4090 实测对比（256 独立测试回合：128 连续 `gauntlet` + 64 导航 + 64 推箱，`EPISODE = 280`）

数据来源：`outputs/luna_mbrl_tdmpc/evaluation.json`（`seed = 680`，约 343 万 / 328 万步同预算，
启用临界阻尼防横摇伺服、二阶加加速度平滑滤波、耦合 25 自由度 WBC 与 3D 连续 S 弯过限高任务）。

**1. 测试集主对比（`main_test`）**

| 控制器 | 总成功率 | `gauntlet` | 导航 / 推箱 | 碰撞率 | 终点误差均值 / 中位 (m) | 平均功耗 (W) | 平均 / 最大 CoM (mm) | 最大 ZMP (mm) | 峰值横摇 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `reactive_wbc` | 32.03% | 0.00% | 100.0% / 28.13% | 50.78% | 0.7736 / 0.9336 | 365.71 | 19.73 / 40.38 | 51.65 | 8.89° |
| `ppo_wbc` (best) | 1.95% | 0.00% | 0.00% / 7.81% | 54.69% | 1.5379 / 1.9192 | 61.12 | 7.53 / 18.92 | 36.85 | 28.63° |
| `tdmpc_prior` | 42.19% | 0.00% | 68.75% / 100.0% | 10.94% | 0.8912 / 0.9158 | 15.18 | 5.99 / 12.75 | 31.21 | 13.20° |
| `tdmpc_mppi` | **95.70%** | **91.41%** | **100.0%** / **100.0%** | **0.00%** | **0.0353** / **0.0085** | **9.26** | 8.51 / **13.35** | **20.73** | **1.015°** |

> `tdmpc_mppi` 在 256 个独立测试回合上取得 **`0.00%` 零碰撞** 与 **`95.70%` 总成功率**（连续 3D `gauntlet`
> `91.41%`，最大下蹲深度 `249.24 mm`，峰值横摇仅 `0.802°`；单障导航 `100.0%`，平均功耗 `4.45 W`；
> 3.0 kg 推箱 `100.0%`，平均功耗 `3.07 W`、平均 CoM 偏移 `3.37 mm`）。
> 纯 NumPy CPU 推理测得 `act_prior` 为 **`0.023 ms`**、默认 MPPI (`30×128×3`) 为 **`158.40 ms`**
> （PyTorch GPU 256 候选评测约 `504.63 ms`）。

**2. 样本效率里程碑（`sample_efficiency`）**

| 环境步数 | `tdmpc_mppi` 总成功 (碰撞) | `gauntlet` | 导航 / 推箱 | `tdmpc_mppi` 平均功耗 / 横摇 | `ppo_wbc` 总成功 (碰撞) | `tdmpc_prior` 总成功 (碰撞) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `512k` | 44.14% (0.78%) | 7.81% | 87.50% / 73.44% | 8.29 W / 1.383° | 1.95% (54.69%) | 1.56% (62.89%) |
| `1536k` | 51.95% (0.00%) | 4.69% | 100.0% / 98.44% | **4.57 W** / 1.082° | 0.00% (72.27%) | 0.39% (8.20%) |
| `3072k` | **91.80%** (**0.00%**) | **83.59%** | **100.0%** / **100.0%** | 9.10 W / **1.022°** | 0.00% (65.63%) | 42.19% (10.94%) |

**3. 伺服增益偏移 + 50 ms 动作延迟压力测试（`servo_shift_stress_test`）**

| 控制器 | 总成功率 | `gauntlet` | 导航 / 推箱 | 碰撞率 | 平均回报 | 平均功耗 (W) | 最大 CoM / ZMP (mm) | 峰值横摇 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `reactive_wbc` | 28.91% | 0.00% | 95.31% / 20.31% | 52.34% | -2690.88 | 376.52 | 40.52 / 52.17 | 8.76° |
| `ppo_wbc` | 1.95% | 0.00% | 0.00% / 7.81% | 57.42% | -1582.48 | 64.86 | 19.25 / 36.39 | 28.74° |
| `tdmpc_prior` | 35.94% | 0.00% | 65.63% / 78.13% | 13.67% | -191.30 | 8.33 | 11.52 / 30.01 | 11.03° |
| `tdmpc_mppi` | **91.80%** | **83.59%** | **100.0%** / **100.0%** | **0.00%** | **815.83** | **8.93** | **13.56** / **20.95** | **1.048°** |

---

## `mjlab` + `mujoco_warp` 工业工位与 `FlashSAC` 广域训练（`Postman-Luna680-IndustrialCell`）

面向真机部署与大规模 GPU 并行训练需求，项目将 Gento Luna V3 680 迁移至 IsaacLab 风格的 Manager-Based **`mjlab` + `mujoco_warp`** 框架，并构建了高纹理多光源工业装配工位（`src/postman/asset_zoo/robots/luna_680/`、`src/postman/tasks/industrial_cell/`）：

- **高逼真工业厂房与双仓格物理交互**：程序化生成环氧地坪（含地面反射）、黑黄警示条纹、彩钢墙板、镀锌滚筒输送线及 KLT 料箱贴图（`textures.py`），布置可随机偏移的安全防撞柱、倾斜高空电缆桥架龙门、带动态 Andon 三色指示灯的 PLC 控制柜、悬臂不锈钢台面，以及带中隔板与左右独立口袋的 2 仓格 VDA-KLT 4115 料箱（`industrial_scene.py`）；双腕柔性垫片采用高摩擦参数（`friction=[0.60, 0.01, 0.002]`）要求精确插入口袋再推运旋正。
- **非对称 25-DoF 全身残差控制**：100 维 Actor 观测与 114 维特权 Critic 观测（`mdp.py`），结合纯 PyTorch 批量运动学与质心雅可比 DLS 逆解（`kinematics_torch.py`、`wbc_action.py`）。
- **Holiday Robotics `FlashSAC` 替换与大幅扩域**（`flash_sac.py`）：采用倒残差单元范数块、`BatchNorm1d`、HL-Gauss 分布式双 Q Critic、`RewardNormalizer`、`ZetaNoise` 与 BF16 GPU 经验池替代 `SuperMimic`，避开可微世界模型在非连续桌面接触上的梯度退化，并与同预算 `RSL-RL PPO` 公平对比。

### 广域随机化范围与 256-Episode 对比结果

- **广域场景分布（`eval_seed=20261201`）**：`init_x ∈ [-0.30, 0.20] m`、`init_y ∈ [-0.42, 0.42] m`、`init_yaw ∈ [-0.42, 0.42] rad`、`obs1_y, obs2_y ∈ [-0.38, 0.38] m`、`oh_z_bottom ∈ [1.44, 1.62] m`（Extreme-DR `[1.42, 1.48] m`）、`oh_yaw ∈ [-0.16, 0.16] rad`、`tote_x ∈ [3.42, 3.50] m`、`tote_y ∈ [-0.40, 0.40] m`、`tote_yaw ∈ [-0.40, 0.40] rad`、`goal_x ∈ [3.62, 3.76] m`、`goal_y ∈ [-0.46, 0.46] m`、`goal_yaw ∈ [-0.28, 0.28] rad`，叠加料箱摩擦（`0.70–1.40x`）与惯量域随机化。

| 评估对象（256-Ep） | 成功率 | 对位达标 | 碰撞率 | 中位误差 | P90 误差 | 中位偏航角 | 龙门净空 (Min / P05 / Med) | 峰值横摇 | 平均功耗 | 平均回报 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nominal_wbc_guide` | 0.39% | 0.39% | 0.78% | 225.20 mm | 306.84 mm | 10.93° | +4.79 / +5.79 / +12.72 cm | 2.35° | 11.03 W | -6.10 |
| `rsl_rl_ppo_wide` | 6.25% | 6.25% | 0.39% | 154.07 mm | 303.31 mm | 11.23° | +4.94 / +5.85 / +12.83 cm | 2.22° | 16.98 W | +2.47 |
| **`flash_sac_wide`** | **99.61%** | **99.61%** | **0.39%** | **6.47 mm** | **11.25 mm** | **0.65°** | +0.89 / +2.28 / +6.32 cm | 2.67° | 12.63 W | **+49.44** |
| **`flash_sac_extreme_dr`** | **99.61%** | **100.00%** | **0.39%** | **7.76 mm** | **12.92 mm** | **0.53°** | -1.04 / +0.80 / +3.57 cm | 2.60° | 13.20 W | **+48.71** |

### 训练、复评与 EGL 渲染命令

```bash
# 1. GPU 并行训练 FlashSAC 与同预算 RSL-RL PPO，并生成 256-episode 对比基准与收敛曲线
PYTHONPATH=/home/zyk/workspaces/ongoing_project/rl_wbc/POSTMAN/src \
  /home/zyk/workspaces/ongoing_project/whole_body_manip/.venv-mjlab/bin/python \
  /home/zyk/workspaces/ongoing_project/rl_wbc/POSTMAN/scripts/train_luna_industrial.py \
  --algo both --num-envs 512 --flashsac-steps 6000 --eval-every 1000 --ppo-iters 192 --eval-episodes 256

# 2. 基于已有最佳权重执行 256-episode 快速复评（仅刷新 evaluation.json）
PYTHONPATH=/home/zyk/workspaces/ongoing_project/rl_wbc/POSTMAN/src \
  /home/zyk/workspaces/ongoing_project/whole_body_manip/.venv-mjlab/bin/python \
  /home/zyk/workspaces/ongoing_project/rl_wbc/POSTMAN/scripts/train_luna_industrial.py \
  --eval-only --eval-episodes 256

# 3. 离屏 EGL 多视角渲染 1280x720 30 fps 5 段工业展示视频与关键帧 GIF
MUJOCO_GL=egl PYTHONPATH=/home/zyk/workspaces/ongoing_project/rl_wbc/POSTMAN/src \
  /home/zyk/workspaces/ongoing_project/whole_body_manip/.venv-mjlab/bin/python \
  /home/zyk/workspaces/ongoing_project/rl_wbc/POSTMAN/scripts/luna_industrial_video.py
```
