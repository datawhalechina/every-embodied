# `vla_force/` — $\pi_{0.5}$ VLA 策略、三层 Force-VLA 力控闭环与路线 A 大幅水墨

本目录完整开源「心境书签」的 **$\pi_{0.5}$ 视觉/力觉 VLA 推理与评测代码**、**三层 Force-VLA 书签闭环（`7/7` 阶段 `[OK]`）** 以及 **路线 A 分层混合 Force-VLA 大幅山水《深山藏古寺》（`300×225 mm`、`7,417` 笔）** 全部源码与量化验收报告。

- **开源模型权重与 1080p 高清展示视频（Datawhale Hugging Face）**：  
  <https://huggingface.co/Datawhale/mindscape-bookmark-force-vla>
  - `pi05_ab_v2_full/`：7-DoF 双目纯 RGB $\pi_{0.5}$ 策略（`8,000` 步微调，未见扰动闭环成功率 `40.0% → 100.0%`）
  - `pi05_force_v1/`：14-D 力觉感知 $\pi_{0.5}$ 策略（`4,000` 步微调，`[j1..j7, fx..tz, contact] → [q_target(7), fz_target(1)]`）

---

## 一、目录结构

```text
vla_force/
├── pi05_visual/                 # 7-DoF 双目纯 RGB π0.5 策略推理、数据采集与闭环评测
│   ├── pi05_policy_server.py    # HTTP 推理服务（接收 top/wrist RGB + 7-DoF 关节角 -> q_target）
│   ├── painting_vla_env.py      # MuJoCo 四技能（墨竹/红日/对准/蘸墨）随机扰动仿真环境
│   ├── eval_pi05_mujoco.py      # 未见扰动闭环评测脚本
│   ├── collect_ab_dataset.py    # LeRobot 格式轨迹采集（399 eps / 34,434 frames）
│   └── run_train_pi05_v2_full.sh
├── force_vla/                   # 三层 Force-VLA 书签闭环（LLM 规划 + π0.5 力觉策略 + 500 Hz Z 导纳）
│   ├── README_FORCE_VLA.md
│   ├── pi05_force_policy_server.py
│   ├── painting_vla_force_env.py
│   ├── z_plane_calibration.py   # 3 点六维力传感触纸 Z 平面标定
│   ├── llm_bookmark_planner.py  # Layer-1 书签任务规划器（支持离线确定性/LLM 双模式）
│   ├── full_bookmark_orchestrator.py
│   ├── collect_force_dataset.py
│   ├── eval_force_vs_baseline.py
│   └── run_train_pi05_force.sh
├── isaac_force_vla/             # 三层串联 Force-VLA 书签（7/7 阶段全通）Isaac Sim 5.1 RTX 渲染
│   ├── run_chained_force_vla_rollout.py
│   ├── render_force_vla_study_isaac.py
│   └── chained_force_vla_report.json
├── route_a_large_landscape/     # 路线 A：分层混合 Force-VLA 大幅《深山藏古寺》（300x225mm, 7,417 笔）
│   ├── run_route_a_shenshan_force_vla.py
│   ├── render_route_a_study_isaac.py
│   └── route_a_report.json
└── sim_venue/                   # AIRBOT P7 + G2P 1:1 真机运动学对齐与展台布局配置
    ├── p7_venue_engine.py
    ├── build_p7_venue_scene.py
    ├── venue_layout_config.json
    └── airbot_p7_venue_scene.xml
```

---

## 二、快速拉取权重并启动 HTTP 推理服务

```bash
# 1. 从 Datawhale Hugging Face 下载微调权重（按需选择 pi05_ab_v2_full 或 pi05_force_v1）
huggingface-cli download Datawhale/mindscape-bookmark-force-vla \
  --include "pi05_ab_v2_full/*" "pi05_force_v1/*" \
  --local-dir ./checkpoints

# 2. 启动 7-DoF 视觉版 π0.5 HTTP 服务（端口 18080）
python vla_force/pi05_visual/pi05_policy_server.py \
  --checkpoint ./checkpoints/pi05_ab_v2_full \
  --port 18080

# 3. 或启动 14-D 力觉版 π0.5 HTTP 服务（端口 18081）
python vla_force/force_vla/pi05_force_policy_server.py \
  --checkpoint ./checkpoints/pi05_force_v1 \
  --port 18081
```

---

## 三、双相机选型说明与 RealSense D435i 替代复现指南

1. **原 $\pi_{0.5}$ 策略是否使用深度数据？**  
   **不使用。** `pi05_ab_v2_full` 与 `pi05_force_v1` 两个模型均只接收双路纯 RGB 图像（`observation.images.top` 与 `observation.images.wrist`，均 `resize` 为 `3×224×224`），推理阶段完全不读深度图；纸面高度与倾角补偿由机械臂触碰 / 六维力传感 3 点或 5 点 Z 平面标定完成，不受深度噪声影响。
2. **当时选用 Orbbec Gemini 336L 的主要考量：**
   - 彩色视场角大（**`94° H × 68° V`**），在较低架设高度（约 **`48–50 cm`**）即可一次拍全机械臂、书签、12 格调色盘、洗笔盆与海绵；
   - 室内近距离抗眩光表现稳定，且与展台地瓜 RDK S600 生态即插即用。
3. **使用两台 RealSense D435i（顶部 + 腕部）复现的架设建议：**
   - **完全兼容**，仅需取两路 RGB 流即可（建议原生 `16:9` 分辨率如 `640×360` 或 `1280×720`，由推理端统一缩放到 `224×224`）。
   - **视角与高度换算**（D435i RGB 视场角为 **`69.4° H × 42.5° V`**，窄于 Gemini 336L）：
     - **策略输入 `observation.images.top`（斜俯视第三人称工位视角）**：训练机位 `venue_overview` 垂直视场角 `fovy ≈ 44°–46°`、距桌面高度约 `46–48 cm`，与 D435i 的 `42.5° V` 高度匹配——将 D435i 架在距桌面 **`48–55 cm`** 高度斜俯视，确保画面同时完整包含机械臂主体、书签、12 格调色盘、洗笔水盆与海绵即可。
     - **纯正顶俯拍监控机位**：若垂直向下架设，建议将 D435i 抬高至距画板 **`60–75 cm`**（对比 Gemini 336L 的 `48–55 cm`），即可完整覆盖 `~35 × 30 cm` 工作区。
     - **腕部 D435i**：安装在 G2P 法兰上方约 **`5–6 cm`** 处、向下并前倾约 **`20°`** 对准笔尖落墨区即可。
