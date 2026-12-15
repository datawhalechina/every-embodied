# AIRBOT P7 × Force-VLA：水墨绘画、$\pi_{0.5}$ 力觉策略与 500 Hz 导纳控制实战

让七轴机械臂在**未知垫高、双轴倾斜且局部翘曲的生宣画板**上完成整幅水墨作品：先由 $\pi_{0.5}$ 力觉策略完成视觉闭环蘸墨与技能执行，再由六维力传感 3 点/5 点触纸标定还原纸面倾斜平面，最后以 500 Hz 混合 Z 轴导纳内环全程吸收残余翘曲，实现零过压（`over_press = 0`）与零空中落墨（`air_ink = 0`）。

本节完整收录 **「心境书签」与路线 A 大幅山水《深山藏古寺》** 的推理服务、力控标定、500 Hz 导纳仿真、Isaac Sim 5.1 RTX 书房渲染源码与定量验收报告；全部微调权重与 1080p 原片托管在 Datawhale Hugging Face，上游交互展台与 Web 体验源码同步维护于 [`Ethan-Chen-plus/ddc2026-mindscape-bookmark`](https://github.com/Ethan-Chen-plus/ddc2026-mindscape-bookmark)。

- **🤗 模型权重与 1080p 完整演示视频（Datawhale Hugging Face）**：<https://huggingface.co/Datawhale/mindscape-bookmark-force-vla>
- **上游展台交互与 GitHub Pages 线上体验**：<https://github.com/Ethan-Chen-plus/ddc2026-mindscape-bookmark>

---

## 一、演示视频与核心效果

### 1.1 真机实拍演示（AIRBOT P7 + G2P + 地瓜 RDK S600）

下方动态预览收录了现场真机连续作画的四段实拍序列（全片 `44 s`，带清晰画面标注），从空白生宣书签起笔，完整展示多色蘸墨、宣纸运笔、不锈钢水盆涡旋洗笔与海绵吸干闭环：

| AIRBOT P7 真机多色宣纸作画与三视角洗笔序列（实拍 · 44 s） |
| :---: |
| [![AIRBOT P7 真机多色宣纸作画与三视角洗笔预览](assets/real-p7-bookmark-preview.gif)](assets/real-p7-bookmark-sequence.mp4) |
| **点击动态图播放完整 720p 真机实拍视频**（[下载 1080p 原片](https://huggingface.co/Datawhale/mindscape-bookmark-force-vla/blob/main/videos/real_p7_bookmark_sequence_1080p.mp4)） |

![AIRBOT P7 真机实拍关键画面：青峰红梅、红日飞燕小亭与三视角涡旋洗笔](assets/real-p7-finished-gallery.jpg)

- **硬件与感知配置（真机现场实录）**：AIRBOT P7 七轴机械臂 + G2P 平行夹爪直夹毛笔、地瓜 **RDK S600** 边缘计算盒、12 格水彩调色盘、不锈钢涡旋洗笔盆与海绵吸干区；画面同步呈现 **DJI 主视角 + Orbbec Gemini 336L 顶视 3D + Logitech C931 近景** 三机位及腕部 RealSense 相机。
- **四段真机内容**：① 真机实画「青峰 · 红梅」多色书签从零完稿；② 真机实画「红日 · 飞燕 · 小亭」多色书签从零完稿；③ B1 `69` 笔 5 色全流程三视角同框（蘸墨 → 运笔 → 换色）；④ 实机触底涡旋洗笔与海绵吸干闭环。

#### 真机 4K 微距特写与成画序列（DDC 2026 现场无人物实拍）

为便于观察真机蘸墨定位、柔性毛笔触纸形变、生宣纸面毛细渗流与换色洗笔细节，下方补充 4K 实拍抽取的四步闭环特写、生宣微距落笔时序及多幅实画成品书签：

![AIRBOT P7 真机 4K 四步作画闭环特写：调色盘蘸墨、生宣微距红日、竹桥花卉运笔与水盆涡旋洗笔](assets/real-p7-closeup-sequence.jpg)

![生宣纸面真实笔锋形变与毛细渗流四帧微距时序（t = 16 s → 24 s → 36 s → 50 s）](assets/real-p7-xuan-ink-progression.jpg)

![DDC 2026 现场真机成画特写：多幅实画宣纸水墨书签成品与交互终端桌面工位](assets/real-p7-bookmarks-closeup.jpg)

- **四步闭环特写**：依次对应 ① 12 格调色盘精准探格蘸墨；② 生宣纸面微距点染红日；③ 俯拍连续绘制青竹、小桥与红花；④ 不锈钢水盆内机械臂搅动涡旋洗笔。
- **生宣笔锋与渗流时序（`16 s → 50 s`）**：同一书签固定微距机位下可见毛笔起笔落墨、笔毫受压微弯铺色、颜料沿生宣纤维自然毛细晕染直至收锋定型的真实物理过程。
- **成品书签与交互工位**：左侧近景展示实机连续完稿的多幅水墨书签与笔宽测试条，右侧展示 RDK S600 边缘计算盒、ECOLINE 颜料瓶、印章与「心境书签」交互平板的完整桌面布局。

---

### 1.2 高保真物理仿真与 Force-VLA 力控演示（MuJoCo 500 Hz + Isaac Sim 5.1 RTX）

在真机系统之上，为系统验证**未知垫高、双轴倾斜与局部翘曲画板**下的力控泛化能力，我们在工作站 GPU 上搭建了 1:1 运动学高保真物理仿真环境（原厂 `AirBot_P7_URDF_V5` + G2P 夹爪 + 10-DOF 柔性毛笔 + 112×112 浅水波洗笔 + 双层粘弹性海绵），并串联实跑 `pi05_force_v1` 与 500 Hz 导纳内环：

| 路线 A《深山藏古寺》四机位书房（明亮日光 · 49 s） | 路线 A 实时力控遥测 HUD（`Fz` + `dz_adm` · 49 s） |
| :---: | :---: |
| [![路线 A《深山藏古寺》四机位书房演示](assets/shenshan-study-quad-poster.jpg)](assets/shenshan-study-quad-4cam.mp4) | [![路线 A 实时力控遥测 HUD 演示](assets/shenshan-route-a-hud-poster.jpg)](assets/shenshan-route-a-force-hud.mp4) |
| 300×225 mm · 7,417 笔 · 四机位同步（720p 预览） | 5 点触纸标定 + 500 Hz Z 导纳波形同步（720p 预览） |

| 三层串联 Force-VLA 书签闭环（`7/7` 阶段全通 · 28 s） |
| :---: |
| [![三层串联 Force-VLA 书签实时力控 HUD](assets/bookmark-3layer-hud-poster.jpg)](assets/bookmark-3layer-force-hud.mp4) |
| 未知桌面偏移 `(+4.0, -3.0, +2.2) mm` 下串联运行 `pi05_force_v1`、3 点 Z 标定与 500 Hz 导纳 |

> **点击上方任意封面可播放仓库内 720p 演示视频**；如需 **1080p 无损高清原片**（含真机实拍与仿真渲染），可前往 [Datawhale Hugging Face `videos/` 目录](https://huggingface.co/Datawhale/mindscape-bookmark-force-vla/tree/main/videos) 或 [GitHub Release `v2.0-force-vla`](https://github.com/Ethan-Chen-plus/ddc2026-mindscape-bookmark/releases/tag/v2.0-force-vla)。

### 你可以在仿真视频中观察到的物理与控制细节

1. **真实物理接触与柔体交互**：毛笔只有在笔毫真正压到生宣画板时才落墨（`air_ink_events = 0`）；洗笔盆内呈现真实 3D 浅水波与墨汁涡旋扩散（最大波幅 `2.69 mm`）；黄色吸水海绵记录粘弹性压痕（`3.10 mm`）与毛细染墨。
2. **倾斜翘曲画板上的零过压作画**：路线 A 中画板底部垫有可见的倾斜楔块（未知抬升 `dz0 = +2.40 mm`、双轴倾角 `slope_x = +0.008, slope_y = -0.006`、叠加 `±0.45 mm` 局部翘曲，最高抬升超 `4 mm`）。系统先以 5 点触纸力标定恢复倾斜平面，再由 500 Hz 导纳内环全程实时调整 `dz_adm`，7,417 笔全程 `max Fz = 0.985 N`（低于 `1.20 N` 过压红线，`over_press = 0`）。

---

## 二、核心算法架构：三层 Force-VLA 力控与大幅水墨生成逻辑

### 2.1 三层 Force-VLA：$\pi_{0.5}$ 策略与 500 Hz 导纳力控的分工

在柔性毛笔水墨任务里，纯视觉位置策略（如 15 Hz $\pi_{0.5}$）和底层高频力控（500 Hz Z 轴导纳）解决的是两类完全不同的不确定性：

```text
Layer 1: 任务/笔划规划器（书签主题规划 / 7,417 笔分色压感规划）
   │  下发当前技能指令、目标颜色与名义目标法向力 Fz_target(t)
   ▼
Layer 2: 15 Hz 力觉感知 π0.5 VLA（pi05_force_v1）
   │  输入：双路 RGB (224×224) + 14-D 状态 [j1..j7, fx..tz, contact_flag] + 语言指令
   │  输出：8-D 动作 [q_target(7), fz_target(1)] —— 负责“看清移位目标 + 决定怎么运笔/用多大笔力”
   ▼
Layer 3a: 3 点 / 5 点六维力传感触纸 Z 平面标定（z_plane_calibration.py）
   │  低速竖直轻触画板角点与中心（触发阈值 Fz >= 0.08 N），补偿笔毫弹性弯曲，拟合倾斜平面 z_nom(x, y)
   ▼
Layer 3b: 500 Hz 混合 Z 轴导纳内环（painting_vla_force_env.py / run_route_a_shenshan_force_vla.py）
   │  每 2 ms 按 dz_adm += (dt / d_eff) * (fz_meas - fz_target - K_z * dz_adm) 柔顺微调 Z 轴
   ▼
AIRBOT P7 七轴关节伺服（1:1 真实运动学，FK 误差 < 0.54 mm）
```

| 对比维度 | Layer 2：$\pi_{0.5}$ 策略（`pi05_force_v1`） | Layer 3：Z 平面标定 + 500 Hz 混合 Z 导纳 |
| :--- | :--- | :--- |
| **控制频率** | ~15 Hz（端到端单步 GPU 推理 `13–33 ms`） | **500 Hz**（`dt = 2 ms` 硬实时物理环） |
| **核心感知** | 双目纯 RGB（`top` + `wrist`）+ 14-D 本体与六维力状态 + 语言指令 | 六维力/力矩传感器法向力 `Fz` |
| **擅长解决的问题** | 颜料盒/书签 **XY 平面视觉移位**（如 `(+6, -5) mm` 盲寻墨格）、多技能语义切换、动态规划目标压感 `fz_target` | 未知 **Z 向桌面垫高、双轴倾角、局部纸面翘曲**，防止笔杆砸纸过压或悬空漏墨 |
| **组合方式（路线 A）** | 用真实 `pi05_force_v1` 处理移位墨盒视觉闭环蘸墨与书签交互技能 | 用 5 点力标定 + 500 Hz 导纳无缝承接 7,417 笔大幅水墨执行 |

---

### 2.2 大幅水墨《深山藏古寺》的完整生成与排程逻辑（5 层 7,417 笔）

相比单元素书签，路线 A 大幅山水《深山藏古寺》（`300 × 225 mm`，`1600 × 1200 px`）需要从空白程序化生宣纸起笔、**零参考图像素拷贝**地分解出可执行机械臂笔划。实际开源算法由 `code/route_a_large_landscape/extract_landscape_strokes.py` 与 `run_route_a_shenshan_force_vla.py` 构成完整四阶段流水线：

![AIRBOT P7 × Force-VLA 大幅水墨《深山藏古寺》完整生成与物理力控架构](assets/shenshan-pipeline-architecture.png)

| 阶段 | 对应源码模块 | 实际算法与关键参数 | 解决的核心绘画问题 |
| :--- | :--- | :--- | :--- |
| **Stage 1：结构解析与留白保护** | `build_importance_maps()`、`compute_tangent_field()` | 3 尺度双边滤波引导 + 亮部留白距离场 `dist_bright` + 多尺度结构张量切线场（`sigma = 3.8 → 0.65`）+ 生宣纸齿纤维图 `make_paper_fiber_grain()` | 笔锋沿山脊/崖壁纹理行笔；用 `dist_bright` 动态限制宽笔半径，防止淡墨渲染溢出云雾、瀑布与屋檐高光 |
| **Stage 2：5 层「先淡后浓」笔触分解** | `generate_full_coverage_layer()`、`extract_gain_verified_ink_contours()`、`extract_calligraphy_and_seals()` | **L1–L2** 宽笔打底与青绿/赭石设色（`1.9–9.6 mm`，保守分位取色 `p70→p54` + 非对称过暗惩罚 `over_dark_penalty = 2.5→1.6`）；**L3–L4b** 细皴与精勾（`0.42–2.20 mm`，叠加纸齿干笔 `dryness` 并逐笔检验残差增益）；**L4a/c/d–L5** 用 **Zhang-Suen 细化骨架**提取古寺、松枝与左上题款，四大地标区加密 + 阴/阳文双朱砂印章 | 共提取 **`7,417` 笔**，严格按中国画“先淡后浓、计白当黑”逐层累积，空白生宣起画离线预览 `PSNR = 22.67 dB` |
| **Stage 3：13 批次色阶与可逆 `2-opt` 排程** | `batch_order`、`optimize_stroke_order()` | 按层与颜料格合批为 **13 个执行批次**（淡墨 → 青绿 → 赭石 → 中墨 → 焦墨 → 朱砂），批内执行**贪心最近邻 + 可逆 `2-opt`**（允许自动反转笔划起止端，`window = 28`），导出 `shenshan_strokes.json` | 全幅 `7,417` 笔仅需 **16 次蘸墨、12 次洗笔吸干**，大幅缩短空中无效移动并统一携带压感 `press` 与精细度 `precision` 标记 |
| **Stage 4：三层 Force-VLA 500 Hz 物理执行** | `run_route_a_shenshan_force_vla.py`、`render_route_a_study_isaac.py` | 串联 **L2 `pi05_force_v1` 移位视觉蘸墨** + **L3a 5 点触纸 Z 平面标定** + **L3b MuJoCo 500 Hz 混合 Z 导纳**（`545,944` 物理步）+ **Isaac Sim 5.1 RTX** 明亮书房四机位与力控 HUD 渲染 | 在垫高 `+2.40 mm`、双轴倾角 `(+0.008, -0.006)` 与 `±0.45 mm` 局部翘曲下实现 `over_press = 0`、`air_ink = 0`、实画 `PSNR = 20.75 dB` |

<details>
<summary>展开查看 Mermaid 文本流程图源码（可直接复用或二次编辑）</summary>

```mermaid
flowchart TD
    IN["输入：参考水墨图 ref_shenshan.jpg (1600x1200) + 程序化空白生宣基底"] --> S1["Stage 1：图像结构解析与留白保护"]
    S1 --> S1A["3 尺度双边滤波引导"]
    S1 --> S1B["亮部留白距离场 dist_bright (云雾/瀑布限宽)"]
    S1 --> S1C["多尺度结构张量切线场 (sigma 3.8 -> 0.65)"]
    S1 --> S1D["重要度权重与生宣纸齿肌理"]
    S1A & S1B & S1C & S1D --> S2["Stage 2：5 层先淡后浓笔触分解 (7,417 笔)"]
    S2 --> S2A["L1-L2 泼染与设色：宽笔 1.9-9.6 mm + 保守分位取色 + 非对称过暗惩罚"]
    S2 --> S2B["L3-L4b 细皴与精勾：笔宽 0.42-2.20 mm + 纸齿飞白 + 逐笔增益校验"]
    S2 --> S2C["L4a/c/d-L5 骨架与双印：Zhang-Suen 骨架提取 + 四大地标加密 + 阴阳文朱砂印"]
    S2A & S2B & S2C --> S3["Stage 3：墨分五色 13 批次排程与可逆 2-opt"]
    S3 --> S3A["13 批次按层与颜料格合批 (16 次蘸墨 / 12 次洗笔吸干)"]
    S3 --> S3B["贪心最近邻 + 可逆 2-opt 走刀优化 -> shenshan_strokes.json"]
    S3A & S3B --> S4["Stage 4：三层 Force-VLA 500 Hz 物理闭环执行"]
    S4 --> L2["Layer 2：pi05_force_v1 移位墨盒视觉闭环蘸墨 (0.08 mm 误差)"]
    L2 --> L3A["Layer 3a：5 点六维力触纸 Z 平面标定 (恢复垫高与双轴倾角)"]
    L3A --> L3B["Layer 3b：MuJoCo 500 Hz 混合 Z 导纳 (545,944 步, over_press=0, air_ink=0)"]
    L3B --> OUT["输出：Isaac Sim 5.1 RTX 四机位书房 MP4 / 力控遥测 HUD / route_a_report.json"]
```

</details>

---

## 三、已验证的定量结果汇总

所有指标均由本节配套脚本与报告文件实际记录（见 `code/isaac_force_vla/chained_force_vla_report.json` 与 `code/route_a_large_landscape/route_a_report.json`）：

| 实验链路 | 测试扰动 / 规模 | 关键验收指标 | 运行环境口径 |
| :--- | :--- | :--- | :--- |
| **7-DoF 视觉版 `pi05_ab_v2_full`** | 书签与颜料盒未见随机扰动（399 轨迹 / 8,000 步微调） | 未见扰动闭环成功率 **`40.0% → 100.0%`**，单步推理 `13.2–15.5 ms` | 工作站 GPU + MuJoCo 闭环；RDK S600 端云实测 `3.3–3.6 Hz` |
| **三层串联 Force-VLA 书签** | 未见偏移 `dx=+4.0, dy=-3.0, dz=+2.2 mm` | **`7/7` 阶段全 `[OK]`**；3 点标定恢复 `+2.268 mm`（RMS `0.070 mm`）；`b2_dip` XY 误差 `0.23 mm`；红日覆盖 `100.0%`、墨竹 `97.2%`；`over_press = 0`、`col = 0` | 工作站 GPU 实跑 `pi05_force_v1` + MuJoCo 500 Hz + Isaac Sim 5.1 RTX |
| **路线 A 大幅《深山藏古寺》** | 墨盒偏移 `(+6, -5) mm` + 画板未知垫高 `+2.40 mm` + 倾斜 `(+0.008, -0.006)` + 翘曲 `±0.45 mm`；`300×225 mm`、`7,417` 笔 | L2 `pi05_force_v1` 视觉蘸墨 **`PASS`（`0.08 mm` 误差、`0` 碰撞、`32.9 ms/step`）**；L3a 5 点标定恢复 `ax=+0.00801, ay=-0.00600`；L3b 545,944 物理步 **`over_press = 0`**、`max Fz = 0.985 N`、`air_ink = 0`、精细层 XY 误差 `0.571 mm`、成画 `PSNR = 20.75 dB / SSIM = 0.5177` | 工作站 GPU 实跑 `pi05_force_v1` + MuJoCo 500 Hz + Isaac Sim 5.1 RTX |

---

## 四、代码结构与模型权重下载

本节 `code/` 目录收录了全部完整、已去硬编码路径的可移植源码（43 个 Python 模块 + 参考画稿，约 `1.8 MB`，通过 `code/_paths.py` 自动定位本地权重与 3D 资产目录，clone 后可直接运行）：

```text
23-Force-VLA水墨绘画与导纳力控实战/
├── README.md                                  # 本教程说明
├── assets/                                    # 预览 GIF、720p 演示视频、真机 4K 序列/特写图与架构图
└── code/
    ├── _paths.py                              # 统一可移植路径解析器（自动发现 hf_bundle/ 与 outputs/）
    ├── requirements.txt                       # 运行依赖清单
    ├── README.md                              # 接口、资产下载与双相机配置速查
    ├── bookmark_v2/                           # 纯 Python 水墨笔触库（33 元素几何、压感画笔、留白守卫）
    ├── sim_venue/                             # AIRBOT P7 + G2P 1:1 运动学引擎与展台 MuJoCo 场景
    ├── p7_high_fidelity/                      # 10-DOF 柔性毛笔、112×112 浅水波、粘弹性海绵、CAD/USD 导出工具
    ├── pi05_visual/                           # 7-DoF 双目纯 RGB π0.5 推理服务、数据采集与闭环评测
    ├── force_vla/                             # 14-D Force-VLA 推理服务、3 点 Z 标定与 500 Hz 导纳闭环
    ├── isaac_force_vla/                       # 三层串联 Force-VLA 书签 7/7 闭环与 Isaac Sim 5.1 渲染
    └── route_a_large_landscape/               # 路线 A《深山藏古寺》7,417 笔提取、力控仿真与明亮书房渲染
```

### 1. 一键从 Datawhale Hugging Face 下载权重与 3D 资产包

微调权重（`pi05_ab_v2_full/`、`pi05_force_v1/`）以及全套自包含 **3D CAD 与 Isaac Sim 书房资产包 `assets_3d/`（仅 `223 MB`，含原厂 `AirBot_P7_URDF_V5`、G2 夹爪 STL、ArtVIP 胡桃木中式书房 USD、RealSense D455 USD、`cad_meshes_shared.usdc` 与 4K HDRI）** 均公开托管在 `Datawhale/mindscape-bookmark-force-vla`：

```bash
pip install -r code/requirements.txt

# 仅跑高精 CAD MuJoCo / 路线 A / Isaac Sim 渲染（仅 223 MB）：
huggingface-cli download Datawhale/mindscape-bookmark-force-vla \
  --include "assets_3d/*" \
  --local-dir ./hf_bundle

# 同时拉取 7-DoF 视觉版与 14-D 力觉版 π0.5 模型权重（各 8.8 GB）：
huggingface-cli download Datawhale/mindscape-bookmark-force-vla \
  --include "assets_3d/*" "pi05_ab_v2_full/*" "pi05_force_v1/*" \
  --local-dir ./hf_bundle
```

> `code/_paths.py` 会自动扫描当前目录与章节目录下的 `./hf_bundle`（也支持通过环境变量 `FORCE_VLA_HF_DIR`、`FORCE_VLA_ASSETS_DIR`、`FORCE_VLA_CKPT_DIR`、`FORCE_VLA_OUT_DIR` 覆盖）。

### 2. 零下载、零显存快速验证三层力控闭环（CPU MuJoCo，实测通过）

无需下载任何大权重或 3D 资产，clone 本仓库后即可在 CPU 上直接跑通 **3 点触纸 Z 平面标定 + 500 Hz Z 导纳内环 + 7/7 书签阶段闭环**（`code/force_vla/full_bookmark_orchestrator.py`）：

```bash
cd "06-策略抓取或抓取VLA/大模型控制、VLA、VLM/23-Force-VLA水墨绘画与导纳力控实战/code"

CUDA_VISIBLE_DEVICES="" MUJOCO_GL=osmesa \
python force_vla/full_bookmark_orchestrator.py \
  --mode expert_force \
  --dz-bm-mm 2.2 --dx-bm-mm 4.0 --dy-bm-mm -3.0
```

在隔离环境中实测约 `58 s` 跑完 `7/7` 阶段（`recovered_dz = +2.262 mm` vs GT `+2.20 mm`，`RMS = 0.065 mm`，`over_press = 0`，`collisions = 0`），自动在 `code/outputs/force_vla/reports/` 生成 JSON 报告、最终画布 PNG 和 `full_bookmark_3layer_demo.mp4`。

### 3. 路线 A《深山藏古寺》7,417 笔提取、高精 CAD 仿真与 Isaac Sim 书房渲染

```bash
# 1) 从随附构图 ref_shenshan.jpg 提取 7,417 笔 5 层水墨计划（约 36 s，纯 CPU）
python route_a_large_landscape/extract_landscape_strokes.py

# 2) 运行路线 A 完整闭环（Layer-2 pi05_force_v1 移位蘸墨 + Layer-3a 5 点力标定 + Layer-3b 500 Hz 7,417 笔）
python route_a_large_landscape/run_route_a_shenshan_force_vla.py

# 3)（可选，需 Isaac Sim 5.1 Python 环境）渲染明亮暖白日光胡桃木书房四机位与实时力控 HUD 视频
/path/to/isaacsim/python.sh route_a_large_landscape/render_route_a_study_isaac.py --video-spp 10 --still-spp 64
```

### 4. 启动 $\pi_{0.5}$ HTTP 推理服务（视觉版 / 力控版）

环境需安装支持 `PI05Policy` 的 `lerobot` + PyTorch CUDA（如 `every-embodied` 中的 $\pi_{0.5}$ 环境）：

```bash
# 7-DoF 双目纯 RGB 版 π0.5 HTTP 服务（默认端口 18080）
python pi05_visual/pi05_policy_server.py \
  --checkpoint ../hf_bundle/pi05_ab_v2_full \
  --port 18080

# 或启动 14-D 力觉感知版 π0.5 HTTP 服务（默认端口 18081）
python force_vla/pi05_force_policy_server.py \
  --checkpoint ../hf_bundle/pi05_force_v1 \
  --port 18081
```

在 Python 中直接加载推理：

```python
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.factory import make_pre_post_processors

REPO_ID = "Datawhale/mindscape-bookmark-force-vla"
SUBFOLDER = "pi05_force_v1"  # 或 "pi05_ab_v2_full"

policy = PI05Policy.from_pretrained(REPO_ID, subfolder=SUBFOLDER).to("cuda").eval()
preprocess, postprocess = make_pre_post_processors(
    policy.config,
    pretrained_path=REPO_ID,
    preprocessor_overrides={"subfolder": SUBFOLDER},
    postprocessor_overrides={"subfolder": SUBFOLDER},
)
```

支持的 4 条标准语言技能提示词（与训练集完全一致）：

```text
align brush to bookmark start position
dip brush into black ink well
paint red sun on the bookmark
paint bamboo stalk on the bookmark
```

> **环境变量覆盖说明**：所有脚本均通过 `code/_paths.py` 自动定位 `./hf_bundle` 与 `./outputs`，如需自定义目录，直接设置 `FORCE_VLA_HF_DIR`、`FORCE_VLA_ASSETS_DIR`、`FORCE_VLA_CKPT_DIR` 或 `FORCE_VLA_OUT_DIR` 即可，无需修改任何 Python 源码。

---

## 五、真机双相机选型与 RealSense D435i 替代复现指南

![AIRBOT P7 + G2P 平行夹爪 + 顶视/腕部双相机 + 地瓜 RDK S600 真机工位硬件布局](assets/real-p7-hardware-setup.jpg)

很多合作团队手头配备的是两台 **Intel RealSense D435i**，而非展台原用的 **Orbbec Gemini 336L**。上图展示了标准工位中顶视支架相机、腕部前倾相机、RDK S600 计算盒、12 格调色盘与生宣夹板的空间相对布局，下方给出可直接落地的对齐参数：

1. **原 $\pi_{0.5}$ 策略不使用深度图**：`pi05_ab_v2_full` 与 `pi05_force_v1` 推理输入均为两路 **纯 RGB（`3×224×224`）**，不读取深度通道；纸面高度与倾角补偿由机械臂 3 点/5 点触碰标定及 500 Hz 导纳内环完成，因此**两台 D435i 可直接替代复现**。
2. **Gemini 336L 与 D435i 视角换算**：

| 相机型号 | 彩色 RGB 视场角 | 策略输入 `observation.images.top`（斜俯视工位）建议高度 | 纯正顶垂直俯拍建议高度 | 腕部相机建议装法 |
| :--- | :--- | :--- | :--- | :--- |
| **Orbbec Gemini 336L**（原展台） | `94° H × 68° V` | 距桌面约 `46–50 cm` | 距画板约 `48–55 cm` | 距 G2P 法兰上方约 `5–6 cm`，向下前倾约 `20°` 对准笔尖接触区 |
| **Intel RealSense D435i**（替代方案） | `69.4° H × 42.5° V` | 距桌面约 **`48–55 cm`** 斜俯视（`42.5° V` 与训练机位 `fovy ≈ 44°–46°` 高度接近，同时框全机械臂、书签、12 格调色盘、洗笔盆与海绵） | 距画板抬高至 **`60–75 cm`** 以覆盖约 `35×30 cm` 工作区 | 同上，取原生 `16:9` RGB（`640×360` 或 `1280×720`）送推理端缩放至 `224×224` |

---

## 六、相关资源与上下游链接

- **Datawhale Hugging Face 权重与 1080p 原片**：<https://huggingface.co/Datawhale/mindscape-bookmark-force-vla>
- **「心境书签」上游交互展台与 GitHub Pages 线上体验仓库**：<https://github.com/Ethan-Chen-plus/ddc2026-mindscape-bookmark>
- **在线体验纯静态水墨书签互动版**：<https://ethan-chen-plus.github.io/ddc2026-mindscape-bookmark/>
