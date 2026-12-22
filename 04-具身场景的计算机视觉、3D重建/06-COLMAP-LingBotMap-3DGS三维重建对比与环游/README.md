# COLMAP（稀疏 SfM / 稠密 MVS）、LingBot-Map 与 3DGS 同场景对比及环游演示

本目录收录《动手学具身智能》第 4.3.4 节配套的**同场景三维重建实测工程与 90 帧环游对比视频**。全部数据基于本项目原创的 Blender 工作台场景（无外部版权图片依赖，`10-具身智能其他仿真工具及仿真前沿/17-Photo2Blender-Real2Sim工作台重建/`），在 **NVIDIA RTX PRO 6000 Blackwell** 上统一完成：36 帧双层弧线扫描输入，外加 **90 帧平滑闭合环游轨迹**用于多视角与边界外推评估。

## 环游对比视频（四宫格 · 90 帧 · 24 FPS）

<video src="assets/flythrough_compare.mp4" controls width="100%"></video>

（若网页端未内嵌播放，可直接下载查看 [`assets/flythrough_compare.mp4`](assets/flythrough_compare.mp4)。）

## 三处代表性环游视角截图

| 右侧斜视（Frame 23/90 · `az +44.0°` · 3DGS `25.58 dB`） |
| :---: |
| ![右侧斜视四宫格对比](assets/quad_022.png) |

| 极低边界新视角（Frame 47/90 · `z 0.38 m` · 3DGS `23.13 dB`） |
| :---: |
| ![极低边界视角四宫格对比](assets/quad_046.png) |

| 左侧近景（Frame 68/90 · `az -44.0°` · 3DGS `35.14 dB`） |
| :---: |
| ![左侧近景四宫格对比](assets/quad_067.png) |

## 同场景定量汇总（`results/*.json`）

| 管线 | 耗时 | 产物规模 | 关键精度 / 质量指标 | 核心特点与边界 |
| :--- | ---: | ---: | :--- | :--- |
| **COLMAP 稀疏 SfM**（`pycolmap 4.2.1`） | `2.47 s` | `2,482` 角点 | `36/36` 注册 · 重投影 `0.70 px` · 对齐 `2.78 mm` | 仅提取纹理角点，几何极准但稀疏 |
| **COLMAP 位姿 + GPU ZNCC MVS**（Plane-Sweep） | `11.8 s` | `273.5 万` 稠密点 | `>=3` 视角几何一致融合（112 深度层） | 相比稀疏 SfM 稠密 **1,102×**；无纹理白墙/书顶自然留洞 |
| **LingBot-Map**（`lingbot-map-long.pt`） | `2.62 s` | `301.5 万` 点 | `13.8 FPS` · 相对旋转误差 `0.53°` · 对齐 `32.82 mm` | 凭神经先验补全无纹理白墙；强逆光窗框与反光细金属易缺 |
| **3DGS**（`gsplat 1.5.3`，4,500 步） | `20.5 s`（训练） | `13.97 万` 高斯 | 90 帧均值 **PSNR `31.33 dB` / SSIM `0.9502`**（最高 `39.84 dB` / 最低 `23.13 dB`） | 常规视角近乎真值，渲染千帧级；极低外推视角显露桌底拖影 |

## 目录结构

- `assets/flythrough_compare.mp4`：90 帧 H.264 四宫格环游对比视频（Blender 真值 / COLMAP+ZNCC MVS / LingBot-Map / 3DGS）。
- `assets/quad_{022,046,067}.png`：右侧斜视、极低边界新视角与左侧近景截图。
- `scripts/`：全部实验脚本（`render_orbit.py`、`render_flythrough_gt.py`、`run_colmap.py`、`run_mvs_dense.py`、`run_lingbot_map.py`、`run_3dgs.py`、`run_3dgs_flythrough.py`、`render_pointclouds.py`、`build_flythrough_and_multiview.py`）。
- `results/`：四份实测 JSON 指标文件。

## 说明

- 脚本中的绝对路径默认指向作者本地工作区；复现时将 `WORK` / `LB_ROOT` 改为你的本地目录即可。
- 大体量原始点云（`fused.ply` 约 40 MB）与 Blender 二进制场景（`.blend`）不直接入库，运行脚本即可重新生成。
