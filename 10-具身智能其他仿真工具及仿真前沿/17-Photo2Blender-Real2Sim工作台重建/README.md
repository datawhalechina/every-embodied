# Photo-to-Blender Real-to-Sim 工作台重建示例

本目录收录《动手学具身智能》第 3.2.3 节配套的原创 **Real-to-Sim** 演示工程：从一张原创的 16:9 现代工作台参考照片出发，由 `GPT-6.3 Astra` 自主编写 **Blender 5.3.1** Python 脚本 `reconstruct_workbench_blender.py`，经过多轮视觉自检与光影润色，在不借助二维投影贴墙的前提下，重建出包含 **376 个三维对象、约 20.2 万个三角面、84 颗独立雕刻键帽、45 片独立多肉叶片、程序化橡木纹理与 `2400×1440` 图表 UI** 的可编辑 `.blend` 场景。

全部参考图、脚本与渲染结果均为本地原创生成，无外部版权图片依赖。

## 效果对比

| 参考照片（输入） | Blender 暖灰白模 |
| :---: | :---: |
| ![参考照片](ref_photo_workbench.png) | ![Blender 暖灰白模](renders/blender_clay.png) |

| Cycles AgX 材质与光影还原 | 高机位反视角三维校验 |
| :---: | :---: |
| ![Cycles AgX 渲染](renders/blender_cycles.png) | ![高机位反视角](renders/blender_overview.png) |

## 目录结构

- `ref_photo_workbench.png`：16:9 原创参考输入照片。
- `reconstruct_workbench_blender.py`：Blender `bpy` 场景重建、材质/光照配置与 Cycles 渲染脚本（内置 `dashboard.png` 生成逻辑）。
- `dashboard.png`：显示器屏幕使用的 `2400×1440` 程序化图表 UI 贴图。
- `workbench_real2sim.blend`（本地生成）：受仓库 `.gitignore` 规则（忽略 `*.blend`）限制未入库，运行上方脚本即可在本地生成完整可编辑的 Blender 5.3.1 源文件。
- `renders/`：`blender_clay.png`（暖灰白模）、`blender_cycles.png`（Cycles CPU 96-SPP 降噪 AgX 渲染）与 `blender_overview.png`（高机位反视角三维校验）。

## 复现方式

需要安装 **Blender 5.3+**（含系统 Python 的 Pillow 与 NumPy 用于生成屏幕贴图）：

```bash
blender --background --python reconstruct_workbench_blender.py
```

如需快速预览光照布局，可设置环境变量 `WB_PREVIEW=1`。
