# EE-Arm7 七轴协作机械臂设计与 MuJoCo 纯摩擦抓取

本目录收录《动手学具身智能》第 3 章（3.2.3 与 3.3 节）配套的完整原创工程：**用 Blender 5.3.1 `bpy` 程序化设计 S–R–S 七轴协作机械臂 `EE-Arm7`（含双导轨平行夹爪与 Datawhale `#246CB4` 配色），再导入 MuJoCo 4.0.1 仅靠指尖硅胶垫库仑摩擦力跑通抓取—搬运—放置闭环**（全程零运动学附着 `attach`、零焊接 `weld`、零位姿钉死 `pin`）。

## 效果预览

![EE-Arm7 整机 Cycles 渲染](renders/ee_arm7_hero.png)

![EE-Arm7 双导轨平行夹爪特写](renders/ee_arm7_gripper_closeup.png)

## 目录结构

- `design_ee_arm7_blender.py`：Blender `bpy` / `bmesh` 参数化建模脚本，生成 10 个运动连杆、分材质 `.obj` 网格、`.blend` 源工程并自动执行四面体有向体积积分惯量审计（验证对称正定与主惯量三角不等式 $I_1 + I_2 > I_3$）。
- `meshes/*.obj`、`ee_arm7_inertia.json`：已导出的分材质网格与惯量审计数据（`.blend` 源工程受仓库 `.gitignore` 规则限制未入库，运行 `design_ee_arm7_blender.py` 即可在本地重新生成 `ee_arm7.blend`）。
- `build_ee_arm7_mjcf.py`、`ee_arm7.xml`：生成并保存 MuJoCo MJCF 模型（`nq=16, nv=15, nu=9`，椭圆摩擦锥 `cone="elliptic"`、`condim="4"`）。
- `hello_ee_arm7_mujoco.py`：七轴零空间逆运动学、五次多项式平滑轨迹与纯摩擦抓取闭环脚本。
- `renders/`：Blender 渲染图、6 帧 MuJoCo 关键帧（`pick_1_pre.png` ~ `pick_6_retreat.png`）与实测遥测 `ee_arm7_telemetry.json`。

## 实测遥测摘要（`renders/ee_arm7_telemetry.json`）

- MuJoCo 版本：`4.0.1`（`nq=16`、`nv=15`、`kinematic_attach=false`）
- 闭爪与搬运法向力：左指最大 `5.18 N` / 右指最大 `5.17 N`，抬升全程最小法向力 `4.87 N`
- 最大抬升高度：`0.1755 m`
- 放置水平误差：`1.82 mm`（`success=true`，搬运采样 `154` 帧）

## 快速复现

1. **运行 MuJoCo 纯摩擦抓取闭环**（需要 Python 3.10+）：

```bash
pip install mujoco numpy scipy pillow
python build_ee_arm7_mjcf.py
MUJOCO_GL=egl python hello_ee_arm7_mujoco.py
```

无 GPU 的服务器可改用 `MUJOCO_GL=osmesa`。

2. **从头重生成机械臂网格与惯量审计**（可选，需要 Blender 5.3.1）：

```bash
blender --background --python design_ee_arm7_blender.py
```
