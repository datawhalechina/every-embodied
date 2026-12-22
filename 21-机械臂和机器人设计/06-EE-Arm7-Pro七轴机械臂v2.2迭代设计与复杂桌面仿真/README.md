# EE-Arm7 Pro 七轴协作机械臂参数化设计与闭环仿真

本目录归档《动手学具身智能：从基础原理到真机实战》第 3 章的七轴协作机械臂进阶参考工程 **`EE-Arm7 Pro`**（**`860 mm` 法兰臂展 / `975 mm` 指尖 TCP**、`J1/J3/J5/J7` 四轴连续无限旋转、非旋转 `link6` 腕部 `D405` 相机整流罩、`114 mm` 零悬空 `0–84 mm` 密封平行夹爪），包含 **Blender 5.3.1 Cycles** 棚拍建模、**工程核验脚本与定量图表**，以及基于宽松开源 `MIT` 资产的 **MuJoCo 4.0.1** 闭环物理验证。

> **定位说明**：本设计为面向具身智能教学与仿真的开源概念参考平台（不含成本/BOM 估算，成本权衡留作教材思考题）；若用于物理样机试制，须以 `engineering/` 中的干涉/质量/热告警为准并补做 3D FEA 与实机标定。

## 一、Blender 5.3.1 Cycles 渲染预览

![EE-Arm7 Pro 整机与复杂桌面工作台](./renders/ee_arm7_pro_hero.png)

| 腕部 `D405` 整流罩 + `Ø64 mm` 法兰 + `114 mm` 零悬空夹爪 | 双臂 `400 mm` 间距协同“扶瓶 + `J7` 旋盖” |
| :---: | :---: |
| ![腕部特写](./renders/ee_arm7_pro_wrist_closeup.png) | ![双臂协作](./renders/ee_arm7_pro_bimanual.png) |

## 二、核心工程核验（`engineering/`）

教材正文仅提炼设计一款七轴臂必须掌握的四项核心约束，完整脚本、供应商核实数据与定量图表归档如下：

| 工程维度 | 脚本 / 数据 | 核验图表 | 关键结论 |
| :--- | :--- | :--- | :--- |
| **内部剖面与质量** | `j2_j4_j7_cross_section.py` / `mass_budget_v24.json` | [j2_j4_j7_cross_section.png](./engineering/j2_j4_j7_cross_section.png) | `CSD-25-2UF` 叠装 `121.8 mm` 可装入 `128 mm` 肩宽（`SHF-25-2UH` 达 `148.4 mm` 超限）；`J4` 外径需由 `Ø86` 扩至 `Ø98–100 mm`；`CSD-2UF` 构型含夹爪相机实算 **`12.85 kg`**（对比 CAD 估值 `10.78 kg`），全 `SHF-2UH` 达 **`18.53 kg`** |
| **刚度、挠度与温升** | `analyze_stiffness_thermal_payload.py` / `stiffness_thermal_payload.json` | [payload_reach_thermal_curve.png](./engineering/payload_reach_thermal_curve.png) | 满展 `860 mm` 下 `3 kg` 静垂度 `2.91 mm`，**谐波扭转柔度占 `89–92%` 主导**；`J2` 在 `3 kg` 满展占 `SHF-25` L10 额定 `67 N·m` 的 `90.4%`；`J6` 须升档 **`SHF-17+`**；高 `Km` 定子 + 铝散热鳍片可将 `3 kg` 悬停稳态温度从 `93.8°C` 压至 `49.4°C` |
| **跨旋转关节光带宽** | `analyze_optical_bandwidth.py` / `bandwidth_architecture.json` | [optical_bandwidth_budget.png](./engineering/optical_bandwidth_budget.png) | `100BASE-FX` 无法直传 `D405` 原始流（`640×480@30` 达 `392.5 Mbps`）；推荐**单芯单模 FORJ + 无源 `1310/1550 nm` WDM 波分复用 `1000BASE-BX`** 物理隔离 `1 kHz` EtherCAT 控制与视频 |

## 三、MuJoCo 4.0.1 闭环物理验证（零 `gravcomp`、纯摩擦）

所有桌面操作任务均关闭重力补偿作弊（`gravcomp=0`），机械臂与物体间零焊死/附着，且静态/铰接道具优先复用宽松开源 `MIT` 资产：

| 任务 | 脚本 | 验证结果 |
| :--- | :--- | :--- |
| **单臂纯摩擦搬运标定块** | `hello_ee_arm7_pro_mujoco.py` | 抬升 **`0.1809 m`**、放置误差 **`1.80 mm`**、搬运最小法向力 `16.03 N`、`success = true` |
| **双臂扶瓶 + `J7` 螺旋拧盖并提离** | `hello_bimanual_twist_and_drawer.py` | 采用 **`DexAgent` (`MIT`)** 真实螺纹宽口瓶；左臂稳瓶（漂移 **`1.29 mm`**），右臂 `J7` 连续旋 **`1,002.9°`** 带动瓶盖旋升 **`+15.31 mm`** 并解锁提离 **`+67.5 mm`**，最小双臂净距 **`43.6 mm`**、`success = true` |
| **单臂拉中空抽屉** | `hello_bimanual_twist_and_drawer.py` | 采用 **`LIBERO` (`MIT`)** `wooden_cabinet`；垂直夹持金属横拉手拉出 **`89.1 mm`**、`front_face_collision_steps = 0`、`success = true` |

## 四、第三方开源资产与协议说明（`third_party/`）

- **`third_party/dexagent_bottle/`**：来自 `dexagent1/DexAgent`（`MIT License`，见目录内 `LICENSE`），提供参数化螺纹宽口瓶与独立旋盖网格。
- **`third_party/libero_wooden_cabinet/`** 与 **`third_party/libero_objects/`**：来自 `Lifelong-Robot-Learning/LIBERO`（`MIT License`，见目录内 `LICENSE`），提供 `wooden_cabinet` 与三件扫描碗碟（已将超大 4K 贴图缩放至 `1024 px` 并移除冗余副本）。
- **`third_party/robosuite_objects/`**：来自 `ARISE-Initiative/robosuite`（`MIT License`，见目录内 `LICENSE`），保留 `bottle` 等基础示例资产备用。

## 五、复现命令

```bash
# 1) 重新导出连杆网格与生成 3 张 Blender Cycles 棚拍渲染
blender --background --python-exit-code 1 --python design_ee_arm7_pro_blender.py

# 2) 重建 MJCF 并运行单臂抓放 + 双臂螺旋脱盖 + LIBERO 拉抽屉闭环
/data/Data14TB/envs/optpo-mujoco4-py311/bin/python build_ee_arm7_pro_mjcf.py
/data/Data14TB/envs/optpo-mujoco4-py311/bin/python hello_ee_arm7_pro_mujoco.py
/data/Data14TB/envs/optpo-mujoco4-py311/bin/python hello_bimanual_twist_and_drawer.py

# 3) 重新生成工程剖面、刚度温升与光带宽图表
/data/Data14TB/envs/adept-ava-cu128-py311/bin/python engineering/j2_j4_j7_cross_section.py
/data/Data14TB/envs/adept-ava-cu128-py311/bin/python engineering/analyze_stiffness_thermal_payload.py
/data/Data14TB/envs/adept-ava-cu128-py311/bin/python engineering/analyze_optical_bandwidth.py
```
