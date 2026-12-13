# `code/` — 完整可移植 Force-VLA & $\pi_{0.5}$ 复现源码

本目录已完成全量去硬编码路径重构（统一由 `_paths.py` 解析路径），配合 Datawhale Hugging Face 仓库即可开箱复现：

- **🤗 权重与 3D 资产包（`assets_3d/` 仅 `223 MB`）**：<https://huggingface.co/Datawhale/mindscape-bookmark-force-vla>

```bash
# 1. 安装基础依赖
pip install -r requirements.txt

# 2. 零下载直接验证 CPU 三层力控闭环（约 58 s，7/7 阶段全通）
CUDA_VISIBLE_DEVICES="" MUJOCO_GL=osmesa \
python force_vla/full_bookmark_orchestrator.py \
  --mode expert_force --dz-bm-mm 2.2 --dx-bm-mm 4.0 --dy-bm-mm -3.0

# 3. 拉取 3D 资产包（223 MB）与 π0.5 权重（按需选择）
huggingface-cli download Datawhale/mindscape-bookmark-force-vla \
  --include "assets_3d/*" "pi05_ab_v2_full/*" "pi05_force_v1/*" \
  --local-dir ../hf_bundle

# 4. 启动 π0.5 HTTP 推理服务（7-DoF 视觉版 / 14-D 力控版）
python pi05_visual/pi05_policy_server.py --checkpoint ../hf_bundle/pi05_ab_v2_full --port 18080
python force_vla/pi05_force_policy_server.py --checkpoint ../hf_bundle/pi05_force_v1 --port 18081

# 5. 运行路线 A《深山藏古寺》7,417 笔提取、物理仿真与 Isaac Sim 5.1 渲染
python route_a_large_landscape/extract_landscape_strokes.py
python route_a_large_landscape/run_route_a_shenshan_force_vla.py
```

详细原理、定量验收指标与 RealSense D435i 双相机替代参数请见上级 [`README.md`](../README.md)。
