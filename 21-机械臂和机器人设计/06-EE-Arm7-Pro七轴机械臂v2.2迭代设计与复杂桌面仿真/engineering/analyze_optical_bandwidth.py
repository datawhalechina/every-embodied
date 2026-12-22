#!/usr/bin/env python3
"""Quantitative optical rotary joint (FORJ) video & real-time control bandwidth analysis.

Outputs (inside the same `engineering/` directory):
  - bandwidth_architecture.json
  - optical_bandwidth_budget.png

Calculates EXACT wire-level bitrates (including Ethernet/IP/UDP/RTP framing, Preamble/SFD/IFG,
and EtherCAT datagram overhead) across D405 resolutions, compares compression codecs (RVL lossless
depth + low-latency H.265 RGB), and evaluates 3 rotary optical link architectures:
  (A) Single 100BASE-FX FORJ carrying uncompressed video + EtherCAT (severe bottleneck failure)
  (B) Single 100BASE-FX FORJ + wrist-side compression (H.265 + RVL)
  (C) Dedicated 1000BASE-LX/SX (or WDM BiDi 1000BASE-BX / dual-channel FORJ)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


OUT_DIR = Path(__file__).resolve().parent
DATAWHALE_BLUE = "#246CB4"
BG_COLOR = "#F8FAFC"
PANEL_BG = "#FFFFFF"
GRID_COLOR = "#E2E8F0"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"
OK_GREEN = "#15803D"
WARN_AMBER = "#B45309"
ERR_RED = "#B91C1C"


def setup_cjk_font() -> str:
    import matplotlib.font_manager as fm

    candidates = [
        "Noto Sans CJK SC",
        "Microsoft YaHei",
        "Source Han Sans SC",
        "Droid Sans Fallback",
        "WenQuanYi Zen Hei",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = next((c for c in candidates if c in available), "DejaVu Sans")
    plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["text.parse_math"] = False
    return chosen


# ---------------------------------------------------------------------------
# 1. Exact Protocol Framing Overhead Constants
# ---------------------------------------------------------------------------
ETH_L1_OVERHEAD_BYTES = 8 + 14 + 4 + 12  # Preamble/SFD (8) + Eth hdr (14) + FCS (4) + IFG (12) = 38 B
VLAN_TAG_BYTES = 4                        # 802.1Q optional tag
IPV4_HDR_BYTES = 20
UDP_HDR_BYTES = 8
RTP_CHUNK_HDR_BYTES = 16                  # 12 B RTP + 4 B frame/fragment header
MTU_BYTES = 1500
UDP_MAX_PAYLOAD = MTU_BYTES - IPV4_HDR_BYTES - UDP_HDR_BYTES - RTP_CHUNK_HDR_BYTES  # 1456 B
UDP_WIRE_BYTES = MTU_BYTES + ETH_L1_OVERHEAD_BYTES                                   # 1538 B
UDP_OVERHEAD_FACTOR = UDP_WIRE_BYTES / UDP_MAX_PAYLOAD                               # 1.05631868x (+5.63%)

# USB 3.1 Gen 1 raw signaling context (8b/10b line coding)
USB3_GEN1_LINE_MBPS = 5000.0
USB3_GEN1_EFFECTIVE_PAYLOAD_MBPS = 3600.0  # typical practical ceiling for UVC cameras

# EtherCAT 7-axis 1 kHz process data frame breakdown (bytes on wire, single direction)
ECAT_7AXIS_PDO_PER_AXIS = 20  # Control/Status + pos/vel/tau + dual-enc + link-side torque + temp
ECAT_7AXIS_PAYLOAD_BYTES = 7 * ECAT_7AXIS_PDO_PER_AXIS  # 140 B
ECAT_HDR_BYTES = 2            # EtherCAT frame header
ECAT_DATAGRAM_HDR_BYTES = 10  # cmd/idx/addr/len/irq
ECAT_WKC_BYTES = 2            # working counter
ECAT_FRAME_WIRE_BYTES = (
    8 + 14 + ECAT_HDR_BYTES + ECAT_DATAGRAM_HDR_BYTES + ECAT_7AXIS_PAYLOAD_BYTES + ECAT_WKC_BYTES + 4 + 12
)  # 192 B per 1 kHz cycle
ECAT_1KHZ_MBPS = (ECAT_FRAME_WIRE_BYTES * 8 * 1000) / 1e6  # 1.536 Mbps per direction

# Optional auxiliary 1 kHz UDP telemetry (wrist IMU + link torque raw stream + gripper state)
AUX_TELEM_PAYLOAD_BYTES = 128
AUX_TELEM_WIRE_BYTES = AUX_TELEM_PAYLOAD_BYTES + IPV4_HDR_BYTES + UDP_HDR_BYTES + ETH_L1_OVERHEAD_BYTES  # 194 B
AUX_TELEM_1KHZ_MBPS = (AUX_TELEM_WIRE_BYTES * 8 * 1000) / 1e6  # 1.552 Mbps

CONTROL_TOTAL_MBPS = ECAT_1KHZ_MBPS + AUX_TELEM_1KHZ_MBPS  # 3.088 Mbps

# Physical Ethernet link nominal line rates (full-duplex per direction)
CAP_100BASE_FX_MBPS = 100.0
CAP_1000BASE_LX_SX_MBPS = 1000.0


def raw_stream_mbps(w: int, h: int, bpp: int, fps: int) -> float:
    return (w * h * bpp * fps) / 1e6


def with_udp_eth_overhead(payload_mbps: float) -> float:
    return payload_mbps * UDP_OVERHEAD_FACTOR


def build_streams():
    # Exact uncompressed D405 streams
    streams = {
        "d405_640x480_30_raw": {
            "label": "D405 640×480 @ 30 FPS (原始 Z16+RGB24)",
            "width": 640, "height": 480, "fps": 30,
            "depth_z16_raw_mbps": round(raw_stream_mbps(640, 480, 16, 30), 3),
            "rgb24_raw_mbps": round(raw_stream_mbps(640, 480, 24, 30), 3),
        },
        "d405_1280x720_30_raw": {
            "label": "D405 1280×720 @ 30 FPS (原始 Z16+RGB24)",
            "width": 1280, "height": 720, "fps": 30,
            "depth_z16_raw_mbps": round(raw_stream_mbps(1280, 720, 16, 30), 3),
            "rgb24_raw_mbps": round(raw_stream_mbps(1280, 720, 24, 30), 3),
        },
        "d405_640x480_90_raw": {
            "label": "D405 640×480 @ 90 FPS (原始 Z16+RGB24)",
            "width": 640, "height": 480, "fps": 90,
            "depth_z16_raw_mbps": round(raw_stream_mbps(640, 480, 16, 90), 3),
            "rgb24_raw_mbps": round(raw_stream_mbps(640, 480, 24, 90), 3),
        },
        "d405_1280x720_30_yuy2": {
            "label": "D405 1280×720 @ 30 FPS (Z16+YUY2 16bpp)",
            "width": 1280, "height": 720, "fps": 30,
            "depth_z16_raw_mbps": round(raw_stream_mbps(1280, 720, 16, 30), 3),
            "rgb24_raw_mbps": round(raw_stream_mbps(1280, 720, 16, 30), 3),  # YUY2 = 16 bpp
        },
    }
    for k, s in streams.items():
        tot_raw = s["depth_z16_raw_mbps"] + s["rgb24_raw_mbps"]
        s["total_raw_mbps"] = round(tot_raw, 3)
        s["depth_wire_mbps"] = round(with_udp_eth_overhead(s["depth_z16_raw_mbps"]), 3)
        s["rgb_wire_mbps"] = round(with_udp_eth_overhead(s["rgb24_raw_mbps"]), 3)
        s["total_wire_mbps"] = round(with_udp_eth_overhead(tot_raw), 3)
        s["total_with_ctrl_wire_mbps"] = round(s["total_wire_mbps"] + CONTROL_TOTAL_MBPS, 3)

    # Wrist-side compressed streams (RVL lossless intra-frame for Z16, conservative 3.0x ratio;
    # typical literature Wilson 2017 reports 3–4x; H.265 low-latency high-quality RGB)
    rvl_ratio_conservative = 3.0
    rvl_ratio_typical = 3.5

    compressed = {
        "640x480_30_rvl3x_h265": {
            "label": "640×480 @ 30 (RVL 3× + H.265 4 Mbps)",
            "rvl_ratio": rvl_ratio_conservative,
            "depth_payload_mbps": round(streams["d405_640x480_30_raw"]["depth_z16_raw_mbps"] / rvl_ratio_conservative, 3),
            "rgb_payload_mbps": 4.0,
            "encode_latency_ms": "10–20",
        },
        "640x480_30_rvl35x_h265": {
            "label": "640×480 @ 30 (RVL 3.5× + H.265 4 Mbps)",
            "rvl_ratio": rvl_ratio_typical,
            "depth_payload_mbps": round(streams["d405_640x480_30_raw"]["depth_z16_raw_mbps"] / rvl_ratio_typical, 3),
            "rgb_payload_mbps": 4.0,
            "encode_latency_ms": "10–20",
        },
        "1280x720_30_rvl3x_h265": {
            "label": "1280×720 @ 30 (RVL 3× + H.265 10 Mbps)",
            "rvl_ratio": rvl_ratio_conservative,
            "depth_payload_mbps": round(streams["d405_1280x720_30_raw"]["depth_z16_raw_mbps"] / rvl_ratio_conservative, 3),
            "rgb_payload_mbps": 10.0,
            "encode_latency_ms": "15–30",
        },
        "1280x720_30_rvl_h265_full": {
            "label": "1280×720 @ 30 (H.265 10 + Z16无损PNG/zstd≈2.5×)",
            "rvl_ratio": 2.5,
            "depth_payload_mbps": round(streams["d405_1280x720_30_raw"]["depth_z16_raw_mbps"] / 2.5, 3),
            "rgb_payload_mbps": 10.0,
            "encode_latency_ms": "20–35",
        },
    }
    for k, c in compressed.items():
        tot_p = c["depth_payload_mbps"] + c["rgb_payload_mbps"]
        c["total_payload_mbps"] = round(tot_p, 3)
        c["depth_wire_mbps"] = round(with_udp_eth_overhead(c["depth_payload_mbps"]), 3)
        c["rgb_wire_mbps"] = round(with_udp_eth_overhead(c["rgb_payload_mbps"]), 3)
        c["total_wire_mbps"] = round(with_udp_eth_overhead(tot_p), 3)
        c["total_with_ctrl_wire_mbps"] = round(c["total_wire_mbps"] + CONTROL_TOTAL_MBPS, 3)

    return streams, compressed


def build_architectures(streams, compressed):
    """Compare Arch A, Arch B, Arch C quantitatively with honest margins & cost deltas."""
    # Serialization jitter of a 1518 B video frame sharing an EtherCAT link (no TSN 802.1Qbu)
    hol_jitter_100m_us = round((1538 * 8) / 100.0, 1)   # 123.0 us
    hol_jitter_1000m_us = round((1538 * 8) / 1000.0, 1) # 12.3 us

    s_640 = streams["d405_640x480_30_raw"]
    s_720 = streams["d405_1280x720_30_raw"]
    s_720_yuy2 = streams["d405_1280x720_30_yuy2"]
    c_640 = compressed["640x480_30_rvl3x_h265"]
    c_720 = compressed["1280x720_30_rvl3x_h265"]

    return [
        {
            "id": "A_100BASE_FX_raw",
            "name": "方案 A：单路 100BASE-FX（无压缩直传）",
            "link_capacity_mbps": CAP_100BASE_FX_MBPS,
            "modes": {
                "640x480_30": {
                    "depth_mbps": s_640["depth_wire_mbps"],
                    "rgb_mbps": s_640["rgb_wire_mbps"],
                    "ctrl_mbps": round(CONTROL_TOTAL_MBPS, 3),
                    "total_mbps": s_640["total_with_ctrl_wire_mbps"],
                    "utilization_pct": round(100.0 * s_640["total_with_ctrl_wire_mbps"] / CAP_100BASE_FX_MBPS, 1),
                    "margin_pct": round(100.0 * (1.0 - s_640["total_with_ctrl_wire_mbps"] / CAP_100BASE_FX_MBPS), 1),
                    "feasible": False,
                },
                "1280x720_30": {
                    "depth_mbps": s_720["depth_wire_mbps"],
                    "rgb_mbps": s_720["rgb_wire_mbps"],
                    "ctrl_mbps": round(CONTROL_TOTAL_MBPS, 3),
                    "total_mbps": s_720["total_with_ctrl_wire_mbps"],
                    "utilization_pct": round(100.0 * s_720["total_with_ctrl_wire_mbps"] / CAP_100BASE_FX_MBPS, 1),
                    "margin_pct": round(100.0 * (1.0 - s_720["total_with_ctrl_wire_mbps"] / CAP_100BASE_FX_MBPS), 1),
                    "feasible": False,
                },
            },
            "hol_jitter_us": hol_jitter_100m_us,
            "extra_bom_usd_est": "基准（$0 增量；单模 FO285×3 ≈ $6k–15k 总成）",
            "verdict": "完全不可行：640×480 溢出 3.92×，1280×720 溢出 11.71×，且队头阻塞抖动达 123 µs",
        },
        {
            "id": "B_100BASE_FX_compressed",
            "name": "方案 B：单路 100BASE-FX + 腕部压缩 (H.265 + RVL)",
            "link_capacity_mbps": CAP_100BASE_FX_MBPS,
            "modes": {
                "640x480_30": {
                    "depth_mbps": c_640["depth_wire_mbps"],
                    "rgb_mbps": c_640["rgb_wire_mbps"],
                    "ctrl_mbps": round(CONTROL_TOTAL_MBPS, 3),
                    "total_mbps": c_640["total_with_ctrl_wire_mbps"],
                    "utilization_pct": round(100.0 * c_640["total_with_ctrl_wire_mbps"] / CAP_100BASE_FX_MBPS, 1),
                    "margin_pct": round(100.0 * (1.0 - c_640["total_with_ctrl_wire_mbps"] / CAP_100BASE_FX_MBPS), 1),
                    "feasible": True,
                },
                "1280x720_30": {
                    "depth_mbps": c_720["depth_wire_mbps"],
                    "rgb_mbps": c_720["rgb_wire_mbps"],
                    "ctrl_mbps": round(CONTROL_TOTAL_MBPS, 3),
                    "total_mbps": c_720["total_with_ctrl_wire_mbps"],
                    "utilization_pct": round(100.0 * c_720["total_with_ctrl_wire_mbps"] / CAP_100BASE_FX_MBPS, 1),
                    "margin_pct": round(100.0 * (1.0 - c_720["total_with_ctrl_wire_mbps"] / CAP_100BASE_FX_MBPS), 1),
                    "feasible": False,
                },
            },
            "hol_jitter_us": hol_jitter_100m_us,
            "extra_bom_usd_est": "+$80–$180（腕部编码 SoM 约 40–60 g / 3–5 W 发热）",
            "verdict": "仅 640×480 可行（占用 59.2% / 余量 40.8%）；1280×720 仍超限 68.8%，且需 TSN 抢占隔离",
        },
        {
            "id": "C_1000BASE_dedicated",
            "name": "方案 C：专用千兆光路 (1000BASE-BX WDM / 双通道 FORJ)",
            "link_capacity_mbps": CAP_1000BASE_LX_SX_MBPS,
            "modes": {
                "640x480_30_raw": {
                    "depth_mbps": s_640["depth_wire_mbps"],
                    "rgb_mbps": s_640["rgb_wire_mbps"],
                    "ctrl_mbps": 0.0,  # isolated EtherCAT channel or separate wavelength
                    "total_mbps": s_640["total_wire_mbps"],
                    "utilization_pct": round(100.0 * s_640["total_wire_mbps"] / CAP_1000BASE_LX_SX_MBPS, 1),
                    "margin_pct": round(100.0 * (1.0 - s_640["total_wire_mbps"] / CAP_1000BASE_LX_SX_MBPS), 1),
                    "feasible": True,
                },
                "1280x720_30_rvl3x_h265": {
                    "depth_mbps": c_720["depth_wire_mbps"],
                    "rgb_mbps": c_720["rgb_wire_mbps"],
                    "ctrl_mbps": 0.0,
                    "total_mbps": c_720["total_wire_mbps"],
                    "utilization_pct": round(100.0 * c_720["total_wire_mbps"] / CAP_1000BASE_LX_SX_MBPS, 1),
                    "margin_pct": round(100.0 * (1.0 - c_720["total_wire_mbps"] / CAP_1000BASE_LX_SX_MBPS), 1),
                    "feasible": True,
                },
                "1280x720_30_yuy2_raw": {
                    "depth_mbps": s_720_yuy2["depth_wire_mbps"],
                    "rgb_mbps": s_720_yuy2["rgb_wire_mbps"],
                    "ctrl_mbps": 0.0,
                    "total_mbps": s_720_yuy2["total_wire_mbps"],
                    "utilization_pct": round(100.0 * s_720_yuy2["total_wire_mbps"] / CAP_1000BASE_LX_SX_MBPS, 1),
                    "margin_pct": round(100.0 * (1.0 - s_720_yuy2["total_wire_mbps"] / CAP_1000BASE_LX_SX_MBPS), 1),
                    "feasible": True,
                },
                "1280x720_30_rgb24_raw": {
                    "depth_mbps": s_720["depth_wire_mbps"],
                    "rgb_mbps": s_720["rgb_wire_mbps"],
                    "ctrl_mbps": 0.0,
                    "total_mbps": s_720["total_wire_mbps"],
                    "utilization_pct": round(100.0 * s_720["total_wire_mbps"] / CAP_1000BASE_LX_SX_MBPS, 1),
                    "margin_pct": round(100.0 * (1.0 - s_720["total_wire_mbps"] / CAP_1000BASE_LX_SX_MBPS), 1),
                    "feasible": False,
                },
            },
            "hol_jitter_us": 0.0,  # physically/wavelength isolated from EtherCAT!
            "hol_jitter_if_shared_us": hol_jitter_1000m_us,
            "extra_bom_usd_est": (
                "WDM 单芯 BiDi SFP (1000BASE-BX, 1310/1550 nm): +$150–$350/轴；"
                "或双通道 FORJ (如 Princetel MJ2): +$1,500–$3,000/轴且 Ø20×65 mm 难装入 J5"
            ),
            "verdict": (
                "强烈推荐：单芯 SM FO285 + WDM 复用（100BASE-FX 控线 + 1000BASE-BX 视频隔离），"
                "640×480 原始仅占 38.9%、1280×720 RVL+H.265 仅占 16.6%；注意 1280×720 RGB24 原始 (1,168.2 Mbps) 仍超 1 Gbps！"
            ),
        },
    ]


# ---------------------------------------------------------------------------
# 2. Publication-Quality Stacked Bar Chart
# ---------------------------------------------------------------------------
def make_figure(streams, compressed, archs, out_path: Path):
    fig = plt.figure(figsize=(16.8, 8.2), facecolor=BG_COLOR, dpi=220)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.22,
                          left=0.06, right=0.975, top=0.82, bottom=0.265)

    fig.suptitle(
        "EE-Arm7 Pro 跨旋转关节光纤链路 (FORJ) 视频与 1 kHz EtherCAT 带宽定量核验",
        fontsize=14.2, fontweight="bold", color=TEXT_DARK, y=0.945
    )
    fig.text(
        0.5, 0.90,
        f"含 L1/L2 + IPv4/UDP/RTP 精确封装开销 (×{UDP_OVERHEAD_FACTOR:.4f}, +{(UDP_OVERHEAD_FACTOR-1)*100:.2f}%)  ·  "
        f"1 kHz EtherCAT 7 轴 + 遥测控制负载 = {CONTROL_TOTAL_MBPS:.2f} Mbps",
        ha="center", fontsize=8.8, color=TEXT_MUTED
    )

    c_depth = DATAWHALE_BLUE
    c_rgb = "#0EA5E9"
    c_ctrl = "#F59E0B"

    # ---- Panel 1: 100BASE-FX vs Uncompressed & Compressed (Log-free clipped clearly OR dual scale) ----
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(PANEL_BG)
    ax1.grid(axis="y", linestyle=":", linewidth=0.7, color=GRID_COLOR, zorder=0)

    s640 = streams["d405_640x480_30_raw"]
    s720 = streams["d405_1280x720_30_raw"]
    c640 = compressed["640x480_30_rvl3x_h265"]
    c720 = compressed["1280x720_30_rvl3x_h265"]

    labels_1 = [
        "方案 A\n640×480\n无压缩",
        "方案 A\n1280×720\n无压缩",
        "方案 B\n640×480\nRVL+H.265",
        "方案 B\n1280×720\nRVL+H.265",
    ]
    d1 = np.array([s640["depth_wire_mbps"], s720["depth_wire_mbps"], c640["depth_wire_mbps"], c720["depth_wire_mbps"]])
    r1 = np.array([s640["rgb_wire_mbps"], s720["rgb_wire_mbps"], c640["rgb_wire_mbps"], c720["rgb_wire_mbps"]])
    ct1 = np.array([CONTROL_TOTAL_MBPS] * 4)
    tot1 = d1 + r1 + ct1

    x1 = np.arange(len(labels_1))
    bw = 0.56
    ax1.bar(x1, ct1, width=bw, color=c_ctrl, edgecolor="#334155", lw=0.6, label="1 kHz EtherCAT + 遥测", zorder=3)
    ax1.bar(x1, d1, width=bw, bottom=ct1, color=c_depth, edgecolor="#334155", lw=0.6, label="深度流 (Z16 / RVL)", zorder=3)
    ax1.bar(x1, r1, width=bw, bottom=ct1 + d1, color=c_rgb, edgecolor="#334155", lw=0.6, label="彩色流 (RGB / YUY2 / H.265)", zorder=3)

    ax1.axhline(100.0, color=ERR_RED, linestyle="--", linewidth=1.6, zorder=4, label="100BASE-FX 物理上限 (100 Mbps)")
    ax1.axhspan(80.0, 100.0, color="#FEE2E2", alpha=0.45, zorder=1)
    ax1.text(2.0, 109.0, "100 Mbps 上限", ha="center", va="bottom", fontsize=7.5, color=ERR_RED, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor="#FCA5A5", lw=0.6, alpha=0.95), zorder=6)

    ax1.set_yscale("log")
    ax1.set_ylim(10, 2800)
    ax1.set_yticks([10, 30, 100, 300, 1000, 2000])
    ax1.set_yticklabels(["10", "30", "100", "300", "1000", "2000"])

    statuses_1 = ["溢出 3.92×", "溢出 11.71×", "通过 (余量 40.8%)", "溢出 1.69×"]
    st_cols_1 = [ERR_RED, ERR_RED, OK_GREEN, ERR_RED]
    for xi, tv, st, sc in zip(x1, tot1, statuses_1, st_cols_1):
        ax1.text(xi, tv * 1.09, f"{tv:.1f} Mbps\n{st}",
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=sc)

    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels_1, fontsize=8.0, color=TEXT_DARK)
    ax1.set_ylabel("链路总比特率 (Mbps，对数坐标)", fontsize=9.0, color=TEXT_DARK)
    ax1.set_title("方案 A / B：单路 100BASE-FX 瓶颈对比", fontsize=10.8, fontweight="bold", color=TEXT_DARK, pad=10)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax1.spines[sp].set_color("#94A3B8")

    # ---- Panel 2: Dedicated 1000BASE-LX/SX / WDM BiDi (Linear Scale!) ----
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(PANEL_BG)
    ax2.grid(axis="y", linestyle=":", linewidth=0.7, color=GRID_COLOR, zorder=0)

    s720_yuy2 = streams["d405_1280x720_30_yuy2"]
    labels_2 = [
        "1280×720\nRVL+H.265\n(压缩推荐)",
        "640×480\nZ16+RGB24\n(原始无损)",
        "1280×720\nZ16+YUY2\n(16bpp 原始)",
        "1280×720\nZ16+RGB24\n(24bpp 原始)",
    ]
    d2 = np.array([c720["depth_wire_mbps"], s640["depth_wire_mbps"], s720_yuy2["depth_wire_mbps"], s720["depth_wire_mbps"]])
    r2 = np.array([c720["rgb_wire_mbps"], s640["rgb_wire_mbps"], s720_yuy2["rgb_wire_mbps"], s720["rgb_wire_mbps"]])
    tot2 = d2 + r2

    x2 = np.arange(len(labels_2))
    ax2.bar(x2, d2, width=bw, color=c_depth, edgecolor="#334155", lw=0.6, zorder=3)
    ax2.bar(x2, r2, width=bw, bottom=d2, color=c_rgb, edgecolor="#334155", lw=0.6, zorder=3)

    ax2.axhline(1000.0, color=ERR_RED, linestyle="--", linewidth=1.6, zorder=4, label="1000BASE-LX/SX 物理上限 (1000 Mbps)")
    ax2.axhline(800.0, color=WARN_AMBER, linestyle=":", linewidth=1.1, zorder=4, label="工程推荐安全线 (80% 占用)")
    ax2.text(0.45, 1022.0, "1000 Mbps 物理上限", ha="center", va="bottom", fontsize=7.5, color=ERR_RED, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor="#FCA5A5", lw=0.6, alpha=0.95), zorder=6)
    ax2.text(0.45, 818.0, "80% 安全线 (800 Mbps)", ha="center", va="bottom", fontsize=7.2, color=WARN_AMBER, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.90), zorder=6)

    statuses_2 = [
        "16.6% (余量 83.4%)",
        "38.9% (余量 61.1%)",
        "93.5% (余量紧)",
        "溢出 16.8%!",
    ]
    st_cols_2 = [OK_GREEN, OK_GREEN, WARN_AMBER, ERR_RED]
    for xi, tv, st, sc in zip(x2, tot2, statuses_2, st_cols_2):
        if xi == 2:
            # Place callout cleanly above the 1000 Mbps dashed line with a short leader arrow!
            ax2.annotate(
                f"{tv:.1f} Mbps\n{st}",
                xy=(xi, tv), xytext=(xi, 1055.0),
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=sc,
                arrowprops=dict(arrowstyle="->", color=sc, lw=0.9, shrinkA=1, shrinkB=2),
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="#FCD34D", lw=0.6, alpha=0.96),
                zorder=7
            )
        else:
            ax2.text(xi, tv + 24.0, f"{tv:.1f} Mbps\n{st}",
                     ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=sc, zorder=7)

    ax2.set_ylim(0, 1400)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_2, fontsize=8.0, color=TEXT_DARK)
    ax2.set_ylabel("独立视频光路比特率 (Mbps，线性坐标)", fontsize=9.0, color=TEXT_DARK)
    ax2.set_title("方案 C：专用千兆光路 (WDM / 双通道 FORJ，EtherCAT 物理隔离)", fontsize=10.8, fontweight="bold", color=TEXT_DARK, pad=10)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax2.spines[sp].set_color("#94A3B8")

    # Shared legend & concise engineering decision strip at bottom
    handles, lgd_labels = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(
        handles + h2, lgd_labels + l2,
        loc="lower center", ncol=6, fontsize=7.8,
        frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
        bbox_to_anchor=(0.5, 0.125)
    )

    summary_box = (
        "关键工程结论：① 100BASE-FX 与视频共线时，单帧 1538 B 队头阻塞抖动达 123.0 µs，破坏 EtherCAT DC (<1 µs) 同步；"
        "② 即使升级至专用 1000BASE-LX/SX，D405 的 1280×720 原始 Z16+RGB24 含封装后仍达 1,168.2 Mbps，无法直接塞入 1 Gbps 链路；"
        "③ 推荐方案：J1/J3/J5 采用单芯 SM FORJ (如 Moog FO285 Ø9.4×26 mm) + 无源 WDM 波分复用（1310/1550 nm 隔离 100M EtherCAT 与 1000BASE-BX 视频），"
        "增量成本约 +$150–$350/轴，避免昂贵且体积庞大的双通道 FORJ (如 Princetel MJ2 Ø20×65 mm)。"
    )
    fig.text(
        0.5, 0.042, summary_box,
        ha="center", va="center", fontsize=7.8, color=TEXT_DARK, wrap=True,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#EFF6FF", edgecolor=DATAWHALE_BLUE, lw=0.9)
    )

    fig.savefig(out_path, dpi=220, facecolor=BG_COLOR)
    plt.close(fig)


def main():
    font_name = setup_cjk_font()
    streams, compressed = build_streams()
    archs = build_architectures(streams, compressed)

    report = {
        "schema_version": "ee_arm7_pro_optical_bandwidth_v1",
        "font_used": font_name,
        "framing_constants": {
            "eth_l1_overhead_bytes": ETH_L1_OVERHEAD_BYTES,
            "ipv4_bytes": IPV4_HDR_BYTES,
            "udp_bytes": UDP_HDR_BYTES,
            "rtp_chunk_bytes": RTP_CHUNK_HDR_BYTES,
            "mtu_bytes": MTU_BYTES,
            "udp_max_payload_bytes": UDP_MAX_PAYLOAD,
            "udp_wire_bytes": UDP_WIRE_BYTES,
            "udp_overhead_factor": round(UDP_OVERHEAD_FACTOR, 6),
            "udp_overhead_pct": round((UDP_OVERHEAD_FACTOR - 1.0) * 100.0, 3),
            "usb3_gen1_line_mbps": USB3_GEN1_LINE_MBPS,
            "usb3_gen1_effective_payload_mbps": USB3_GEN1_EFFECTIVE_PAYLOAD_MBPS,
        },
        "control_1khz_budget": {
            "ecat_7axis_pdo_per_axis_bytes": ECAT_7AXIS_PDO_PER_AXIS,
            "ecat_frame_wire_bytes": ECAT_FRAME_WIRE_BYTES,
            "ecat_1khz_mbps_per_dir": round(ECAT_1KHZ_MBPS, 3),
            "aux_telemetry_wire_bytes": AUX_TELEM_WIRE_BYTES,
            "aux_telemetry_1khz_mbps": round(AUX_TELEM_1KHZ_MBPS, 3),
            "total_control_mbps": round(CONTROL_TOTAL_MBPS, 3),
        },
        "uncompressed_streams": streams,
        "compressed_streams": compressed,
        "architectures": archs,
        "key_findings": [
            f"Raw D405 640x480@30 (Z16+RGB24) = {streams['d405_640x480_30_raw']['total_raw_mbps']:.3f} Mbps payload / {streams['d405_640x480_30_raw']['total_wire_mbps']:.3f} Mbps wire.",
            f"Raw D405 1280x720@30 (Z16+RGB24) = {streams['d405_1280x720_30_raw']['total_raw_mbps']:.3f} Mbps payload / {streams['d405_1280x720_30_raw']['total_wire_mbps']:.3f} Mbps wire (EXCEEDS even 1000BASE-LX/SX by 168.2 Mbps!).",
            f"100BASE-FX + RVL(3x) + H.265(4 Mbps) at 640x480@30 + 1 kHz EtherCAT = {compressed['640x480_30_rvl3x_h265']['total_with_ctrl_wire_mbps']:.3f} Mbps (59.2% util), still fails at 1280x720@30 ({compressed['1280x720_30_rvl3x_h265']['total_with_ctrl_wire_mbps']:.3f} Mbps).",
            "WDM passive BiDi over a single-channel SM FORJ (e.g., Moog FO285 Ø9.4×26 mm) isolates 100M EtherCAT from 1000BASE-BX video at +$150–$350/axis without dual-channel FORJ bulk.",
        ],
    }

    json_path = OUT_DIR / "bandwidth_architecture.json"
    png_path = OUT_DIR / "optical_bandwidth_budget.png"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    make_figure(streams, compressed, archs, png_path)

    print(f"[OK] Wrote {json_path}")
    print(f"[OK] Wrote {png_path} (font={font_name})")
    for k, s in streams.items():
        print(f"  RAW {k:24s}: payload={s['total_raw_mbps']:8.3f} Mbps | wire={s['total_wire_mbps']:8.3f} Mbps | +ctrl={s['total_with_ctrl_wire_mbps']:8.3f} Mbps")
    for k, c in compressed.items():
        print(f"  CMP {k:24s}: payload={c['total_payload_mbps']:8.3f} Mbps | wire={c['total_wire_mbps']:8.3f} Mbps | +ctrl={c['total_with_ctrl_wire_mbps']:8.3f} Mbps")
    print(f"  CTRL 1kHz EtherCAT={ECAT_1KHZ_MBPS:.3f} Mbps + Aux={AUX_TELEM_1KHZ_MBPS:.3f} Mbps = {CONTROL_TOTAL_MBPS:.3f} Mbps")


if __name__ == "__main__":
    main()
