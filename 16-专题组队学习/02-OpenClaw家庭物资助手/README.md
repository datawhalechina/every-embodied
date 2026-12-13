# OpenClaw 家庭物资助手（囤囤钳 TuntunClaw）

这组教程面向已经有 OpenClaw、飞书和地瓜机器人基础环境的读者，目标是把家庭物资管理、低库存提醒、飞书多维表格同步和机械臂任务串成一条可复现链路，并补充 **DDC 2026 现场实物版（松灵 NERO 7 轴 + 地瓜 RDK X5 单板脱机运行）**的真机演示视频与视频帧序列。

## 实物现场版真机演示速览

| TuntunClaw 囤囤钳真机实拍演示（42 s） | 6 步连续取送归位视频帧序列 |
| :---: | :---: |
| [![TuntunClaw 真机实拍预览](./assets/tuntunclaw-nero-real-preview.gif)](./assets/tuntunclaw-nero-real-demo.mp4) | [![TuntunClaw 真机关键帧序列](./assets/tuntunclaw-real-keyframe-sequence.jpg)](./README_05_实物现场版与真机演示.md) |
| **点击动图播放完整 720p 真机视频** | **点击查看完整帧序列、AI 7 分区识别与 RDK X5 脱机部署说明** |

## 本专题包含什么

1. OpenClaw 前后端与飞书配置的接入方式
2. 家庭物资库存模型与低库存提醒
3. 飞书多维表格同步
4. 物资助手前端展示
5. **实物现场版真机演示（松灵 NERO 7 轴 + 地瓜 RDK X5 脱机部署、视频与关键帧序列）**
6. 发布时需要排除的本地大文件和场景编辑器

## 章节目录

- [01 项目目标与范围](./README_01_项目目标与范围.md)
- [02 OpenClaw 与飞书接入](./README_02_OpenClaw与飞书接入.md)
- [03 库存与多维表格同步](./README_03_库存与多维表格同步.md)
- [04 前端展示与发布清单](./README_04_前端展示与发布清单.md)
- [05 实物现场版与真机演示（视频 + 关键帧序列）](./README_05_实物现场版与真机演示.md)

## 代码目录

- [tuntunclaw 公开代码目录](./tuntunclaw/README.md)

## 发布边界

公开时只保留教程需要的 Markdown、少量脚本、前端源码和示意图。不要把场景编辑器、模型权重、缓存、下载包、临时调试文件一起带出去。
