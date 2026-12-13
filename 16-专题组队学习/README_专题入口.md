# 专题入口

本目录用于放置适合组队学习的完整实践专题。每个专题都应该包含清晰的学习目标、章节目录、可复现步骤和发布边界。

## 在线专题展示

[打开专题组队学习入口](https://datawhalechina.github.io/every-embodied/zh-cn/#/topics)，先看完整演示，再进入学习计划与复现教程。

- [地瓜机器人](https://datawhalechina.github.io/every-embodied/zh-cn/#/topics/rdk)：[MicroDuck](https://datawhalechina.github.io/every-embodied/zh-cn/#/topics/microduck) 与 [Jumper 螃蟹机器人](https://datawhalechina.github.io/every-embodied/zh-cn/#/topics/jumper)。
- [Aura 交互机器人与具身 Agent](https://datawhalechina.github.io/every-embodied/zh-cn/#/topics/aura)：多视角完整过程、视觉识别与家庭任务。
- [AMD Physical AI](https://datawhalechina.github.io/every-embodied/zh-cn/#/topics/amd)：家庭操作、灵巧手与多相机仿真。
- [星海图 G0.5](https://datawhalechina.github.io/every-embodied/zh-cn/#/topics/galaxea-g05)：双手弹琴、同场景叠衣对照与万圣节长程操作。

## 当前专题

- [OpenClaw 家庭物资助手（囤囤钳 TuntunClaw）](./02-OpenClaw家庭物资助手/README.md) · [实物现场版与真机演示](./02-OpenClaw家庭物资助手/README_05_实物现场版与真机演示.md)
- [地瓜机器人新版教程桌宠](./03-地瓜机器人新版教程桌宠/README.md)
- [AMD ROCm 策略复刻专题](./04-AMD-ROCm策略复刻专题/README.md)

- [MicroDuck 与 Jumper 联合组队学习：21 天方案](./08-MicroDuck与Jumper联合组队学习/学习指南.md) · [招募文案](./08-MicroDuck与Jumper联合组队学习/招募文案.md)

- [Aura 交互机器人与具身 Agent：14 天组队学习](./09-Aura交互机器人与具身Agent专题/README.md) · [学习计划](./09-Aura交互机器人与具身Agent专题/学习计划.md) · [完整视频](./09-Aura交互机器人与具身Agent专题/视频目录.md)
- [星海图 G0.5 仿真复现专题](./10-星海图G0.5仿真复现专题/README.md) · [叠衣服与桌面整理](./10-星海图G0.5仿真复现专题/02-叠衣服与桌面整理.md) · [万圣节收纳](./10-星海图G0.5仿真复现专题/03-万圣节收纳.md)

## 专题关系

地瓜机器人新版教程桌宠侧重硬件入口、MagicBox 控制、语音、按钮、灯效和舵机交互。OpenClaw 家庭物资助手在这个基础上继续扩展到家庭物资管理、飞书通知、多维表格同步和前端展示。

如果读者第一次接触这套内容，建议先学习地瓜机器人新版教程桌宠，再学习 OpenClaw 家庭物资助手。

AMD ROCm 策略复刻专题侧重异构 GPU 环境中的策略训练、评估和排障，适合已经具备 LeRobot / MuJoCo 基础，并希望在 AMD 设备上复刻 ACT、SmolVLA 和 pi_0 的读者。它可以和第 06 章策略抓取教程配套学习。

## 资料整理建议

学习这些专题时，建议把教程正文、轻量脚本、指标表格和代表截图放在章节目录里。模型权重、缓存、下载包、镜像文件、`.env`、Hugging Face token、SSH 密钥和本机私有配置应放在自己的实验目录或缓存目录中，不要混进教程材料。
