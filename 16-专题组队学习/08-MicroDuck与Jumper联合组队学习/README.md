# MicroDuck 与 Jumper 联合组队学习（第 87 期）

本目录为 Datawhale 第 87 期组队学习 **「08）MicroDuck 与 Jumper（跳跳）联合专题」** 统一入口：**12 月 14 日正式开始，共 21 天（至 01 月 04 日 03:00）**。

- 完整视频展示与招募介绍：[招募文案.md](./招募文案.md)
- 详细实操规范、项目选项与故障排查清单：[学习指南.md](./学习指南.md)
- 两个原专题入口：[MicroDuck 原专题](../05-MicroDuck运动策略与任务开发专题/README.md) · [Jumper 螃蟹机器人原专题](../07-Jumper螃蟹机器人专题/README.md)

**选看 · MicroDuck 踏雪留痕（52 秒）**

[![点击播放作者短片《MicroDuck 雪地行走》](https://kabilankb.github.io/microduck-snow/media/poster.jpg)](https://kabilankb.github.io/microduck-snow/media/microduck_in_the_snow.mp4)

[▶ 播放雪地短片](https://kabilankb.github.io/microduck-snow/media/microduck_in_the_snow.mp4) · [对照平地训练画面](https://kabilankb.github.io/microduck-snow/media/training.mp4) · [作者项目页](https://kabilankb.github.io/microduck-snow/) · [中文复现教程](https://mp.weixin.qq.com/s/uj9twKODY0bElC87Afg_dw)

小鸭子只在平地上学过走路。换到可变形的积雪上，看看它落脚时雪面怎样下陷，抬脚后又留下怎样的脚印。短片由作者用雪地仿真记录渲染而成。

## 第 87 期 21 天任务与直达入口（12 月 14 日 – 01 月 04 日）

> 初学者按行点击对应 **图文教程** 与 **Notebook** 即可开始；Notebook 已保存运行输出，暂无 GPU 时可直接在线通读并完成代码分析与作业记录。

| 任务 | 时间与天数 | 截止时间（北京时间） | 学习资料与 Notebook（点击直达） | 评审 / 最低产出 |
| --- | --- | --- | --- | --- |
| **Task01：两种身体，一个闭环** | 12 月 14–16 日（第 1–3 天，3 天） | 12 月 17 日 03:00 | [小鸭子最小环境](../05-MicroDuck运动策略与任务开发专题/02-可运行代码/hello-world/README.md) · [00 小鸭子最小控制示例](../05-MicroDuck运动策略与任务开发专题/03-Notebook/00_MuJoCo策略控制_HelloWorld.ipynb)<br>[01 小螃蟹环境检查](../07-Jumper螃蟹机器人专题/03-Notebook/01_环境检查与项目地图.ipynb) · [02 小螃蟹模型与六足步态](../07-Jumper螃蟹机器人专题/03-Notebook/02_模型与六足步态.ipynb) | 环境记录、控制流程图、小鸭子回放视频；两种机器人关节与动作接口对照。 |
| **Task02：平衡与扰动** | 12 月 17–18 日（第 4–5 天，2 天） | 12 月 19 日 03:00 | [篮球平衡教程](../05-MicroDuck运动策略与任务开发专题/01-任务资料/01-MicroDuck篮球平衡强化学习/README.md) · [01 篮球平衡 Notebook](../05-MicroDuck运动策略与任务开发专题/03-Notebook/01_篮球平衡_PPO_ONNX_BPU_MuJoCo.ipynb)<br>[浏览器扰动教程](../05-MicroDuck运动策略与任务开发专题/01-任务资料/02-mjswan-MicroDuck浏览器物理扰动/README.md) · [02 浏览器物理扰动 Notebook](../05-MicroDuck运动策略与任务开发专题/03-Notebook/02_浏览器物理扰动_回放与接口.ipynb) | 固定模型的两组设置、视频和现象解释（阅读篮球平衡奖励与支撑接触，改变一次外力或命令）。 |
| **Task03：读懂并运行训练链路** | 12 月 19–21 日（第 6–8 天，3 天） | 12 月 22 日 03:00 | [高跷行走教程](../05-MicroDuck运动策略与任务开发专题/01-任务资料/03-MicroDuck高跷行走强化学习复现/README.md) · [03 高跷行走 Notebook](../05-MicroDuck运动策略与任务开发专题/03-Notebook/03_高跷行走_课程与ONNX_BPU.ipynb)<br>或 [球平衡教程](../05-MicroDuck运动策略与任务开发专题/01-任务资料/05-MotrixLab-MicroDuck球平衡与FastSAC/README.md) · [05 球平衡 Notebook](../05-MicroDuck运动策略与任务开发专题/03-Notebook/05_球平衡_FastSAC_ONNX_BPU.ipynb) | 训练代码导读、实际配置、日志或已有日志分析；原模型与改动版本的同条件对照（高跷行走或球平衡）。 |
| **Task04：小螃蟹迈开腿** | 12 月 22–24 日（第 9–11 天，3 天） | 12 月 25 日 03:00 | [小螃蟹专题说明](../07-Jumper螃蟹机器人专题/README.md) · [03 动作训练与评估 Notebook](../07-Jumper螃蟹机器人专题/03-Notebook/03_动作训练与评估.ipynb) · [工作站复现记录](../07-Jumper螃蟹机器人专题/01-学习资料/Ubuntu工作站复现记录.md) | 模型来源、速度命令、实际速度、重置次数与回放视频；训练组另交保存与恢复记录。 |
| **Task05：跳起来或跳支舞** | 12 月 25–27 日（第 12–14 天，3 天） | 12 月 28 日 03:00 | [05 官方动作包对比](../07-Jumper螃蟹机器人专题/03-Notebook/05_官方动作包_跳跃与舞蹈.ipynb) · [06 跳跃训练](../07-Jumper螃蟹机器人专题/03-Notebook/06_跳跃_参考动作训练与评估.ipynb) / [07 舞蹈训练](../07-Jumper螃蟹机器人专题/03-Notebook/07_舞蹈_参考动作训练与评估.ipynb) · [实跑记录](../07-Jumper螃蟹机器人专题/01-学习资料/跳跃与舞蹈实跑记录.md) | 参考动作与策略的关系、任务判据、模型来源、评估记录和视频（区分上游动作包，任选跳跃或舞蹈训练）。 |
| **Task06：选择项目，定位问题** | 12 月 28–29 日（第 15–16 天，2 天） | 12 月 30 日 03:00 | 从[项目选项](./学习指南.md#项目选项每组深入一项)任选一项：[06 梯面攀爬](../05-MicroDuck运动策略与任务开发专题/03-Notebook/06_梯面攀爬_接触与部署模板.ipynb) / [09 跨缝跳跃](../05-MicroDuck运动策略与任务开发专题/03-Notebook/09_跨缝跳跃_PPO_GPU_ONNX.ipynb) / [04 舞蹈场景](../07-Jumper螃蟹机器人专题/03-Notebook/04_外观场景与作品.ipynb) / [07 RDK 端侧推理](../05-MicroDuck运动策略与任务开发专题/03-Notebook/07_RDK网页与多策略_BPU验收.ipynb) | 故障复现步骤、定位证据、最小修改与对照计划（从平衡形态、技能切换、跳跃对照、舞蹈场景、端侧推理选修中任选一项）。 |
| **Task07：修复验证与作品制作** | 12 月 30–31 日（第 17–18 天，2 天） | 01 月 01 日 03:00 | 沿用所选项目 Notebook 与[故障排查作业规范](./学习指南.md#故障排查作业从现象到验证)；有板端条件可选修 [07 RDK 部署](../05-MicroDuck运动策略与任务开发专题/03-Notebook/07_RDK网页与多策略_BPU验收.ipynb) | 修复前后指标表、两段视频或时间标记、完整运行步骤（同模型/场景/命令/种子验证，有板端条件可选修部署）。 |
| **Task08：同伴复现与交流** | 01 月 01–03 日（第 19–21 天，3 天） | 01 月 04 日 03:00 | [成果与结业检查清单](./学习指南.md#视频与最终成果) · [实验记录模板](../07-Jumper螃蟹机器人专题/01-学习资料/实验记录模板.md) | 同伴复现记录、最终笔记本、结果摘要与视频（第 19 天交换复现、第 20 天修正文档、第 21 天展示）。 |
