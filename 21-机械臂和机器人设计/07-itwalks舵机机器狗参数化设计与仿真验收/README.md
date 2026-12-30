# 舵机机器狗参数化设计与仿真验收：腿加长一点，还走得动吗

前面几节里，代码智能体画的是零件、机械臂和灵巧手。这一节换一个会走路的对象：一只用十二个常见舵机驱动、可以自己 3D 打印的机器狗。

它的难点不在造型，而在牵一发动全身。腿加长几厘米，零件会不会相撞、线够不够长、舵机扛不扛得住、原来的步态还能不能用，全都要重新回答。本节就沿着“把腿加长”这一个改动走完整条链路：改参数、查干涉、算扭矩、搜步态、看验收报告。

<p align="center">
  <img src="https://raw.githubusercontent.com/abdumutalipabay0/itwalks/main/dog/pictures/exploded.webp" width="75%" alt="机器狗爆炸图：机身、四条腿、十二个舵机、电池和电路板">
</p>

图 1 机器狗爆炸图，由参数化源文件直接渲染。

> 本节使用开源项目 [itwalks](https://github.com/abdumutalipabay0/itwalks)（MIT），由本节作者维护。文中的行走结果都来自 MuJoCo 仿真，版本为 itwalks 0.4.0、MuJoCo 4.2.0、Python 3.12。

## 学完能做什么

1. 读懂一个“整机参数化”的 Python 源文件，并安全地修改它。
2. 用自动检查发现改动带来的干涉，再把它改对。
3. 手算一只脚需要多大的舵机扭矩。
4. 为改过的身体重新搜索步态，并看懂仿真验收报告。

## 第一步：先认识它，不用安装

打开 [itwalks 首页](https://abdumutalipabay0.github.io/itwalks/)。页面里的机器狗由 MuJoCo 在浏览器中实时计算，大家可以推它、朝它扔球，再往下滚动，看它拆成一个个零件。

滚动时留意两个设计细节，后面会用到：

- 每个受力关节两侧都有支撑：一侧是舵机，另一侧是轴承，舵机轴不用单独扛住整条腿。
- 十二个关节的结构几乎相同，一条腿只有三种主要打印件：髋叉、大腿、小腿。

## 第二步：准备环境

需要 git 和 [uv](https://docs.astral.sh/uv/)，不需要显卡、ROS 或 CAD 软件。

```bash
git clone --depth 1 https://github.com/abdumutalipabay0/itwalks
cd itwalks/dog
uv run dog.py check
```

第一次运行时，uv 会自动装好依赖。`check` 会让前后各一条腿走遍全部关节行程，检查零件是否相撞，再按装配顺序倒着拆一遍，确认每个零件拿得出来、螺丝刀伸得进去、舵机线够长。原始设计的最后一行是：

```text
ALL GOOD
```

打开 `dog.py`，开头就是全部尺寸：舵机型号、大腿和小腿长度、机身、电池、配合间隙。往下每个零件一个函数，例如 `thigh()`、`shin()`、`hull()`。它和第 1 节的 Build123d 是同一种思路，只是几何内核换成了轻量的 `manifold3d`。

## 第三步：把腿加长，先错一次

参数可以直接写在命令后面，只对这一次运行生效。先只加长大腿 `L1`：

```bash
uv run dog.py check L1=120
```

这次最后一行变成了 `NOT GOOD YET`。往上找 `Moving` 那一行，会看到 `FL_thigh` 与 `FL_shin`、`RL_thigh` 与 `RL_shin`：膝盖完全折起时，大腿和小腿碰到了一起。

原因不难想到：两段腿原来的长度是配好的，只改一段，折叠时就会错位。把小腿 `L2` 也加长：

```bash
uv run dog.py check L1=120 L2=125
```

又回到 `ALL GOOD`。这就是把检查写进源文件的好处：错误出现在屏幕上，而不是出现在打印完、装到一半的时候。

确认没问题以后，生成整套文件：

```bash
uv run dog.py L1=120 L2=125
```

打印件、`robot.xml`、`robot.urdf`、采购清单 `parts.md` 和图文装配指南 `build.md` 会一起更新。想恢复原样，用 `git checkout .` 即可。

## 第四步：用手算一遍扭矩

走路时，一只脚最多要撑住大约一半的体重。脚离抬腿的舵机有多远，力臂就有多长：

$$
\tau \approx \frac{m}{2} \times d
$$

以 itwalks 自带的六足螃蟹为例：总重 1.6 kg，脚离抬腿舵机 10.5 cm，需要 0.8 kg × 10.5 cm = 8.4 kg·cm。它用的 MG996R 按实测算是 9.8 kg·cm，只有约 1.2 倍余量。做实物时建议留出 2 到 3 倍。

想看“脚伸多远、能撑多重”的完整表格：

```bash
uv run ../skills/itwalks/scripts/itwalks.py limits crab
```

注意别直接用商品页上的扭矩。常见舵机的标称值、实测值和出处见 [舵机表](https://abdumutalipabay0.github.io/itwalks/servos.html)。

## 第五步：给新身体重新搜索步态

重量和腿长变了，步态也要重新找。以原来的步态为起点，在自己的电脑上搜索：

```bash
uv run ../skills/itwalks/scripts/itwalks.py walk robot.xml --servo DS3235 --power "3S LiPo 2200 mAh 50C, two 6 V 10 A BEC" --board pca9685 --phone --start walk/gait.json -o walk-long
```

这里的步态不是神经网络，而是每个关节几条正弦波。程序用 CMA-ES 尝试约一万组参数，普通笔记本几分钟就能跑完。最好的一组会被放进 100 个没见过的仿真环境，每个环境同时带着所有扰动：

| 扰动 | 范围 |
|---|---|
| 地面摩擦 | 0.5 到 1.2 |
| 每个零件的质量 | 上下浮动 20% |
| 舵机力气 | 按电池压降和发热打折 |
| 控制延迟 | 0 到 40 ms |
| 齿轮间隙 | 每个关节 2 度 |
| 外力 | 随机方向推一下 |

结果在 `walk-long/report.md`，`walk-long/robot.html` 是可以离线打开的 3D 页面。

## 第六步：看懂验收报告

原始设计的报告在 `walk/report.md`。把两份报告并排打开，填写下表：

| 报告里的行 | 原始腿长 | 加长以后 | 说明 |
|---|---|---|---|
| Speed | | | 仿真速度，实物通常更慢 |
| All faults at once | | | 100 个扰动环境里走完的次数 |
| Hottest servo | | | 最累的舵机用了堵转扭矩的百分之几，越低越好 |
| Servos must lift | | | 买来的舵机至少要举起的重量 |
| Can carry | | | 背上还能加多重 |
| Steers | | | 后退、横移和转弯的速度 |

一次示例运行的趋势是：腿长了，仿真里走得更快；代价是最累的舵机更吃力，能背的重量明显变小，转弯也变慢。快和省力不能同时要，这正是设计里要做的取舍。

## 第七步：让代码智能体来改

同样的改动也可以用一句话完成。在 Claude Code、Codex 等工具里安装技能：

```bash
npx skills add abdumutalipabay0/itwalks
```

然后说：

> 用 DS3235 舵机做这只机器狗，腿再长一点。

```mermaid
flowchart LR
    A["一句话需求<br/>舵机、腿长、用途"] --> B["修改 dog.py 的参数"]
    B --> C["check<br/>干涉、装配、线长"]
    C -->|"不通过"| B
    C -->|"通过"| D["打印件、清单、指南<br/>robot.xml"]
    D --> E["walk<br/>搜索步态"]
    E --> F["100 个扰动环境"]
    F -->|"舵机太吃力"| B
    F -->|"通过"| G["3D 页面、报告、ESP32 程序"]
```

图 2 从一句话到验收报告。大家自己动手做过一遍第三到第六步，就能判断智能体改得对不对。

## 想做成实物

采购清单在 `parts.md`，图文装配指南在 `build.md`，所有打印件都不需要支撑。建议按指南的顺序来：先买一个舵机，打印两个 `TEST_FIRST` 试件确认配合，再打印并测试一条腿，最后才做其余部分。

## 练习

1. 运行 `uv run dog.py check L1=110`。为什么这次只加长大腿也能通过？
2. 运行 `uv run dog.py check SERVO=MG996R`，再对照 `dog.py` 里的 `SIZES`：舵机变弱以后，设计改了哪些尺寸？
3. 从 `servos.html` 里选一个你有的舵机，按 [水瓶测试](https://abdumutalipabay0.github.io/itwalks/test-your-servo.html) 量一次，和标称值差多少？

## 参考资料

- 机器狗源文件与指南：https://github.com/abdumutalipabay0/itwalks/tree/main/dog
- 验收规则：https://github.com/abdumutalipabay0/itwalks/blob/main/validation/EXAM.md
- MuJoCo 文档：https://mujoco.readthedocs.io
