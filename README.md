<div align="center">
    <img src="assets/main.png" width="100%" alt="Banner" />


  <pre style="font-family: 'Courier New', monospace; font-size: 16px; color: #000000; margin: 0; padding: 0; line-height: 1.2; transform: skew(-1deg, 0deg); display: block;">
  ███████╗███╗   ███╗██████╗  ██████╗ ██████╗ ██╗███████╗██████╗ 
  ██╔════╝████╗ ████║██╔══██╗██╔═══██╗██╔══██╗██║██╔════╝██╔══██╗
  █████╗  ██╔████╔██║██████╔╝██║   ██║██║  ██║██║█████╗  ██║  ██║
  ██╔══╝  ██║╚██╔╝██║██╔══██╗██║   ██║██║  ██║██║██╔══╝  ██║  ██║
  ███████╗██║ ╚═╝ ██║██████╔╝╚██████╔╝██████╔╝██║███████╗██████╔╝
  ╚══════╝╚═╝     ╚═╝╚═════╝  ╚═════╝ ╚═════╝ ╚═╝╚══════╝╚═════╝ 
  </pre>

  # Every-Embodied : Zero to Hero in Embodied AI

  <p align="center">
    📌 <a href="https://datawhale-eai.feishu.cn/wiki/QvxQwV2Qyij1NakV9IdcjTl1nJd">组队学习文档 (Team Learning)</a> · ✨ <a href="#learning-map">学习地图 (Learning Map)</a> · 🤖 <a href="#sota">前沿复现 (SOTA)</a> · 📖 <a href="https://datawhalechina.github.io/every-embodied/zh-cn/" target="_blank">在线阅读</a> · <a href="https://atomgit.com/datawhalechina/every-embodied" target="_blank">AtomGit 仓库</a>
  </p>

  <p align="center">
      <a href="https://github.com/datawhalechina/every-embodied/stargazers" target="_blank">
          <img src="https://img.shields.io/github/stars/datawhalechina/every-embodied?color=0052cc&style=for-the-badge&logo=star&logoColor=white&labelColor=1a1a2e" alt="Stars"></a>
      <a href="https://github.com/datawhalechina/every-embodied/network/members" target="_blank">
          <img src="https://img.shields.io/github/forks/datawhalechina/every-embodied?color=0052cc&style=for-the-badge&logo=git-fork&logoColor=white&labelColor=1a1a2e" alt="Forks"></a>
      <a href="LICENSE" target="_blank">
          <img src="https://img.shields.io/badge/License-CC--BY%204.0-4ecdc4?style=for-the-badge&logo=creative-commons&logoColor=white&labelColor=1a1a2e" alt="License"></a>
  </p>
  <p align="center">
    <a href="./README.md"><img alt="简体中文" src="https://img.shields.io/badge/简体中文-d9d9d9"></a>
    <a href="./README.en.md"><img alt="English" src="https://img.shields.io/badge/English-d9d9d9"></a>
    <a href="./README.ja.md"><img alt="日本語" src="https://img.shields.io/badge/日本語-d9d9d9"></a>
  </p>
  <div align="center">
    <p><strong>Supported By</strong></p>
    <img src="./assets/logo.drobo.svg" height="30" style="margin: 0 10px;"> 
    <img src="./assets/zhiyuan.png" height="40" style="margin: 0 10px;"> 
    <img src="./assets/hugging-face.png" height="40" style="margin: 0 10px;">
    <img src="./assets/shanghaiailab.png" height="45" style="margin: 0 10px;"> 
    <img src="./assets/damo1.png" height="52" style="margin: 0 10px;"> 
    <img src="./assets/damo2.png" height="50" style="margin: 0 10px;"> 
    <img src="./assets/aup-logo.svg" height="34" style="margin: 0 12px;" alt="AUP — AMD University Program">
    <img src="./assets/rocm-logo.png" height="34" style="margin: 0 12px;" alt="ROCm">
    <img src="./assets/aplux.png" height="40" style="margin: 0 12px;" alt="阿加犀 APLUX">
  </div>

</div>

  

  

  ## 🚀 快速开始 (Quick Start) ：一分钟体验 Hello Every-Embodied

  想要立刻在本地跑通第一个具身智能仿真 Demo？只需三步：

  ```bash
  # 1. 克隆仓库
  git clone --depth 1 https://github.com/datawhalechina/every-embodied.git
  cd every-embodied
  
  # 2. 创建并激活 Conda 环境（推荐 Python 3.10–3.12；ruckig >= 0.17.3 要求 Python >= 3.9）
  conda create -n embodied python=3.11 -y
  conda activate embodied
  
  # 3. 安装已测试版本依赖并运行基础机械臂抓取 Demo
  pip install mujoco==3.7.0
  # 可选：更平滑的 jerk 限制轨迹规划（不安装也可运行，会自动回退到内置 quintic 插值）
  pip install ruckig==0.19.4
  python examples/01_hello_every_embodied_mujoco.py
  ```
  > 💡 如果仍在使用 Python 3.8，`pip install ruckig` 会回退到旧源码包并因 `scikit-build-core` 报错；推荐升级至 Python 3.10–3.12，或直接跳过 `ruckig` 安装运行。详细说明请见：`examples/README.md`



  <br>

<table align="center">
  <tr>
    <td width="33%" valign="top" align="center">
      <a href="./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/22-RoboAPI云端动作模型与RoboLab仿真实测/assets/local-mugs-dual.mp4"><img src="./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/22-RoboAPI云端动作模型与RoboLab仿真实测/assets/local-mugs-dual-preview.gif" width="100%" alt="RoboAPI 本机仿真：机械臂扶正白杯，外部视角与腕部鱼眼视角"></a>
      <br>
      <strong><a href="./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/22-RoboAPI云端动作模型与RoboLab仿真实测/README.md">RoboAPI 腕部鱼眼与白杯扶正</a></strong>
      <br>
      <sub>本机仿真 · 杂物桌面双视角 · 任务成功</sub> · <a href="./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/22-RoboAPI云端动作模型与RoboLab仿真实测/assets/local-mugs-dual.mp4">观看视频</a>
    </td>
    <td width="33%" valign="top" align="center">
      <a href="./07-机器人操作、运动控制/Locomotion/09-DribbleAMP人形机器人足球带球/assets/g1-stadium.mp4"><img src="./07-机器人操作、运动控制/Locomotion/09-DribbleAMP人形机器人足球带球/assets/g1-stadium-preview.gif" width="100%" alt="G1 人形机器人球场带球仿真预览"></a>
      <br>
      <strong><a href="./07-机器人操作、运动控制/Locomotion/09-DribbleAMP人形机器人足球带球/README.md">G1 人形机器人足球带球</a></strong>
      <br>
      <sub>球场带球，训练假人场景</sub> · <a href="./07-机器人操作、运动控制/Locomotion/09-DribbleAMP人形机器人足球带球/assets/g1-stadium.mp4">观看视频</a>
    </td>
    <td width="33%" valign="top" align="center">
      <a href="./10-具身智能其他仿真工具及仿真前沿/16-IsaacLab3多后端与柔体操作/assets/rj45-official.mp4"><img src="./10-具身智能其他仿真工具及仿真前沿/16-IsaacLab3多后端与柔体操作/assets/rj45-preview.gif" width="100%" alt="Isaac Lab 灵巧手插拔网线官方视频预览"></a>
      <br>
      <strong><a href="./10-具身智能其他仿真工具及仿真前沿/16-IsaacLab3多后端与柔体操作/README.md">灵巧手插拔网线</a></strong>
      <br>
      <sub>Isaac Lab 官方仿真 · 脚本控制</sub> · <a href="./10-具身智能其他仿真工具及仿真前沿/16-IsaacLab3多后端与柔体操作/assets/rj45-official.mp4">观看视频</a>
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top" align="center">
      <a href="./10-具身智能其他仿真工具及仿真前沿/16-IsaacLab3多后端与柔体操作/assets/tablecloth-official.mp4"><img src="./10-具身智能其他仿真工具及仿真前沿/16-IsaacLab3多后端与柔体操作/assets/tablecloth-preview.gif" width="100%" alt="Isaac Lab 五工位抽桌布官方视频预览"></a>
      <br>
      <strong><a href="./10-具身智能其他仿真工具及仿真前沿/16-IsaacLab3多后端与柔体操作/README.md#22-tablecloth-trick柔性布料与多机器人">五工位抽桌布</a></strong>
      <br>
      <sub>Isaac Lab 官方仿真 · 柔性布料</sub> · <a href="./10-具身智能其他仿真工具及仿真前沿/16-IsaacLab3多后端与柔体操作/assets/tablecloth-official.mp4">观看视频</a>
    </td>
    <td width="33%" valign="top" align="center">
      <a href="./10-具身智能其他仿真工具及仿真前沿/16-IsaacLab3多后端与柔体操作/assets/teapot-local.mp4"><img src="./10-具身智能其他仿真工具及仿真前沿/16-IsaacLab3多后端与柔体操作/assets/teapot-preview.gif" width="100%" alt="茶壶倒水本机仿真视频预览"></a>
      <br><strong><a href="./10-具身智能其他仿真工具及仿真前沿/16-IsaacLab3多后端与柔体操作/README.md#23-teapot-fill茶壶倒水与液体仿真">茶壶倒水与液体仿真</a></strong>
      <br><sub>本机仿真 · 水流入碗并有洒落</sub> · <a href="./10-具身智能其他仿真工具及仿真前沿/16-IsaacLab3多后端与柔体操作/assets/teapot-local.mp4">观看视频</a>
    </td>
    <td width="33%" valign="top" align="center">
      <a href="./10-具身智能其他仿真工具及仿真前沿/16-IsaacLab3多后端与柔体操作/assets/coffee-local.mp4"><img src="./10-具身智能其他仿真工具及仿真前沿/16-IsaacLab3多后端与柔体操作/assets/coffee-preview.gif" width="100%" alt="灵巧手舀咖啡本机仿真视频预览"></a>
      <br><strong><a href="./10-具身智能其他仿真工具及仿真前沿/16-IsaacLab3多后端与柔体操作/README.md#24-rizonsharpa-coffee舀取倒入和搅拌">灵巧手舀咖啡</a></strong>
      <br><sub>本机仿真 · 舀粉、倒入与搅拌</sub> · <a href="./10-具身智能其他仿真工具及仿真前沿/16-IsaacLab3多后端与柔体操作/assets/coffee-local.mp4">观看视频</a>
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top" align="center">
      <a href="https://sunlight02.github.io/humanoid-badminton/"><img src="./07-机器人操作、运动控制/Locomotion/08-UniSuperMimic世界模型全身动作跟踪/assets/badminton-cover.svg" width="100%" alt="人形机器人羽毛球真机对打演示封面"></a>
      <br><strong><a href="https://sunlight02.github.io/humanoid-badminton/">人形机器人羽毛球对打</a></strong>
      <br><sub>独立研究 · 真机正反手与跳跃回球</sub> · <a href="https://sunlight02.github.io/humanoid-badminton/">观看视频</a>
    </td>
    <td width="33%" valign="top" align="center">
      <a href="https://supermimic.github.io/media/real/real_bay-wide.mp4"><img src="https://raw.githubusercontent.com/miao-org/awesome-supermimic/2467d16a13a7898d6ae01998b0c654fdfae5b2eb/assets/official/real-g1-wide.gif" width="100%" alt="SuperMimic 官方 G1 真机动作视频预览"></a>
      <br><strong><a href="./07-机器人操作、运动控制/Locomotion/08-UniSuperMimic世界模型全身动作跟踪/README.md">SuperMimic 全身动作跟踪</a></strong>
      <br><sub>论文作者真机演示 · 翻滚与起身</sub> · <a href="https://supermimic.github.io/media/real/real_bay-wide.mp4">观看视频</a>
    </td>
    <td width="33%" valign="top" align="center">
      <a href="https://www-ye.github.io/ego2robot_blog/assets/ego2robot_video.mp4"><img src="https://www-ye.github.io/ego2robot_blog/assets/fig_ego2r_realplay_gallery.png" width="100%" alt="Ego2Robot 官方演示：人手操作转成机器人合成视频"></a>
      <br><strong><a href="./09-具身智能数据及评估基准benchmark/05-Ego2Robot第一视角人类视频转机器人数据/README.md">Ego2Robot：人手视频转机器人数据</a></strong>
      <br><sub>作者演示 · 合成对照与真机实验</sub> · <a href="https://www-ye.github.io/ego2robot_blog/assets/ego2robot_video.mp4">观看视频</a>
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top" align="center">
      <img src="./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/20-GPT6-Astra机器人弹琴与上下文工程/assets/piano-xiaohongshu-preview.gif" width="100%" alt="G0.5 机器人弹琴播放预览">
      <br>
      <strong><a href="./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/20-GPT6-Astra机器人弹琴与上下文工程/README.md">G0.5 × 机器人弹琴</a></strong>
      <br>
      <sub>《我爱你，中国》双手多指演奏</sub>
      <br>
      <a href="./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/20-GPT6-Astra机器人弹琴与上下文工程/assets/piano-xiaohongshu.mp4">带声音完整视频</a>
    </td>
    <td width="33%" valign="top" align="center">
      <img src="./16-专题组队学习/05-MicroDuck运动策略与任务开发专题/01-任务资料/01-MicroDuck篮球平衡强化学习/assets/basketball-balance-preview.gif" width="100%" alt="MicroDuck 篮球平衡播放预览">
      <br>
      <strong><a href="./16-专题组队学习/05-MicroDuck运动策略与任务开发专题/01-任务资料/01-MicroDuck篮球平衡强化学习/README.md">MicroDuck 篮球平衡</a></strong>
      <br>
      <sub>机器人在篮球上保持平衡</sub>
      <br>
      <a href="./16-专题组队学习/05-MicroDuck运动策略与任务开发专题/01-任务资料/01-MicroDuck篮球平衡强化学习/assets/basketball-balance.mp4">完整视频</a>
    </td>
    <td width="33%" valign="top" align="center">
      <a href="./15-Challenge竞赛/AgiBot_World_Model/AgiBot_World_Model比赛复现与改进教程.md"><img src="./15-Challenge竞赛/AgiBot_World_Model/assets/frame_00036_new.png" width="100%" alt="AgiBot World Model 改进方法评估结果"></a>
      <br>
      <strong><a href="./15-Challenge竞赛/AgiBot_World_Model/AgiBot_World_Model比赛复现与改进教程.md">AgiBot World Model 比赛评估</a></strong>
      <br>
      <sub>改进方法预测结果，点击查看基线对比与复现教程</sub>
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top" align="center">
      <img src="assets/quick_start.gif" width="100%">
      <br>
      <strong><a href="./examples/README.md">项目快速入门</a></strong>
      <br>
      <sub>基于mujoco一键了解项目基础</sub>
    </td>
    <td width="33%" valign="top" align="center">
      <img src="assets/zhiyuan.gif" width="100%">
      <br>
      <strong><a href="./10-具身智能其他仿真工具及仿真前沿/08GenieSim3配置.md">Genie Sim的Pi0部署</a></strong>
      <br>
      <sub>基于Pi0和Isaac Sim实现高保真仿真</sub>
    </td>
    <td width="33%" valign="top" align="center">
      <img src="assets/2025-07-02-20-50-54-image.png" width="100%">
      <br>
        <strong><a href="./03-机器人硬件、lerobot及地瓜RDK-X5与犀牛派X1开发板控制教程/03RDK-X5连接lerobot机械臂进行遥操作.md">LeRobot 遥操作</a></strong>
      <br>
      <sub>支持地瓜 RDK-X5 连接 SO101 机械臂实操</sub>
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top" align="center">
      <img src="assets/2025-06-17-12-11-28-image.png" width="100%">
      <br>
        <strong><a href="./04-具身场景的计算机视觉、3D重建/01-sam和深度估计.md">视觉语义感知</a></strong>
      <br>
      <sub>场景分割与目标检测，让机器人“看懂”环境</sub>
    </td>
    <td width="33%" valign="top" align="center">
      <img src="assets/plane.gif" width="100%">
      <br>
        <strong><a href="./13-其他前沿项目复现/无人机大模型+Groundingdino实践/无人机多模态大模型.md">LLM控制无人机导航VLN</a></strong>
      <br>
      <sub>通过WebUI快速上手无人机大模型VLN导航</sub>
    </td>
    <td width="33%" valign="top" align="center">
      <img src="assets/libero.gif" width="100%">
      <br>
      <strong><a href="./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/01SmolVLA-LIBERO/01SmolVLA-libero.md">基于SmolVLA微调LIBERO基准</a></strong>
      <br>
      <sub>小型VLA测试机器人终身学习基准</sub>
    </td>
  </tr>
    <tr>
    <td width="33%" valign="top" align="center">
      <img src="assets/chunwan_robot.gif" width="100%">
      <br>
        <strong><a href="./07-机器人操作、运动控制/Locomotion/01春晚舞蹈机器人复刻.md">春晚机器人复刻</a></strong>
      <br>
      <sub>输入豆包生成功夫视频，输出机器人mujoco仿真</sub>
    </td>
    <td width="33%" valign="top" align="center">
      <img src="assets/ETPNav.gif" width="100%">
      <br>
        <strong><a href="./08-具身导航及VLN/03前沿VLN复现/01VLNCE/02ETPNav代码复现.md">ETPNav-VLN导航复现</a></strong>
      <br>
      <sub>连续环境视觉语言导航 (VLN-CE) 领域强力 Baseline</sub>
    </td>
    <td width="33%" valign="top" align="center">
      <img src="assets/lingbot_map_university.gif" width="100%">
      <br>
        <strong><a href="./04-具身场景的计算机视觉、3D重建/03-LingBot-Map视频流式三维重建.md">LingBot-Map 视频建图</a></strong>
      <br>
      <sub>从连续校园视频流式估计轨迹、深度与点云</sub>
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top" align="center">
      <img src="./10-具身智能其他仿真工具及仿真前沿/11UniLab-MotrixSim异构RL训练/assets/screenshots/teaser_pbr_overview.png" width="100%">
      <br>
        <strong><a href="./10-具身智能其他仿真工具及仿真前沿/11UniLab-MotrixSim异构RL训练/README.md">UniLab + MotrixSim 异构 RL</a></strong>
      <br>
      <sub>6GB 显卡跑通 state-based RL，并体验 uv run --no-sync demo teaser 的 PBR 渲染器</sub>
    </td>
    <td width="33%" valign="top" align="center">
      <img src="./10-具身智能其他仿真工具及仿真前沿/09SIM1柔体仿真与数据生成/assets/sim1/sim1-replay-smoke-frame.png" width="100%">
      <br>
        <strong><a href="./10-具身智能其他仿真工具及仿真前沿/09SIM1柔体仿真与数据生成/01SIM1环境配置与运行.md">SIM1 柔体仿真与数据生成</a></strong>
      <br>
      <sub>双臂布料任务的 replay、渲染与扩散轨迹生成流程</sub>
    </td>
    <td width="33%" valign="top" align="center">
      <img src="./21-机械臂和机器人设计/03ForgeCAD视觉逆向工程入门/assets/official_3dprinter_gpt52codex_frame.png" width="100%">
      <br>
        <strong><a href="./21-机械臂和机器人设计/03ForgeCAD视觉逆向工程入门/README.md">ForgeCAD 3D 打印机、键盘与灵巧手</a></strong>
      <br>
      <sub>复刻 public kit 的 3D 打印机、视频键盘和可动灵巧手案例，跑通参数渲染 GIF 与 STEP/STL/3MF 导出</sub>
    </td>
  </tr>



  <tr>
    <td width="33%" valign="top" align="center">
      <a href="./16-专题组队学习/07-Jumper螃蟹机器人专题/assets/dance-final.mp4"><img src="./16-专题组队学习/07-Jumper螃蟹机器人专题/assets/posters/dance.gif" width="100%" alt="Jumper 螃蟹机器人参考动作舞蹈仿真预览"></a>
      <br>
      <strong><a href="./16-专题组队学习/07-Jumper螃蟹机器人专题/03-Notebook/07_舞蹈_参考动作训练与评估.ipynb">Jumper 螃蟹机器人：参考动作舞蹈</a></strong>
      <br>
      <sub>训练策略 · MuJoCo 仿真</sub> · <a href="./16-专题组队学习/07-Jumper螃蟹机器人专题/assets/dance-final.mp4">完整视频</a>
    </td>
    <td width="33%" valign="top" align="center">
      <a href="./10-具身智能其他仿真工具及仿真前沿/15-MuJoCo-Roadster特技仿真/README.md"><img src="https://raw.githubusercontent.com/xkhainguyen/roadster-stunt/a726d1a23ee1954d7376e6e48cc7c4460fd3ac4f/docs/kickflip.gif" width="100%" alt="Roadster 汽车空中翻转 MuJoCo 仿真预览"></a>
      <br>
      <strong><a href="./10-具身智能其他仿真工具及仿真前沿/15-MuJoCo-Roadster特技仿真/README.md">Roadster 汽车特技仿真</a></strong>
      <br>
      <sub>社区开源演示：喷气推力与空中翻转</sub>
    </td>
    <td width="33%" valign="top" align="center">
      <a href="https://rimbot.com/research/nimcritic/"><img src="https://rimbot.com/image/research/nimcritic/stack-cubes_source.webp" width="100%" alt="NimCritic 官方演示：堆叠三色方块与任务进度"></a>
      <br><strong><a href="./05-具身场景的深度和强化学习/09-NimCritic与机器人过程奖励/README.md">NimCritic：机器人过程奖励</a></strong>
      <br><sub>作者演示 · 视频与进度曲线</sub> · <a href="https://rimbot.com/research/nimcritic/">观看演示</a>
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top" align="center">
      <a href="./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/23-Force-VLA水墨绘画与导纳力控实战/assets/shenshan-study-quad-4cam.mp4"><img src="./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/23-Force-VLA水墨绘画与导纳力控实战/assets/shenshan-study-quad-preview.gif" width="100%" alt="AIRBOT P7 四机位书房水墨画《深山藏古寺》仿真预览"></a>
      <br><strong><a href="./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/23-Force-VLA水墨绘画与导纳力控实战/README.md">AIRBOT P7 × Force-VLA 水墨画《深山藏古寺》</a></strong>
      <br><sub>Isaac Sim 四机位书房 · 倾斜翘曲画板力控作画</sub> · <a href="./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/23-Force-VLA水墨绘画与导纳力控实战/assets/shenshan-study-quad-4cam.mp4">观看视频</a>
    </td>
    <td width="33%" valign="top" align="center">
      <a href="./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/23-Force-VLA水墨绘画与导纳力控实战/assets/real-p7-bookmark-sequence.mp4"><img src="./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/23-Force-VLA水墨绘画与导纳力控实战/assets/real-p7-bookmark-preview.gif" width="100%" alt="AIRBOT P7 真机多色宣纸书签作画与三视角洗笔实拍预览"></a>
      <br><strong><a href="./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/23-Force-VLA水墨绘画与导纳力控实战/README.md#11-真机实拍演示airbot-p7--g2p--地瓜-rdk-s600">AIRBOT P7 真机多色水墨书签</a></strong>
      <br><sub>真机实拍 · 多色运笔、涡旋洗笔与三视角闭环</sub> · <a href="./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/23-Force-VLA水墨绘画与导纳力控实战/assets/real-p7-bookmark-sequence.mp4">观看视频</a>
    </td>
    <td width="33%" valign="top" align="center">
      <a href="./16-专题组队学习/02-OpenClaw家庭物资助手/assets/tuntunclaw-nero-real-demo.mp4"><img src="./16-专题组队学习/02-OpenClaw家庭物资助手/assets/tuntunclaw-nero-real-preview.gif" width="100%" alt="TuntunClaw 囤囤钳真机实物版：松灵 NERO 7 轴机械臂与地瓜 RDK X5 连续取送归位预览"></a>
      <br><strong><a href="./16-专题组队学习/02-OpenClaw家庭物资助手/README_05_实物现场版与真机演示.md">TuntunClaw 囤囤钳真机实物版</a></strong>
      <br><sub>真机实拍 · NERO 七轴 + RDK X5 单板取送归位</sub> · <a href="./16-专题组队学习/02-OpenClaw家庭物资助手/assets/tuntunclaw-nero-real-demo.mp4">观看视频</a>
    </td>
  </tr>



</table>



  <div align="center">
    <h3>⭐ 欢迎点点 Star 共同构建具身智能开源生态 ❤️</h3>
  </div>
  具身智能（Embodied AI）是通往通用人工智能（AGI）的关键钥匙。

  **Every-Embodied 致力于打造一个“基础友好、工程可复现、前沿可拓展”的学习库。**
  我们希望降低门槛：即使你目前只有 Python 基础，也可以从仿真和最小可运行 Demo 出发，逐步完成从“看懂”到“动手复现”的跨越。

  - **入门友好**：优先提供可运行示例与环境脚本，不要求你一开始就掌握复杂机器人学推导
  - **实践导向**：强调“跑起来-看结果-再理解原理”的学习路径，减少抽象概念带来的挫败感
  - **前沿连接**：从 MuJoCo / Isaac Sim 到 VLA / VLN，让学习路径与产业热点保持同步

## 👥 项目受众

这个项目不仅面向机器人专业背景同学，也欢迎更多跨领域学习者加入：

- **Python 初学者 / 转型开发者**：有基础编程能力，希望系统进入 AI+机器人、具身智能方向
- **高校学生 / 研究生**：希望通过课程项目、毕业设计或论文复现快速建立具身智能实践能力
- **算法工程师**：希望把视觉、强化学习、大模型能力迁移到真实物理交互场景
- **硬件与机器人爱好者**：希望理解从硬件控制、仿真验证到 Sim2Real 部署的完整链路
- **教育工作者与社区组织者**：希望基于开源教程组织课程、读书会、训练营和项目共创

---


  本教程分为三个阶段，带你逐层深入具身智能的世界：

| 阶段         | 核心技能                            | 产出                                                         |
| :----------- | :---------------------------------- | :----------------------------------------------------------- |
| **第一阶段** | 机器人学基础、硬件选型、ROS 入门    | 搭建自己的第一台仿真机器人 / 配置仿真环境                    |
| **第二阶段** | 计算机视觉、运动规划、强化学习      | 完成“识别-规划-抓取”闭环任务                                 |
| **第三阶段** | 模仿学习、大模型(VLA/VLN)、Sim2Real | 复现大模型导航VLN、OpenVLA、SmolVLA 等前沿项目，实现仿真或真实部署 |

  ## AMD ROCm 仿真长程案例

  | DexJoCo 双臂河内塔 | RoboCasa365 长程装餐任务 |
  | --- | --- |
  | [![DexJoCo 双臂河内塔视频封面](./16-专题组队学习/04-AMD-ROCm策略复刻专题/assets/competition_showcase/dexjoco_bimanual_hanoi_poster.jpg)](https://ethan-chen-plus.github.io/amd-physical-ai-showcase/assets/videos/dexjoco/recovery/bimanual-hanoi.mp4) | [![RoboCasa365 长程装餐视频封面](./16-专题组队学习/04-AMD-ROCm策略复刻专题/assets/competition_showcase/robocasa_pack_identical_lunches_poster.jpg)](https://ethan-chen-plus.github.io/amd-physical-ai-showcase/assets/videos/robocasa-recovery/pack-success.mp4) |
  | Pi0.5 双臂协同，三视角，47.6 秒 | GR00T N1.5 家庭长时序操作，四视角，195 秒 |

  点击封面观看完整视频。

  两段完整回合均在 AMD Ryzen AI MAX+ 395 上完成闭环推理和视频录制。查看 [AMD Physical AI 仿真基准与长程视频复现教程](./16-专题组队学习/04-AMD-ROCm策略复刻专题/README_09_AMD_Physical_AI仿真基准与长程视频复现.md)，继续学习 Every Embodied、RoboCasa365、DexJoCo、DISCOVERSE、RoboWits 和 Unitree G1 的任务协议、评估结果与多视角导出流程。

  ## 🔥 News & Highlights

  - **[2026-12-27]** 新增 [舵机机器狗参数化设计与仿真验收](./21-机械臂和机器人设计/07-itwalks舵机机器狗参数化设计与仿真验收/README.md)：把一只十二舵机的 3D 打印机器狗的腿加长，从干涉检查、扭矩手算到步态搜索和仿真验收走完整条链路，一台笔记本即可完成。

  - **[2026-12-13]** 更新 [OpenClaw 家庭物资助手（囤囤钳 TuntunClaw）](./16-专题组队学习/02-OpenClaw家庭物资助手/README_05_实物现场版与真机演示.md)：新增 **松灵 NERO 7 轴 + 地瓜 RDK X5 单板全脱机**实物现场版真机演示视频（42 s）、6 步连续取送归位视频帧序列、DDC 2026 展台 AI 7 分区视觉标点与 1:1 MuJoCo 数字孪生对照。

  - **[2026-12-13]** 新增 [AIRBOT P7 × Force-VLA 水墨绘画与 500 Hz 导纳力控实战](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/23-Force-VLA水墨绘画与导纳力控实战/README.md)：完整开源 AIRBOT P7 真机多色宣纸作画与三视角洗笔实拍序列、7-DoF 视觉版与 14-D 力觉版 $\pi_{0.5}$ 权重（Datawhale Hugging Face）、223 MB 自包含 3D CAD 与书房资产包、3 点/5 点触纸 Z 平面标定与 500 Hz 导纳源码、RealSense D435i 双相机复现指南及四机位书房《深山藏古寺》仿真视频。

  - **[2026-11-13]** 新增 [NimCritic 与机器人过程奖励](./05-具身场景的深度和强化学习/09-NimCritic与机器人过程奖励/README.md)：配合官方视频与交互示例，理解进度预测、失败回退、奖励塑形和相关模型。

  - **[2026-11-13]** 新增 [Ego2Robot 第一视角视频转机器人数据](./09-具身智能数据及评估基准benchmark/05-Ego2Robot第一视角人类视频转机器人数据/README.md)：结合官方视频讲解动作重定向、机械臂合成、质量筛选和真实机器人实验。

  - **[2026-11-13]** 新增 [hiRobot 与 hiWBC 机器人接口和全身控制部署](./07-机器人操作、运动控制/04-hiRobot与hiWBC统一部署/README.md)：整理项目开源状态、硬件支持、仿真与策略接入，并提供本机验证的无硬件接口示例。

  - **[2026-11-13]** 新增 [果蝇连接组与机器人控制](./07-机器人操作、运动控制/Manipulation/03-果蝇连接组与机器人控制/README.md)：串联 FlyWire、Eon 数字果蝇、FlyArm 机械臂和相关开源项目。

  - **[2026-11-13]** 更新 [SuperMimic、InstantTrack 与 BlinkMimic 训练加速专题](./07-机器人操作、运动控制/Locomotion/08-UniSuperMimic世界模型全身动作跟踪/04-SuperMimic与InstantTrack-BlinkMimic训练加速.md)：补充三者技术演进、同机实测与 v1.4 版本对照。

  - **[2026-11-11]** 新增 [FloodDiffusion 2 流式人体动作生成](./07-机器人操作、运动控制/Locomotion/11-FloodDiffusion2流式人体动作生成/README.md)：介绍文字与路径控制、多窗口共享历史、几何损失和官方复现流程。

  - **[2026-11-11]** 新增 [RoboAPI 云端动作模型与 RoboLab 仿真实测](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/22-RoboAPI云端动作模型与RoboLab仿真实测/README.md)：覆盖腕部相机适配、三个桌面操作场景、本机视频、调用额度与逐轮推理延迟。

  - **[2026-11-08]** 更新 [UniSuperMimic 全身动作跟踪](./07-机器人操作、运动控制/Locomotion/08-UniSuperMimic世界模型全身动作跟踪/README.md)：增加视频动作、训练加速、灵巧手实战和 41 个社区项目的完整中文合集。

  - **[2026-11-05]** 新增 [MotionBricks 与 CrowdBricks 实时动作生成](./07-机器人操作、运动控制/Locomotion/10-MotionBricks与CrowdBricks实时动作生成/README.md)：梳理关键姿态动作生成、智能原语、群体批量推理与官方演示。

  - **[2026-11-07]** 新增 [Isaac Lab 3.0 多后端与柔体操作](./10-具身智能其他仿真工具及仿真前沿/16-IsaacLab3多后端与柔体操作/README.md)：介绍多后端仿真、网线插拔和抽桌布示例，提供官方视频、源码与版本说明。

  - **[2026-11-05]** 新增 [第一视角手部重建到机器人动作重定向](./07-机器人操作、运动控制/Manipulation/02-MANO第一视角到机器人动作重定向/README.md)：梳理 MANO 手部重建、坐标标定、机械臂和灵巧手映射、仿真检查及真机复现流程。

  - **[2026-11-05]** 新增 [DribbleAMP 人形机器人足球带球](./07-机器人操作、运动控制/Locomotion/09-DribbleAMP人形机器人足球带球/README.md)：提供本机球场与训练假人场景视频，介绍 G1 预训练策略、动作先验、两阶段训练与六杆绕行扩展。

  - **[2026-11-04]** 新增 [MorphMimic 跨人形机器人世界模型与动作跟踪](./07-机器人操作、运动控制/Locomotion/04-MorphMimic跨人形机器人世界模型与动作跟踪/README.md)：梳理三机器人共享策略、预训练权重、BONES-SEED 数据准备、单卡训练和三卡联合训练流程。

  - **[2026-10-29]** 新增 [Jumper 螃蟹机器人专题](./16-专题组队学习/07-Jumper螃蟹机器人专题/README.md)：整理开源模型与动作资源，提供 7 篇 Notebook、Ubuntu 工作站训练和评估记录，以及三足行走、跳跃和舞蹈仿真视频。
  - **[2026-10-29]** 新增 [BladeMaster 与 DexLab 柔体切割仿真入门](./10-具身智能其他仿真工具及仿真前沿/13-BladeMaster与DexLab柔体切割/README.md)：补充 CPU 仿真实测与动画：豆腐切成两块，香蕉三刀得到四块，并记录刀具接触与切割结果。
  - **[2026-10-25]** 更新 [MicroDuck 球平衡与 FastSAC](./16-专题组队学习/05-MicroDuck运动策略与任务开发专题/01-任务资料/05-MotrixLab-MicroDuck球平衡与FastSAC/README.md)：固定 MotrixLab 版本与依赖，更新训练、回放及 ONNX 导出命令，并保留旧版 Notebook 和视频的版本说明。
  - **[2026-10-25]** 新增 [HIL-SERL 人机协同强化学习与 MuJoCo 插孔](./05-具身场景的深度和强化学习/08-HIL-SERL人机协同强化学习与MuJoCo插孔/README.md)：配图讲解干预动作如何进入双回放缓冲区，并提供官方 Panda 仿真、示范采集、actor/learner 启动与插孔任务移植路线。

  - **[2026-10-25]** 新增 [SmolWAM 轻量世界动作模型](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/12SmolWAM轻量世界动作模型/README.md)：以三张官方图拆解单帧适配、注意力汇、边界层剪枝、状态条件动作查询和单步整流流，整理 LIBERO 结果、布局蒸馏与官方代码入口。

  - **[2026-10-23]** 新增 [Agnes Harness 多设备 Demo 实践](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/11Agnes-Harness多设备Demo/README.md)：在 Ubuntu 上运行 MHS 四设备、火星基地与三个插件示例，提供固定版本启动器、自动验证脚本和实机运行截图；手动与模拟模型路线无需 API Key。

  - **[2026-10-23]** 新增 [TurboVLA 轻量视觉语言动作模型精读](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/21-TurboVLA轻量视觉语言动作模型精读/README.md)：拆解 DINOv3、BERT、双向交互与 ACT 动作块，整理 v3 的 LIBERO / RoboTwin 结果、关键消融、推理计时口径，以及多卡训练和单卡梯度累积复现路线。
  - **[2026-10-23]** 新增 [PHP 人形跑酷：动作匹配、视觉策略与 MuJoCo 体验](./07-机器人操作、运动控制/Locomotion/04-PHP人形跑酷/README.md)：从官方浏览器试玩入手，讲解 Motion Matching、强化学习教师与 DAgger＋RL 学生策略，提供固定代码版本的双 ONNX 模型本地推理、动作数据生成及训练评估入口。
  - **[2026-10-21]** 新增 [LTX Alpha Gen 视频抠像与透明合成教程](./04-具身场景的计算机视觉、3D重建/05-LTX-Alpha-Gen视频抠像与透明合成.md)：从连续透明度、IC-LoRA 参考条件讲到官方 ComfyUI 工作流、Python 推理和透明视频导出，并说明显存需求与离线处理的时间量级。
  - **[2026-10-18]** 新增 [DepthART 轻量单目深度估计教程](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/10DepthART轻量单目深度估计/README.md)：复现约 6M 参数的 MobileNetV4-M-slim-SPF，提供 CPU ONNX 运行脚本、224/448 深度图和完整测速记录，区分参数量、文件大小与端侧实时部署条件。
  - **[2026-10-18]** 新增 [BeyondRetarget 单目视频动作复现教程](./07-机器人操作、运动控制/Locomotion/03-BeyondRetarget单目视频动作复现/README.md)：提供官方在线推理客户端、固定版本的 Linux 本地基础版步骤、八机器人动作文件检查器与实测记录，区分轨迹生成、运动学回放和物理控制验证。
  - **[2026-10-06]** 新增 [G0.5 × 双手钢琴：琴位变化后的重新就位与续弹](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/20-GPT6-Astra机器人弹琴与上下文工程/README.md)：公开 R1 Pro 双手演奏、G0.5 模型接入、移琴调整与续弹代码，提供本地回放、练习曲谱及运行记录。
  - **[2026-09-29]** 更新 [Booster K1 网页 MuJoCo 本机部署与 AMP 训练教程](./07-机器人操作、运动控制/Locomotion/02-BoosterK1-mjlab-AMP/README.md)：区分上游在线 demo 与 Windows 本机静态托管，标明 K1 网页模型和 `policy.bin` 的上游目录，补充 MIME 兼容服务器、获授权后的 GitHub Pages 发布步骤及 Linux + NVIDIA 可选训练指南。
  - **[2026-09-05]** 更新 [Microduck 双足强化学习教程](./05-具身场景的深度和强化学习/05-OpenDuckMini与Microduck双足强化学习/README.md)：新增 BallKick 非对称 actor-critic、奖励与随机化拆解，提供独立训练和 ONNX 导出命令，并接入官方 Microduck Sandbox，讲清 MuJoCo WebAssembly、onnxruntime-web、Three.js 与 50 Hz 浏览器闭环；本机实测右脚策略成功触球并保存画面与 QA 记录。
  - **[2026-09-04]** 新增 [UniCross 统一跨技能灵巧操作导读](./05-具身场景的深度和强化学习/07-UniCross统一跨技能灵巧操作导读/README.md)：归入强化学习与灵巧操作章节，系统拆解抓取、搬移、手内旋转和手内平移如何共享手-物关系观测、增量动作空间与奖励结构，十个 PPO 专家如何通过 DAgger 蒸馏为单一策略，以及未见物体、扰动、Allegro / MANO / Sharpa Wave 跨手型和长时程组合实验；同时更新 [Microduck 双足强化学习教程](./05-具身场景的深度和强化学习/05-OpenDuckMini与Microduck双足强化学习/README.md)，加入由同一 walking policy 实时执行的 12 秒命令编舞视频和可复现录制参数。
  - **[2026-08-29]** 新增 [AMD Physical AI 仿真基准与长程视频复现教程](./16-专题组队学习/04-AMD-ROCm策略复刻专题/README_09_AMD_Physical_AI仿真基准与长程视频复现.md)：汇总 Every Embodied、RoboCasa365、DexJoCo、DISCOVERSE、RoboWits 和 Unitree G1 的 AMD ROCm 运行链路、正式评估协议与多视角视频，并提供 DexJoCo 双臂河内塔和 RoboCasa365 长程装餐任务的完整成功回合。
  - **[2026-08-23]** 新增 [EVA-Client 真机部署与评测工程导航](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/19-EVA-Client真机部署与评测工程导航/README.md)：归入现有 VLA 章节，系统讲解 EVA-Client 如何衔接 LeRobot 数据、外部 VLA 策略服务器与真实机器人，覆盖 Transport、Robot Definition、Policy Client、五种 action chunk 调度策略、七类控制台工作流、可审计评测日志、无真机 open-loop 体验和两进程真机部署模式；同时明确当前官方版本尚未提供 SO-101 适配，并给出社区扩展所需的机器人描述、硬件节点、动作契约、配置与安全验证清单。
  - **[2026-09-08]** 新增 [VLNVerse 导航比赛经验分享](./15-Challenge竞赛/VLNVerse/README.md)：记录基线训练、InternVLA 双系统迁移、训练资产补齐、渲染输入排查、多卡权重导出和完整评估经验，附逐条验证摘要与提交包检查脚本。
  - **[2026-08-01]** 新增 [ATEC2026 赛后复盘与开源方案教程](./15-Challenge竞赛/ATEC2026/README.md)：将 Task A/B/D/E 的任务边界、观测契约、环境视角调试、Task B 公开方案对照、评估与复现边界，以及中文 Workspace Memory 统一归入第 15 章，并配套 [Task B 公开复现归档](https://huggingface.co/datasets/Datawhale/atec2026-task-b-reproducibility) 与 Task E 开源资源。
  - **[2026-07-18]** 新增 [Dexbotic-RLinf 工程化 VLA 后训练导读](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/17-Dexbotic-RLinf工程化VLA后训练导读/README.md)：归入现有 VLA 章节，系统讲解 Dexbotic 如何把 RLinf 作为分布式强化学习后端，用 PPO 对 Dexbotic π0 / DM0 在 LIBERO 上做在线 fine-tuning，覆盖 Dexbotic 三层工具箱架构、RLinf frontend 与 Dexbotic backend 两种启动方式、`dexbotic_pi0` / `dexbotic_dm0` 动态模型注册、actor / rollout / env worker 分工、checkpoint 下载、TensorBoard 指标、standalone evaluation，以及该链路更适合作为工程化后训练导读而非轻量一键复现的边界。
  - **[2026-08-05]** 新增 [DM0.5 高性能推理与 OpenDM 开源导读](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/18-DM0.5高性能推理与OpenDM导读/README.md)：归入现有 VLA 章节，系统拆解 DM0.5 的 Gemma3 VLM prefix、Action Expert suffix、KV cache、Flow Matching action chunk 和公开 OpenDM 代码入口；进一步分析官网公告中的 Vision TensorRT、Tuned FlexAttention、FP8 E4M3 Tensor Core MLP、Triton fused kernels 与启动期 CUDA Graph 如何组成 9.29× 推理优化链路，并明确 OpenDM 当前可复现的模型/训练/推理/评测范围，以及 DM0.5 专用 9.29× 部署代码尚未在公开仓库完整出现的边界。
  - **[2026-07-18]** 新增 [Robots That Know What to Ask 奖励对齐导读](./05-具身场景的深度和强化学习/04-Robots-That-Know-What-to-Ask奖励对齐导读/README.md)：归入 `05-具身场景的深度和强化学习`，系统拆解 RSS 2026 论文 *Robots That Know What to Ask: Recovering Misaligned Rewards through Targeted Explanations*，重点讲清 ASQ 如何从示教特征方差中识别欠指定奖励维度，用自然语言解释引导人类补充 corrective demonstrations，并覆盖 JacoRobot 仿真、Franka 真实用户实验、LLM filtering、demo-specific rationality / weighting、与 VLA / 世界模型后训练的接口，以及当前未检索到官方代码仓库的复现边界。
  - **[2026-07-18]** 新增 [GE-Sim 2.0 闭环视频世界模拟器导读](./17-具身世界模型/GE-Sim-V2闭环视频世界模拟器导读/README.md)：归入 `17-具身世界模型`，系统拆解 AgiBot Genie Envisioner World Simulator 2.0，重点讲清它如何从动作条件视频生成推进到可闭环调用的 learned world simulator，覆盖 Pixel-aligned Action Condition、Proprioceptive State Expert、World Judge、DMD2 加速、WorldArena 公共榜第一、2B G01 + OmniPicker 开源权重、`WorldModelEnv.step(actions)` 接口、pi05 policy demo rollout、成功/失败示例和当前 World Judge 尚需自接 RewardClient 或等待进一步发布的复现边界。
  - **[2026-07-18]** 新增 [Agentic-VLA 在线适应导读](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/16-Agentic-VLA在线适应导读/README.md)：归入现有 VLA 章节，系统拆解 *Efficient Online Adaptation for Vision-Language-Action Models*，重点讲清它不是新的 VLA 基座，而是围绕 OpenVLA-OFT 构建的 agentic online adaptation 外环，覆盖 Adaptive Reward Synthesis、Language-Guided Exploration、Experience Memory、GRPO、LIBERO / RoboTwin 2.0 评测、1-shot 与跨任务迁移结果、reward hacking / memory interference 风险，以及当前未检索到官方代码仓库的复现边界。
  - **[2026-07-18]** 新增 [Shape Your Body 价值梯度机器人设计导读](./21-机械臂和机器人设计/04-Shape-Your-Body价值梯度机器人设计导读/README.md)：归入 `21-机械臂和机器人设计`，系统讲解 TU Darmstadt / RIG / DFKI 的 *Value Gradients for Multi-Embodiment Robot Design*，重点拆解如何先训练多具身 policy 和 value function，再冻结 critic 并通过 Value-Gradient Design Search 优化新的机器人身体参数，覆盖 URMA、direct-design critic、soft trust region、50 机器人训练集、190-1177 维连续设计空间、单机器人与 held-out robot 设计结果、设计分析热力图，以及当前项目页显示 `Code (soon)` 的开源边界。
  - **[2026-07-18]** 新增 [VisualThink-VLA 视觉证据推理导读](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/15-VisualThink-VLA视觉证据推理导读/README.md)：归入现有 VLA 章节，系统拆解 *Visual Intermediate Reasoning for Effective and Low-Latency VLA Policies*，重点讲清为什么文本 CoT 不适合实时机器人闭环控制，VisualThink-VLA 如何用 `bbox / edge / motion / relation` 四类 routed visual evidence 替代长文本推理，覆盖 frozen VLA backbone、Visual State Composer、FullSoft teacher、soft-hard collaborative routing、VisualEvidence-Kit、754.7k VisualEvidence-Set、BridgeData V2 22.8x 延迟加速和当前 MIT 代码骨架复现入口。
  - **[2026-07-18]** 新增 [LWD 真机机群强化学习导读](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/14-LWD真机机群强化学习导读/README.md)：归入现有 VLA 章节，系统拆解智元 AGIBOT Finch / Shanghai Innovation Institute 的 *Learning while Deploying*，重点讲清真机部署如何变成数据飞轮，覆盖 16 台 AgiBot G1 双臂机器人、8 个真实操作任务、离线到在线 replay、Distributional Implicit Value Learning、Q-learning with Adjoint Matching、flow-based VLA action head、长时程任务收益，以及当前项目页公开但尚未提供一键复现代码入口的复现边界。
  - **[2026-07-18]** 新增 [Dexora 高自由度双臂灵巧 VLA 导读](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/13-Dexora高自由度双臂灵巧VLA导读/README.md)：归入现有 VLA 章节，系统拆解清华、智源、港大、北大等团队的 ICRA 2026 Manipulation and Locomotion 最佳论文候选工作，重点讲清 Dexora 为什么是 36-DoF 双臂双灵巧手 VLA，覆盖外骨骼 + Apple Vision Pro 混合遥操作、MuJoCo 数字孪生、100K 级仿真轨迹、10K+ 真实遥操作 episodes、discriminator-guided quality-aware diffusion-transformer 训练、双手灵巧任务、跨本体泛化和当前代码/数据公开入口。
  - **[2026-07-18]** 新增 [Galaxea G0.5 自回归 VLA 导读](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/12-Galaxea-G0.5自回归VLA导读/README.md)：归入现有 VLA 章节，围绕 “记忆 + CoT + 动作表征” 这条技术线，系统拆解 G0.5 如何用过去 5 秒 6 帧多视角 RGB、Embodiment ID、任务指令和 proprioception 作为输入，在同一条自回归流中生成 `Subtask / BBox / Trace / ActionHint` 与 action tokens，覆盖 ActionCodec、27 维共享动作空间、Qwen3.5 2B VLM-as-Actor、DROID / Bridge-SimplerEnv / RoboTwin / LIBERO / BEHAVIOR-1K 结果和 G0.5 Community License 开源边界。
  - **[2026-07-18]** 新增 [PRTS 强化学习原生 VLA 导读](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/11-PRTS强化学习原生VLA导读/README.md)：归入现有 VLA 章节，围绕 TeleAI PRTS-Droid 跻身 MolmoSpaces 全球 TOP3 的榜单事件，系统讲解 PRTS 如何把 reward-label-free contrastive RL 放进 VLA 预训练，覆盖 Qwen3-VL backbone、single-forward attention mask、Flow Matching Action Expert、goal-reachability value、LIBERO / RealMan / Flexiv / MolmoSpaces 评测和 CC BY-NC 4.0 开源边界。
  - **[2026-07-18]** 新增 [τ0-WM 统一视频-动作世界模型导读](./17-具身世界模型/tau0-WM统一视频动作世界模型导读/README.md)：归入 `17-具身世界模型`，系统拆解 Shanghai Innovation Institute 与 AGIBOT Finch 的 5B 级开源 video-action world model，覆盖 Wan2.2-TI2V-5B / Action DiT 架构、VAM 与 ACVS 双接口、27.3K 小时异构数据、modality-specific supervision masks、re-denoising consistency、test-time proposal-evaluation-revision，以及 GitHub / Hugging Face 当前可复现和暂未放出的 Simulator / TTC 边界。
  - **[2026-07-18]** 新增 [NBS 主动感知路径规划导读](./08-具身导航及VLN/03前沿VLN复现/03-主动感知NBS导读/README.md)：归入 `08-具身导航及VLN` 的导航规划前沿线，系统讲解 IJRR OnlineFirst 论文 *An Efficient Beam Search Algorithm for Active Perception in Mobile Robotics*，覆盖 active perception 问题定义、Node-wise Beam Search、Expected Gain、RRAG 在线构图、Habitat / HSSD 三类主动感知任务、ANYmal 真机验证，以及 OpenApero 当前代码尚未公开的复现边界。
  - **[2026-07-18]** 新增 [BWM 动作条件世界模型导读](./17-具身世界模型/BWM动作条件世界模型导读/README.md)：归入 `17-具身世界模型`，系统讲解同济 Boundless 团队在 WorldArena 上开源第 1、overall 第 2 的 action-conditioned video world model，覆盖 Wan2.2-TI2V-5B 基座、Action Encoder、AdaLN 动作注入、自回归 rollout、WorldArena 榜单图、官方 GIF 示例、HF 权重和当前训练代码/技术报告未发布边界。
  - **[2026-07-18]** 新增 [3DVLA 三维空间实例增强 VLA 导读](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/09-3DVLA三维空间实例增强VLA导读/README.md)、[PhysBrain 1.0 物理常识增强 VLA 导读](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/10-PhysBrain物理常识增强VLA导读/README.md)、[HumanoidMimicGen 全身规划数据生成导读](./10-具身智能其他仿真工具及仿真前沿/12HumanoidMimicGen全身规划数据生成导读/README.md) 与 [Gamma-World 多智能体世界模型导读](./17-具身世界模型/Gamma-World多智能体世界模型导读/README.md)：3DVLA 与 PhysBrain 归入现有 VLA 章节，分别拆解 3D 空间实例 token 注入 action expert，以及人类第一人称视频如何转成物理常识监督、再通过 TwinBrainVLA 和 LangForce 迁移到机器人控制；HumanoidMimicGen 归入仿真与数据生成章节，系统讲解少量人形示教、技能约束、全身 IK/运动规划、G1 benchmark 和 sim-and-real co-training；Gamma-World 归入世界模型章节，补充 NVIDIA x 清华多智能体共享世界模型的项目图、代码/权重入口、Simplex RoPE、Sparse Hub Attention、24 FPS 流式 rollout 和两人训练到四人泛化。
  - **[2026-07-07]** 更新 [Datawhale 具身智能零基础入门组队学习路径 v6](./19-Datawhale每月组队学习/06组队学习路径v6.md)：基于最近新增的世界模型、VLA 前沿、Locate Anything 视觉语言定位、LingBot-Map 三维重建、Build123d / Text-to-CAD / ForgeCAD 代码建模、SIM1、UniLab + MotrixSim 与 AMD ROCm 专题，重新组织 20 天组队学习路线，按“操作控制”“感知建图”“导航规划”“世界模型”四条主线拆分，并明确 Task01 截止时间为 07月17日03:00。
  - **[2026-07-02]** 新增 [RoboDream 可组合世界模型数据合成导读](./17-具身世界模型/RoboDream可组合世界模型数据合成导读/README.md)，放入 `17-具身世界模型` 前沿导读线：系统拆解 USC PSI Lab 与 TRI 提出的 *Compositional World Models for Scalable Robot Data Synthesis*，重点讲清它不是可实时 `step(action)` 的神经仿真器，而是基于 robot-only 轨迹、scene prior、object prior 的机器人示教视频合成数据引擎；教程补充官方架构图、prior extraction、retrieval and rebirth、prop-free teleoperation、真实机器人实验表和当前代码开源边界。
  - **[2026-06-29]** 新增 [EventVLA 视觉证据记忆](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/06EventVLA视觉证据记忆导读/README.md)、[WALL-OSS 开源 VLA 模型](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/07WALL-OSS开源VLA模型导读/README.md)、[WALL-X 工程框架导航](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/08WALL-X开源工程框架导航/README.md) 与 [WALL-WM 事件级世界动作模型](./17-具身世界模型/WALL-WM事件级世界动作模型导读/README.md)：前三篇归入现有 VLA 章节，WALL-WM 归入世界模型章节，分别补充官方图解、开源地址、权重/数据入口和当前适合的复现边界。
  - **[2026-06-29]** 新增 [AMD ROCm 策略复刻专题](./16-专题组队学习/04-AMD-ROCm策略复刻专题/README.md)，基于 AMD Ryzen AI MAX+ / ROCm 设备复刻 MuJoCo 抓杯任务，整理 ACT DAgger 诊断、SmolVLA 红/蓝杯加权采样、pi_0 权限 smoke test 与训练门控，并配套 Notebook、成功率图表和成功/失败关键帧，方便大家从排障过程学会在 AMD 平台上迁移具身策略。
  - **[2026-06-27]** 新增 [Locate Anything 视觉语言定位复现教程](./04-具身场景的计算机视觉、3D重建/04-Locate-Anything视觉语言定位.md)，覆盖 `nvidia/LocateAnything-3B` 本地环境、RTX PRO 6000 Blackwell smoke test、Parallel Box Decoding 原理，以及与 YOLO26n 的同图速度和任务边界对比。
  - **[2026-06-27]** 新增 [WoG 条件空间世界模型导读](./17-具身世界模型/WoG条件空间世界模型导读/README.md)，系统拆解 ByteDance Seed 与港大提出的 *World Guidance*：从总览图、两阶段训练、Future Encoder、Q-Former query、condition alignment 到 SIMPLER/真机/人类视频实验，重点说明它不是可 rollout 的传统世界模型，而是把未来观测蒸馏成动作相关 latent condition 来增强 VLA 动作生成。
  - **[2026-06-27]** 新增 [RAW-Dream 任务无关世界模型强化 VLA 导读](./17-具身世界模型/RAW-Dream任务无关世界模型强化VLA/README.md)，梳理微软等作者的 *Reinforcing VLAs in Task-Agnostic World Models*：明确不是 pi0.5 基座，而是 OpenVLA-OFT + Wan 2.1 world model + Qwen3-VL reward + GRPO 的后训练范式，并补充 DNV 技巧、LIBERO/真机评测边界和可继续追踪的开源仓库。
  - **[2026-06-02]** 新增 [RISE 自我改进机器人策略复现教程](./17-具身世界模型/RISE自我改进机器人策略复现/README.md)，覆盖论文方法、组合世界模型流水线、OpenPI policy/value、LTX-Video dynamics model、RLinf imagination RL、Blackwell cu128 环境适配、公开模型资产下载校验，以及官方图与视频素材本地归档。
  - **[2026-06-02]** 新增 [扩散数理基础及问题解析入门](./17-具身世界模型/1、扩散数理基础及问题解析入门/扩散数理基础及问题解析入门.md)，讲解扩散模型需要的数理基础，用简单的代码讲解扩散模型，让大家在不推导复杂公式的前提下，熟悉vae和ddpm，为后续的世界模型学习打下基础。
  - **[2026-06-02]** 新增 [AGILE 人形机器人 Loco-Manipulation Isaac Lab 复现教程](./05-具身场景的深度和强化学习/03AGILE人形机器人Loco-Manipulation复现/README.md)，覆盖官方任务边界、Isaac Sim 5.1 / Isaac Lab 2.3.2 复刻、T1/G1 本地渲染视频、pick-place checkpoint 未随仓库开源说明、评估报告与 Sim2MuJoCo 链路。
  - **[2026-06-02]** 新增 [HIMLoco 四足机器人运动控制 Isaac Lab 复现教程](./05-具身场景的深度和强化学习/02HIMLoco-IsaacLab复现/README.md)，覆盖论文方法、原仓库流水线、Blackwell GPU 旧栈排障、Isaac Lab 迁移、smoke test 曲线与本地渲染视频。
  - **[2026-06-02]** 新增 [Genesis World 1.0 完整体验与机器人仿真流水线](./10-具身智能其他仿真工具及仿真前沿/Genesis仿真环境配置/03Genesis%20World%201.0完整体验与机器人仿真流水线.md)，补充 Genesis World 1.0 环境配置、机器人仿真流程和功能体验记录。
  - **[2026-05-31]** 新增 [ForgeCAD 官方 3D 打印机、键盘与灵巧手案例复现](./21-机械臂和机器人设计/03ForgeCAD视觉逆向工程入门/README.md)，对齐 `KoStard/forgecad-public-kit` 的 `3dprinter-gpt52codex` benchmark，补充视频键盘和官方可动灵巧手，跑通参数渲染 GIF、多视角截图、STEP/STL/3MF 导出和打印检查边界说明。
  - **[2026-05-31]** 新增 [UniLab + MotrixSim 异构机器人 RL 训练复现](./10-具身智能其他仿真工具及仿真前沿/11UniLab-MotrixSim异构RL训练/README.md)，覆盖 6GB 显卡上的 state-based RL 训练、资源占用记录、MotrixSim checkpoint 回放，以及 `uv run --no-sync demo teaser` 的 PBR renderer 多视角截图体验。
  - **[2026-05-14]** 新增 [LingBot-Map 视频流式三维重建教程](./04-具身场景的计算机视觉、3D重建/03-LingBot-Map视频流式三维重建.md)，覆盖官方连续校园场景 smoke test、点云渲染预览、环境配置、代码与论文数据流讲解，以及轻量本地 Web demo。
  - **[2026-05-12]** 新增 [Build123d 代码建模](./21-机械臂和机器人设计/01Build123d代码建模入门/README.md) 与 [Text-to-CAD 6DOF 教学机械臂](./21-机械臂和机器人设计/02Text-to-CAD工程化建模入门/README.md) 教程，补充 CAD-as-code、Codex CAD skill、STEP/STL/GLB 生成与预览。
  - **[2026-05-11]** 新增 [DiT4DiT-LIBERO 训练与评估复现教程](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/05DiT4DiT-LIBERO/01DiT4DiT-LIBERO训练与评估.md)，覆盖官方方法图解、LIBERO 评估 smoke test、`libero_spatial` 训练 smoke test、数据元信息修复、日志与多视角视频结果展示。
  - **[2026-04-29]** 新增 [SIM1 柔体仿真与数据生成](./10-具身智能其他仿真工具及仿真前沿/09SIM1柔体仿真与数据生成/01SIM1环境配置与运行.md)、[InternVerse / InternDataEngine 小空间体验教程](./10-具身智能其他仿真工具及仿真前沿/10Internverse教程/InternDataEngine_小空间功能体验教程.md)、[EBench / GenManip 最小复现记录](./09-具身智能数据及评估基准benchmark/04-EBench.md)，补充仿真数据生成、合成数据引擎与评测基准介绍。
  - **[2026-04-11]** 新增了无人机相关教程：系统的讲解无人机从控制到轨迹生成再到轨迹优化的完整流程，包括比较难以理解的微分平坦性，SE3控制器，minimumsnap轨迹优化等内容，包含12个可运行的简单易懂案例，不用复杂的环境，不用复杂的代码，助你从零入门无人机。
  - **[2026-04-07]** 新增LeWorldModel世界模型教程和复现指导！用最通俗的话、最清晰的结构，把LeWM从头到尾讲明白，一步到位带你吃透最新的LeWM世界模型算法，不管是入门世界模型还是深入科研都能用
  - **[2026-03-17]** 新增具身导航综合入门实践视频教程！仅需“半天”即可走通从感知决策再到规划控制的所有的算法：从入门具身导航到深入研究一站式
  - **[2026-03-17]** 新增视频教程：LeHome柔性衣物折叠ICRA2026比赛视频教程 http://xhslink.com/o/2oxCz0RTXcA
  - **[2026-03-16]** 新增达摩院 x Datawhale 组队学习 https://github.com/datawhalechina/every-embodied/tree/main/16-%E4%B8%93%E9%A2%98%E7%BB%84%E9%98%9F%E5%AD%A6%E4%B9%A0/01-%E8%BE%BE%E6%91%A9%E9%99%A2%E7%BB%84%E9%98%9F%E5%AD%A6%E4%B9%A0
  - **[2026-03-16]** 新增LeHome ICRA2026 比赛教程 https://github.com/datawhalechina/every-embodied/blob/main/15-Challenge%E7%AB%9E%E8%B5%9B/LeHome/README.md
  - **[2026-03-05]** 算力自由平台复刻ETPNav连续环境导航算法视频教程 http://xhslink.com/o/8t08X6dROt5 
  - **[2026-03-02]** 新增[具身智能面试教程](./12-具身智能面试问题汇总)
  - **[2026-02-28]** 复刻ACT机械臂抓取水杯算法 https://www.bilibili.com/video/BV1YFAbzoECf
  - **[2026-02-25]** 复刻mujoco机械臂数据采集 https://www.bilibili.com/video/BV1DNAbzpE6Z
  - **[2026-02-23]** 新增春晚武术机器人复刻视频教程 https://www.datawhale.cn/learn/content/258/6228
  - **[2026-02-22]** 新增 ETPNav(IEEE TPAMI 2024)复现教程指导
  - **[2026-02-21]** 新增春晚武术机器人复刻
  - **[2026-02-16]** 新增GenieSim一键启动镜像和视频教程
  - **[2026-01-15]** 新增Habitat导航实战一键启动镜像和视频教程及大模型导航实战VLN教程

  <details>
  <summary>Past News</summary>

  - **[2025-07-02]** 新增 **地瓜 RDK-X5** 连接 LeRobot SO101 遥操作实战教程。
  - **[2025-06-25]** 发布 **OpenVLA** 及 OmniGibson 仿真环境深度指南。
  - **[2025-03-31]** 推出 **具身场景的计算机视觉** 模块，支持物体识别与复杂抓取。
  - **[2025-01-01]** 项目初始化，发布具身智能基础路线图。
    </details>


  <span id="sota"></span>
  ## 📽️视频教程

  AIRBOT P7 × Force-VLA 水墨绘画与导纳力控：[真机多色作画与三视角洗笔实拍（44s）](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/23-Force-VLA水墨绘画与导纳力控实战/assets/real-p7-bookmark-sequence.mp4) · [《深山藏古寺》四机位书房仿真（49s）](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/23-Force-VLA水墨绘画与导纳力控实战/assets/shenshan-study-quad-4cam.mp4) · [实时力控遥测 HUD](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/23-Force-VLA水墨绘画与导纳力控实战/assets/shenshan-route-a-force-hud.mp4) · [完整源码与权重教程](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/23-Force-VLA水墨绘画与导纳力控实战/README.md)

  TuntunClaw 囤囤钳真机实物版（NERO 7 轴 + 地瓜 RDK X5）：[真机连续取送归位与展台实拍（42s）](./16-专题组队学习/02-OpenClaw家庭物资助手/assets/tuntunclaw-nero-real-demo.mp4) · [视频关键帧序列与脱机部署教程](./16-专题组队学习/02-OpenClaw家庭物资助手/README_05_实物现场版与真机演示.md)

  G0.5 × 机器人弹琴：[《我爱你，中国》音乐室成片](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/20-GPT6-Astra机器人弹琴与上下文工程/assets/piano-xiaohongshu.mp4) · [钢琴移位续弹视频](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/20-GPT6-Astra机器人弹琴与上下文工程/assets/piano-relocation-performance.mp4) · [开源复现教程](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/20-GPT6-Astra机器人弹琴与上下文工程/README.md)

  Habitat导航基础复现： https://www.datawhale.cn/learn/content/258/6154

  GenieSim一键启动教程：https://www.datawhale.cn/learn/content/258/6172

  Joycon服务器本地异步遥控机械臂教程：https://www.datawhale.cn/learn/content/258/5728

  Mujoco仿真UR机械臂抓取实验：https://www.bilibili.com/video/BV1WhxeznE61/

  春晚武术机器人复刻视频教程：http://xhslink.com/o/1lB9dX0Vt2t

  ACT机械臂抓取水杯算法训练 https://www.bilibili.com/video/BV1YFAbzoECf
    
  Mujoco机械臂数据采集 https://www.bilibili.com/video/BV1DNAbzpE6Z

  算力自由平台复刻ETPNav连续环境导航算法视频教程 http://xhslink.com/o/8t08X6dROt5

  具身导航入门到实践！仅需“半天”即可走通从感知决策再到规划控制的所有的算法：从入门具身导航到深入研究一站式
  - Part 1 环境基础与安装: http://xhslink.com/o/9KuYgWrRpaE
  - Part 2 代码演示讲解与分析: http://xhslink.com/o/2xY3fit6cmj

  


  <span id="learning-map"></span>
  **专题入口：** [具身上下文工程](./06-策略抓取或抓取VLA/具身上下文工程/README.md)——机器人观测、动作接口、记忆与闭环验证，含 Gemini 4 Argon 案例中文解析。

  ## 🗺️ 学习地图

  ### 一、基础入门 - 走进机器人的世界

| 章节                | 关键内容                                                     | 状态 |
| :------------------ | :----------------------------------------------------------- | :--- |
| **1. 具身智能概述** | [定义背景、发展历程、未来趋势](./01-具身智能概述/01具身智能概述.md) | ✅    |
| **2. 机器人学基础** | [运动学(DH参数)](<./02-机器人基础和控制、手眼协调/02机器人运动学与 DH 参数.md>)、[动力学](02-机器人基础和控制、手眼协调/03机器人动力学.md)、[坐标变换](02-机器人基础和控制、手眼协调/01机器人空间描述与坐标变换.md) | ✅    |
| **3. 硬件与电子**   | [地瓜开发板实战](03-机器人硬件、lerobot及地瓜RDK-X5与犀牛派X1开发板控制教程/01RDKX5超新手入门教程.md)、[LeRobot遥操作](03-机器人硬件、lerobot及地瓜RDK-X5与犀牛派X1开发板控制教程/03RDK-X5连接lerobot机械臂进行遥操作.md)、[传感器选型](03-机器人硬件、lerobot及地瓜RDK-X5与犀牛派X1开发板控制教程/06传感器选型与数据采集.md)、[执行器原理](03-机器人硬件、lerobot及地瓜RDK-X5与犀牛派X1开发板控制教程/05执行器原理与选型.md)、[阿加犀开发板实战](03-机器人硬件、lerobot及地瓜RDK-X5与犀牛派X1开发板控制教程/08犀牛派X1系统准备.md) | ✅    |
| **4. 软件基础设施** | ROS/ROS2 通信机制、[Build123d / Text-to-CAD / ForgeCAD / Shape Your Body 机器人设计](./21-机械臂和机器人设计/README.md)、[FlashLib 高速机器学习库](./11-其他辅助工具/FlashLib高速机器学习库.md)、[其他辅助工具](./11-其他辅助工具/README.md)、AutoCAD/SolidWorks 基础                   | 🚧    |

  ### 二、核心技术 - 给机器人装上大脑

  | 章节                   | 关键内容                                       | 状态 |
  | :--------------------- | :--------------------------------------------- | :--- |
  | **5. 计算机视觉 (CV)** | [目标检测 (YOLO)](./04-具身场景的计算机视觉、3D重建/02-抓取注意力热图.md)、[视觉语言定位 (Locate Anything)](./04-具身场景的计算机视觉、3D重建/04-Locate-Anything视觉语言定位.md)、[图像分割 (SAM)](./04-具身场景的计算机视觉、3D重建/01-sam和深度估计.md)、[视频流式三维重建 (LingBot-Map)](./04-具身场景的计算机视觉、3D重建/03-LingBot-Map视频流式三维重建.md)、[DepthART 轻量单目深度估计](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/10DepthART轻量单目深度估计/README.md)、[LTX Alpha Gen 视频抠像与透明合成](./04-具身场景的计算机视觉、3D重建/05-LTX-Alpha-Gen视频抠像与透明合成.md)、6D 位姿估计   | ✅    |
  | **6. 运动与控制**      | 路径规划 (A*/RRT)、轨迹优化、PID 与 MPC 控制、模仿学习 (IL)、[hiRobot 与 hiWBC 控制部署](./07-机器人操作、运动控制/04-hiRobot与hiWBC统一部署/README.md)、[ACT复现](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/04mujoco复现ACT、Pi0、SmolVLA/3.train.ipynb)、[Booster K1 网页 MuJoCo 本机部署与 AMP 训练](./07-机器人操作、运动控制/Locomotion/02-BoosterK1-mjlab-AMP/README.md)、[PHP 人形跑酷与视觉策略](./07-机器人操作、运动控制/Locomotion/04-PHP人形跑酷/README.md)、[DribbleAMP 人形机器人足球带球](./07-机器人操作、运动控制/Locomotion/09-DribbleAMP人形机器人足球带球/README.md)、[MotionBricks 与 CrowdBricks 实时动作生成](./07-机器人操作、运动控制/Locomotion/10-MotionBricks与CrowdBricks实时动作生成/README.md)、[第一视角手部到机器人动作重定向](./07-机器人操作、运动控制/Manipulation/02-MANO第一视角到机器人动作重定向/README.md)、[Hand-Eye 标定](./02-机器人基础和控制、手眼协调/补充01手眼协调.md)、AnyGrasp 抓取算法、灵巧手操作   | 🚧    |
  | **7. 强化学习 (RL)**   | [NimCritic 与机器人过程奖励](./05-具身场景的深度和强化学习/09-NimCritic与机器人过程奖励/README.md)、[UniSuperMimic 全身动作跟踪](./07-机器人操作、运动控制/Locomotion/08-UniSuperMimic世界模型全身动作跟踪/README.md)、 [果蝇连接组与机械臂控制](./07-机器人操作、运动控制/Manipulation/03-果蝇连接组与机器人控制/README.md)、 [AssembleNIST 精密装配与强化学习](./07-机器人操作、运动控制/Manipulation/01-AssembleNIST精密装配与强化学习/README.md)、 [HIL-SERL 人机协同强化学习与 MuJoCo 插孔](./05-具身场景的深度和强化学习/08-HIL-SERL人机协同强化学习与MuJoCo插孔/README.md)、[多机器人PPO/SAC 算法详解](./05-具身场景的深度和强化学习/01多机器人搬运家具强化学习.md)、[Robots That Know What to Ask 奖励对齐](./05-具身场景的深度和强化学习/04-Robots-That-Know-What-to-Ask奖励对齐导读/README.md)、[UniLab + MotrixSim state-based RL 训练](./10-具身智能其他仿真工具及仿真前沿/11UniLab-MotrixSim异构RL训练/README.md)、Isaac Gym 并行训练实战、[MorphMimic 跨人形机器人动作跟踪](./07-机器人操作、运动控制/Locomotion/04-MorphMimic跨人形机器人世界模型与动作跟踪/README.md) | ✅    |
  | **8. 仿真环境**        | [Isaac Lab 3.0 多后端与柔体操作](./10-具身智能其他仿真工具及仿真前沿/16-IsaacLab3多后端与柔体操作/README.md)、Isaac Sim 高级渲染、[MuJoCo 物理引擎下OMY/Nova5/Franka机械臂和ACT/Pi0/SmolVLA算法复现](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/04mujoco复现ACT、Pi0、SmolVLA)、[Genie-Sim3教程](./10-具身智能其他仿真工具及仿真前沿/08GenieSim3配置.md)、[MotrixSim PBR teaser 渲染体验](./10-具身智能其他仿真工具及仿真前沿/11UniLab-MotrixSim异构RL训练/README.md#7-扩展体验motrixsim-pbr-teaser-渲染器)、[HumanoidMimicGen 全身规划数据生成](./10-具身智能其他仿真工具及仿真前沿/12HumanoidMimicGen全身规划数据生成导读/README.md)、[PhysicsNeMo 物理 AI 求解器](./10-具身智能其他仿真工具及仿真前沿/13-PhysicsNeMo物理AI求解器导读/README.md) | ✅    |

  ### 三、具身大脑 - 前沿论文复现与真机部署

| 章节                  | 关键内容                                    | 状态 |
| :-------------------- | :------------------------------------------ | :--- |
| **9. 具身智能benchmark和数据讲解** | [LIBERO](./09-具身智能数据及评估基准benchmark/01-libero.md)、[SimplerENV](./09-具身智能数据及评估基准benchmark/02-simplerenv.md)、[Ego2Robot 第一视角视频转机器人数据](./09-具身智能数据及评估基准benchmark/05-Ego2Robot第一视角人类视频转机器人数据/README.md)       | ✅    |
| **10. VLA 大模型**    | [AIRBOT P7 × Force-VLA 水墨绘画与导纳力控实战](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/23-Force-VLA水墨绘画与导纳力控实战/README.md)、[RoboAPI 云端动作模型与仿真实测](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/22-RoboAPI云端动作模型与RoboLab仿真实测/README.md)、[SmolVLA 训练和部署](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/01SmolVLA-LIBERO/01SmolVLA-libero.md)、[OpenVLA部署](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/02OpenVLA复现/02openvla复现.md)、[DiT4DiT-LIBERO 训练与评估](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/05DiT4DiT-LIBERO/01DiT4DiT-LIBERO训练与评估.md)、[RT-1 / RT-2 / RT-X 论文解读与代码分析](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/03RT系列论文解读与代码分析/01RT系列论文解读与代码分析.md)、[EventVLA 视觉证据记忆](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/06EventVLA视觉证据记忆导读/README.md)、[WALL-OSS 开源 VLA 模型](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/07WALL-OSS开源VLA模型导读/README.md)、[WALL-X 工程框架导航](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/08WALL-X开源工程框架导航/README.md)、[3DVLA 三维空间实例增强 VLA](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/09-3DVLA三维空间实例增强VLA导读/README.md)、[PhysBrain 1.0 物理常识增强 VLA](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/10-PhysBrain物理常识增强VLA导读/README.md)、[PRTS 强化学习原生 VLA](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/11-PRTS强化学习原生VLA导读/README.md)、[Galaxea G0.5 自回归 VLA](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/12-Galaxea-G0.5自回归VLA导读/README.md)、[Dexora 高自由度双臂灵巧 VLA](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/13-Dexora高自由度双臂灵巧VLA导读/README.md)、[LWD 真机机群强化学习](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/14-LWD真机机群强化学习导读/README.md)、[VisualThink-VLA 视觉证据推理](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/15-VisualThink-VLA视觉证据推理导读/README.md)、[Agentic-VLA 在线适应](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/16-Agentic-VLA在线适应导读/README.md)、[Dexbotic-RLinf 工程化 VLA 后训练](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/17-Dexbotic-RLinf工程化VLA后训练导读/README.md)、[DM0.5 高性能推理与 OpenDM](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/18-DM0.5高性能推理与OpenDM导读/README.md)、[EVA-Client 真机部署与评测](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/19-EVA-Client真机部署与评测工程导航/README.md)、[TurboVLA 轻量 VLA 精读](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/21-TurboVLA轻量视觉语言动作模型精读/README.md) 、[SmolWAM 轻量世界动作模型](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/12SmolWAM轻量世界动作模型/README.md) | ✅    |
| **11. 具身世界模型** | [LeWM 世界模型分析解读与实验复现](./17-具身世界模型/Leworldmodel分析解读与实验复现/Leworldmodel分析解读与实验复现.md)、[RAW-Dream 任务无关世界模型强化 VLA 导读](./17-具身世界模型/RAW-Dream任务无关世界模型强化VLA/README.md)、[WoG 条件空间世界模型导读](./17-具身世界模型/WoG条件空间世界模型导读/README.md)、[WALL-WM 事件级世界动作模型](./17-具身世界模型/WALL-WM事件级世界动作模型导读/README.md)、[RoboDream 可组合世界模型数据合成导读](./17-具身世界模型/RoboDream可组合世界模型数据合成导读/README.md)、[Gamma-World 多智能体世界模型](./17-具身世界模型/Gamma-World多智能体世界模型导读/README.md)、[BWM 动作条件世界模型](./17-具身世界模型/BWM动作条件世界模型导读/README.md)、[τ0-WM 统一视频-动作世界模型](./17-具身世界模型/tau0-WM统一视频动作世界模型导读/README.md)、[GE-Sim 2.0 闭环视频世界模拟器](./17-具身世界模型/GE-Sim-V2闭环视频世界模拟器导读/README.md)、[SmolWAM 轻量世界动作模型](./06-策略抓取或抓取VLA/大模型控制、VLA、VLM/12SmolWAM轻量世界动作模型/README.md) | ✅    |
| **12. 导航与主动感知**    | [VLN概念基础](./08-具身导航及VLN/03前沿VLN复现/01VLNCE/02ETPNav代码复现.md)、[ETPNav](./08-具身导航及VLN/03前沿VLN复现/01VLNCE/02ETPNav代码复现.md)、[NBS 主动感知路径规划](./08-具身导航及VLN/03前沿VLN复现/03-主动感知NBS导读/README.md)  | ✅    |
| **13. 综合项目复现** | [无人机多模态LLM导航](./13-其他前沿项目复现/无人机大模型+Groundingdino实践/无人机多模态大模型.md)| ✅    |

  ### 四、专题组队学习 - 面向活动组织与专题共学

| 专题 | 关键内容 | 状态 |
| :--- | :--- | :--- |
| **OpenClaw 家庭物资助手（囤囤钳 TuntunClaw）** | [专题首页](./16-专题组队学习/02-OpenClaw家庭物资助手/README.md)、[OpenClaw 与飞书接入](./16-专题组队学习/02-OpenClaw家庭物资助手/README_02_OpenClaw与飞书接入.md)、[库存与多维表格同步](./16-专题组队学习/02-OpenClaw家庭物资助手/README_03_库存与多维表格同步.md)、[实物现场版与真机演示](./16-专题组队学习/02-OpenClaw家庭物资助手/README_05_实物现场版与真机演示.md) | ✅ |
| **星海图 G0.5 仿真复现专题** | [专题首页](./16-专题组队学习/10-星海图G0.5仿真复现专题/README.md)、[双手弹琴](./16-专题组队学习/10-星海图G0.5仿真复现专题/01-双手弹琴.md)、[叠衣服与桌面整理](./16-专题组队学习/10-星海图G0.5仿真复现专题/02-叠衣服与桌面整理.md)、[万圣节收纳](./16-专题组队学习/10-星海图G0.5仿真复现专题/03-万圣节收纳.md) | ✅ |
| **Aura 交互机器人与具身 Agent** | [14 天组队学习](./16-专题组队学习/09-Aura交互机器人与具身Agent专题/README.md)、[SDK 与视觉](./16-专题组队学习/09-Aura交互机器人与具身Agent专题/01-学习资料/02-SDK遥测相机与视觉工作台.md)、[同家庭三罐任务与完整多视角视频](./16-专题组队学习/09-Aura交互机器人与具身Agent专题/视频目录.md) | ✅ |
| **Jumper 螃蟹机器人专题** | [专题首页](./16-专题组队学习/07-Jumper螃蟹机器人专题/README.md)、[三足行走](./16-专题组队学习/07-Jumper螃蟹机器人专题/03-Notebook/03_动作训练与评估.ipynb)、[跳跃](./16-专题组队学习/07-Jumper螃蟹机器人专题/03-Notebook/06_跳跃_参考动作训练与评估.ipynb)、[舞蹈](./16-专题组队学习/07-Jumper螃蟹机器人专题/03-Notebook/07_舞蹈_参考动作训练与评估.ipynb) | ✅ |
| **19. Datawhale 每月组队学习路径** | [具身智能零基础入门 v6](./19-Datawhale每月组队学习/06组队学习路径v6.md)、[v5 旧版路径](./19-Datawhale每月组队学习/05组队学习路径v5.md) | ✅ |
| **16. 达摩院组队学习专题** | [专题导航](./16-专题组队学习/01-达摩院组队学习/README.md)、[Task01 理论与趋势](./16-专题组队学习/01-达摩院组队学习/Task%2001_理论与趋势.md)、[Task02 技术透视](./16-专题组队学习/01-达摩院组队学习/Task%2002_技术透视.md)、[Task03 演示实操](./16-专题组队学习/01-达摩院组队学习/Task%2003_详细演示实操%20-%20从想法到实现.md)、[Task04 总结分享](./16-专题组队学习/01-达摩院组队学习/Task%2004_总结分享.md) | ✅ |

  ## 🛠️ 环境要求

  在开始之前，请确保你的开发环境满足以下基础要求（不同子项目复现可能略有不同，请参考各自项目的readme，我们会通过conda或mamba环境实现）：

  - **Python**: 3.8+
  - **GPU**: 推荐 NVIDIA RTX 3060+ (用于 Isaac Sim 渲染与 RL 训练)
  - **OS**: Ubuntu 20.04 / 22.04 (推荐)
  - **Core Libs**:
    - `MuJoCo` (物理引擎)
    - `Isaac Sim` (Nvidia 仿真平台，需要IsaacSim配置时我们会为大家提供预安装的一键启动镜像)

  ## 🤝 参与贡献

  我们非常欢迎社区的贡献！无论是修复 Bug、补充文档，还是提交新的复现代码！

  

## 贡献者名单（教程部分）

| 姓名            | 职责                     | 简介           | GitHub                                                 |
| --------------- | ------------------------ | -------------- | ------------------------------------------------------ |
| Ethan-Chen-plus | 项目负责人               | 中国科学院大学 | [@Ethan-Chen-plus](https://github.com/Ethan-Chen-plus) |
| YYPro           | 第1、2、3、4章贡献者     | 中国科学院大学 | [@YYpro](https://github.com/Suibian-YY-pro)            |
| 李昀迪          | 第2、8、13章贡献者       | 北京科技大学   | [@muzilyd](https://github.com/muzilyd)                 |
| 张天一          | 第8章贡献者              | 北京工业大学   | [@GodoneZ](https://github.com/GodoneZ)                 |
| 陈可为          | 第5、6、7、9、10章贡献者 | 中国科学院大学 | [@Ethan-Chen-plus](https://github.com/Ethan-Chen-plus) |
| 霍海杰          | 第1章贡献者             | 佛山大学      | [@howe12](https://github.com/howe12) |

  **其他贡献者风采（补充相关资源、单独push readme子教程、文档挑错）：**

  感谢以下小伙伴的参与和贡献：howe, Miles, 麦芒, HAO, [zhangningboo](https://github.com/zhangningboo)，[机智流硬件冷小莫](1412195676@qq.com)，[icarried](https://github.com/icarried)[修复雅可比矩阵文档](https://github.com/datawhalechina/every-embodied/issues/29) , [PeterH0323-贡献RDKx5入门教程](https://github.com/PeterH0323) 

  **英文教程翻译者贡献：**

我们同时准备了[英文部分](./en)的教程，感谢如下小伙伴的贡献：Lune、刘远洋、苏家煜、梁坚斌

  <div align=center style="margin-top: 30px;">
    <a href="https://github.com/datawhalechina/every-embodied/graphs/contributors">
      <img src="https://contrib.rocks/image?repo=datawhalechina/every-embodied" />
    </a>
  </div>

  ## Star History

  [![Star History Chart](https://api.star-history.com/svg?repos=datawhalechina/every-embodied&type=date&legend=top-left)](https://www.star-history.com/#datawhalechina/every-embodied&type=date&legend=top-left)

  ## 📬 联系我们

  <div align=center>
  <p>如果你发现教程有 Bug，或者有任何想要交流、学习、讨论、吐槽的具身智能内容，或者有更 High-level 的 Idea，别让它只停留在你的神经元里！扫码直连微信交流群（Every-Embodied读者交流2群），一起为具身智能‘注入灵魂’。</p>
  <img src="./assets/wechat.png" width="180" height="180">
  <p>扫描下方二维码关注公众号：Datawhale</p>
  <img src="https://raw.githubusercontent.com/datawhalechina/pumpkin-book/master/res/qrcode.jpeg" width="180" height="180">
  <p>
    <a href="https://datawhale-eai.feishu.cn/wiki/QvxQwV2Qyij1NakV9IdcjTl1nJd">📚 飞书知识库</a> | 
    <a href="https://www.datawhale.cn/learn/summary/258">🌐 官方网站</a>
  </p>


  </div>

  ## 📄 LICENSE

  <div align="center">
  <a rel="license" href="https://creativecommons.org/licenses/by/4.0/">
    <img alt="CC BY 4.0 License" style="border-width:0" src="https://img.shields.io/badge/license-CC--BY%204.0-lightgrey" />
  </a>
  <br />
  本项目文档与教程内容采用 <strong>Creative Commons Attribution 4.0 International (CC BY 4.0)</strong> 许可协议。
  <br />
  你可以自由分享与改编本项目内容，但需保留来源署名。详细条款见 <a href="LICENSE">LICENSE</a>。
  </div>




