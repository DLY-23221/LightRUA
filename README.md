<div align="center">

<img src="docs/media/lightrua.jpg" width="100%" alt="LightRUA 3.0 · 宇树 As2-W EDU 单目视觉导航与长期空间记忆">

**[快速开始](#快速开始)　·　[实机记录](#实机记录)　·　[系统架构](#系统架构)　·　[部署指南](docs/deployment.md)　·　[开发与测试](docs/development.md)**

</div>

# LightRUA

LightRUA 是面向宇树 **As2-W EDU** 的中文导航研究项目。它用一颗前视 RGB 相机、底盘里程和 IMU 执行多阶段指令，在本机保存地点和目标实例，供下一次任务检索。封面采用[宇树官方 As2-W 系列产品图](https://www.unitree.com/As2-W/)。

> 找到一间会议室，回来，再去一次刚才找到的那间会议室。

这条指令里最关键的是「刚才那间」。第一次到达后，系统把地点编号绑定到任务步骤。返程使用本次出发位姿，重访时复用已绑定的编号。打开网页演练，可以逐步查看它如何记录会议室、回到入口，再找到同一间房。

| 想做什么 | 从哪里开始 |
| --- | --- |
| 在电脑上试用任务分解、切换和重访 | [本地演练](#快速开始)，无需显卡、机器人或云端密钥 |
| 接入前视相机，查看导航预测 | [实机环境与只读预览](docs/deployment.md) |
| 研究重定位、目标跟踪或自主返程 | [源码导读和回归用例](docs/development.md) |
| 复盘一趟任务，区分预测、运动请求和实际反馈 | [历史回放与评测](docs/development.md#历史回放) |

## 快速开始

以 Linux、Python 3.11 和 Bash 为例。安装依赖后，内置演练可在本机完成。

```bash
git clone https://github.com/DLY-23221/LightRUA.git
cd LightRUA/lightRUA
python3.11 -m venv .venv
.venv/bin/python -m pip install --no-deps -r requirements.lock
.venv/bin/python -B server.py --read-only
```

打开 **[127.0.0.1:8060](http://127.0.0.1:8060/)**，在「任务控制」选择「寻找会议室，返回后再去一次」。观察地图上的路线和右侧任务进度，在「任务记录」查看执行过程。退出时在终端按 `Ctrl+C`。

<p align="center"><img src="docs/media/console.png" width="94%" alt="任务控制台截图，演练中已找到会议室 R1，接下来返回走廊"></p>

**图为模拟场地。** 演练使用内置任务和地图，不会驱动底盘。连接相机和运行 LightNav 属于「现场导航」，需要另行配置环境。

## 实机记录

### 两站之间，机器狗实际走了哪条路？

下图把一次实机任务中从出发到首次返程的 33 个关键帧投影到平面。橙点按路径长度回放，时间经过压缩。实线是去程，虚线是返程。两条线有大段重叠，返程末帧和出发点之间也存在偏差。

![实机里程轨迹动画，依次经过两站，沿部分重合路线回到出发点附近](docs/media/route.svg)

这段记录只展示选取的往返片段，后续重访未完成。轨迹来自相对里程估计，可能漂移。系统能根据起点方位和已有地图规划返程，实机仍可能绕行、沿来路返回或提前停下。

### 从前视画面到三维点云

下面是另一段实机采集的重建结果。用 PyCOLMAP 估计多视角几何，再融合单目深度，按高度重新着色。蓝色较低，黄色较高。画面中包含 **87,832 个点**。可在本机控制台切换二维地图与三维视图。

![实机多视角重建点云，颜色对应相对高度](docs/media/environment.jpg)

单目重建可能出现空洞和虚假墙面。三维点云供观察和复盘，规划使用独立的通路与地图证据。**当前版本仍有目标越过、误匹配和碰撞风险。实机运行需要现场监护与随时可用的遥控接管。** 详见[部署前检查](docs/deployment.md#现场检查)。

## 系统架构

![中文架构图，网页下达任务，本地规划器结合视觉、长期记忆和行为树选择技能，通过导航控制器连接底盘](docs/media/architecture.svg)

- **规划与执行**　优先在本地解析任务、确定指代关系。Unified Planning 处理技能前置条件，py_trees 选择执行分支，Open-RUA 调度技能并记录结果。复杂语义或图像歧义可交给千问。
- **局部导航**　[LightNav-0.5](https://github.com/lightorigins/LightNav-0.5) 负责视觉语言导航和人物跟随。控制器利用短时轨迹与里程反馈调整方向。场地地图为重访、返程和主动观察提供路径依据。
- **场地记忆**　分开保存目标位置、观察位置和到访记录。跨任务使用历史位置前先估计坐标变换。发现多个外观相似的目标时，保留实例区分。
- **实验与回放**　按任务追踪模型预测、技能调用和底盘反馈。遥操样本供离线训练与分析，公开仓库不含现场数据库、遥操记录、API 密钥和模型权重。

## 相关项目与资料

感谢 [Open-RUA](https://github.com/Open-RUA/uni-robot-agent)、[LightNav](https://github.com/lightorigins/LightNav-0.5)、[Unitree SDK2 Python](https://github.com/unitreerobotics/unitree_sdk2_python)、[py_trees](https://github.com/splintered-reality/py_trees)、[Unified Planning](https://github.com/aiplan4eu/unified-planning)、[LoTIS](https://github.com/KTH-RPL/lotis) 和 [COLMAP](https://github.com/colmap/colmap)。首页编排参考了 [Visual Navigation Transformer](https://github.com/robodhruv/visualnav-transformer) 的机器人项目展示方式。

各组件的使用范围、获取方式与随附许可见[依赖与素材说明](docs/deployment.md#依赖与素材)。
