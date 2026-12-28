<div align="center">

<img src="docs/media/lightrua.svg" width="100%" alt="LightRUA · 单目视觉与长期空间记忆 · 连续多阶段长程导航任务">

**[实机运行](#实机运行)　·　[系统架构](#系统架构)　·　[模拟演练](#模拟演练)　·　[实机部署](#实机部署)　·　[开发与测试](docs/development.md)**

</div>

# LightRUA

LightRUA 是面向宇树 **As2-W EDU** 的单目视觉导航系统。它结合前视 RGB、底盘里程和 IMU，将中文指令拆解为可执行的导航任务，并按场地保存地点、目标实例和通行路线。

> 找到一间会议室，回来，再带我去刚才找到的那间会议室。

首次到达时，系统将会议室绑定到一个地点编号。返回时以本次出发位姿为目标。收到重访指令后，Agent 根据同一编号检索观察位置和历史路线，区分场地中名称相同的会议室。

## 实机运行

### 多目标导航

> 前往绿植立柱，再到红色灭火器旁，最后返回起点并恢复出发朝向。

<p align="center">
  <img src="docs/media/map-2d.gif" width="49%" alt="控制台二维环境地图，显示通行栅格、目标位置和实机轨迹">
  <img src="docs/media/map-3d.gif" width="49%" alt="控制台三维环境地图，显示实机采集的彩色点云和导航轨迹">
</p>

实机记录在 LightRUA 4.0 控制台中回放，同步展示前视画面、底盘反馈和任务进度。

<p align="center"><img src="docs/media/navigation.webp" width="100%" alt="多目标导航控制台回放，从前视相机观察目标接近、返程与朝向恢复"></p>

### 人物跟随

> 一直跟随穿深色牛仔裤的人。

左侧显示行走轨迹、前视画面与底盘反馈，右侧显示跟随指令及执行状态。

<p align="center"><img src="docs/media/tracking.webp" width="100%" alt="人物跟随实机回放，展示运动轨迹、前视画面和跟随状态"></p>

### 自主探索与目标搜索

**寻找会议室入口**　机器人绕过立柱，沿玻璃隔断移动，转向敞开的房门。下方为搜索与接近入口的实机片段。

<p align="center"><img src="docs/media/exploration.webp" width="100%" alt="在前视画面中沿玻璃隔断搜索会议室入口"></p>

**搜索小车**　机器人在墙边调整观察方向。控制台同步显示重规划记录、航向变化和局部导航指令。

<p align="center"><img src="docs/media/search.webp" width="100%" alt="小车搜索实机片段，机器人调整视角，车辆进入前视画面"></p>

### 三维重建

<p align="center"><img src="docs/media/reconstruction.webp" width="100%" alt="环绕展示实机采集的室内彩色点云，可从不同方向观察通道、立柱和绿植"></p>

LightRUA 使用 [PyCOLMAP](lightRUA/mapping.py) 匹配不同视角下的特征点，估计相机位姿和稀疏三维结构，再结合底盘里程恢复场景尺度。随后，系统利用稀疏点的深度校准 Depth Anything V2 的单目深度估计，将像素投影到三维空间。经过[多视角一致性检查与体素融合](lightRUA/environment.py)，得到三维地图。

## 系统架构

![LightRUA 4.0 的任务规划、Agent Harness、长期空间记忆与导航控制](docs/media/architecture.svg)

| 模块 | 主要功能 | 实现 |
| --- | --- | --- |
| 任务规划 | 解析中文指令，绑定目标实例并确定步骤依赖 | [本地任务图](lightRUA/task_graph.py) · Unified Planning · [Qwen4-Max](lightRUA/adapters.py) |
| 技能执行 | 选择导航、跟随和恢复动作，记录执行结果 | [行为树](lightRUA/skill_tree.py) · [Open-RUA](lightRUA/rua_runtime.py) |
| Agent Harness | 评估目标接近程度与搜索覆盖范围，根据执行反馈调整策略 | [进度监测](lightRUA/harness.py) · [任务执行](lightRUA/mission_runtime.py) · [执行审计](lightRUA/agent_audit.py) |
| 空间记忆 | 按场地维护地点、目标实例、通路与历史经验 | [场地记忆](lightRUA/site_memory.py) · [地图配准](lightRUA/atlas.py) · [经验检索](lightRUA/experience.py) |
| 路径规划 | 结合稠密地图、实走轨迹和通行代价规划路线 | [场地底图](lightRUA/dense_nav.py) · [代价地图](lightRUA/route_grid.py) |
| 导航与控制 | 预测局部轨迹，结合前视观测与里程反馈跟踪路点 | [LightNav](https://github.com/lightorigins/LightNav-0.5) · [近场监测](lightRUA/near_field.py) · [运动控制](lightRUA/motion_runtime.py) |

## 模拟演练

在 Linux 和 Python 3.11 环境中即可运行。模拟演练无需机器人、独立显卡或云端账号。

```bash
git clone https://github.com/duopeng1999/LightRUA.git
cd LightRUA/lightRUA
python3.11 -m venv .venv
.venv/bin/python -m pip install --no-deps -r requirements.lock
.venv/bin/python -B server.py --read-only
```

打开 [Web 控制台](http://127.0.0.1:8060/)，在侧栏选择「演练」，点击「寻找会议室，返回后再去一次」，再点击「开始演练」。地图和任务进度同步展示探索、返回与重访过程。

<p align="center"><img src="docs/media/console.png" width="94%" alt="模拟演练控制台，机器人在会议室 R1 与起点之间执行往返任务"></p>

## 实机部署

实机运行使用 **As2-W EDU、前视 RGB 相机、配有 NVIDIA GPU 的 Linux 主机**。先完成上方控制台环境安装，再按[部署指南](docs/deployment.md)安装 [LightNav 与权重](docs/deployment.md#安装-lightnav)，配置 [Unitree SDK2 和 Cyclone DDS](docs/deployment.md#接入相机与里程)。复杂语义解析可选配[千问服务](docs/deployment.md#可选的千问视觉与语义服务)。

### 1. 连接设备

从仓库根目录执行。使用 `ip -br link` 确认与机器狗直连的网卡，将示例网卡名和 SDK 解释器路径替换为本机配置。

```bash
ip -br link
export LIGHTRUA_INTERFACE=enp129s0
export LIGHTRUA_SDK_PYTHON="$PWD/.venv-sdk/bin/python"
lightRUA/.venv/bin/python -B lightRUA/server.py --read-only
```

进入「现场导航」，选择场地，连接相机和里程。确认画面更新、底盘反馈正常后，点击「只读预览」。控制台按需启动本机 LightNav 服务，预览阶段不发送运动指令。

### 2. 启动实机任务

完成[现场检查](docs/deployment.md#现场检查)后，按 `Ctrl+C` 退出预览服务，在同一终端运行以下命令。

```bash
lightRUA/.venv/bin/python -B lightRUA/server.py --enable-drive
```

刷新 [Web 控制台](http://127.0.0.1:8060/)，在「现场导航」核对场地和任务，选择「实机任务」，按页面提示确认启动。结束后可在「记录」中查看执行时间线与决策依据。

## 开发资源

[部署与模型配置](docs/deployment.md) · [代码导读与离线测试](docs/development.md) · [历史回放](docs/development.md#历史回放) · [依赖与素材](docs/deployment.md#依赖与素材)

感谢 [Open-RUA](https://github.com/Open-RUA/uni-robot-agent)、[LightNav](https://github.com/lightorigins/LightNav-0.5)、[Unitree SDK2 Python](https://github.com/unitreerobotics/unitree_sdk2_python)、[py_trees](https://github.com/splintered-reality/py_trees)、[Unified Planning](https://github.com/aiplan4eu/unified-planning)、[LoTIS](https://github.com/KTH-RPL/lotis) 和 [COLMAP](https://github.com/colmap/colmap)。
