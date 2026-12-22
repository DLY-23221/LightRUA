# LightRUA 开发与测试

[项目首页](../README.md) · [部署指南](deployment.md)

## 跟着一条任务读代码

以「找一间会议室，回来，再去一次刚才找到的会议室」为例。网页的「任务控制」用内置场景演练，入口在 [mission.py](../lightRUA/mission.py)。研究现场执行请从 [live.py](../lightRUA/live.py) 和以下模块开始。两条执行路径分别测试。

| 关键问题 | 实现入口 | 建议检查 |
| --- | --- | --- |
| 如何把中文变成步骤 | [planner.py](../lightRUA/planner.py) · [turns.py](../lightRUA/turns.py) | 本地解析与转向指令是否保留用户指定的顺序 |
| 「刚才那间」如何关联 | [task_graph.py](../lightRUA/task_graph.py) · [site_memory.py](../lightRUA/site_memory.py) | 区分任务中的步骤引用、场地中的地点编号和当前观测 |
| 谁来选择技能 | [skill_tree.py](../lightRUA/skill_tree.py) · [rua_runtime.py](../lightRUA/rua_runtime.py) | 行为树在阶段边界选择技能，Open-RUA 执行并发布事件 |
| 怎样识别和跟踪 | [vocabulary.py](../lightRUA/vocabulary.py) · [instance.py](../lightRUA/instance.py) · [arrival.py](../lightRUA/arrival.py) | 同类物体、目标被遮挡、看到目标但尚未接近 |
| 如何把旧地图用到新任务 | [atlas.py](../lightRUA/atlas.py) · [relocalize.py](../lightRUA/relocalize.py) · [location_belief.py](../lightRUA/location_belief.py) | 变换来自哪个里程坐标系，是否有足够的对应关系 |
| 怎样返回起点 | [route_grid.py](../lightRUA/route_grid.py) · [trail.py](../lightRUA/trail.py) · [navigation.py](../lightRUA/navigation.py) | 对比自由返程和用户明确要求原路返回的行为 |
| 如何处理目标丢失 | [exploration.py](../lightRUA/exploration.py) · [recovery_plan.py](../lightRUA/recovery_plan.py) | 观察点、恢复动作和原任务的衔接 |
| 一条路线如何变成运动 | [streams.py](../lightRUA/streams.py) · [course.py](../lightRUA/course.py) · [drive.py](../lightRUA/drive.py) | 区分模型路点、速度请求、底盘应答和实际反馈 |
| 怎样绘制地图 | [mapping.py](../lightRUA/mapping.py) · [environment.py](../lightRUA/environment.py) · [spatial.js](../lightRUA/static/spatial.js) | 二维坐标、通路证据和三维渲染各自的数据来源 |

想给系统加技能，可以先阅读 `task_graph.CAPABILITIES` 中的前置条件和预期状态，再检查行为树能否选中它、执行层能否记录结果。给成功、失败和中断各写一条模拟用例，尤其要确认恢复原任务时没有跳过当前步骤。

## 离线回归

按[快速开始](../README.md#快速开始)准备环境。除特别说明，以下命令均在 `lightRUA/` 目录执行。部分测试会打开本机回环端口，不需要真实相机、凭据或运动控制。

```bash
.venv/bin/python -B -m unittest discover -s tests
.venv/bin/python -B -m unittest discover -s tests -p 'test_home_navigation.py' -v
```

基础环境会跳过可选的 MuJoCo 和 scikit-learn 测试。需要完整评测时，把依赖安装到单独的目录，仅在运行测试的进程里启用。

```bash
.venv/bin/python -m pip install --no-deps --target .runtime/research/deps \
  -r offline/evaluation/requirements.txt
PYTHONPATH=.runtime/research/deps .venv/bin/python -B -m unittest discover -s tests
PYTHONPATH=.runtime/research/deps .venv/bin/python -B sim_stress.py --count 20
```

[压力测试](../lightRUA/sim_stress.py)用平面运动模型注入反馈中断、遮挡、朝向误差、偏移和绕行。所得表现只反映仿真场景。根目录的 [test_as2w_lightnav.py](../test_as2w_lightnav.py) 另测独立命令行客户端，需要在能导入机器人 SDK、LightNav 源码、NumPy 与 websockets 15 的环境中运行 `python -B -m unittest test_as2w_lightnav`，其中设备与网络均为模拟对象。

### 网页测试

在独立的 `18060` 端口启动测试实例。它使用内存数据库，关闭实机控制，不使用日常控制台的 `8060` 端口。

```bash
.venv/bin/python -B tests/preview_server.py
```

另开终端，在 `lightRUA/` 下使用 Node.js 运行以下命令。测试覆盖演练、指令切换、任务记录、接口页面和移动端布局。完成后退出上述测试服务。

```bash
npm install --prefix .runtime/browser --no-save playwright-core@1.55.0 @sparticuz/chromium@140.0.0
NODE_PATH="$PWD/.runtime/browser/node_modules" node tests/browser.cjs
```

网页脚本和样式位于 [static](../lightRUA/static)。只有修改 Three.js 查看器或前端依赖时才需要执行 `sh offline/environment/build.sh`。

## 历史回放

实机记录保存在 `.runtime/places.db`，演练记录保存在 `.runtime/missions.db`。新安装的控制台没有历史现场数据。选择同一个场地有助于检索旧记录，跨任务使用几何位置还取决于重定位结果。

1. 在「任务记录」找到要分析的实机记录。核对分段、模型建议、实际请求、停车反馈和现场结果。
2. 在「现场导航」的路线回放中选择一趟包含去程与返程的记录。记下任务编号和去程最后一帧编号。去程结束后应留有独立的返程样本。
3. 如需生成离线对照，按提示填入自己的编号。此命令不调用相机或底盘。

```bash
read -rp '任务编号或唯一前缀 ' RUN
read -rp '去程末帧编号 ' THROUGH
.venv/bin/python -B replay_route.py --run "$RUN" --through "$THROUGH" --model none
```

启用 LoTIS 对照需要按[部署指南](deployment.md#lotis-反向路线定位)准备权重。对照时重点看朝向变化后的错配、经过终点后是否继续发送速度请求、视觉与里程冲突发生在哪一段。

[dataset.py](../lightRUA/dataset.py) 支持按任务导出样本和汇总评测。分开记录同一起点、不同起点和新场地。未现场核实的结果保留为未知。系统显示完成、现场确认到达、无碰撞、无人工接管分别记录。遥操数据仅供离线研究。

## 在线与离线的边界

- [Open-RUA](https://github.com/Open-RUA/uni-robot-agent) 的技能、执行器和事件接口用于运行时。任务状态和空间记录由本机保存。
- [OpenNavMap](https://github.com/RPL-CS-UCL/OpenNavMap) 和 [CROSS](https://github.com/jiaming-ai/CROSS) 的互操作评估入口是 [validate_maps.py](../lightRUA/validate_maps.py)，需另行安装上游工程及其依赖。这些离线验证没有部署上游完整 ROS 或 GPU 定位栈。
- [benchmark_language.py](../lightRUA/benchmark_language.py) 用于本地语言模型实验，与默认云端辅助路径分开。
- 提交变更前用 `git diff --cached --name-only` 核查文件。运行目录、虚拟环境、场地照片、密钥、原始遥操样本和模型权重都应留在本机。共享故障报告前请去掉现场标识和私密信息。
