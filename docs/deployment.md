# As2-W EDU 部署指南

[项目首页](../README.md) · [开发与测试](development.md)

先按[模拟演练](../README.md#模拟演练)安装控制台环境。以下命令默认从仓库根目录 `LightRUA/` 执行。子目录 `lightRUA/` 存放控制台和任务引擎。

## 三个独立环境

| 路径 | 用途 | 使用条件 |
| --- | --- | --- |
| `lightRUA/.venv/bin/python` | Web 控制台、本地规划、CPU 视觉模块 | Python 3.11，支持模拟演练 |
| `.venv/bin/python` | LightNav、vLLM 和可选 LoTIS 进程 | 启动现场推理时准备 |
| `.venv-sdk/bin/python` | 相机、里程和底盘接口 | 实机使用，可用 `LIGHTRUA_SDK_PYTHON` 指向已有环境 |

`requirements.lock` 固定了本项目使用的 60 个包。安装时指定 `--no-deps` 可跳过 Open-RUA 声明的 Codex 与 Claude Agent SDK，这两个依赖不在当前执行路径中。因此 `pip check` 可能提示缺少它们。不要对 LightNav 环境套用这个精简参数。

## 安装 LightNav

先阅读 [LightNav-0.5 仓库](https://github.com/lightorigins/LightNav-0.5)及[模型说明](https://huggingface.co/LightOriginsHQ/LightNav-0.5)。使用 Python 3.11 和兼容 vLLM 0.19.1 的 NVIDIA 环境。以下命令会下载源码、依赖与权重。

```bash
git clone https://github.com/lightorigins/LightNav-0.5.git LightNav-0.5
git -C LightNav-0.5 apply --check ../patches/flashinfer-warmup.patch
git -C LightNav-0.5 apply ../patches/flashinfer-warmup.patch
python3.11 -m venv .venv
.venv/bin/python -m pip install -e './LightNav-0.5[vllm,video]'
.venv/bin/hf download LightOriginsHQ/LightNav-0.5 \
  --local-dir LightNav-0.5/checkpoints/LightNav-0.5
test -f LightNav-0.5/checkpoints/LightNav-0.5/eval_config.json
```

[补丁](../patches/flashinfer-warmup.patch)使启动脚本可以关闭一次额外的 FlashInfer 预热。应用前通过 `git apply --check` 检查补丁与上游 `vllm_utils.py` 的兼容性。

[启动脚本](../serve_lightnav.py)提供 8 GB 显存参考配置。它使用语言层 FP8、视觉层 BF16、eager 模式、单请求、2,048 token 上下文和 0.25 GiB 固定 KV 缓存。它会在临时目录调整历史采样，原权重目录保持不变。

控制台优先连接 `127.0.0.1:8050`，需要时会从根目录的 `.venv` 拉起推理进程。单独排查模型时，可以手动运行以下命令，等待日志出现 `READY`。

```bash
.venv/bin/python -B serve_lightnav.py --task vlnce
```

人物跟随使用 `--task tracking`，原始历史采样使用 `--original-history`。同一端口同时只能运行一个模型服务。由控制台管理进程时可自动切换任务。手动启动的进程需要自行退出和切换。

## 接入相机与里程

按 [Unitree SDK2 Python](https://github.com/unitreerobotics/unitree_sdk2_python) 的说明配置 Cyclone DDS 和对应机型的 SDK。先检查接口，尤其是 As2 运动客户端。若当前 SDK 缺少该模块，需要使用厂商提供的匹配版本。

```bash
export LIGHTRUA_SDK_PYTHON="$PWD/.venv-sdk/bin/python"
ip -br link
# 按实际接入机器人、链路为 UP 的有线网卡修改
export LIGHTRUA_INTERFACE=enp129s0
"$LIGHTRUA_SDK_PYTHON" -B - <<'PY'
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.as2.sport.sport_client import SportClient
from unitree_sdk2py.go2.video.video_client import VideoClient
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
print("SDK 模块导入成功")
PY
```

这段检查只导入模块。若 Cyclone DDS 安装在自定义目录，先按本机实际路径设置 `CYCLONEDDS_HOME`。相机与底盘进程共用这套网卡配置。`does not match an available interface` 通常需要先核对网卡名称和线缆状态。

## 可选的千问视觉与语义服务

模拟演练无需凭据。实机任务通过百炼 Responses API 调用 [Qwen4-Max](../lightRUA/adapters.py)，请求包含任务指令、关键帧和相关参考图，按服务商标准计费。默认采用自适应推理策略，针对任务规划、目标消歧和复杂恢复启用深度思考。高频观测使用非思考模式。

使用密钥管理器注入 `DASHSCOPE_API_KEY`，或在启动控制台的 Bash 终端临时输入。输入内容不会回显，也不会作为命令文本保存。

```bash
read -rsp '请输入百炼 API Key ' DASHSCOPE_API_KEY
echo
export DASHSCOPE_API_KEY
```

默认使用 `dashscope.aliyuncs.com`。使用北京工作空间专属域名时，可设置 `DASHSCOPE_WORKSPACE` 为工作空间 ID。[配置入口](../lightRUA/provider.py)只读取环境变量。退出控制台后可执行 `unset DASHSCOPE_API_KEY DASHSCOPE_WORKSPACE`。

## 现场检查

1. 在已配置好变量的终端，从根目录执行 `lightRUA/.venv/bin/python -B lightRUA/server.py --read-only`。打开 [控制台](http://127.0.0.1:8060/)，进入「现场导航」，检查前视画面、里程反馈和场地选择。
2. 使用「只读预览」查看模型预测与任务分解。预览会使用已配置的推理服务，禁用底盘运动。检查日志中是否有断流、目标混淆或模型不匹配。
3. 退出预览进程，再用 `lightRUA/.venv/bin/python -B lightRUA/server.py --enable-drive` 启动。核对任务后在网页点击确认。

**运行模式**　省略模式参数时默认开放实机入口。开发、回放与诊断使用 `--read-only`。控制台仅监听本机回环地址。

## 可选本地模型

本节命令在 `lightRUA/` 下执行。按使用场景选择模块，文件保存在 `.runtime/`。

| 功能 | 获取方式 |
| --- | --- |
| DINOv2 小型 INT8 地点检索 | `bash offline/vision/fetch.sh dino` |
| YOLO-World 与 CLIP 文本编码 | `bash offline/vision/fetch.sh world` |
| Depth Anything V2 Small 环境重建 | `sh offline/environment/fetch.sh` |
| 前视近场监测 · UINT8 | `sh offline/environment/fetch.sh uint8` |
| NanoTrack 视觉跟踪 | `sh offline/nanotrack/fetch.sh` |
| stella_vslam 离线对照 | `bash offline/stella/build.sh`，需要 CMake、C++17、OpenCV 开发包、Eigen、yaml-cpp、spdlog、SQLite、SuiteSparse、nlohmann-json 及 curl |

权重获取脚本在落盘前核对 SHA-256。请先查阅 [DINOv2](https://huggingface.co/onnx-community/dinov2-small)、[YOLO-World 导出模型](https://huggingface.co/Instemic/yolo-world-onnx)、[CLIP](https://huggingface.co/Xenova/clip-vit-base-patch32) 及 [Depth Anything V2](https://huggingface.co/onnx-community/depth-anything-v2-small) 对应的使用条款。

### 稠密场地底图

[导入工具](../lightRUA/import_site_scan.py) 使用同一次建图导出的彩色点云与相机配准数据。输入目录包含 `deliverables/indoor.ply`、`next/feat.db` 和 `next/tri2/`，其中 `tri2/` 保存 `names`、`obs`、`xyz`、`result` 与 `intrinsic`。

```bash
.venv/bin/python -B import_site_scan.py /path/to/survey
```

默认场地从 `.runtime/site-scan/` 读取底图、正射投影和定位索引。实机观测独立保存，配准后的地面与障碍证据参与路径规划。`LIGHTRUA_DENSE_NAV=0` 可关闭稠密底图对规划的影响。

### LoTIS 反向路线定位

从 `lightRUA/` 执行，使用根目录的推理环境。在实际使用前还需按所选版本的 LoTIS 和 DINOv3 说明补齐 Python 依赖。

```bash
mkdir -p .runtime/lotis
git clone https://github.com/KTH-RPL/lotis.git .runtime/lotis/lotis
git -C .runtime/lotis/lotis checkout c3724e06b5c10897ddbc791ce930b41a90c65379
git clone https://github.com/facebookresearch/dinov3.git .runtime/lotis/dinov3
git -C .runtime/lotis/dinov3 checkout 6876159a11b4df116f30f667f8c9888617df0751
../.venv/bin/hf download fnnBsch/lotis final_config.yaml --local-dir .runtime/lotis
.venv/bin/python -B fetch_lotis.py
```

再从 [Meta 官方申请页面](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/)获取 DINOv3 ViT-B/16 LVD-1689M，将 `dinov3_vitb16_pretrain*.pth` 放入 `.runtime/lotis/`。已有授权的用户也可参考 [replay_route.py](../lightRUA/replay_route.py) 中的 Hugging Face 目录加载方式。

## 依赖与素材

- [LightNav 的随附许可](../patches/LightNav-LICENSE.txt)对应补丁所涉及的上游项目。完整 LightNav、机器人 SDK、模型与第三方研究仓库由使用者分别安装。
- 控制台使用 [Leaflet](../lightRUA/static/vendor/leaflet.LICENSE.txt) 和 [Three.js](../lightRUA/static/vendor/three.LICENSE.txt) 的前端构建产物。重建方式见 [build.sh](../lightRUA/offline/environment/build.sh)。
- 封面使用[宇树 As2-W 官网](https://www.unitree.com/As2-W/)的[产品渲染图](https://www.unitree.com/images/b53aa7f28733499f9c5f93548fee2baa_800x800.png)。模拟演练截图来自 4.0 控制台。实机动图以历史任务的传感器数据、模型输出和执行日志在新版界面回放。多目标导航的两幅地图与前视画面使用同一组路线关键帧。人物跟随使用同期里程与前视观测。接口测试使用[合成场景](../lightRUA/tests/scene.jpg)。
