# VisionEdit Agent

VisionEdit Agent 是一个带视觉反馈的图像编辑工作台。上传一张图片并描述想要的修改，系统会按依赖关系拆分任务，定位编辑区域，执行编辑，并同时检查语义结果和保护区。每个子任务通过验收后即保存，供后续编辑使用。后续失败时保留最近的已验收阶段。没有通过的阶段时，「已验收结果」为空。候选图、定位框、失败原因和修正参数都可以在工作台查阅。

子任务的主要效果通过后即保存。从已保存版本出发，Agent 每项最多尝试三次细节精修。剩余问题随已保存版本带入后续任务和整图复查。整图复查结合用户完整指令和待精修问题，允许在整图修复上限内继续修改。仍有明显问题时保留已验收结果，并标记部分完成。

DeepSeek 分别保留用户的任务描述和写给图像模型的生成提示词。后者可以补充目标部位、相对位置和原图参照。定位重试单独计数。视觉审查暂时中断时，Agent 会用同一张候选自动复核一次，持续中断时保留为待复查版本。

默认使用 **Mock 模式**。内置客厅示例会将沙发改为深蓝色、删除桌上的杯子，并在窗边添加绿植。第一次删除会留下杯柄。验收记录会指出残留，并在该候选图上只精修杯柄区域。CPU 示例规则只覆盖特定场景与操作。真实模式通过云端模型处理符合尺寸和格式要求的图片，不需要 GPU、模型下载或训练。

真实模式由视觉模型逐项判断效果及约束，并提供可见证据。发现明确问题时，它可以提出精修坐标和指令，或建议从历史版本恢复误改区域。这些路径同样适用于新增、替换、改色、位置和结构调整。精修时保留修正框外的候选像素。所有子任务结束后，会基于原图和用户的完整指令做全局验收。精修候选通过复核后才提交。

新增物体时，视觉模型先识别原图的媒介、材质和光照。生成提示词会带入这些信息，新增物体默认沿用原图的照片、插画或渲染风格。可以在执行日志查看识别出的原图风格。用户指定风格时，以用户要求为准。

如果局部重绘后新增物体仍缺失，且图像服务支持全图指令编辑，Agent 可以在重试预算内改用全图指令。若物体仍缺失，也可以放大目标周围的局部再生成，定位并分离新物体后再放回原图。两种方案的合成都限制在允许编辑的区域内，结果仍需逐项验收。

## 架构

```mermaid
flowchart LR
    U[React 工作台] -->|图片和指令| A[FastAPI]
    A -->|SSE 状态和日志| U
    A --> W[LangGraph 与后台线程池]
    W --> L[DeepSeek 任务规划]
    W --> V[Qwen-VL 感知、定位、验收]
    W --> G[通义万相或 Seedream 编辑]
    W --> C[OpenCV 与 scikit-image]
    W --> S[(SQLite 元数据和检查点)]
    W --> F[本地 PNG 文件]
```

```mermaid
flowchart TD
    P[视觉感知] --> PL[任务规划]
    PL --> S[选择子任务]
    S -->|有待执行项| G[目标定位]
    S -->|任务已处理| GR[全局验收]
    G -->|有有效框或全局操作| M[Mask]
    G -->|定位失败| R[反思与修正]
    G -.->|多次无法定位| H[等待人工框选]
    H -.-> G
    M --> T[工具选择]
    T --> E[执行编辑]
    E --> C[候选验收]
    C -->|通过| CV[提交版本]
    CV --> S
    C -->|失败| R
    R -->|有明确的局部修正建议| RF[精修或恢复区域]
    RF --> C
    R -->|重新定位| G
    R -->|调整区域| M
    R -->|改用保护区复合| T
    R -->|更新提示词和种子| E
    R -->|结束该子任务| S
    GR -->|有明确的局部修正建议| RF
    GR -->|有限回滚和重做| S
    GR -->|完成或输出部分成果| O[输出]
```

| 模块 | 作用 |
| --- | --- |
| `backend/workflow` | LangGraph 节点、状态、条件路由与恢复 |
| `backend/providers` | DeepSeek、Qwen-VL、万相、Seedream 和 Mock；接口声明 Mask 和全图能力 |
| `backend/tools` | 原图坐标、矩形 Mask 与 OpenCV 操作注册 |
| `backend/evaluation` | 语义验收、有效保护区 SSIM、MAE 与像素变化 |
| `backend/storage` | SQLite、上传文件、请求账本、父子版本和回滚 |
| `backend/main.py`、`backend/service.py` | FastAPI、会话隔离、SSE 和后台执行 |
| `frontend` | React、TypeScript、Vite 工作台 |
| `benchmark`、`tests` | 四组消融评测、Mock 集成与协议测试 |

节点的 State 字段、几何约定、接口及恢复时序见 [架构说明](docs/architecture.md)。

## Windows 安装与启动

Python 3.10 或兼容版本。建议新环境使用 Python 3.12 或 3.13。本项目在 Windows 的 Python 3.14 上验证。重新构建前端需要 Node.js 22 或 24 LTS。

在 PowerShell 中进入项目文件夹，从文件夹右键打开终端也可以。

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

直接启动后端。若已有 `frontend/dist`，后端会同时服务工作台。

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

打开 [工作台](http://127.0.0.1:8000) 或 [API 文档](http://127.0.0.1:8000/docs)。如果首页返回 404，先执行下面的前端构建，再重启后端。可以把 `py` 换为 `python`。直接调用虚拟环境的 Python，PowerShell 无需放宽脚本执行策略。

### Mock 演示

1. 在工作台选择「载入示例」，源图片和编辑指令会自动填写。
2. 保持「Mock · CPU 模拟」，点击「开始编辑」。
3. 查看子任务和日志。在「反馈与修正」中查看杯柄位置、修正指令和候选版本。
4. 切换到被拒绝的杯子版本查看失败原因和 Mask，再切换到最新版本拖动前后对比滑块。
5. 如要回滚，选中原图或历史已验收版本，点击「恢复选中版本」。系统会新增恢复记录。

Mock 还支持“亮度提高 20%”“降低饱和度 30%”“裁剪 [0.1,0.2,0.8,0.9]”。裁剪参数为归一化的左、上、右、下坐标。Mock 调用单独计数，真实 API 次数与费用为零。

### 前端开发与构建

后台保持运行。在另一个终端进入 `frontend` 后执行下列命令。

```powershell
npm.cmd ci
npm.cmd run dev
```

打开 [Vite 开发工作台](http://127.0.0.1:5173)。Vite 将 `/api` 和 SSE 代理到 8000 端口。构建生产文件使用 `npm.cmd run build`。后端在启动时检查 `frontend/dist/index.html`。

### PyCharm 调试

1. 用 PyCharm 打开项目根目录。将 Python Interpreter 指向 `.venv\Scripts\python.exe`。
2. 新建 Python Run/Debug 配置，类型选模块，模块名填 `uvicorn`，参数填 `backend.main:app --host 127.0.0.1 --port 8000`。Working directory 设为项目根目录。
3. 在 `backend/workflow/nodes.py` 的 `grounding_node`、`evaluate_node` 或 `reflection_node` 打断点。使用 Debug 启动，在工作台提交 Mock 示例。调试时关闭 Uvicorn 的 `--reload`，避免子进程影响断点。
4. 环境会自动加载根目录的 `.env`。测试配置可把 `tests` 设为 pytest 目标。

## 真实 API 模式

把 `.env.example` 复制为 `.env`，填入 `DEEPSEEK_API_KEY` 和 `DASHSCOPE_API_KEY`。建议填写百炼华北 2（北京）的 `DASHSCOPE_WORKSPACE_ID`，它会生成工作空间专属域名。留空时使用已支持的北京公开域名。确认账号开通了所选模型，重启后端，再在工作台选「云端 · 通义万相」。也可将 `DEFAULT_PROVIDER` 改为 `wanx` 设置界面默认选项。

| 用途 | 默认模型 | 实现 |
| --- | --- | --- |
| 规划 | `deepseek-flash` | OpenAI 兼容 `POST /chat/completions`，JSON 模式 |
| 感知、定位、Critic | `qwen3-vl-plus` | 百炼 `POST /compatible-mode/v1/chat/completions`，Base64 图片 |
| 局部/全图编辑 | `wanx2.1-imageedit` | Base64 输入，`description_edit_with_mask` 或 `description_edit`；异步提交后按任务 ID 查询 |
| 局部/全图编辑 | `wan2.7-image-pro` | 共用百炼凭据，使用 `bbox_list` 提示作用点，保留相关效果的自然延展 |
| 备用全图编辑 | `doubao-seedream-5-5-261028` | 火山方舟 `POST /api/v3/images/generations`，返回 Base64 PNG |

官方接口参考已用于核对模型、参数和异步流程。 [DeepSeek JSON](https://api-docs.deepseek.com/guides/json_mode/) · [Qwen-VL OpenAI 兼容接口](https://help.aliyun.com/zh/model-studio/qwen-vl-compatible-with-openai) · [Qwen 视觉定位坐标](https://help.aliyun.com/zh/model-studio/vision/) · [万相图像编辑 API](https://help.aliyun.com/zh/model-studio/wanx-image-edit-api-reference)

备用模式需额外设置 `ARK_API_KEY`，再选「云端 · Seedream（全图）」。其图生图接口接收参考图和指令，无原生 Mask 参数。该模式会明确记录全图编辑；定位 Mask 用于保护区评估，必要时在本地复合像素。该项目不会自动将万相任务转发给火山引擎。 [火山方舟图片生成 API](https://console.volcengine.com/ark/region%3Acn-beijing/docs/image-generation-api)

工作台可选「云端 · 万相 2.7 Pro」，或将 `DEFAULT_PROVIDER` 设为 `wanx27`。2.7 Pro 接受宽高 240–8000 像素、宽高比 1:8–8:1 的原图，单次请求出一张 2K 图。模型按图片计费，工作台使用 `WANX27_IMAGE_CNY` 估算单图费用。 [万相 2.7 图像编辑 API](https://help.aliyun.com/zh/model-studio/wan-image-generation-and-editing-api-reference)

万相 2.7 Pro 的定位框提供编辑位置。整图候选和精修结果保留生成的自然光影，画面验收负责检查误改，框外像素指标用于诊断。工作台默认每个子任务可重试 4 次，可调至 8 次。全局验收默认允许 2 轮修复，并受任务的 API 调用次数、费用和时间配置约束。

万相 2.1 要求提交的原图与 Mask 尺寸相同，宽高均为 512–4096 像素，编码前各不超过 10 MB。上传端对 PNG、JPEG 和 WebP 做解码、EXIF 朝向归一化及透明像素合成，并以 PNG 保存。PNG 可能比原压缩文件大。上传和提交前会检查适用的图像限制。模型请求使用后端凭据。工作台显示每个任务的请求次数和本地费用估计，实际付费以供应商账单为准。

部分常用设置如下。其余参数见 `.env.example`。

| 环境变量 | 默认 | 用途 |
| --- | --- | --- |
| `MAX_API_CALLS` | 40 | 单任务模型服务请求上限，含万相查询、下载与 GET 重试 |
| `MAX_SECONDS` | 480 | 任务创建后的时限，人工确认期间暂停 |
| `MAX_BUDGET_CNY` | 10 | 按配置预留的最高估计费用 |
| `MAX_CONCURRENT_JOBS` | 2 | 单进程后台并发上限 |
| `MAX_FINAL_REPAIRS` | 1 | 全局验收失败后的有限修正次数 |
| `SEMANTIC_MIN`、`SSIM_MIN`、`MAE_MAX`、`CHANGED_RATIO_MAX` | 0.70、0.90、10、0.12 | MVP 的可校准验收阈值 |

## 测试与评测

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m benchmark.run
```

默认运行内置 Mock 样例，结果写入 `benchmark/results/report.json` 和同名 CSV。Benchmark 从同一清单读取输入、用户指令、人工定义的子任务和可选保护区标注。四组使用相同图像编辑模型。Baseline 用原始指令生成一次。Planner 分解任务后串行编辑。Mask-Control 增加定位和区域控制。Full-Agent 增加反馈验收、修正和版本恢复。前三组仍执行输入输出形状校验。

更换数据可使用 `--dataset path/to/dataset.json`。示例数据格式见 [benchmark/example.json](benchmark/example.json)。数据清单支持图片相对路径、`editable_bboxes` 半开矩形或 `editable_mask` 同尺寸二值图，以及 `human_review` 字段。保护区指标使用所有组共享的独立标注。命令输出每组完整成功率、子任务成功率、首次生成成功率、自动修正成功率、保护区 SSIM、像素变化、耗时、调用量和费用，并保留分母和缺失项。首次生成率以可判定的首批候选为分母，自动修正率以已判定失败的首次候选为分母。可通过 `--judge none` 关闭独立 VLM/Mock 判定以待人工填表。工作流与独立评分的开销分别入表。消融原生 Mask 时建议用 Wanx，报告会标出所选 Provider 的 Mask 能力。

真实评测必须显式开启，并提供样本数和本地预算。例如只跑一例 Full-Agent。

```powershell
.\.venv\Scripts\python.exe -m benchmark.run --provider wanx --allow-paid --limit 1 --max-total-cost 12 --mode full-agent
```

## 已知局限与后续方向

- 矩形 Mask 属于粗粒度区域控制。细长物体、近邻实例和精确边缘可能需要人工框选；后续可加交互式多区域标注和已验证的云端分割服务。
- 保护区评估依靠同一像素网格或 OpenCV 已知裁剪偏移。对于未知画幅变化，系统报告无法对齐。对同尺寸的内容位移，保护区指标按坐标差异处理。阈值需要在真实、有人工标签的数据集上校准。
- 请求账本会恢复已知远端任务 ID，提交状态未知时保留有效版本并报错。服务没有跨 Uvicorn 进程的任务认领机制。请单进程运行。多实例部署需引入队列、租约、用户认证、配额和文件清理机制。
- 默认会话在同源浏览器中隔离用户数据，适合本机演示。由反向代理提供 TLS 时需配置 `PUBLIC_ORIGIN`、`SECURE_COOKIE`，并加上部署方的访问控制。创建后的图片和日志保留在 `data/`，需按实际使用场景制定保留策略。
- 云端语义和生成质量需要持有效密钥运行后实测。接入新供应商时应先核对公开接口，声明 Mask 能力，并对齐请求恢复与费用统计。
