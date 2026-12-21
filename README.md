# RAG-ASR

双塔（audio-text）神经检索，用于 ASR 热词偏置。项目内置 Amphion / Qwen3 ASR 的 HuggingFace backend 代码，不依赖原始源码路径；训练数据、词池和部分权重仍依赖本机或共享盘路径。

Gemma v3 的[动态选词实验](docs/UTILITY_DATA.md#gemma-动态选词)在召回端决定每句送给 ASR 的 0–50 个词。训练直接使用已登记的音频与热词。通过 `ae` 对照实际识别效果和送词量。当前实验没有改变在线服务的默认行为。

## 热词召回流程

```mermaid
flowchart TD
    audioInput["整段音频 WAV"] --> fbank["WhisperFbank 特征"]
    fbank --> audioEncoder["ASR audio encoder"]
    audioEncoder --> projector["projector 帧级特征"]
    projector --> audioAdapter["audio adapter + attention pool"]
    audioAdapter --> audioEmbedding["整句音频检索向量"]

    hotwordPool["热词池文本"] --> tokenizer["tokenizer"]
    tokenizer --> textEmbeddingTable["冻结 text embedding"]
    textEmbeddingTable --> textAdapter["text adapter + attention pool"]
    textAdapter --> hotwordEmbedding["热词检索向量缓存"]

    audioEmbedding --> similarity["向量相似度 top-K"]
    hotwordEmbedding --> similarity
    similarity --> wordList["召回热词列表 WORD_LIST"]
    projector --> projectorOut["PROJECTOR_OUT + PROJECTOR_LEN"]
    wordList --> downstreamAsr["下游 ASR biasing"]
    projectorOut --> downstreamAsr
```

## 目录

```
RAG-ASR/
├── configs/               # 宿主机和 Compose 各有一份服务配置
├── checkpoints/           # 基座 + adapter 权重说明；大权重可用软链接
├── docs/                  # 服务与项目组织文档
├── examples/              # 可运行示例、冒烟脚本与示例数据（见 examples/README.md）
├── evaluation/            # 数据集级离线评测与压测（见 evaluation/README.md）
├── tests/                 # 纯 pytest 单测（无网络、无本机服务依赖）
├── src/rag_asr/           # 可安装 Python 包
│   ├── backends/          # Amphion / Qwen3 HF 模型代码（内置）
│   ├── dual_tower.py      # 双塔、adapter、pooling、loss
│   ├── dataset.py         # Lhotse 数据集与特征 collate
│   ├── infer.py           # 离线批量检索与 recall 输出
│   ├── serve.py           # 在线服务核心 RAGASRRetriever
│   ├── model_loader.py    # backend 注册、基座和 adapter 加载
│   ├── vllm_bypass.py     # vLLM encoder bypass 协议与客户端
│   ├── train.py           # DDP 训练入口
│   └── eval_biasing.py    # biasing TSV 评测
├── scripts/               # shell 运维入口：训练、离线推理、服务启动、环境构建
└── triton/                # Triton model repository
    └── rag_asr_retrieve/
        ├── config.pbtxt
        └── 1/model.py     # Triton 模型版本 1
```

## 安装

```bash
cd RAG-ASR
pip install -e .
pip install -e ".[faiss]"   # 可选，加速 top-K
pip install -e ".[serve]"   # 可选，本地 HTTP 调试服务
```

默认配置使用 `examples/hotword_pool.txt` 作为只读种子，运行时可变热词库写到已忽略的 `var/hotwords/default.txt`。部署到真实业务时，按实际路径修改 `configs/serve.yaml` 中的模型目录、运行时词池目录和 Triton 执行环境。

## CPU 单测

在独立的 Python 3.11 环境中运行与 PR 检查相同的命令。测试使用模拟输入，无需权重、GPU 或运行中的服务。

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio
python -m pip install -e '.[dev]'
python -c 'import fastapi, httpx, torch'
python -m pytest -q -rs
```

先检查依赖，避免 pytest 因缺包跳过整组 Gemma 接口测试。CPU 单测覆盖请求分发、文本分批和结果顺序。服务启用 `--cuda-graphs` 或 `--compile-text` 时，会在启动时抽样对比对应路径与普通路径的输出。单独使用 `--compile` 时只做预热。

## 新机器部署

如果调用方自己管理词池和检索，只需要音频与文本向量，请按 [Gemma 向量服务](docs/SCRIPTS.md#gemma-向量服务) 的说明启动。它通过命令行接收模型路径和 adapter 权重。

下文介绍 Triton 推理和 HTTP 管理服务。宿主机默认读取 `configs/serve.yaml`，Compose 默认读取 `configs/serve.compose.yaml`。项目内默认模型目录是 `checkpoints/base/amphion_1.7b_merged`，可用软链接指向真实权重。外部训练和评测数据不随仓库分发，需要通过环境变量传入。

### Docker Compose

推荐新机器优先使用 Compose 部署 RAG-ASR 自身的两个服务面：Triton 推理面和 HTTP 管理面。镜像只包含代码、Triton server 和固定的 Python backend 执行环境；大模型权重由宿主机挂载。

```bash
cd RAG-ASR

# 指向包含 hotword_adapter/best_adapter.pt 的基座模型目录。
export RAG_ASR_MODEL_DIR=/path/to/amphion_1.7b_merged

docker compose build rag-asr-triton
docker compose up -d rag-asr-triton rag-asr-http

curl http://127.0.0.1:10001/v2/health/ready
curl http://127.0.0.1:10001/v2/models/rag_asr_retrieve/ready
```

Compose 使用 `configs/serve.compose.yaml`，运行数据保存在 `rag-asr-data` volume 的 `/data/rag-asr` 下，包括热词池、检索缓存、enrollment embedding 和渲染后的 Triton model repository。镜像内的 `/opt/rag-asr/triton-exec-env.tar.gz` 是 Triton Python backend execution env 归档，`/opt/rag-asr/triton-exec` 供 HTTP 管理面直接运行。宿主机需要可用的 NVIDIA Container Toolkit。
若宿主机端口已被占用，可用 `RAG_ASR_TRITON_HTTP_PORT`、`RAG_ASR_TRITON_GRPC_PORT`、`RAG_ASR_TRITON_METRICS_PORT` 和 `RAG_ASR_HTTP_PORT` 覆盖宿主机侧端口；容器内端口和 `configs/serve.compose.yaml` 不变。

### Host mode

最小服务启动流程：

```bash
cd RAG-ASR
pip install -e ".[serve]"

# 如果模型或热词库不在默认位置，先修改 configs/serve.yaml。
# 需要先准备官方 Triton server 本体；见 docs/SERVICE.md 的“安装官方 Triton server 本体”。

# 首次创建 Triton server 环境和 Python backend 执行环境。
bash scripts/build_envs.sh

# 注意：Triton Python backend 执行环境必须匹配 Triton Python backend stub。
# 默认 24.10-py3 使用 Python 3.10；不要指向已有的 server 启动环境。

# 按需修改 configs/serve.yaml 后启动。
bash scripts/start_triton.sh
```

离线推理或训练还需要设置外部数据根目录，例如 `RAG_ASR_DATA_ROOT=/path/to/DATA_ASR` 和 `RAG_ASR_HOTWORD_ROOT=/path/to/hotword`；目录结构不一致时用更细粒度的 `RAG_ASR_*_DIR` 变量覆盖。完整变量说明见 [docs/SCRIPTS.md](docs/SCRIPTS.md)，Triton 执行环境和 Python stub symlink 说明见 [docs/SERVICE.md](docs/SERVICE.md)。

AF-980 的训练、调参和验收使用[固定版本的中英文 Common Voice 数据](docs/UTILITY_DATA.md)。

## 最少入口

日常使用优先只看这 4 个入口：

- `bash scripts/start_triton.sh`：启动 Triton 在线服务，加载 `rag_asr_retrieve`。
- `bash scripts/serve_http.sh`：启动 RAG-ASR HTTP 管理/调试服务，负责热词池管理和 enrollment embedding 状态。
- `python scripts/triton_hotword_client.py ...`：旧 Triton 直连客户端，可用于状态检查和单条音频检索；热词管理新链路优先走 HTTP 管理服务。
- `bash scripts/infer.sh`：离线批量检索，用于数据集评测或生成 `hw_map`。
- `bash scripts/train_retrieval.sh`：训练双塔检索 adapter。

其他 `scripts/` 下的脚本主要用于环境构建、兼容入口或本地调试；可运行示例与冒烟脚本在 `examples/`，数据集级评测与压测在 `evaluation/`。脚本索引见 [docs/SCRIPTS.md](docs/SCRIPTS.md)，在线服务细节见 [docs/SERVICE.md](docs/SERVICE.md)。

## 在线服务

推荐把在线路径拆成两个服务面：

- Triton 推理面：`rag_asr_retrieve`，默认 HTTP `10001`、gRPC `10002`、metrics `10003`，负责音频检索、热词召回和 projector 输出。
- HTTP 管理面：`scripts/serve_http.sh`，默认 `8080`，可用 `PORT=18080` 独立启动，负责热词池增删查、清空、reload，以及 enrollment embedding 的 upsert/get/delete。

先启动 Triton 推理面：

```bash
bash scripts/start_triton.sh
```

如需给 `audiollm-demo` 提供热词池或 enrollment 管理，另起 HTTP 管理面：

```bash
# 使用包含模型依赖和 FastAPI/uvicorn 的执行环境；不要用只包含
# tritonserver/tritonclient 的 server 启动环境。
conda activate triton-exec310
PORT=18080 bash scripts/serve_http.sh
```

灰度或生产部署时建议把该管理面作为独立 systemd 服务运行，并把
`RAG_ASR_TRITON_CONDA_ENV` 指向同一类 Python 3.10 执行环境
（例如 `triton-exec310`）。如果 Triton `infer` 输出 shape 正确但 payload
是 `binary_data_size=0`，优先检查执行环境是否为 Python 3.10 且
`numpy<2`，再重建 `var/triton-exec-env.tar.gz`。

Triton 直连客户端仍保留为兼容/诊断入口：

```bash
bash scripts/hotword_status.sh
python scripts/triton_hotword_client.py --url localhost:10001 status
python scripts/triton_hotword_client.py --url localhost:10001 list --limit 20
python scripts/triton_hotword_client.py --url localhost:10001 infer --wav audio.wav --top-k 50

# 热词池只使用 hotword_pool_id，不再接受 USER_ID/user_id 兼容字段。
python scripts/triton_hotword_client.py --url localhost:10001 --hotword-pool-id tenant-a infer --wav audio.wav
```

验证 vLLM encoder bypass 路径时，vLLM 需要以 `--enable-mm-embeds` 启动：

```bash
python examples/vllm_encoder_bypass.py \
  --vllm-url http://localhost:8009 \
  --triton-url localhost:10001 \
  --wav examples/audio/cv_zh_33411896.wav
```

常用参数语义：

- `--url`：Triton HTTP 地址，本机服务默认 `localhost:10001`。
- `--hotword-pool-id`：热词池 ID，默认 `default`；不同热词池互相隔离。
- `status`：显示当前服务 live/ready 状态、模型 ready 状态、热词总量、样例热词和关键配置；`hotword_status.sh` 默认输出人类可读文本，加 `-j` 输出 JSON。
- `list --limit N`：最多显示 N 条已有热词，只控制查询结果分页大小，不影响热词库容量。
- `list --query TEXT`：按子串过滤已有热词，用于确认某个热词是否已入库。
- `list --offset N`：分页偏移量，和 `--limit` 配合浏览大词库。
- `import FILE`、`add WORD...`、`delete WORD...`、`clear`：兼容 Triton 管理命令；`delete` 按列表删除，`clear` 清空当前 `--hotword-pool-id` 指定的整池。生产管理推荐调用 HTTP 管理面的 `/hotword-pool` 接口。
- `infer --wav FILE --top-k K`：对单条音频做检索，返回 `WORD_LIST`、`PROJECTOR_LEN` 和 `PROJECTOR_OUT` 形状；这里的 `--top-k` 是召回热词数量，和 `list --limit` 不同。

## 离线批量检索

```bash
bash scripts/infer.sh
```

离线结果可用 `rag-asr-merge-shards` 合并；`scripts/merge_hw_maps.py` 仅保留为兼容入口。

推荐模型目录（均在项目内）：

- 基座模型：`checkpoints/base/amphion_1.7b_merged`
- 热词 adapter：`checkpoints/base/amphion_1.7b_merged/hotword_adapter/best_adapter.pt`

显式 `adapter_ckpt` 仍可用于训练和实验；服务部署优先使用基座模型目录内的 `hotword_adapter`，避免 base model 与 adapter 版本错配。

## 训练

```bash
bash scripts/train_retrieval.sh
```

## Python API

```python
from rag_asr.infer import retrieve_neural

hw_map = retrieve_neural(
    items, [], top_k_max=50,
    adapter_ckpt="checkpoints/base/.../hotword_adapter/best_adapter.pt",
    base_model_path="checkpoints/base/amphion_1.7b_merged",
    hotword_pool_file="pool.txt",
)
```

## 说明

- **模型代码**：`backends/amphion` 与 `backends/qwen3` 已从原仓库复制，通过 `model_loader.register_backends()` 注册到 HuggingFace。
- **基座权重**（~4GB）：默认软链接到现有 checkpoint；见 `checkpoints/README.md` 改为本地拷贝。
- **评测数据 / 词池**：离线评测词池仍可通过外部数据盘路径传入；在线服务运行时词池默认在 `var/hotwords/`，`examples/hotword_pool.txt` 仅作只读种子。
- **Triton 目录**：`triton/rag_asr_retrieve/1/` 中的 `1` 是 Triton 标准模型版本目录，不是 Python 包层级。
- **运行产物**：`build/`、`*.egg-info/`、`exp/`、`_retrieve_cache/` 和 `var/` 都应视为本地生成物，不作为源码维护。

## 项目组织建议

当前仓库是“研究训练 + 离线检索 + 在线部署”一体项目。短期保持 `src/rag_asr/`、`scripts/`、`triton/` 三层即可；长期维护优先把服务路径集中到 `configs/serve.yaml`，再逐步把脚本按 `train`、`infer`、`serve`、`env` 分组，并将运行产物迁到 `var/`。
