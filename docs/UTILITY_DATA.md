# AF-980 热词检索数据

## 版本与用途

| 用途 | 固定引用 | 中文 | 英文 |
| --- | --- | ---: | ---: |
| 打标与训练 | `common_voice_{zh,en}@retrieval-v1-20261221` 的 `train` | 26,929 | 1,085,458 |
| 选模型和设门限 | AmphionEval `asr/cv-hotword-retrieval-dev@v1-20261221` | 2,069 | 53,636 |
| 最终验收 | AmphionEval `asr/cv-hotword-retrieval@v1-20261221` | 10,550 | 16,294 |

`train` 和 `dev` 均从 `commonvoice_{zh,en}_hotwords@hotwords-v1-20260805` 的 `train` 切分。两种语言共保留 477,718 条无热词训练句和 23,431 条无热词调参句，用于判断什么时候不该给识别模型送词。现有对比学习入口默认只收有热词句，效用打标请使用专用读取器。

在装有 `audio-data-contract`、Lhotse、PyTorch 的环境中，用 `AUDIO_DATA_CATALOG` 指向含新版本的登记目录，`AUDIO_DATA_ROOTS_FILE` 指向本机 `roots.json`。读取器会核对版本、允许用途、文件摘要和条数。旧注册表缺少版本时会报错。

```python
import os
from audio_data_contract import load_catalog, load_roots
from rag_asr.utility_dataset import load_utility_dataset

catalog = load_catalog(os.environ["AUDIO_DATA_CATALOG"])
roots = load_roots()
dev = load_utility_dataset(catalog, roots, "zh", purpose="model_selection")
train = load_utility_dataset(catalog, roots, "zh", purpose="train")
```

样本的 `source` 包含数据版本和划分，例如 `common_voice_zh@retrieval-v1-20261221:train`。`id` 取自原始 supervision。打标时用 `(source, id)` 关联音频、候选和标签，保留所用识别模型的固定版本。只有 `train` 样本返回打标所需的 `text`。新增标签作为派生训练数据在 `audio-data-contract` 单独登记。

## Gemma 动态选词

每句尽量保留能改善识别的热词，减少无关提示。50 是上限，允许返回空列表。给词和不给词时都可能识别错误，单看初稿有无漏词无法衡量提示的作用。当前方案不读取 ASR 初稿、`missed`、教师标签或验收集。更换 ASR 后可直接用原选词器复测。

第一版冻结 Gemma v3，用逻辑回归估计候选出现在标注热词里的概率。两个输入分别是候选的余弦相似度和它相对本句第 51 名的分差。按检索顺序保留超过或达到门限的候选，最多 `top_k` 个，不补齐。分差始终用第 51 名作参照。词表、底座权重、适配器和文本提示必须与训练时一致。服务须在 `/health` 返回 `model_sha256`，当前只支持至少 51 个词的固定词表。

训练直接读取上表的 ADC `train`，按各语种原有的有词和无词比例抽样。无词句的候选全部作为负例。候选来自本语种完整训练词表，按入库规则去重并去除无法通过提示协议的词。生成的 `selector.json` 记录来源、抽样、模型、词表摘要和系数。只保存选词器及词表，训练样本和特征不另存为新标签集。

```bash
python -m rag_asr.gemma_selection --catalog "$AUDIO_DATA_CATALOG" --roots "$AUDIO_DATA_ROOTS_FILE" \
  --gemma-base "$GEMMA_BASE" --v3-adapter "$V3_ADAPTER" --samples 640 --seed 980 --output "$OUT"
```

使用包含 `--gemma-selector` 的 AmphionEval 和当前 RAG-ASR。启动 `scripts/serve_gemma_embed.py`，用 `ae eval-sets show asr/cv-hotword-retrieval-dev@v1-20261221` 核对受限调参集。从同一登记按语种取清单，`LANGUAGE` 为 `zh` 或 `en`。此处 0.05 是试跑值。

```bash
ae open-audio-llm hotword-retrieve --supervisions "$SUPERVISIONS" --recordings "$RECORDINGS" \
  --pool "$OUT/$LANGUAGE/pool.txt" --adapter-sha256 "$V3_SHA256" --top-k 50 \
  --gemma-selector "$OUT/$LANGUAGE/selector.json" --min-probability 0.05 --output dynamic.jsonl
ae open-audio-llm vllm --supervisions "$SUPERVISIONS" --recordings "$RECORDINGS" \
  --model "$SERVED_MODEL" --port 18091 --prompt-style qwen3_asr --no-language \
  --retrieved-hotwords dynamic.jsonl --output dynamic.json
```

标注命中概率只是第一版的选词依据。整句收益用同一 ASR、同一录音和解码参数实测。去掉 `--gemma-selector` 和 `--min-probability` 生成固定数量对照，或用 `--no-hotwords` 替换 `--retrieved-hotwords` 做无提示对照。先检查 CER/WER、标注热词召回和干扰词误出，再看平均送词数、P95 与空列表比例。调参只用 `dev`。同等识别效果下优先选更短的列表。实际延迟和输入 token 成本需另测。

## 单次编码的局部重排

该功能默认关闭，适用于单一固定词表的离线联调。线上调用方仍然管理自己的词表。服务启动时将词向量载入显存。每句只运行一次 Gemma，将整句向量与词表做内积，对前 100 个候选并行计算局部相似度。重排头有 164 个可训练参数，结合整句分数、相对分差和 1、3、9 个音频 token 窗口的局部匹配。每个候选独立判定，按分数排序后最多返回 50 个，允许空列表。训练时只用实际召回的候选和原有标注，保留无词句，不补入漏召回的正例。

### 训练与启动

在原有 Gemma v3 和 ADC 环境中，按语言分别训练。下例使用中文。训练只写 `pool.txt` 和 `reranker.json`，中间特征不落盘。部署前核对底座、适配器、文本提示和有序词表的摘要。更换词表需重新验证。

```bash
LANGUAGE=zh
FIT="$OUT/rerank/$LANGUAGE"
python -m rag_asr.train_gemma_reranker --catalog "$AUDIO_DATA_CATALOG" --roots "$AUDIO_DATA_ROOTS_FILE" \
  --gemma-base "$GEMMA_BASE" --v3-adapter "$V3_ADAPTER" --language "$LANGUAGE" \
  --samples 4096 --epochs 10 --seed 980 --output "$FIT"
python scripts/serve_gemma_embed.py --model-path "$GEMMA_BASE" --adapter-ckpt "$V3_ADAPTER" \
  --cuda-graphs --reranker "$FIT/reranker.json" --rerank-pool "$FIT/pool.txt"
```

启动时用同一补齐长度的普通前向校验 CUDA Graph 的局部特征。不同补齐长度会影响局部特征，需在目标推理路径上确定门限。`POST /retrieve/audio` 接收和 `/embed/audio` 相同的 PCM 字段，另传 `pool_sha256`、`top_k`、`coarse_only` 和可选 `min_probability`。返回的 `indices` 是词表从零开始的行号。池摘要不一致时返回 HTTP 409。音频 token 不离开设备。关闭服务端重排只需省略启动时的两个重排参数。

### 同一位置的候选分差

训练时加 `--competitive`，写到新的 `--output` 目录。原版 `gemma-local-reranker/1` 仍是训练默认。服务根据权重文件的 `schema` 选择结构，`gemma-local-reranker/2` 有 276 个可训练参数。两版共用同一套训练标注、候选池和音频编码。第二版多看 7 个分数，包括整句分差、三个时间尺度的最大局部分差和三个注意力加权分差。每个位置上，候选得分减去其余候选的最高分。并列第一时分差为零，只有一个候选时也记零。不同时间位置可以支持不同的词。最终每个词仍独立过门限。

先比较同一 ASR 上无提示、粗排 50、原版动态和第二版动态的中文 CER 与英文 WER。按语种检查在相近池内命中数下送了多少词，以及无标注、标注全在词表外、池内单词和多词四组的表现。`ae open-audio-llm hotword-retrieve` 的 `exact_by_coverage` 给出各组的送词数、命中数和空列表句数，`exact_set` 统计恰好送齐池内标注且没有多送的句数。没有标注的提示也可能有用，最终仍看真实解码结果。仅在识别效果满足要求的方案之间比较输入 token、检索延迟和并发排队时间。

### 用其他训练录音构建拟合词表

默认训练词表包含拟合录音自己的标注，因而很少见到录音中有热词、词表却没有对应项的情况。在上述训练命令中同时加 `--competitive --disjoint-fit-pool`，使用新的输出目录。先固定原有的拟合样本，再从同一 `train` 划分的剩余录音收集词表。其他录音也标过的词仍然保留，大小写和拼写取自其他录音。每条拟合录音从这个词表重新检索前 100 个候选。即使没有命中任何标注，也保留该条录音参与训练。

`reranker.json` 中的 `fit_pool` 记录拟合词表的构建方式、大小、SHA-256 和候选中至少有一个标注词的录音数。拟合词表只在训练时使用。导出的 `pool.txt` 仍由全部训练录音构建，启动服务时校验其原有摘要。两组实验共用样本、训练轮数、模型结构和推理词表。这里按录音隔离，其他录音仍可能来自同一说话人。

### 对齐分桶与按词长匹配

2026-12-22 调研关注一个问题。整句得分相近时，怎样判断候选在录音中有足够的连续发音证据，能安全地送给 ASR？

- [CLAR](https://arxiv.org/abs/2603.25460)（2026-03-26）用 CIF 学习单调对齐，再按词长做局部匹配。这里先验证连续窗口的价值，复用现有 Gemma 输出，未训练 CIF。
- [VISH-ASR](https://arxiv.org/abs/2610.27867)（2026-10-20）直接在 CTC 逐帧后验上搜索候选的发音路径。论文表 4 的 M-VISH 在 100 个候选时平均搜索耗时 71 ms，未计入声学特征提取。当前 Gemma 接口只提供嵌入。要验证字音顺序，还需单独获得后验，并在本系统重新测量耗时。
- [BR-ASR](https://www.isca-archive.org/interspeech_2025/gong25_interspeech.html)（Interspeech 2025）在训练中逐渐引入难区分的候选以缓解同音混淆。训练端调整可以保留单次编码，但需额外检查同音词误送和多词漏召回。论文的词池、数据与识别模型不同，不能直接套用收益和时延。

两组实验沿用同一 `train` 录音、原始热词标注、隔离拟合词表、完整服务词表和 10 轮训练。为每组选择新的 `--output`，在上面的训练命令后分别加下列参数。两组推理都使用 `--cuda-graphs`。

1. `--competitive --disjoint-fit-pool --serving-buckets`。原训练每 16 句按批内最长音频补齐。实验改为逐句在服务端相同的时长桶里编码，复制输出并等待拷贝完成后才复用同一块缓冲区。组批时只补齐已经编码的特征和掩码。`fit_audio` 记录实际使用的桶。加载这类权重时，服务会检查是否启用了带音频 token 的 CUDA Graph，桶配置必须与训练一致。旧权重没有该字段时沿用原行为。
2. `--competitive --disjoint-fit-pool --serving-buckets --length-aware`。第三版 `gemma-local-reranker/3` 有 340 个可训练参数。它给每个候选增加四个特征，分别是估计窗口长度的对数、最强连续窗口的平均相似度、它比全句均值高多少、在这个窗口里相对逐帧最强对手的平均分差。按独立候选过门限，允许返回空列表，也允许选出多个不同位置的词。

词长在建库时估算。每秒约 25 个音频 token，中文为主的词按每个字母、数字或汉字 5 个 token，英文为主的词按 2 个。窗口长度限制在 3–50 个 token，实际扫描时最多取有效音频长度。通过前缀和一次计算前 100 个候选各自的窗口分数，跳过跨越非音频位置的窗口。语速和缩写读法会影响这个估算，窗口内的平均分也无法检查发音顺序。每句仍只做一次音频编码。两个开关默认都关闭。

### 让高分干扰词在训练中占更大权重

第三组在第二组命令上加 `--zlpr`，仅更换训练目标。依据 [ZLPR](https://arxiv.org/abs/2208.02955)（2022-08-05），每句对负例得分和正例的相反数分别计算 `logsumexp`，两组各附加一个固定的 0，再把两项相加。分数最高的负例、分数最低的正例分到的梯度更大。一句没有正例时只训练负例项。使用原有候选和标注，未添加合成标签或 ASR 初稿。

权重记录 `fit_loss=zlpr`，第三版推理结构不变。服务参数 `min_probability` 沿用已有的 sigmoid 刻度。0.5 对应原始得分 0，允许所有词落在门限以下。两种损失的分数分布可能不同，不能把同一个门限当作相同命中概率。对照时同时看命中数、提示长度和实际识别错误率。

### 同一窗口里的拼写顺序

在分桶、隔离拟合词表和 ZLPR 对照上加 `--ordered`，训练输出 `gemma-local-reranker/4`。这个开关包含 `--competitive` 和 `--length-aware`。服务从权重读取版本，旧版不会建片段索引。按词表原样保留输出拼写，另取字母、数字和汉字做大小写折叠，从两端各取最多三个字符，每段不超过词长的一半。片段去重后在建库时一次性编码，拟合时只从拟合词表生成片段。

先用完整词找到得分最高的连续窗口。取窗口前后等长的两半，奇数长度时跳过中间位置。用归一化音频 token 的前缀和求两段均值，分别计算与词首、词尾的内积。再计算正序两项之和减去交换两段后的总分，并标记顺序证据是否可用。窗口不足两个 token、没有完整窗口、片段相同或无法拆分时，四项都置零。只对前 100 个候选取片段向量，每句仍做一次 Gemma 编码。这种方法用拼写近似发音，缩写、同音词和不规则拼写需要单独验证。

### 用 Jev 训练逐词核验头

`gemma-local-reranker/5` 复用第三版的 19 个整句和局部特征，冻结原重排头，另训练一个 337 参数的逐词核验头。服务端一次编码音频，两个头各自对同一批 100 个候选打分。将两路 sigmoid 分数相乘后排序和过门限，允许返回空列表。乘积用于排序，未校准为真实概率。在同一门限下，该方法只能压低候选分数，无法挽回初选以外的词。服务端无需 Jev、ASR 初稿或新增接口。

`FIT` 指向用 `--competitive --disjoint-fit-pool --serving-buckets --length-aware --zlpr` 训练的第三版目录。训练环境使用支持 `decision` 的 Transformers 5.26.0 和本地 Qwen-Audio-3.1-Jev Base 导出，加载模型代码前校验导出清单和清单中各文件的 SHA-256。按语言分别运行，`HEADS` 指向新目录。

```bash
HF_HUB_OFFLINE=1 python -m rag_asr.train_jev_verifier \
  --catalog "$AUDIO_DATA_CATALOG" --roots "$AUDIO_DATA_ROOTS_FILE" --language "$LANGUAGE" \
  --gemma-base "$GEMMA_BASE" --v3-adapter "$V3_ADAPTER" --jev-base "$JEV_BASE" \
  --reranker "$FIT/reranker.json" --pool "$FIT/pool.txt" --output "$HEADS" \
  --samples 384 --top-k 3 --selection-seed 980 --seeds 980 981 --epochs 10
HEAD="$HEADS/jev-980.json"
python scripts/serve_gemma_embed.py --model-path "$GEMMA_BASE" --adapter-ckpt "$V3_ADAPTER" \
  --cuda-graphs --reranker "$HEAD" --rerank-pool "$FIT/pool.txt"
```

从 ADC 登记的 `common_voice_zh` 或 `common_voice_en` 的 `retrieval-v1-20261221:train` 还原第三版的 4,096 条拟合录音，从其余训练录音重建拟合词表。核对训练记录、录音 ID 和词表摘要后抽取 384 句。每句按原头得分取前三个词，不补入标注。Jev 只收到音频和逐词问题，`noul` 概率仅在内存中参与训练，未导出逐条标签。开发集只用于评测。

每个种子使用相同候选、初始权重和批次顺序。`labels-*.json` 用原标注训练，`jev-*.json` 用原标注和 Jev 概率的较大值训练，保留所有已有正例。特征标准化折入核验头首层，权重内保存来源、训练参数、抽样摘要及原重排头摘要。训练只覆盖高分候选，服务时还会给排名靠后的候选打分，需检查低分词的漏选。按下一节评测时用实际所选 `HEAD` 计算 `RERANKER_SHA256`，沿用 `FIT/pool.txt`。

### 开发集对照

使用包含 AmphionEval !220 的 `ae`。在另一个终端中指定相同的 `FIT`、调参集清单及适配器摘要。固定数量的重排对照去掉 `--min-probability`，同卡粗召回对照再加 `--coarse-only`。每次使用新的输出路径。对照轮次使用相同的 `-n` 和录音顺序。

```bash
RERANKER_SHA256=$(sha256sum "$FIT/reranker.json" | cut -d' ' -f1)
ae open-audio-llm hotword-retrieve --supervisions "$SUPERVISIONS" --recordings "$RECORDINGS" \
  --pool "$FIT/pool.txt" --adapter-sha256 "$V3_SHA256" --gemma-reranker-sha256 "$RERANKER_SHA256" \
  --top-k 50 --min-probability 0.05 -n 768 --output ranked.jsonl > ranked.report.json
ae open-audio-llm vllm --supervisions "$SUPERVISIONS" --recordings "$RECORDINGS" \
  --model "$SERVED_MODEL" --port 18091 --backend chat --prompt-style qwen3_asr --no-language \
  --retrieved-hotwords ranked.jsonl -n 768 --concurrency 24 --output ranked.asr.json
```

2026-12-22 在 `asr/cv-hotword-retrieval-dev@v1-20261221` 每种语言前 768 句试跑。以下各格依次为中文 / 英文。中文词表有 26,465 词，英文 447,928 词。按句去重后与词表精确匹配的标注共 332 / 389 个，全部标注共 996 / 646 个。命中列只统计提示列表中的标注词。识别使用 `AmphionASR-1.7B` 的 `v3-ar-r7-confgate`，输入 token 包括音频、指令及热词。原动态策略使用先前 `ae` 导出的同批次 v3 列表，原检索路径的延迟不参与比较。

| 策略 | 平均送词 | 命中数 | 检索 P95（ms） | 平均输入 token | 中文 CER / 英文 WER（%） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无提示 | 0 / 0 | 0 / 0 | — | 81.5 / 96.4 | 9.86 / 4.25 |
| 原动态 0.005 | 18.42 / 14.55 | 280 / 350 | — | 157.3 / 147.6 | 10.62 / 4.80 |
| 粗排 50 | 50 / 50 | 289 / 368 | 23.70 / 24.23 | 275.4 / 269.6 | 9.80 / 4.75 |
| 重排 50 | 50 / 50 | 286 / 362 | 23.83 / 24.67 | 276.9 / 270.6 | 9.97 / 4.80 |
| 粗排 5 | 5 / 5 | 234 / 290 | 23.20 / 24.20 | 103.3 / 114.4 | 10.67 / 5.31 |
| 重排 5 | 5 / 5 | 239 / 291 | 23.53 / 24.35 | 103.5 / 114.9 | 10.98 / 5.16 |
| 重排动态 0.05 | 4.21 / 2.01 | 245 / 251 | 23.53 / 24.75 | 101.0 / 104.5 | 10.23 / 5.17 |
| 重排动态 0.005 | 24.63 / 10.43 | 283 / 330 | 23.65 / 24.48 | 181.0 / 134.2 | 10.06 / 5.21 |

检索和解码分开运行。检索在单张 A800 上用同一服务、同一路径，预热后逐句测本机 HTTP 往返。动态 0.05 的 P50 为 20.27 / 21.96 ms，P99 为 25.80 / 26.35 ms，空列表有 89 / 215 句。分位数来自独立轮次，包含运行抖动。该结果不覆盖启动建库、音频准备、线上并发排队或 ASR 端到端延迟。启动校验的四个合成输入中，同长度局部特征平均余弦相似度最低为 0.99999994，与未补齐前向比较最低为 0.97082。

重排改善了前 5 位命中，整体 CER / WER 未稳定改善。动态 0.05 相比粗排 50 节省约 63% / 61% 的总输入 token，中文 CER 和英文 WER 分别上升 0.43 / 0.42 个百分点。保留现有默认路径。仅做开发集试跑，不发布为正式成绩。

### 提高送词门限

2026-12-22 使用相同的中英各 768 句，重新启动 ASR 做同轮对照。下表每格依次为中文 / 英文。动态组最多送 50 词。两个语种的粗排 50 和第一版 0.05 映射均与上次逐字节一致，各轮 ASR 解码有波动。不同轮次分别保留无提示和粗排基线。

| 第一版条件 | 平均词数 | 池内命中数 | 空列表句数 | CER / WER（%） |
| --- | ---: | ---: | ---: | ---: |
| 无提示 | 0 / 0 | 0 / 0 | 768 / 768 | 9.77 / 4.24 |
| 粗排 50 | 50 / 50 | 289 / 368 | 0 / 0 | 9.81 / 4.80 |
| 0.05 | 4.21 / 2.01 | 245 / 251 | 89 / 215 | 10.20 / 5.14 |
| 0.25 | 0.98 / 0.43 | 169 / 129 | 409 / 555 | 10.21 / 4.34 |
| 0.50 | 0.39 / 0.15 | 113 / 54 | 573 / 675 | 9.93 / 4.28 |
| 0.80 | 0.10 / 0.02 | 49 / 10 | 705 / 755 | 9.88 / 4.20 |

第一版英文 0.80 相对无提示少错 3 个词，同时只命中 389 个池内标注中的 10 个。中文四档门限的 CER 均高于无提示。单独收紧门限难以兼顾高召回与整体识别准确率。

另用四个并发客户端各请求中文前 256 句，同一张 A800 预热后比较本机 HTTP 检索往返。粗排 50 各客户端 P95 为 59.31–59.95 ms，第一版 0.05 为 60.39–61.49 ms。四份输出都与各自的单路结果逐字节一致。耗时仅覆盖检索请求，线上音频准备、跨机传输和 ASR 解码需另测。

### 局部分差对照

继续使用相同的 768 句和以下同轮基线。第二版和第一版均用各语种同一批 4,096 条训练录音、种子 980、10 轮训练、冻结 Gemma v3。分差版只改变重排特征和对应分类器。为检验召回上限附近的识别效果，增加了宽松的 0.005 门限。

| 条件 | 平均词数 | 池内命中数 | 空列表句数 | CER / WER（%） |
| --- | ---: | ---: | ---: | ---: |
| 无提示 | 0 / 0 | 0 / 0 | 768 / 768 | 10.10 / 4.24 |
| 粗排 50 | 50 / 50 | 289 / 368 | 0 / 0 | 9.88 / 4.79 |
| 第一版 0.05 | 4.21 / 2.01 | 245 / 251 | 89 / 215 | 10.12 / 5.14 |
| 第二版 0.005 | 23.34 / 10.01 | 283 / 337 | 0 / 0 | 10.07 / 5.46 |
| 第二版 0.05 | 4.93 / 2.17 | 258 / 272 | 7 / 63 | 10.33 / 5.59 |
| 第二版 0.25 | 1.45 / 0.53 | 206 / 160 | 181 / 440 | 10.24 / 4.70 |
| 第二版 0.50 | 0.70 / 0.19 | 171 / 79 | 389 / 629 | 10.26 / 4.25 |

同为 0.05 时，第二版在有多个池内标注的句子中命中 116/159 和 122/183 个词，第一版为 109/159 和 111/183。恰好送齐且没有多送的句数从 1/74 和 2/82 变为 1/74 和 8/82。与此同时，两类没有池内标注的录音合计收到的词数从 1,702 / 693 增至 2,258 / 849。这里的两类分别是无标注和标注全在词表外，无法据此断定具体哪个提示造成了识别错误。两版同门限的提示预算不同。

本轮第二版所有门限的中文 CER 均高于粗排 50，英文 WER 均高于无提示。保留原有默认路径。以上均为受限开发集的选模记录，未发布为正式成绩。早期映射可用 AmphionEval !222 的 `ae open-audio-llm hotword-audit --allow-legacy` 配合原始报告复核，缺少逐条参考标注摘要时，结果的 `reference_verified` 为 `false`。新映射直接使用该命令，不加兼容参数。

### 隔离拟合录音后的对照

2026-12-22 在同一受限开发集的中英各 768 句上，使用包含 AmphionEval !222 的 `ae` 复测。每种语言的 4,096 条训练录音与第二版相同。排除拟合录音后，中文拟合词表为 22,853 词，英文为 446,597 词。前 100 名候选中含有标注词的拟合录音分别有 1,233 / 1,642 条。服务使用原有的 26,465 / 447,928 词。两种语言的粗排映射均与前一轮门限实验逐字节一致，各自四份检索报告的参考标注摘要一致。

同轮共 9,216 次解码，全部成功。各格为中文 / 英文，最后一列只统计预热后的单路本机 HTTP 检索往返。原第二版的提示由上轮保存的映射提供，重新解码，不重复计检索时间。

| 条件 | 平均词数 | 池内命中数 | 空列表句数 | CER / WER（%） | 检索 P95（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无提示 | 0 / 0 | 0 / 0 | 768 / 768 | 9.87 / 4.26 | — |
| 粗排 50 | 50 / 50 | 289 / 368 | 0 / 0 | 9.78 / 4.75 | 21.01 / 22.73 |
| 第二版 0.05 | 4.93 / 2.17 | 258 / 272 | 7 / 63 | 10.25 / 5.60 | — |
| 隔离版 0.005 | 6.47 / 6.05 | 259 / 314 | 1 / 0 | 10.65 / 5.29 | 21.63 / 23.22 |
| 隔离版 0.05 | 1.42 / 1.25 | 201 / 236 | 171 / 188 | 10.22 / 5.13 | 21.48 / 23.05 |
| 隔离版 0.25 | 0.44 / 0.24 | 137 / 96 | 498 / 599 | 9.92 / 4.34 | 21.84 / 23.12 |

同为 0.05 时，隔离版在没有池内标注的录音上共送出 567 / 453 个词，较原第二版明显减少，同时少命中 57 / 36 个池内标注。中文放宽到 0.005 后与原第二版命中数相近，平均多送 1.54 个词，CER 高 0.41 个百分点。隔离版 0.25 的 CER / WER 在这三档中最低，只命中 137/332 和 96/389 个池内标注，相对无提示中文多错 6 个字，英文多错 6 个词。差距较小，且未做客户回归。此次隔离训练没有证明可以兼顾高召回和识别收益。保留现有默认策略，暂不对这组实验权重做线上性能优化。

### 分桶与连续窗口的同轮解码

2026-12-22 仍取登记 `dev` 中英各前 768 句，每组同一 ASR 服务进程内解码 12,288 次，均成功。分桶组只改第二版拟合时的音频编码，窗口组固定分桶后改用第三版。两组均核对录音 ID、参考、词表和映射摘要。下表每格依次为中文 / 英文。两个基线和上一版的识别结果在每轮重新测量，跨轮同一策略有波动。

| 对照组 | 门限 | 上一版 CER / WER（%） | 实验版 CER / WER（%） | 实验版池内命中数 | 实验版平均送词 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 分桶，无提示 9.81 / 4.26，粗排 50 为 9.75 / 4.72 | 0.005 | 10.79 / 5.32 | 10.58 / 5.26 | 259 / 315 | 6.63 / 6.06 |
| 分桶 | 0.05 | 10.32 / 5.11 | 10.39 / 5.13 | 204 / 235 | 1.46 / 1.24 |
| 分桶 | 0.25 | 10.05 / 4.38 | 10.35 / 4.38 | 145 / 93 | 0.45 / 0.23 |
| 窗口，无提示 9.86 / 4.24，粗排 50 为 9.66 / 4.74 | 0.005 | 10.50 / 5.26 | 10.46 / 5.46 | 257 / 320 | 6.18 / 5.82 |
| 窗口 | 0.05 | 10.31 / 5.09 | 10.36 / 5.08 | 212 / 238 | 1.53 / 1.27 |
| 窗口 | 0.25 | 10.04 / 4.37 | 10.12 / 4.38 | 149 / 116 | 0.50 / 0.29 |

0.05 时，分桶切换到窗口后，中文多词录音的池内命中从 89 增至 97，英文保持 104。在没有池内标注的录音上，送词总数从 579 / 451 增至 622 / 470。未标注的词不一定无用，需结合解码结果判断。单路本机 HTTP 检索 P95 分别为 23.98 / 22.38 ms 和 21.66 / 23.29 ms，两组在不同作业里测量，不能据此判断提速。

按 `ae` 的 `exact_set` 统计，每句送出的集合与池内标注恰好相同才算通过。无池内标注时要求空列表。下列每格为符合条件的句数 / 该组总句数，按语种分列。

| 0.05 门限 | 无标注 | 标注全在池外 | 池内单词 | 池内多词 |
| --- | ---: | ---: | ---: | ---: |
| 分桶中文 | 85/217 | 63/304 | 36/173 | 7/74 |
| 窗口中文 | 71/217 | 78/304 | 34/173 | 9/74 |
| 分桶英文 | 136/346 | 32/134 | 59/206 | 13/82 |
| 窗口英文 | 135/346 | 26/134 | 62/206 | 13/82 |

两组各档 CER / WER 都高于同轮无提示。先保留实验选项，不切换线上策略。以上为开发集选型，未做独立客户验收。

### 逐词 BCE 与按句 ZLPR 对照

2026-12-22 固定第三版窗口、分桶和拟合词表，只换训练损失。用同一批中英各 768 句，在同一 ASR 进程完成 13,824 次解码，无失败。每格依次为中文 / 英文。池内标注共 332 / 389 个。输入 token 包括音频、指令和热词，按每组 768 次请求的服务累计计数之差计算均值。

| 条件 | 平均送词 | 池内命中数 | 空列表句数 | 平均输入 token | CER / WER（%） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无提示 | 0 / 0 | 0 / 0 | 768 / 768 | 81.5 / 96.4 | 10.09 / 4.24 |
| 粗排 50 | 50 / 50 | 289 / 368 | 0 / 0 | 275.4 / 269.6 | 9.87 / 4.72 |
| BCE 0.005 | 6.18 / 5.82 | 257 / 320 | 5 / 0 | 106.4 / 115.9 | 10.52 / 5.54 |
| ZLPR 0.005 | 7.68 / 6.76 | 272 / 336 | 13 / 3 | 113.6 / 119.1 | 10.25 / 5.35 |
| BCE 0.05 | 1.53 / 1.27 | 212 / 238 | 165 / 185 | 89.6 / 101.8 | 10.40 / 5.06 |
| ZLPR 0.05 | 1.80 / 1.42 | 230 / 252 | 206 / 209 | 90.6 / 102.3 | 10.56 / 5.03 |
| BCE 0.25 | 0.50 / 0.29 | 149 / 116 | 474 / 561 | 84.6 / 97.9 | 10.21 / 4.39 |
| ZLPR 0.25 | 0.51 / 0.29 | 160 / 118 | 478 / 580 | 84.7 / 97.8 | 10.06 / 4.34 |
| ZLPR 0.50 | 0.14 / 0.06 | 68 / 31 | 667 / 720 | 82.5 / 96.7 | 9.97 / 4.19 |

在送词量接近的 0.25 档，ZLPR 比 BCE 多命中 11 / 2 个词，没有池内标注的录音上少送了 18 / 15 个词。池内多词录音中恰好送齐的仅 12/74 和 2/82 句。与无提示相比，中文少错 4 字，英文多错 8 词。0.50 档英文少错 4 词，但仅 48 句有提示，覆盖不到一成的池内标注。无提示中文 CER 在这三轮间波动了 0.28 个百分点，小幅差异仍待独立复核。

0.005 档命中数相当于粗排 50 的 94.1% / 91.3%，单路本机 HTTP 检索 P95 为 22.67 / 23.83 ms，不含 ASR 解码和并发排队。该档两语种的整体错率都高于同轮无提示和粗排 50。三轮实验仍未找到能同时保留高召回、减少提示并改善识别的配置。未用留出的说话人选门限，未做客户回归，保留服务默认路径。

### 整句门限与逐词门限

冻结 ZLPR 权重，另做一次离线诊断。最高分未达到 0.05 时整句返回空列表，其余录音保留 0.005 档的全部候选和顺序。同轮使用开发集前 768 / 768 句，7,680 次解码全部成功。各列依次为中文 / 英文。

| 条件 | 平均送词 | 池内命中数 | 多词恰好选对句数（共 74 / 82） | CER / WER（%） |
| --- | ---: | ---: | ---: | ---: |
| 无提示 | 0 / 0 | 0 / 0 | 0 / 0 | 9.71 / 4.21 |
| 粗排 50 | 50 / 50 | 289 / 368 | 0 / 0 | 9.87 / 4.79 |
| 逐词 0.005 | 7.68 / 6.76 | 272 / 336 | 0 / 0 | 10.30 / 5.30 |
| 整句 0.05，逐词 0.005 | 6.64 / 5.34 | 267 / 324 | 0 / 0 | 10.55 / 4.79 |
| 逐词 0.05 | 1.80 / 1.42 | 230 / 252 | 4 / 10 | 10.43 / 5.02 |

加入整句门限后，中文 206 句、英文 209 句返回空列表，仍送词的句子保留了原来的全部候选。只清空整句无法把原来多送的列表改成恰好选对的非空列表。两语种错率均高于同轮无提示。该诊断只用于定位问题，未加入服务。

### 拼写顺序的同轮对照

2026-12-22 复用第三版 ZLPR 的训练录音、隔离拟合词表、分桶和训练参数，第四版增加 `--ordered`。两版都从 100 个候选中最多送 50 个词。用 `ae` 在同一 ASR 进程重放各自的候选，每组中文 / 英文各 768 句，12,288 次解码全部成功。池内标注共 332 / 389 个。

| 条件 | 平均送词 | 池内命中数 | 多词恰好选对句数（共 74 / 82） | CER / WER（%） |
| --- | ---: | ---: | ---: | ---: |
| 无提示 | 0 / 0 | 0 / 0 | 0 / 0 | 9.81 / 4.23 |
| 粗排 50 | 50 / 50 | 289 / 368 | 0 / 0 | 9.81 / 4.75 |
| 第三版 0.005 | 7.68 / 6.76 | 272 / 336 | 0 / 0 | 10.45 / 5.32 |
| 第四版 0.005 | 7.63 / 4.48 | 274 / 321 | 0 / 0 | 10.11 / 5.53 |
| 第三版 0.05 | 1.80 / 1.42 | 230 / 252 | 4 / 10 | 10.46 / 5.03 |
| 第四版 0.05 | 1.92 / 1.06 | 245 / 234 | 5 / 12 | 10.41 / 5.06 |
| 第三版 0.25 | 0.51 / 0.29 | 160 / 118 | 12 / 2 | 10.12 / 4.30 |
| 第四版 0.25 | 0.67 / 0.21 | 181 / 97 | 8 / 1 | 10.12 / 4.34 |

0.005 档加入顺序特征后，中文少错 41 字，英文多错 16 词，两种语言仍没有一条多词句恰好选对。0.05 档中文多命中 15 个，英文少命中 18 个。第四版在该档的单路本机 HTTP 检索 P95 为 23.75 / 25.11 ms，第三版此前测得 22.64 / 23.92 ms。三档错率均高于同轮无提示。只跑了一个训练种子，保留实验开关，服务默认路径不变。

### Jev 逐词核验的小样本对照

2026-12-22 从同一登记开发集各取前 128 句，中文只覆盖 4 位说话人，英文覆盖 50 位。用 `ae open-audio-llm hotword-retrieve` 取第三版 ZLPR 在 0.005 档的前 10 个词，不足 10 个不补齐。上限用于控制核验成本。两次运行的初始候选文件逐字节相同。另测直接提高 Gemma 门限的两组对照，均沿用上限 10。

对每个候选分别提问 `Does a speaker in audio_0 say the exact word or phrase {word}?`，其中 `{word}` 是保留原文字符的 JSON 字符串，含双引号。用 Qwen-Audio-3.1-Jev（Base）和 Qwen-Audio-3.1-Jev-Tiny 的 `decision` 接口做完整音频推理，按原顺序保留 `Noul` 概率至少为 0.5 的词。核验只看音频和候选，无法找回初选漏掉的词。每格依次为中文 / 英文，池内标注共 48 / 60 个，含多个池内词的录音共 10 / 12 句。

| 条件 | 平均送词 | 池内命中数 | 空列表句数 | 多词恰好选对句数 | 检索 P95（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 粗排 50 | 50 / 50 | 32 / 56 | 0 / 0 | 0 / 0 | 21.30 / 23.25 |
| Gemma 0.005 | 4.71 / 6.27 | 25 / 44 | 2 / 0 | 0 / 0 | 22.73 / 23.79 |
| Gemma 0.05 | 1.48 / 1.42 | 22 / 33 | 38 / 34 | 0 / 1 | 22.36 / 23.22 |
| Gemma 0.25 | 0.32 / 0.25 | 16 / 19 | 97 / 98 | 2 / 0 | 22.33 / 23.62 |
| Gemma 0.005 + Base | 0.72 / 2.19 | 24 / 38 | 80 / 18 | 3 / 0 | 3605.02 / 3656.58 |
| Gemma 0.005 + Tiny | 3.45 / 5.84 | 24 / 44 | 33 / 0 | 0 / 0 | 601.03 / 611.39 |

中文候选总数从 603 降到 92，Base 保住了初选 25 个命中的 24 个，覆盖全部 48 个池内标注的一半。39 句没有热词标注的中文录音中，Base 有 36 句返回空列表。英文候选从 802 降到 280，Base 丢掉了 6 个命中。Tiny 在英文保住全部 44 个命中，但仍送出 748 个词。标注可能不完整，未命中标注的词不能直接当作负例。

时延为单张 A800 上单路本机 HTTP 往返，包含 Gemma 和所选核验步骤，不含 ASR 解码及并发排队。使用 Transformers 5.26.0、BF16，每个问题单独前向，`causal_conv1d_fn` 和 `chunk_gated_delta_rule` 均回退到 PyTorch 参考实现。未测流式或合批优化。

用 `ae open-audio-llm vllm` 在同一 AmphionASR-1.7B 进程解码 7 组，1,792 次请求全部成功。平均输入 token 按每组前后的服务累计计数计算，包含音频、指令和热词。

| 条件 | 平均输入 token | CER / WER（%） |
| --- | ---: | ---: |
| 无提示 | 71.09 / 97.59 | 30.77 / 4.24 |
| 粗排 50 | 263.20 / 270.55 | 30.56 / 3.76 |
| Gemma 0.005 | 91.05 / 118.54 | 33.55 / 5.96 |
| Gemma 0.05 | 78.90 / 103.45 | 32.16 / 4.94 |
| Gemma 0.25 | 73.02 / 98.80 | 30.99 / 4.31 |
| Gemma 0.005 + Base | 74.79 / 105.25 | 30.77 / 5.18 |
| Gemma 0.005 + Tiny | 85.53 / 117.24 | 31.57 / 5.80 |

相对 Gemma 0.005，Base 让 ASR 在 128 句中合计少读 2,082 / 1,701 个 token。对比无提示，中文总错误数相同，英文多错 12 个词。之前单独跑的四组对照中，Base 为 30.93% / 5.25%，无提示为 30.77% / 4.16%。中文样本集中，不能把这批错率与前 768 句直接比较。两版模型卡均将权重标为 CC BY-NC-SA 4.0。这批开发集核验输出只用于诊断，未参与训练。Jev 本体未接入实时服务。

## 历史实验与复现

下文保留按教师初稿加权的试训方法，供复核已有登记和实验。动态选词不走这条训练流程。

### 句内排序训练信号

`rag-asr-train` 使用 `--utility-labels` 启用 `rag_asr.utility_loss.utility_ranking_loss`，与原有双向对比学习损失相加。每行对应一条录音，所有张量按同一候选词顺序排列。

- `logits` 是可反向传播的检索分数。`gold` 包括所有正确词，漏检的正确词也要补回候选。`missed` 是无热词初稿漏写的正确词，权重 `miss_weight` 显式传入，取值至少为 1。
- `measured` 标出老师实际给过 `u_add` 的位置。只把本句内低于已测词效用中位数、标为 `near_sound` 且不属于 `gold` 的词作为负例。填充位的所有掩码均为假。
- 对同一句的正负词对计算 `softplus(负例分数 − 正例分数)`，乘上正例权重后按词对数取均值。没有词对时梯度为零。无热词句保留给后续整句开关训练。权重、开关和门限只用 `dev` 选择。

若要给没有排序词对的漏词也加权，可在下方训练命令中加 `--utility-a2t-miss-weight 2`。它对每个正确词的音频到文本交叉熵单独加权，初稿漏词乘指定倍数，其余乘 1，最后除以正例数。整体损失尺度会随漏词比例变化。该参数要求已登记的标签、有限且至少为 1 的倍数、正的 `--loss-w-a2t` 和至少一个负例。省略时沿用原训练方式。

`--utility-miss-weight` 仍只控制句内排序。两个参数同时启用时，有排序词对的漏词在两项损失中各自加权，文本到音频损失保持原样。每轮日志中的 `A2T` 按语种汇总各卡实际使用的漏词次数和正例次数，采样重复时重复计数。

### 标签登记与微调

每种语言使用一份独立的 ADC 标签版本。`languages` 只填该语种，`provenance.sources` 包含对应的 `common_voice_{zh,en}@retrieval-v1-20261221`。`train` 划分只允许 `train`，`statistics.record_count` 填标签行数。`artifacts.utility_labels` 指向一份有 SHA-256 的 gzip JSONL 文件，制品的 `metadata.teacher` 记录 `模型名@版本`。更换教师时重新打标并登记新版本。

每行保留训练样本的 `source` 和 `id`，`missed` 列出无提示初稿漏写的正确词，`candidates` 最多 50 个，每个包含 `word`、布尔值 `near_sound` 和数值 `u_add`，未测填 `null`。以下为格式示例。

```json
{"source":"common_voice_en@retrieval-v1-20261221:train","id":"example","missed":["coast"],"candidates":[{"word":"cost","near_sound":true,"u_add":-1.0},{"word":"other","near_sound":false,"u_add":0.3}]}
```

训练入口会从已登记的 `train` 取正确词并补回漏检词，拒收来源不符、重复或查不到的 ID。排序阶段只训练已打标、有正确词且满足时长限制的句子。每种语言的负词表取自该语种完整训练划分。无需传入额外的训练清单、词表或验证清单。下面的变量须指向实际登记、模型和实验配置，标签未生成时不能启动。

```bash
torchrun --standalone --nproc-per-node=1 -m rag_asr.train \
  --base-model-path "$GEMMA_BASE" --resume "$V3_ADAPTER" \
  --utility-labels "$ZH_LABEL_REF" "$EN_LABEL_REF" --utility-teacher "$TEACHER_REF" \
  --utility-weight "$RANK_WEIGHT" --utility-miss-weight "$MISS_WEIGHT" \
  --lang-batches --output-dir "$OUT"
```

`--utility-weight` 是辅助损失系数，必须大于 0。`--utility-miss-weight` 至少为 1。冻结音频编码器续训时，保存的 adapter 包含 v3 已训练的音频编码器和投影权重。用 `ae` 单独做模型选择与验收，无验证成绩时不能根据文件名 `best_adapter.pt` 判断优劣。

## 重建与核验

训练和调参的登记引用见 [cv-hotword-utility.yaml](../configs/cv-hotword-utility.yaml)。`ae eval-sets show asr/cv-hotword-retrieval-dev@v1-20261221` 应只包含 `validation`，指向 `common_voice_{zh,en}@retrieval-v1-20261221` 的 `dev`，可见性为 `restricted`。复核训练与验收文本是否重合时，用 `audio-data-contract` 的 `scripts/eval_overlap/check_text.py eval` 指定这份 `--configs`，目录需同时包含原始测试集和新版本声明。

使用 AIDC 已部署的原始登记和两份固定的源训练排除名单。迁移时录音路径已改写，Git 中的旧 `legacy_asr` 清单与 AIDC 同名版本的文件摘要不同。`utility_data.SOURCE_SHA256` 固定了 AIDC 上的 8 份输入，版本号相同但摘要不同会中止构建。名单来自 `audio-data-contract` 的 `scripts/eval_overlap/check_text.py`，生成方法与覆盖范围见该仓库 `docs/datasets/cv-hotword-retrieval.md`。在 RAG-ASR 仓库运行，`work` 必须指向新目录。

```bash
work=$(mktemp -d)
for lang in zh en; do
  cp "/workspace/data/datasets/common_voice_${lang}/versions/retrieval-v1-20261221/source_overlap.txt" \
    "$work/commonvoice_${lang}_hotwords@hotwords-v1-20260805@train.txt"
done
PYTHONPATH=src python -m rag_asr.utility_data \
  --catalog /workspace/data/registry/catalog --roots /workspace/data/registry/roots.json \
  --overlap "$work" --output "$work/rebuilt"
```

脚本按原始顺序保留 Lhotse 记录和 `custom.hotwords`，只写清单、源排除名单和 `qc.json`，沿用原音频路径。核对结果时检查四份清单的条数、时长、无热词句数和 SHA-256。初次构建使用 Python 3.14.7，压缩库版本可能影响 gzip 字节。登记时按数据仓库流程发新版本，保留已有产物。

## 历史实验的小样本训练标签

`common_voice_{zh,en}@utility-pilot-v1-20261221` 只用于检查训练流程。每种语言固定抽取 256 条有热词句和 64 条无热词句，种子为 980。近音候选和等量对照来自对应语种的训练词表，未经过 Gemma v3 前 50 词检索。中文有 390 对、英文有 298 对有效排序词，其中共 100 对涉及初稿漏词。对比学习只使用有热词句，保留空热词记录供后续研究。

复现时需安装本项目 `utility` 可选依赖、`audio-data-contract` 和包含 `hotword-labels` 的 AmphionEval。校验教师交付包，关闭 MTP，使用登记的 `builder` 中的 `tf_chat_template.jinja` 启动本机服务。以下命令在独立的空目录中运行。

```bash
teacher=AmphionASR-1.7B@ar-r7-confgate-20261205
registry=(--catalog "$AUDIO_DATA_CATALOG" --roots "$AUDIO_DATA_ROOTS_FILE")
python -m rag_asr.utility_pilot "${registry[@]}" --output samples
mkdir drafts
for lang in zh en; do
  ae open-audio-llm vllm --task asr --no-hotwords --no-language --port 18091 \
    --model "${teacher%@*}" --supervisions "samples/$lang/supervisions.jsonl.gz" \
    --recordings "samples/$lang/recordings.jsonl.gz" --concurrency 32 --output "drafts/$lang.json"
done
python -m rag_asr.utility_pilot "${registry[@]}" --output near --mine --drafts drafts --teacher "$teacher"
for lang in zh en; do
  ae open-audio-llm hotword-labels "${registry[@]}" --selection "near/$lang" \
    --teacher "$teacher" --port 18091 --workers 24 --output "$lang.jsonl.gz"
done
```

要从 Gemma v3 对每句训练录音实际检索出的前 50 个词中挖掘候选，用下列命令替代上面的 `--mine` 步骤。后续 `ae open-audio-llm hotword-labels` 的 `--selection` 改为 `"mined/$lang"`，输出写入新目录。运行环境同时需要 Gemma、读音词典和 AmphionEval 的文本规范化依赖。

```bash
python -m rag_asr.utility_pilot "${registry[@]}" --output mined --mine \
  --drafts drafts --teacher "$teacher" --gemma-base "$GEMMA_BASE" --v3-adapter "$V3_ADAPTER"
```

入口校验固定的 EmbeddingGemma 2 和 v3 权重。各语种用本语种完整训练词表，按录音检索，`top50.jsonl.gz` 的 `words` 保留原始排名。筛去正确词及参考中已出现的词，按排名各取至多 5 个近音词和等量非近音对照，数量取较短一组。某组为空就保留空候选，不从其他录音或词表补齐。`selection.json` 记录权重、词表与排名文件摘要。登记时保留原始排名，教师标签中只含实际测过的候选。

更换候选策略或教师后，重新打标并在数据仓库登记新版本。训练使用已登记版本和 `--utility-teacher`，禁止用验收集生成新标签。

### 复现前 50 词试训

2026 年 12 月 21 日的 `common_voice_{zh,en}@utility-top50-v1-20261221` 已在 `audio-data-contract` 登记，详见该仓库 `docs/datasets/cv-hotword-utility-top50.md`。与 `utility-pilot-v1-20261221` 使用同一组 640 条录音，两个版本不要拼接。每种语言保留 64 条无热词句，另外 256 条用于对比学习。

| 语种 | 有配对候选的句子 | 有效排序句 | 有效排序词对 | 涉及初稿漏词的词对 |
| --- | ---: | ---: | ---: | ---: |
| 中文 | 71 | 54 | 174 | 5 |
| 英文 | 53 | 43 | 126 | 27 |

同一个漏词可能和多个负例配对。按录音内的漏词计数，中文 38 个中有 33 个所在句无配对候选，剩余 5 个进入排序。英文 102 个中有 85 个所在句无配对候选，另有 2 个所在句无低于中位数的近音负例，剩余 15 个进入排序。全部正确词原本都参加音频到文本训练，只有进入排序的漏词能用到原来的排序加权。

使用上文的 ADC 环境变量、固定的 EmbeddingGemma 2 和 v3 权重，`OUT` 选一个新目录。单卡运行以下命令可复现这轮训练配置。

```bash
torchrun --standalone --nproc-per-node=1 -m rag_asr.train \
  --base-model-path "$GEMMA_BASE" --resume "$V3_ADAPTER" \
  --utility-labels common_voice_zh@utility-top50-v1-20261221 common_voice_en@utility-top50-v1-20261221 \
  --utility-teacher AmphionASR-1.7B@ar-r7-confgate-20261205 --utility-weight 0.1 --utility-miss-weight 2 \
  --lang-batches --batch-size 16 --num-negatives 128 --lr 1e-5 --epochs 1 --temperature 0.0164 \
  --warmup-ratio 0.05 --max-duration-s 15 --num-workers 2 --seed 42 --log-every 1 --output-dir "$OUT"
```

ACP `pt-y7t91o5v` 完成 32 步，所有权重有限。适配器与池化层的 14 个张量更新，音频编码器和投影的 752 个张量与起点相同。该结果仅验证数据和训练流程。12 月 5 日教师启动时有分词器正则警告，候选与空提示的参考 token 已逐句核对一致。

## 验收边界

用 `ae eval-sets show asr/cv-hotword-retrieval@v1-20261221` 核对[登记选择](../configs/cv-hotword-retrieval.yaml)。只取原始 `test` 中 `custom.clean.pass` 为真的样本，未设条数和时长上限。以排序后、换行拼接且末尾无换行的 ID 集合计算 SHA-256，须与 `utility_data.ACCEPTANCE` 一致。隔离训练数据时使用全部原始测试样本，包括被质检拒绝的 205 句。

M2 的 `none`、`v3`、`oracle` 三种条件使用同一组 ID。旧 `tfdev_*` 由测试集产生，禁止用于打标、训练、门限和模型选择。Gemma v3 曾用每种语言的 2,000 句测试样本做验证，报告需说明这一限制。正式验收通过 `ae` 单独运行，保留每句实际送入识别模型的 0–50 个词及顺序。评测集登记只固定样本，不能替代检索、提示词和打分口径的核对。
