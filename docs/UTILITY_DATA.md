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

## 句内排序训练信号

`rag_asr.utility_loss.utility_ranking_loss` 是独立的辅助损失，尚未接入 `rag-asr-train`。需要在上述 `train` 上重新打标，再与原始对比学习目标一起使用。每行对应一条录音，所有张量按同一候选词顺序排列。

- `logits` 是可反向传播的检索分数。`gold` 包括所有正确词，漏检的正确词也要补回候选。`missed` 是无热词初稿漏写的正确词，权重 `miss_weight` 显式传入，取值至少为 1。
- `measured` 标出老师实际给过 `u_add` 的位置。只把本句内低于已测词效用中位数、标为 `near_sound` 且不属于 `gold` 的词作为负例。填充位的所有掩码均为假。
- 对同一句的正负词对计算 `softplus(负例分数 − 正例分数)`，乘上正例权重后按词对数取均值。没有词对时梯度为零。无热词句保留给后续整句开关训练。权重、开关和门限只用 `dev` 选择。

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

## 验收边界

用 `ae eval-sets show asr/cv-hotword-retrieval@v1-20261221` 核对[登记选择](../configs/cv-hotword-retrieval.yaml)。只取原始 `test` 中 `custom.clean.pass` 为真的样本，未设条数和时长上限。以排序后、换行拼接且末尾无换行的 ID 集合计算 SHA-256，须与 `utility_data.ACCEPTANCE` 一致。隔离训练数据时使用全部原始测试样本，包括被质检拒绝的 205 句。

M2 的 `none`、`v3`、`oracle` 三种条件使用同一组 ID。旧 `tfdev_*` 由测试集产生，禁止用于打标、训练、门限和模型选择。Gemma v3 曾用每种语言的 2,000 句测试样本做验证，报告需说明这一限制。正式验收通过 `ae` 单独运行，保留每句实际送入识别模型的 0–50 个词及顺序。评测集登记只固定样本，不能替代检索、提示词和打分口径的核对。
