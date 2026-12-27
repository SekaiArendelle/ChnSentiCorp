# 基于机器学习与预训练语言模型的中文评论情感分类研究

用相同数据、分类器和选参规则，对比字符 TF-IDF 与冻结中文 RoBERTa 两种表示。标签 `1` 表示正面，`0` 表示负面。详见[实验报告](REPORT.md)与[实测指标](results/metrics.json)。

## 复现

安装 [uv](https://docs.astral.sh/uv/)，在仓库根目录依次执行：

```bash
uv sync --locked
uv run --locked python -m sentiment.prepare
uv run --locked python -m sentiment.evaluate
```

- 使用 Python 3.12 和 CPU。首次运行需联网安装依赖、访问 Hugging Face；原始数据和权重缓存于 `data/`。重新运行 prepare 会校验文件并重建清洗结果，evaluate 每次重新拟合、覆盖上次输出。
- `sources.json` 固定了 [ChnSentiCorp](https://huggingface.co/datasets/lansinuote/ChnSentiCorp) 和 [uer/chinese_roberta_L-2_H-128](https://huggingface.co/uer/chinese_roberta_L-2_H-128) 的版本、地址与 SHA-256。若网络受限，可按清单将文件手动放到 `data/<清单键名>`，再执行上述命令。使用数据与模型前请核对上游使用条件。
- `sentiment/prepare.py` 负责清洗、全局去重和保留原始划分；`sentiment/models.py` 定义表示与分类器；`sentiment/evaluate.py` 负责计时、指标以及难例筛选。

| 输出文件 | 内容 |
| --- | --- |
| `data/{train,validation,test}.jsonl`、`data/stats.json` | 清洗后的样本和各划分统计 |
| `results/metrics.json` | 实验环境、选参轨迹、分阶段耗时、测试指标、混淆矩阵和难例错误数 |
| `artifacts/predictions.jsonl` | 测试集逐条文本、标签、两模型预测与候选难例标签 |
| `artifacts/errors.jsonl` | 至少一个模型预测错误的记录；`test:42` 表示原始测试集从 0 开始计数的第 42 号行 |

仓库只提交汇总指标，不提交权重、完整语料或逐条预测。报告为一次实验的静态记录，复跑时计时会变化。

## 质量检查

```bash
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

单元测试使用构造样本，不需要下载语料或预训练模型。
