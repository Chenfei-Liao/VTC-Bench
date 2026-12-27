# 评测数据集

依赖 `Pillow`、`pyarrow`，自动下载另需 `huggingface_hub`。无需安装 Hugging Face `datasets`、lmms-eval 或配置 GPT 密钥。

```python
from vtcbench import datasets

name = 'chartqa'
print(datasets.NAMES, datasets.source(name), datasets.max_tokens(name))
for doc, image, prompt in datasets.samples(name, 'small.jsonl', limit=2, seed=42):
    print(doc['index'], doc['category'], image.size, prompt)
    print(datasets.correct(name, '25%', doc))
```

`small.jsonl` 每行一个对象，例如 `{"question":"What is the share?","image":"chart.png","answer":"0.25","type":"human_test"}`。图片路径相对数据文件，也可用绝对路径。可用 JSON 数组或单个 Parquet 文件；Parquet 的 `image` 还可以是原始字节或 Hugging Face 的 `{bytes, path}` 结构。仅使用可信本地数据。返回 RGB PIL 图片，`doc` 只保留可序列化的评分和标识字段。没有 `index` 时用打乱前的行号。`limit=None` 遍历全部，正整数取固定种子洗牌后的前 N 项；抽样单位为题目，不保证保留完整题组。

`path=None` 会通过 Hugging Face Hub 缓存固定提交的指定评测分片。`source(name)` 给出仓库、提交和相对路径，也可将按此布局存放的本地目录作为 `path`。**limit 只限制输出，不限制下载量**，首次运行会下载该 split 的所有分片并用 Arrow 加载；小规模验证建议用本地小文件。GQA 原始问题文件可直接指定 `testdev_balanced_instructions` 下的 Parquet，须保留同级目录 `testdev_balanced_images`，按 `imageId` 对 `id` 关联；自制单文件请直接放入 `image`。

## 评分口径
提示词和生成长度参照 `external/DART/lmms-eval/lmms_eval/tasks` 的默认配置；MMStar 使用原项目的 16 token。`correct` 返回单题布尔值，不计算跨题聚合指标。

- `mmstar`：Lin-Chen/MMStar val，问题内含选项，沿用原有前缀匹配。
- `chartqa`：lmms-lab/ChartQA test，`type` 区分子集。非零数值允许 5% 相对误差，百分数转小数；零或文本按忽略大小写的字符串比较。
- `gqa`：lmms-lab/GQA testdev balanced，忽略大小写和 ASCII 标点后精确匹配。
- `pope`：lmms-lab/POPE 默认 test，去首尾空白、忽略大小写后严格匹配 yes/no；平均值为准确率，不是 F1。
- `ocrbench`：echo840/OCRBench test，`answer` 可为字符串或候选列表，任一子串命中即正确。保留 `question_type` 对应的分类和 `dataset`；HME100k 按 DART 去空格与换行。全量正确题数对应总分。
- `mme`：lmms-lab/MME test，按 DART 解析 yes/no、y/n 和前四字符，保留 `question_id` 供配对。单题均值不等于官方按类别合计的 Accuracy + Accuracy+。
- `mmbench`、`mmbench_cn`：lmms-lab/MMBench 英文、中文有标签 dev。使用 `hint` 和非空 `A`–`E` 构造问题。只运行本地选项字母及唯一选项文本匹配，未解析按错计，不调用 GPT 兜底，也不做循环题组聚合，不能等同官方 GPT 评分。

离线测试：`.venv/bin/python -B -m unittest discover -s tests -p test_datasets.py`。
