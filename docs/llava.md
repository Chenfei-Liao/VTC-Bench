# LLaVA-OneVision 7B 单图后端

在仓库根目录运行（单张支持 BF16 的 NVIDIA GPU）：

```bash
CUDA_VISIBLE_DEVICES=3 bash llava-env.sh --backend llava --dataset mmstar --limit 1 --scale 2 --method all
```

`llava-env.sh` 使用 `${XDG_CACHE_HOME:-$HOME/.cache}/vtcbench-llava-4513`，首次启动安装 `requirements-llava.txt`，不加载 DART 的 Transformers 分支。主脚本可用 `exec bash llava-env.sh "$@"` 转发参数。默认下载 `llava-hf/llava-onevision-qwen2-7b-ov-hf`，固定版本见 `vtcbench.llava.REVISION`。`--model` 可指定含 processor 和权重的本地 HF 快照，不能直接传原版 LLaVA 仓库格式。

```python
from PIL import Image
from vtcbench.llava import Llava, METHODS

engine = Llava(None)
engine.max_new_tokens = 16
image = Image.open('example.jpg')
inputs = engine.prepare(image, 'What is shown?')
print(engine.predict(inputs))
for method in METHODS:
    print(method, engine.predict(inputs, budget=0.25, method=method))
```

`prepare` 先将 RGB 图片各边除以 `scale` 并向下取整（最小 1 像素），再走 HF 对话模板和 AnyRes。输入可多次顺序复用；不要并发调用同一个实例。`predict` 返回生成文本、最终送入解码器末层的视觉序列长度，计入保留的换行和汇总 token。`budget=None` 或 `1` 走原生生成；其他值表示保留比例，范围 `(0, 1)`。AnyRes 存在固定全图分支及离散网格，缩小图片不保证按面积减少 token，甚至可能长度相同。

## 对照实现及差异

- DART：参考 `external/DART/llava/model/language_model/modeling_llama_self.py`。在 Qwen2 前两层之后，用第二层旋转后的 K 的 L1 范数选最多 4 个图像和 4 个后续文本枢轴，按与枢轴余弦相似度从低到高补齐。与参考的集合迭代及整除后另加枢轴不同，固定按分数依次处理，枢轴计入预算，余数分配到前几个枢轴。
- FastV：参考 `external/EffiVLM-Bench/kv_cache_compression/qwen_model.py` 的 origin 分支，仅重算第二层最后一个查询对所有键的注意力，跨头平均。两种解码器方法保留原始位置，前两层仍为完整 KV，之后保留 `max(1, floor(N * budget))` 个视觉位置；该数字不代表所有层的缓存大小。
- VisionZip / PruMerge+：参考同目录 `siglip_model.py`，在投影前按每块 729 个 SigLIP token 分配预算。VisionZip 用倒数第二层多头注意力、5.4:1 主导/上下文分配和键聚类。PruMerge+ 用末层 Q/K、IQR 离群点与等步长采样，向量化计算最多 32 个邻居的加权贡献，每块附加一个剩余汇总 token。按原索引还原稀疏网格后，由 HF 负责去填充、插值和换行，再移除空位置并追加汇总。实际长度受裁剪、插值和附加 token 影响，不能直接用 `N * budget` 推算。

这是 HF Transformers 4.51.3、SDPA、贪心解码的适配，不保证与原仓库的模板、浮点运算、并列排序或输出逐位一致。只支持单图、无填充、batch size 1。

## 不下载模型的回归测试

```bash
bash llava-env.sh --help
CUDA_VISIBLE_DEVICES=3 LLAVA_TEST_DEVICE=cuda "${XDG_CACHE_HOME:-$HOME/.cache}/vtcbench-llava-4513/bin/python" -m unittest discover -s tests -p test_llava.py -v
```

测试在小型随机 OneVision 模型上检查末层实际输入长度、连续生成、极小预算和重复使用。省略 `LLAVA_TEST_DEVICE` 使用 CPU。测试不衡量模型准确率。
