<p align="center"><img src="docs/elsewhen.svg" width="100%" alt="Elsewhen"></p>

[English](README.md) · [下载交互回放](https://github.com/xiaoyulics/elsewhen/releases/download/v0.1.0/elsewhen.html) · [5,376 对分叉实验](https://github.com/xiaoyulics/elsewhen/releases/download/v0.1.0/field-study.html) · [Agent 协议](docs/protocol.md)

如果模型在某一步做了另一个选择，接下来会发生什么？

Elsewhen 是一套开源反事实实验工具。固定上文，在一个决策点短暂切换规则，然后恢复原有策略。两条路径各自延续自己的历史，在相同步骤对相同候选复用随机数。研究人员和 Agent 都能从一条统计曲线回到生成时的某一步。

## 从一间面包店开始

模型写下 *As the sun rises*。在第 4 个 token 上启用一次 Gamma 水印，*rises* 变成了 *rose*。后面连续 11 个 token 又完全相同。到了 +12，原路径出现了 *pastries*，另一条则是 *roasting vegetables*。

![两条真实生成轨迹在 +12 再次分开](docs/observatory.png)

试着在同一位置切换到 **Temperature 1.5**。你会看到干预方法变了，整段 24 个 token 却完全相同。再试试 Unigram 和 Adaptive。仅凭这次生成的文本，能辨认出哪种方法在那一步生效了吗？

从 [Releases](https://github.com/xiaoyulics/elsewhen/releases/tag/v0.1.0) 下载 HTML 后直接用浏览器打开。页面为英文，支持离线回放。也可以用 Python 3.9 以上版本，在新环境里运行下面的命令。

~~~sh
git clone https://github.com/xiaoyulics/elsewhen.git
cd elsewhen
python -m pip install .
elsewhen demo --panel --open
elsewhen twins trial-106
elsewhen inspect trial-106 --lag 12
elsewhen verify --full
~~~

## 从一次观察到一组实验

- [水印实验](docs/watermark.md)涵盖 2 个模型、6 个提示、16 个种子、4 种水印，共 768 次干预。152 次改变了第一个 token，其中 66 次和其他水印产生了完全相同的改变轨迹。[逐组记录](docs/indistinguishable.json)
- [采样实验](docs/sampling.md)把水印替换为单步升温、降温、缩小候选集合或贪心解码。可以检查改变前后的候选分数和随机数。
- [扩展实验](docs/scale.md)使用另外 24 个续写开头，比较 7 种单步干预。5,376 对轨迹中有 1,792 对第一步不同，其中 1,133 对在观察窗口中至少经历过一次“相同后再次分开”。每个点只纳入该位置两侧仍有 token 的样本。
- [多种干预的共同选择](docs/occupancy.md)研究另一个问题。如果对原来的 192 个上下文重新采样，有多少次改变会与其他方法选择同一个新 token？对共享随机数的联合分布积分，得到 37.710%。在 Katana 上做 25,165,824 次五路重抽，结果为 37.713%。这些重抽只改变首步随机数，没有增加新模型样本。

以上数字对应各自固定的模型、提示、采样方法和窗口。不同 token 不一定代表不同语义，单个位置重新相同也不能证明干预的影响已经消失。

## 自己动手

~~~sh
elsewhen scale --html field.html --csv curves.csv
elsewhen agent --field field_point '{"model":0,"arm":"gamma","lag":12,"limit":3}'
elsewhen agent --field --mcp
~~~

[Core](docs/core.md) 让你接入可复现的状态转移函数。[Atlas](docs/atlas.md) 计算其他首步选择的概率与后续传播。[Observatory](docs/protocol.md) 展示具体分叉和状态。[Protocol](docs/protocol.md) 允许 Agent 通过 Python、JSONL 或 MCP 读取相同证据。

Agent Lab 用网格路径演示相同动作背后的状态差异。[Reasoning Lab 和 Alignment Lab](docs/pilots.md) 分别使用可校验的算术程序和有限资源分配策略。这三个实验室目前是受控模拟，不能用于推断真实模型的内部推理或安全性。

原有 `wmtrace` 命令和记录格式继续可用。新水印方法可以通过 [Python 插件](docs/algorithms.md) 加入。代码采用 [MIT 许可](LICENSE)，部分复用数据遵循 [独立的授权与来源说明](NOTICE.md)。
