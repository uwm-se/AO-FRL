# AO-FRL 中文导读

**Agent-Orchestrated Federated Representation Learning for Non-IID Data**

Lei Yao · Tian Zhao · IEEE COMPSAC 2026

[英文主页](../README.md) · [论文](https://doi.org/10.1109/COMPSAC69091.2026.00016) · [公开 PDF](https://boyang.cs.uwm.edu/publication/compsac2026_AO_FRL.pdf) · [完整结果 CSV](table-ii.csv) · [BibTeX](ao-frl.bib)

## 下一轮该多传哪一类样本？

假设不同客户端拍到的图片差别很大，有的以猫为主，有的以狗为主。要是分类器已经很擅长识别狗，却经常认错猫，服务器能否让客户端下一轮多提供一些猫的样本？

AO-FRL 让客户端用固定的编码器提取图像特征，上传经过裁剪的特征向量和标签。服务器训练分类器，并定期把分类器发回客户端。客户端反馈每一类的准确率，服务器据此调整各类的上传目标。

![三个类别的准确率分别为 20%、50%、80%，上传目标从各 100 个调整为 120、100 和 80 个。](assets/ao-frl.svg)

图中是一个教学示例。假设每类起初都需要 100 个样本，反馈系数为 1。A 类准确率为 20%，权重为 1.8，三类的平均权重为 1.5。所以 A 类的新目标为 `100 × 1.8 / 1.5 = 120`。这是所有客户端合计的目标，实际能上传多少取决于各自持有的样本。[查看分配函数](../utils.py)

## 论文报告了什么？

![CIFAR-100 八组设置的准确率与 Macro-F1 峰值。两个指标分别取峰值，可能对应不同轮次。](assets/table-ii.svg)

研究使用 CIFAR-100、20 个客户端和 Dirichlet α = 0.3 的数据划分，最多运行 80 轮。[论文表 II](https://boyang.cs.uwm.edu/publication/compsac2026_AO_FRL.pdf#page=7) 中，AO-FRL（σ = 0.02）在第 8 轮达到最高准确率 **66.66%**，FedAdam 在第 80 轮达到 **65.85%**。两者的准确率峰值相差 **0.81 个百分点**，Macro-F1 峰值相差 **0.78 个百分点**。

达到峰值的轮数无法直接换算成训练耗时。表中的 1,694 MB 是该 AO-FRL 配置收敛时的通信量。要知道第 8 轮用了多少流量，还需要逐轮日志。[查看八组结果](../README.md#published-results)

**复现实验前请留意反馈来源。** 论文描述的是客户端验证集反馈，公开代码使用客户端训练集的特征计算反馈。当前程序在单个进程中模拟客户端和服务器。请先核对[实验设置](experiments.md#setup)和[评测流程](experiments.md#evaluation-protocol)。

## 在本地核算论文数据

在仓库根目录运行下面的命令。Python 3.8 或更高版本即可，无需 GPU 或额外依赖。第一条从表 II 的 CSV 计算 AO-FRL（σ = 0.02）与 FedAdam 的峰值差，第二条把对照方法换成 FedAvg。

```bash
python3 examples/table_ii.py
python3 examples/table_ii.py --baseline FedAvg
```

输出中的 `pp` 表示百分点。每个指标单独取峰值，例如集中式模型的准确率在第 24 轮最高，Macro-F1 在第 16 轮最高。脚本只读取已发表的数字，不会训练模型。[更换 σ 或检查图表](experiments.md#compare-table-ii-entries)

## 通信上限相同时，能跑到哪一轮？

这个[离线示例](../examples/compare_at_budget.py)使用两组虚构的逐轮日志，演示如何在相同通信上限下选取检查点。

```bash
python3 examples/compare_at_budget.py
python3 examples/compare_at_budget.py --budget-bytes 650000
```

当通信上限从 1,000,000 字节降到 650,000 字节时，A 的第 2 轮需要 700,000 字节，超出上限，所以只能选第 1 轮。B 的第 1 轮需要 600,000 字节，两次都能选中。你也可以[换成自己的逐轮日志](experiments.md#compare-logs-by-byte-budget)。

## 引用与复用

如果研究使用了本文方法或已发表的结果，可以从[引用区](../README.md#citation)复制论文条目。复用代码时，建议同时记录提交版本、运行参数和数据划分。
