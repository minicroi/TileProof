# TileProof

**Verification-guided Triton kernel optimization with replayable GPU experiments.**

TileProof 让模型提出 Softmax 代码变换，用 Z3 检查有界访存，再把 GPU 上的数值误差与配对计时反馈给下一轮。模型只能修改受限的分块、归约、掩码和启动参数，远程执行器只运行模板生成的代码。

[实验报告](kernel_lab/softmax/最终实验报告.md) · [逐轮决策](kernel_lab/softmax/final_run/search/rounds.csv) · [修复补丁](kernel_lab/softmax/final_run/repair/repair.diff) · [泛化测试](kernel_lab/softmax/final_run/generalization.csv)

## 一次正确但未被采用的修复

模型为减少判断删除了写入时的列掩码。对一行一列的输入，Z3 找到列下标 1 的非法写入。将上轮失败提案和反例交给模型续跑，模型恢复列保护，同时将 warps 从 4 改为 8。

```diff
- tl.store(Y + idx, out, mask=row < M)
+ tl.store(Y + idx, out, mask=(row < M) & (col < N))
```

修复版通过 7 组 GPU 数值检查，但在 7 轮配对测速中都未超过历史最优，系统保留旧版。这个[独立续跑案例](kernel_lab/softmax/final_run/repair.json)不计入下表的搜索预算。

## 实验结果

RTX 3080 Ti，FP32，32,771 × 127。每种方法最多提出 4 个候选，最终用新输入独立复测 11 轮。

| 方法 | 中位耗时 | 相对初始加速 | 模型调用 |
|---|---:|---:|---:|
| 初始 Triton | 52.224 μs | 1.000× | 0 |
| 固定参数搜索 | 45.056 μs | 1.159× | 0 |
| 动态测试 Agent | 44.032 μs | 1.186× | 4 |
| SMT + 动态测试 Agent | 44.032 μs | 1.186× | 4 |

两个 Agent 在 8 种新形状、3 种分布上均通过 24 组数值检查。与初始实现相比，各有 19 组更快、3 组持平、2 组更慢。相对参数搜索的配对加速比中位数均为 1.00×。

**验证范围**　Z3 只检查限定的行列索引与掩码，矩阵行数 1–65,536，列数 1–128。两次搜索中，具体边界检查与 SMT 检出了同一个非法候选。没有观察到 SMT 额外检出的错误。该检查不证明整个程序正确，也不涵盖浮点等价或编译器行为。

## 离线复现

在 Python 3.9–3.12 环境中运行。无需 GPU、SSH 或模型密钥。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python optimize_softmax.py audit
python -m unittest test_softmax
python replay.py
```

用浏览器打开生成的 `replay.html`，按轮查看补丁、反例、模型反馈和计时。历史记录保留了实验在 DevPilot 中运行时的原始提示词和版本摘要。

## GPU 复测与在线搜索

- `python optimize_softmax.py retest` 在远程 GPU 重测冻结候选与修复案例，无模型调用。
- `python optimize_softmax.py final` 启动新搜索。两组各 4 次提案，另有一次独立修复，最多 9 次付费请求。新结果保存在独立目录。
- `python optimize_softmax.py audit --out 路径` 核验新实验的输出。

原实验使用 AutoDL、PyTorch 2.1.2+cu118、Triton 2.1.0。远端需提供 SSH 与 `/root/miniconda3/bin/python`，其他环境请调整 [link.py](kernel_lab/softmax/link.py)。只连接自己信任的主机。模型请求在客户端发出，使用终端隐藏输入密钥。不要提交自己的密钥或未脱敏的轨迹。

[候选控制器](kernel_lab/softmax/driver.py) · [代码变换与约束](kernel_lab/softmax/space.py) · [GPU 执行器](kernel_lab/softmax/worker.py) · [汇总与复核](kernel_lab/softmax/analysis.py)
