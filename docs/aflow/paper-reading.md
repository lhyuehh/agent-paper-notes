# 论文阅读笔记：AFlow

> **论文**：*AFlow: Automating Agentic Workflow Generation*
> **作者**：Jiayi Zhang、Jinyu Xiang（共同一作）等；通讯作者 Yuyu Luo、Chenglin Wu（ICLR 2025 Oral）
> **单位**：DeepWisdom，HKUST(GZ) / HKUST，中国人民大学，南京大学，复旦大学，KAUST，Université de Montréal & Mila
> **链接**：[arXiv:2410.10762](https://arxiv.org/abs/2410.10762) · [代码](https://github.com/FoundationAgents/AFlow)（MIT）
> **配图**：下文图片均截取自原论文，版权属原作者。
>
> 本笔记按读的时候提的问题来组织。数字都核对过论文正文、表和附录；公式里的 $`\lambda`$、$`\alpha`$ 用正文式 (3) 的数值。标"（代码核对）"的地方，是我读了仓库 `main` 上对应文件之后的判断，没有实际跑过搜索。

---

## 0. 一页纸看懂

**一句话**：把 workflow 写成代码（节点是一次 LLM 调用，边是连接这些调用的代码），用一种 MCTS 变体加上真实执行的反馈，自动改这段代码和里面的 prompt。

六个基准上，执行器都是 GPT-4o-mini 时，AFlow 平均 **80.3**。最强的手工基线 CoT-SC 是 **76.0**。论文说的 5.7%，就是相对这个 76.0 的提升：$`(80.3-76.0)/76.0\approx 5.7\%`$。绝对差距是 4.3 个点。相对唯一放进主表的自动方法 ADAS（67.2），论文写的是 19.5%：$`(80.3-67.2)/67.2\approx 19.5\%`$。

成本那句摘要要单独看附录 D：HumanEval 上，用 DeepSeek-V2.5 **执行**「搜索时执行器是 GPT-4o-mini」搜出的 workflow，pass@1 为 0.9390，测试集花费 $0.0291；GPT-4o 的 IO 是 0.9389、$0.6371。论文写前者是后者成本的 **4.55%**。这个美元数是测试集上的推理花费，不含搜索本身的花费。

读之前先把三个词分开，后面每节都用得上：

| 词 | 在这篇论文里指什么 |
|---|---|
| Node | 一次 LLM 调用。参数是模型 $`M`$、prompt $`P`$、温度 $`\tau`$、输出格式 $`F`$ |
| Operator | 人预先写好的一小段「节点 + 边」组合，比如 Ensemble、Review & Revise。用来缩小搜索空间 |
| 树节点 | MCTS 树上的一个节点。它是**一整套** workflow（代码、`prompt_custom`、分数、修改经验），不是上面那个 Node |

---

## 1. 要解决的问题

手工搭的链（CoT、Self-Refine、Ensemble）换一个任务就要重做。论文把已有的自动方法分成三档，并指出各自停在哪里：

- **只优化 prompt**（DSPy 这类）：workflow 骨架仍要人先搭好。
- **用图表示 workflow**（GPTSwarm）：基本的 DAG 不容易写出条件分支和循环。
- **用代码表示、但经验是一条线性历史**（ADAS）：搜索空间够大，可是每轮把过去的 workflow 都堆进 prompt，信息越堆越糊，有限轮数里搜不出有效结构。

AFlow 沿用代码表示，改的是搜索方式：用树把「哪次修改有用、哪次失败」留在对应的父 workflow 上，而不是揉成一条越来越长的历史。

论文自己也把范围说死了：这篇文章做的是**有数值评价函数的推理任务**。开放式任务只在附录 F 里讨论，用 LLM-as-judge 把没有标准答案的输出打成分数，主实验没有这一档。

---

## 2. 搜索空间：workflow 写成代码

一个 agentic workflow 是一串 LLM 调用节点，边规定执行顺序。论文先把「所有可能的 workflow」写成

```math
\mathcal{S}=\{(\mathcal{N},E)\mid E\in\mathcal{E}\}
```

```math
\mathcal{N}=\{N(M,\tau,P,F)\mid M\in\mathcal{M},\;\tau\in[0,1],\;P\in\mathcal{P},\;F\in\mathcal{F}\}
```

优化问题是：搜索算法 $`\mathcal{A}`$ 在 $`\mathcal{S}`$ 里找一个 workflow，使任务 $`T`$ 上的评价函数 $`G`$ 最大。

```math
W=\mathcal{A}(\mathcal{S},G,T),\qquad W^{*}=\arg\max_{W\in\mathcal{S}}G(W,T)
```

边可以是图、神经网络或代码。论文选代码，因为 `if`、循环这些写法本来就能表达分支和重复，不必再给 DAG 打补丁。

实际搜索时，模型 $`M`$、温度 $`\tau`$、输出格式 $`F`$ **固定**。还在动的是各节点的 prompt，以及用代码写的边。算子集合 $`\mathcal{O}`$ 是预先给定的积木。正文把这个缩小后的空间写成式 (1)(2)：

```math
\mathcal{S}_{\mathrm{AFlow}}=\{(P_1,\ldots,P_n,E,O_1,\ldots,O_n)\mid P_i\in\mathcal{P},\;E\in\mathcal{E},\;O_i\in\mathcal{O}\}
```

```math
W^{*}=\mathrm{AFlow}(\mathcal{S}_{\mathrm{AFlow}},G,T)
```

> **我的理解**：公式里的「搜索」搜的是 prompt 文本和一段 Python，不是神经网络的权重。评价 $`G`$ 来自把这段 Python 真正跑在验证题上，不是一个可微的损失。

---

## 3. 图 3 左栏：节点、算子、代码边

![图3：搜索空间、MCTS 循环、搜出的 workflow](assets/fig3-framework.png)

*（原论文 Figure 3）左：搜索空间，只放开 prompt，边用代码表示，算子是给定的。中：软混合概率选择、LLM 扩展、执行评估、经验回传，直到轮数用完或不再提升。右：数学、问答、代码三类任务上搜出的 workflow 示意。*

### 3.1 节点里什么能动

左上角把参数分成两块：

- **固定**：模型、温度、输出格式（xml / json / markdown / raw）。格式这一项论文注明受 Tam et al. (2024) 启发。
- **可变**：prompt。图里的例子就是一段 "Think step by step..." 加 `Question: {question}`。

空白模板 $`W_0`$ 只提供调用节点和算子的框架。附录 A.3 的 `Workflow.__call__` 直接 `raise NotImplementedError`，优化器要填的就是这个函数。

### 3.2 算子是什么，为什么要有

算子是人从已有文献里抽出来的常用操作，收成统一接口。正文第 3.2 节列了七个：

| 算子 | 做什么 |
|---|---|
| Generate | 基本生成。附录里分成 ContextualGenerate（带上已有思考）和 CodeGenerate |
| Format | 把已有解答收成要求的格式 |
| Review & Revise | 先评审再改，对应 Self-Refine 那类循环 |
| Ensemble | 多份解答里选出一份。附录的实现是让 LLM 回一个字母，再映射回原文 |
| Test | 跑公开测试。MBPP 没有公开测试时，按 Zhong et al. (2024a) 用每题的第一个测试 |
| Programmer | 写 Python 并执行。附录里单次执行超时 180 秒，最多试 3 次 |
| Custom | 默认的基本节点。没有专用算子时，就用它现造一个节点 |

目的写在论文里：代码空间近乎无限，少量人工先验用来提高搜索效率。算子集合可以再加。即使一个预定义算子都不用、只留 Custom，AFlow 仍然能搭节点。这件事的实验在第 8 节。

### 3.3 边就是 `__call__` 里的控制流

左下角那段代码是边的意思：`generate` 之后再 `custom`，然后 `if response == 'False'` 走失败分支，否则返回。传统图里「一个节点两条出边」在这里不成立，分支就是 Python 的 `if` / `for`。附录 A.5 把这句话写明了。

优化 prompt（附录 A.1）还限制了图的复杂度不超过 10，并要求一次回复里给出**这一处**修改。

---

## 4. 图 3 中栏：一次搜索循环

中栏四个箭头围着 Global Performance 转。颜色图例：灰是候选 workflow，黄是本轮选中的，橙是新扩展出来的子节点。

### 4.1 先分清树上的节点

> **Q：图左边的 Node 和图中间树上的方块是同一个东西吗？**
>
> **A：两样东西。** 左边的 Node 是 workflow **内部**的一次 LLM 调用。中间每一方块是搜索树上的一整个 workflow。树的根是空白模板 $`W_0`$。树上的一条边是一次修改：加一个算子，或改一处 prompt。子节点带着自己的代码、prompt、分数，以及「这次改动相对父节点是变好还是变差」。

论文强调这种粒度是为了复用经验：再次选到同一个 workflow 时，把曾经在它上面成功和失败的修改原样拿回来，而不是只记得一个平均分。

### 4.2 四步，加上怎么停

附录 A.6 把轮数和早停写死了：$`N=20`$，top-$`k`$ 的 $`k=3`$，连续轮数 $`n=5`$。数据在搜索开始前按 20% / 80% 划成验证集和测试集，随机种子 42。空白模板先在验证集上跑 5 次，再留下分数方差高的题，作为之后真正使用的验证集。论文没有给出这批题最后剩多少道。

```mermaid
flowchart TD
    INIT["初始化<br/>W0 空白模板；数据 1:4，seed 42<br/>空白模板跑 5 次，留下高方差题"] --> SEL
    SEL["Selection<br/>软混合概率，从 top-k 里抽父 workflow"] --> EXP
    EXP["Expansion<br/>优化器 LLM 只改一处<br/>输出 modification、graph、prompt"] --> EVA
    EVA["Evaluation<br/>在验证集上执行 5 次<br/>记均值和标准差"] --> BACK
    BACK["Backpropagation<br/>写回分数、这次改动、相对父节点是否变好"] --> STOP
    STOP{"停止？"}
    STOP -->|"未满 20 轮，且 top-k 仍在变"| SEL
    STOP -->|"满 20 轮，或 top-k 连续 5 轮没有提升"| OUT["返回搜索过程中最好的 W*"]
```

**Selection。** 从 top-$`k`$ 个 workflow（以及初始 workflow，见下面的公式说明）里抽样。分布是均匀分布和按分数的 softmax 的混合，正文式 (3)：

```math
P_{\mathrm{mixed}}(i)=\lambda\cdot\frac{1}{n}+(1-\lambda)\cdot\frac{\exp\!\big(\alpha\cdot(s_i-s_{\max})\big)}{\sum_{j=1}^{n}\exp\!\big(\alpha\cdot(s_j-s_{\max})\big)}
```

$`n`$ 是参与抽样的 workflow 个数，$`s_i`$ 是第 $`i`$ 个的分数，$`s_{\max}`$ 是其中的最高分。正文写 $`\alpha=0.4`$ 控制分数的影响力，$`\lambda=0.2`$ 控制探索和利用的比例。把初始 workflow 放进候选，是为了任何一轮都还能从空白模板长出新分支，避免只在已经高分的树上打转。

**Expansion。** 优化器是 Claude-3.5-sonnet。它拿到的上下文包括：选中 workflow 的代码和 prompt、它的分数、挂在这个节点上的历史修改（哪些变好、哪些失败）、算子说明，以及执行日志。日志那句 prompt 是："Below are the logs of some results ... that performed well but encountered errors"。输出三个字段：`<modification>`、`<graph>`、`<prompt>`。系统负责写盘、再跑。一次只改一处：要么加一个算子，要么改一处 prompt。

**Evaluation。** 有标准答案的任务直接执行。每个新 workflow 在验证集上跑 5 次，用均值和标准差，避免一次采样的运气主导下一轮。

**Backpropagation。** 记三件事：这个 workflow 的分数、优化器相对父节点改了什么、这次修改是否优于父节点。经验回传到父节点；分数同时进入全局记录，供以后的 Selection 使用。

**停止。** 正文：top-$`k`$ 的平均分连续 $`n`$ 轮没有提升，或者总轮数达到 $`N`$。附录算法的注释写成「top-$`k`$ 个 workflow 连续 $`n`$ 轮保持不变」。两处用词不完全一样，数值都是 $`k=3`$、$`n=5`$、$`N=20`$。

### 4.3 和教科书里的 MCTS

这篇的搜索用了 MCTS 的外壳：选择、扩展、评估、回传，树上每个节点是一个状态。和常见的 UCT 版 MCTS 相比，实现上是另一套规则：

- 选择用式 (3) 的软混合概率，没有 UCT，也没有访问次数。
- 没有随机 rollout。评估就是把 workflow 在验证集上真的跑完。
- 回传的不只是一个标量。父节点留下的是「哪次修改成功、哪次失败」的文字经验，下一轮扩展时写进优化器的 prompt。

附录 A.6 的伪代码里，$`\lambda`$ 和 $`\alpha`$ 写成了 $`\lambda\leftarrow 0.4`$、$`\alpha\leftarrow 0.2`$，和正文式 (3) 对调了。本笔记叙述方法时用正文的 $`\lambda=0.2`$、$`\alpha=0.4`$。和仓库默认值的差别放在第 10 节。

### 4.4 图 6：GSM8K 上一条走到最好的路径

![图6：GSM8K 上的树状迭代](assets/fig6-tree-path.png)

*（原论文 Figure 6）黄节点是从第 1 轮走到最好 workflow 的路径，白节点是路径之外的轮次。左右两块 prompt 里，论文用紫色标出这一步改动的正文；截图里对应的是左右提示块中后加的那几句。*

图上印出的分数，沿最优路径是：

| 轮次 | 图上的分数 | 这一步改了什么 |
|---|---|---|
| 1 | 0.8591 | 空白模板，只有一个没有 prompt 的节点 |
| 2 | 0.8872 | 加上 ScEnsemble |
| 3 | 0.9160 | 加上 Programmer，用它做一步检查 |
| 8 | 0.9333 | 改格式用的 custom prompt：最终答案只留一个数 |
| 10 | 0.9352 | 改推理用的 custom prompt：逐步检查，并把答案代回原题 |

第 2、3 轮是加算子，第 8、10 轮是改 prompt，和正文「一次只改一处」一致。失败分支留在树上。正文举了两处：第 5 轮加了一个 custom review，直接改掉前面复杂流程给出的答案、没有额外推理，准确率下降；第 14 轮改写题面时过度盯住 "discount"，准确率也下降。这些白节点的分数图上没有印出来，这里就不补。

树的用处在这个例子里很具体：第 10 轮的 prompt 修改长在第 8 轮已经改好格式的那条枝上，同时第 5、14 轮的失败还在，后面的优化器可以避开。

---

## 5. 自动发生在哪，人还固定什么

自动的是循环里的 **Expansion** 和 **Evaluation**：优化器写出下一版代码和 prompt，执行器在验证集上打分，经验写回去，再选下一个父节点。人不再逐轮改 workflow。

搜索开始之前，人仍然定下这些东西：

| 人固定的 | 论文里的取值 |
|---|---|
| 空白模板 $`W_0`$ | 只留一个待填的 `__call__` |
| 算子集合 $`\mathcal{O}`$ | 第 3.2 节那一组；具体任务可以删减 |
| 评价函数 $`G`$ | 各基准自己的 F1、pass@1、solve rate |
| 数据划分 | 1:4，种子 42，再按空白模板的分数方差筛验证题 |
| 优化器 / 执行器 | 优化器 Claude-3.5-sonnet；执行器按实验指定 |
| 轮数和早停 | $`N=20`$，$`k=3`$，$`n=5`$ |

所以「自动化」指的是：模板、算子、指标、划分给定之后，workflow 的代码和 prompt 由搜索写出来。产出是一个静态 workflow，部署时按这段代码执行，不再在解题过程中改拓扑。

---

## 6. 图 3 右栏：搜出来的 workflow 长什么样

右栏是三类任务的示意图，不是唯一答案。附录 B 给了搜到的具体代码，结构都对得上这张图：

- **数学**：Programmer 写代码求解，Custom 负责把答案写细、写全，再 ScEnsemble。MATH 的最优 workflow 还会把最终答案收进 `\boxed{}`。GSM8K 上主实验的最优代码见图 5(B)：Custom 生成 5 份解答，ScEnsemble 选一份，Programmer 做验证，验证有输出就用验证结果，否则退回 ensemble 的结果。
- **问答**：多路生成，Fact Check / Ensemble，再 Format。HotpotQA 的最优 workflow 是 AnswerGenerate 三次、ScEnsemble、然后用一段「不要写 The answer is」的 prompt 把答案收短。论文把这归到执行反馈：F1 会惩罚多余的词，优化器从日志里学到该改格式。
- **代码**：多次 CodeGenerate，Ensemble，Test，失败则 Fix Code。MBPP 上搜到的结构和人工设计的「生成测试、执行、再修」相近（附录 B 对到 Ridnik et al. 2024）。MBPP 的最优 workflow 在第 14 轮出现：3 次 `custom_code_generate`，ScEnsemble，Test，失败再用 FIX_CODE_PROMPT。

---

## 7. 实验怎么设的

### 7.1 数据、指标、谁在优化、谁在执行

优化器和执行器是两个模型。优化器一律是 Claude-3.5-sonnet。执行器按实验换成 DeepSeek-V2.5、GPT-4o-mini-0718、Claude-3.5-sonnet-0620 或 GPT-4o-0513，都走 API。温度：DeepSeek-V2.5 为 1，其余为 0。

数据按已有 workflow 优化工作的习惯做 1:4 划分：

| 数据集 | 用多少数据 | 指标 |
|---|---|---|
| GSM8K、HumanEval、MBPP | 全量，再 1:4 | GSM8K：solve rate；两道代码题：pass@1 |
| HotpotQA、DROP | 各随机抽 1000 条，再 1:4 | F1 |
| MATH | 难度 level 5 的四类共 617 题：Combinatorics & Probability、Number Theory、Pre-algebra、Pre-calculus | solve rate |

Table 1 的执行器是 GPT-4o-mini，在划出的测试集上测 3 次取平均。AFlow 搜索 20 轮。ADAS 的优化器也是 Claude-3.5-sonnet，执行器 GPT-4o-mini，搜索 30 轮。

手工基线：IO（直接调用）、CoT、CoT-SC（5 个答案；表头写作 5-shot）、MedPrompt（3 个答案、5 票）、MultiPersona、Self-Refine（最多 3 轮）。自动基线只有 ADAS。

### 7.2 Table 1：六个基准，执行器都是 GPT-4o-mini

![图1：六个基准上的性能](assets/fig1-performance.png)

*（原论文 Figure 1）黄柱是 AFlow。纵轴从 30 起。MATH 上各方法都明显更低，AFlow 的 56.2 仍是该组最高。*

下表数字转录自论文 Table 1。

| 方法 | HotpotQA | DROP | HumanEval | MBPP | GSM8K | MATH | 平均 |
|---|---|---|---|---|---|---|---|
| IO (GPT-4o-mini) | 68.1 | 68.3 | 87.0 | 71.8 | 92.7 | 48.6 | 72.8 |
| CoT | 67.9 | 78.5 | 88.6 | 71.8 | 92.4 | 48.8 | 74.7 |
| CoT-SC (5-shot) | 68.9 | 78.8 | 91.6 | 73.6 | 92.7 | 50.4 | 76.0 |
| MedPrompt | 68.3 | 78.0 | 91.6 | 73.6 | 90.0 | 50.0 | 75.3 |
| MultiPersona | 69.2 | 74.4 | 89.3 | 73.6 | 92.8 | 50.8 | 75.1 |
| Self-Refine | 60.8 | 70.2 | 87.8 | 69.8 | 89.6 | 46.1 | 70.7 |
| ADAS | 64.5 | 76.6 | 82.4 | 53.4 | 90.8 | 35.4 | 67.2 |
| **AFlow** | **73.5** | **80.6** | **94.7** | **83.4** | **93.5** | **56.2** | **80.3** |

读这张表时我记下的几点：

- 六列都是 AFlow 最高。Self-Refine 的平均 70.7 低于 IO 的 72.8，ADAS 的 67.2 也低于 IO。主表里的自动方法对照，就是这一行比 IO 还低的 ADAS。
- 论文写 AFlow 在 MATH 和 MBPP 上相对 ADAS 提高 57%。原始分数是 MATH 56.2 对 35.4、MBPP 83.4 对 53.4，相对差距分别是 $`(56.2-35.4)/35.4\approx 58.8\%`$ 和 $`(83.4-53.4)/53.4\approx 56.2\%`$。
- GSM8K 上 93.5 对 CoT-SC 的 92.7，只有 0.8 个点。平均分被 HumanEval、MBPP、MATH、HotpotQA 拉开。

### 7.3 Table 2：workflow 换一个执行模型还管不管用

Table 2 只做 HumanEval 的测试集，每个格子测 3 次取平均。行是**测试时**的执行模型。Ours 是搜索时用 GPT-4o-mini 当执行器搜出来的 workflow；Ours\* 是搜索时用 DeepSeek-V2.5 当执行器搜出来的。优化器仍然是 Claude-3.5-sonnet。

| 测试时的模型 | IO | CoT | CoT-SC | MedPrompt | MultiPersona | Self-Refine | Ours | Ours∗ |
|---|---|---|---|---|---|---|---|---|
| GPT-4o-mini | 87.0 | 88.6 | 91.6 | 91.6 | 89.3 | 87.8 | **94.7** | 90.8 |
| DeepSeek-V2.5 | 88.6 | 89.3 | 88.6 | 88.6 | 89.3 | 90.0 | 93.9 | **94.7** |
| GPT-4o | 93.9 | 93.1 | 94.7 | 93.9 | 94.7 | 91.6 | **96.2** | 95.4 |
| Claude-3.5-sonnet | 90.8 | 92.4 | 93.9 | 91.6 | 90.8 | 89.3 | **95.4** | 94.7 |

迁移之后，多数格子仍高于该行的手工基线。同一模型自己搜、自己跑更好：GPT-4o-mini 上 Ours 94.7 高于 Ours\* 90.8；DeepSeek-V2.5 上 Ours\* 94.7 高于 Ours 93.9。GPT-4o 这一行，Ours 96.2，IO 是 93.9，CoT-SC 是 94.7。

论文的结论是：搜出来的 workflow 可以换模型用，但不同模型要各自的 workflow 才到自己的最好成绩。

### 7.4 图 4：测试集上的性能和美元成本

![图4：HumanEval 测试集的性能–成本](assets/fig4-pareto.png)

*（原论文 Figure 4）横轴是划出的 HumanEval 测试集的总花费，对数坐标。颜色是测试时的执行模型，点的形状是方法。虚线是 Pareto 前沿，点线是 GPT-4o IO 的性能。精确数字在附录 D。*

附录 D 里和摘要那句 4.55% 直接对应的几行（分数是 0 到 1 的 pass@1，成本是美元）：

| 测试时的模型 | 方法 | 分数 | 成本（$） |
|---|---|---|---|
| deepseek | AFlow（搜索执行器 gpt-4o-mini） | 0.9390 | 0.0291 |
| gpt-4o | IO | 0.9389 | 0.6371 |
| deepseek | AFlow（搜索执行器 deepseek） | 0.9466 | 0.0377 |
| gpt-4o-mini | AFlow（搜索执行器 gpt-4o-mini） | 0.9470 | 0.0513 |

论文写：DeepSeek 执行「用 GPT-4o-mini 搜出」的 workflow，与 GPT-4o IO 成绩相当，成本是后者的 4.55%。DeepSeek 执行「用 DeepSeek 搜出」的 workflow、以及 GPT-4o-mini 执行「用 GPT-4o-mini 搜出」的 workflow，成绩高于 GPT-4o IO，成本分别是后者的 5.92% 和 8.05%。图注写明，成本是执行划出的测试集的总花费。搜索时优化器、执行器、验证集上反复跑的那些钱不在这个数里。

---

## 8. 消融：没有算子也能搜

![图5：GSM8K 上有无算子的曲线，以及最优 workflow 代码](assets/fig5-gsm8k-ablation.png)

*（原论文 Figure 5）(A) 有算子 / 无算子在 GSM8K 验证集和测试集上的最好成绩曲线。(B) 有算子时搜到的 GSM8K workflow。论文选 GSM8K 做这张图，是因为题量更大，同样的百分点对应更多做对的题，曲线不容易被小题库的抖动带偏。*

正文给出的数字：去掉全部预定义算子之后，GSM8K 仍有 **93.1%**，高于手工设计。有算子时收敛更快，最终也更好；主表里带算子的 GSM8K 是 93.5。无算子的那次搜索自己长出了类似 ensemble 的结构：三套不同的解题 prompt 各生成一份，再用一段比较 prompt 选出最终数字（附录 B）。

图 5(B) 的代码，按论文排版转写如下：

```python
async def __call__(self, problem: str):
    solutions = []
    for _ in range(5):  # Generate 5 solutions
        solution = await self.custom(
            input=problem, instruction=MATH_SOLVE_PROMPT
        )
        solutions.append(solution["response"])
    final_solution = await self.sc_ensemble(
        solutions=solutions, problem=problem
    )
    verification = await self.programmer(
        problem=problem,
        analysis=final_solution["response"],
    )
    if verification["output"]:
        return verification["output"], self.total_cost
    else:
        return final_solution["response"], self.total_cost
```

> **我的理解**：算子是效率先验，不是能不能搜出来的前提。空白模板加 Custom 已经能长出「多解再选择」。有算子时，同样的结构可以直接调用 ScEnsemble，少走一些弯路。

---

## 9. 值得记住的点，以及局限

搜得动，主要靠两件事叠在一起：代码能写出条件和循环；树把每次修改的成败留在父节点上，扩展时连同错题日志一起交给优化器。仓库公开、MIT，实验设置在正文第 5.1 节和附录 A.6 里写得比较全。

局限也是读的时候就看得到的：

- 主实验几乎都是有标准答案的题。开放式任务只在附录 F 给了评价 prompt，没有放进 Table 1。
- 人仍要定模板、算子、评价函数和数据划分。自动的是给定这些之后的代码和 prompt。
- 验证集和测试集来自同一次随机划分，验证题还专门挑了空白模板上方差高的题。早停和 Selection 用的都是这个验证集。
- 主表里的自动方法只有 ADAS，而 ADAS 平均分低于 IO。DSPy、TextGrad、GPTSwarm 没有出现在 Table 1。
- 搜出来的是静态 workflow。解题当时不会再改图。附录 E 把这种「预定顺序的一串 LLM 调用」和会在执行中改 workflow 的工作分开了。
- 名叫 MCTS，选择规则不是 UCT。式 (3)、附录算法、仓库默认值三处的 $`\lambda`$、$`\alpha`$ 还不一致，见下一节。
- 4.55% 只比较测试集推理成本。20 轮、每轮验证集跑 5 次、优化器还是 Claude-3.5-sonnet，搜索本身不便宜，论文没有把这笔钱加进图 4。

---

## 10. 论文 vs 当前仓库

对照的是 [FoundationAgents/AFlow](https://github.com/FoundationAgents/AFlow) `main` 上的 `run.py`、`scripts/optimizer.py`、`scripts/optimizer_utils/data_utils.py`、`scripts/optimizer_utils/convergence_utils.py`。没有跑搜索，也没有逐个打开算子实现。

| # | 论文 | 仓库 `main` | 影响 |
|---|---|---|---|
| 1 | 正文式 (3)：$`\alpha=0.4`$，$`\lambda=0.2`$ | `DataUtils.DEFAULT_ALPHA = 0.2`，`DEFAULT_LAMBDA = 0.3` | 默认超参和正文不同 |
| 2 | 附录 A.6 伪代码写成 $`\lambda\leftarrow 0.4`$，$`\alpha\leftarrow 0.2`$ | 同第 1 行，另外一套数 | 论文内部正文和附录已经对调过一次 |
| 3 | 式 (3) 直接用分数 $`s_i`$。图 6、附录 D 的分数都是 0 到 1 的小数 | `select_round` 里先做 `score * 100`，再送进 softmax | 同样的 $`\alpha`$，乘 100 之后分布会尖很多。见下面的数值例子 |
| 4 | 选择时包含初始 workflow，以便随时从空白模板再探索 | `get_top_rounds` 只在第 1 轮**已经**进入 top sample 时才保留它，随后 `select_round` 仍按分数重排 | 弱的空白模板不会被强制留在候选里 |
| 5 | 附录 $`k=3`$ | `run.py --sample` 默认 4，传给 `get_top_rounds` | top-k 的宽度默认不一样 |
| 6 | 每个新 workflow 在验证集上执行 5 次 | `Optimizer` 形参默认 `validation_rounds=5`，但 `run.py --validation_rounds` 默认 **1**，并且会把这个 1 传进去 | 按 README / CLI 直接跑，验证只有 1 次 |
| 7 | 早停：top-k 平均分连续 5 轮不提升；或附录注释「top-k 保持不变」 | `check_convergence(top_k=3, z=0, consecutive_rounds=5)`。$`z=0`$ 时，条件是 top-k 均值的变化为 0。`--check_convergence` 默认开启 | 规则接近附录的「不变」，和正文的「不提升」用词不同 |
| 8 | 算子是第 3.2 节的完整菜单 | `EXPERIMENT_CONFIGS` 按数据集收紧。QA：Custom、AnswerGenerate、ScEnsemble。数学：Custom、ScEnsemble、Programmer。代码：Custom、CustomCodeGenerate、ScEnsemble、Test | 默认搜索看不到 Format、Review、Revise |
| 9 | 优化器输出修改、图和 prompt | `GraphOptimize` 三个字段就是 `modification`、`graph`、`prompt`，用 XML 解析 | 和论文的三个标签一致 |
| 10 | 最多 20 轮；Table 1 执行器 GPT-4o-mini；优化器 Claude-3.5-sonnet | `--max_rounds` 默认 20，`--exec_model_name` 默认 `gpt-4o-mini`，`--opt_model_name` 默认 `claude-3-5-sonnet-20241022` | 这三项和论文对齐 |

第 3 行值得单独算一下，否则会把「0.4 和 0.2」看成一次很小的常数改动。下面四个概率是我用式 (3) 算的演示，分数 0.90、0.85、0.80 是虚构的，只用来看数量级。

| 设定 | $`P(0.90)`$ | $`P(0.85)`$ | $`P(0.80)`$ |
|---|---|---|---|
| 正文：$`\alpha=0.4`$，$`\lambda=0.2`$，分数用 0 到 1 的小数 | 0.339 | 0.333 | 0.328 |
| 仓库：$`\alpha=0.2`$，$`\lambda=0.3`$，分数先乘 100 | 0.566 | 0.271 | 0.163 |

正文那组参数代进 0 到 1 的分数时，三项几乎拉不开。仓库乘过 100 之后，高分 workflow 会拿到明显更大的概率。复现论文表格时，要先决定跟随正文式 (3)，还是跟随仓库这套默认值。本笔记前面各节叙述方法时用正文的数值。

---

## 11. 和我关心的问题怎么对上

这篇对得上的是「workflow / 多智能体拓扑能不能被搜出来」这件事，对法有三处：

- **拓扑写成代码。** 谁调用谁、失败了走哪条分支，都在 `__call__` 里，条件循环不用另造一种图语言。
- **经验存在树上。** 一次修改是否有用，记在父 workflow 上，下一轮扩展读的是这些修改记录和错题日志。
- **算子是可复用的积木，同时保留从空白模板长出来的能力。** 有算子更快；没有算子时，GSM8K 上仍能自己长出 ensemble 式的结构（93.1%）。

搜索是离线的。优化器在验证集上改代码，结束后交出一段固定的 workflow。这不是在线的 agentic RL：解题的时候策略不再更新。奖励来自 F1、pass@1、solve rate 这种有标准答案的指标。和 uplift、搜索广告、推荐没有直接关系。
