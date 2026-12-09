# Changelog

## v0.35.0 切了，re-ask 触发——**守住 0.32，平台迁移在 0.36 付一次**：它证伪了自己的一条前提（2026-12-09）

12-04 的「不升」决定和 0.34 审计的 12-05 附录都把再问的时机押在 0.35 上。v0.35.0 昨天（2026-12-08）切了；对着 tag 而不是记忆查完，**结论是这条触发条件自己塌了一半**：

- **#71659 不在 0.35.0 里**。merge commit 距 tag **ahead 267**（release 分支 12-04 前就切了），tag 树里没有 `vllm/models/qwen4_moe/`，发布说明里也没有。**shim 和 `--chat-template` workaround 还是承重的**——退休等 0.36（或 main 源码构建），不是 0.35。#66130（FlyDSL MXFP4）与 #71090 也仍 open：**12-04 列的三条升级理由一条都没到**。
- **fp8 QSA 的退休提前了一个版本**：AMD QSA 原生接受 `fp8/fp8_e4m3`（及 Octave）**0.34.0 的源码里就有**（`amd/qsa.py:111-127` @ tag），不是 0.35 才来——`compat/qsa_kvfp8.py` 可以早一版退役，而 `r9k_qsa.hip` 的 fp8 分支留作我们的快路径（它比 Triton 读路径快 7-11%）。0.35 新增的才是 RDNA4 Octave 3-4bit KV（#67844，G17/G18 闸门）。
- **成本侧反而变贵**：0.35 的 ROCm wheel 只有 `+rocm101` 且 **cp314-only**（rocm100 目录 404），torch 2.13+rocm10.1.0，AITER 0.1.30.post2，镜像全部 Python 3.14——在 0.34 审计的全部移植项（`spec:mtp` 失去靶子、orjson、`--block-size` 64、capture 后 KV 尺寸）**之上再叠一次 py3.12→3.14 迁移和全部 `.so`/镜像重建**。

**判决：守住 0.32.0+rocm723**——0.35 是一次平台迁移，不含我们列的任何一条理由。迁移要付就**在 0.36 付一次**（#71659 应在其中，shim 同一步退休）；急要 Octave/AITER 0.1.30 则 0.34（cp312 兼容）是踏石。本周零成本动作不变：当前 pin 上的 `AITER=1` 与 NSEQ=64 两臂。全文与同步三阶段的价目：**`notes/vllm-0.35.md`**；0.34 审计附录末尾已加更正指针。纯 notes，无代码改动。

## 阶梯第 5 格的价签：**`tools/draft_budget.py`** —— 是 soak 不是 window，而且**它依赖 rung 4**（2026-12-09）

「16 宽的 drafter 是一个窗口还是一场浸泡？」这个问题是**一堆常量加一个测量**，而在一个撤不回的窗口里回答它，是周末消失的标准方式。

**常量（SpecForge main，2026-12-09 抓的，出处写进常量本身）**：

- **16 是这个家族的默认值，不是我们的请求**：DFlash 给 Qwen3-8B 的参考 preset 就是 **`block_size: 16`**、5 层草稿、`num_anchors: 512`。**我们的包才是窄的那个（8）。**
- 配方：**10,000 步 × 每卡 4 × 8 卡 × 3072 序列 × 6 epoch**（ShareGPT），而且是 **disaggregated** —— 目标在服务、drafter 在训练。
- 同仓一条 DMTP 发布说明提到 **step-7000 的导出过了 artifact 检查** → 7,000 步是这个家族**已知可用**的尺寸（0.7×）。

**算出来的价**：

| | |
|---|---|
| drafter 显存 | 395,158,784 参数 = 0.736 GiB 权重 + **4.416 GiB fp32 Adam** = 5.152 GiB 常驻 / 6.94 GiB 带余量 |
| 余量 | 每张 32 GiB 卡剩 **25.06 GiB**——而且 **trainer 的显存是 drafter 的，不是 35B 的** |
| 目标侧工作量 | 10,000 步 × 4 × 4 卡 × 3072 = **4.915 亿 token 的目标前向** |
| 墙钟 | 8,000 tok/s → **17.1 h**；7,000 步 → **11.9 h**；**4,000 tok/s 直接翻倍** |
| 缺的那一个数 | **我们自己在 3072 长度上的 prefill 吞吐**——工具把它连同 `bench/prefill.py 2000 8000` 一起点名，而不是**猜两位小数** |

**判决：soak，不是 window。**

**宽度买到什么、买不到什么**（这条最要紧）：块宽是 preset 的字段 + 目标函数 mask 槽的属性，**不是层数也不是参数量**——16 宽的 Qwen4 drafter 是**同一个** ~395M 网络。而 16 宽 depth 1 = **每步 16 个 token**，**那正是 rung 4 在 8 宽 depth 2 已经能到的数**。所以：

> **rung 5 买到的是更宽的块，不是另一个天花板；它依赖 rung 4 成功，而不是取代它。**

`tests/test_draft_budget.py` **18 项 OK**：常量必须带出处与日期 · preset 是 16 而我们是 8 · 宽度不改变参数量 · **Adam 12 B/参数（不算状态就只是推理的预算）** · 余量是算出来的不是「感觉」 · drafter 放得下且**理由是 disaggregated** · token 数算术 · 墙钟随吞吐线性 · 天花板 = 宽 × 深度 · 无吞吐时**点名缺口与命令** · 有吞吐时打印小时数与它假设的速率 · 7,000 步是**数字形式的选项而不是建议** · `--dry` 也列出缺的那个数 · 计划的天花板两栏都在（rung 4 与 5 可比）· 以及**它说出 rung 4 得先成功**。

**回归**：`test_round_gate` 22 · `test_prefix_stage` 30 · `test_spec_ab` 17 · `test_spec_yield` 16 · `test_sidecars` 全过 · `test_render_pages` / `test_quant_ab` / `test_readme`(60 路径) / `test_weight_bytes` / `test_percept_api_doc` 全 OK。
## 阶梯第 4 格的**门**也写完了：`r9700_vllm/spec/round_gate.py` —— 8 × 2 = **16**，而且它是策略不是 kernel（2026-12-09）

rung 4 是 `rounds.py` 的移植，而它冒险的部分是**一条关于计数的规则**——多少 lane、多少匹配草稿、多少块——**而计数规则不需要 GPU 就能检查**。Kernel 不是墙；**门是**，而一个没人跑过的门会在窗口中间被「调」。

**三个决定**：

1. **一趟在我们这台机器上值多少**——用**引擎报告的宽度**与 **rung 1 量到的 MAL**，不用 LoopMax 的表。`plan()` 给天花板、`from_receipt()` 读 rung 1 的回执（**这一臂自己的数字胜过别的机器的公开数字**）：`8 宽 × depth 2 = 16 token/轮`——**正是这整个问题在问的 16**；`4 × 8 = 32`。
2. **什么时候可以再给一块**——门是**按轮、跨 lane** 的：`at_gate = 有多少 lane 持有 ≥ min_match 个匹配`，`need = ceil(lanes/2)`。**数 lane 而不是数 token**：一条扛着整块的 lane 不能把 8 条的一轮拖过门。`c=1` 退化成「那条 lane 有半块」= 他们 `=1` 关掉的那条单请求路径；**两种都写明**，而不是从比较里掉出来。`R9K_ROUND_BLOCKS=1` 是**条件不是缺席**（「这就是 MTP 今天做的事，而且是一个可以拿来比的合法臂」）。
3. **什么可以先提交**——续写块是从 finish 尚未确认的浅层边界起草的，所以**它的 KV 行是临时的**：front 的判决最多提交第一块。**把临时行写进下一步要读的缓存，是那个「看起来合理却错」的失败模式。**

**一条被抓出来的逻辑错**：`honest` 原本无条件写「would clear LoopMax's tau of 13.04」——而 4.664 × 2 = **9.33 并不 clear**。现在它**被求值而不是被断言**：clear 时说「这是 rung-4 的结果，属于回执路径旁边」；不 clear 时说「**这正是 depth 2 × 8 宽所预测的**；下一档是 depth 3，天花板 24 —— 量其中一档并说是哪一档，**不要两档都报**」。**一个对照是断言，就不是对照。**

**上机命令**：

```bash
R9K_RECEIPT=bench/results/spec-ab-dflash7-<ts>/spec-yield.json \
  python3 -m r9700_vllm.spec.round_gate
```

```
receipt      ...  (arm dflash7, git abc1234)
depth        2 blocks per verification (max 4; R9K_ROUND_BLOCKS=1 is off)
gate         a lane is at the gate with 4+ of 8 matched drafts
ceiling      16 tokens per round if every block is fully accepted
expectation  9.33 at this box's MAL of 4.664
shallow      cut at layer 19 (dflash2)          ← rung 3 的切点，rung 4 靠它才能续写
comparator   LoopMax's rounds are 16-wide; ours are narrower, so its tau is a ceiling and not a target
commit       ... provisional until the round's full-depth finish ...
```

**没有回执 → 点名 SKIP 并回落到环境**；**没有宽度 → 退出 2 且不打天花板**；**没有浅层切点 → 拒绝并给出操作顺序**（「rung 3 先——**没人能到达的天花板不是目标**」）；**有天花板没期望 → 「一个在上限上瞄准空气的界」**，并点名 `spec_yield.py`。

**本机**：`tests/test_round_gate.py` **22 项 OK**——min_match（16→8 是他们的 / 8→4 是 DFlash2 的 / 3→2 是我们的 / 0→0 是「没有 drafter 就没有门槛」而不是 1）、depth 的默认与夹取（`0`/`-3`→1、`four`/空→默认 2、`9`→4）、depth 1 的自我描述、**数 lane 与数 token 不是同一个门**（一条 8 的 lane 在 8 条里是 1/8）、`c=1` 的退化、无块无 lane 不崩、天花板 = depth × width 且 **8×2 恰好是 16**、无浅层/无宽度的拒绝、**对照被求值**、回执供数与零轮次的情况、CLI 的四种输出与退出码、以及出处（`LOOPMAX_BLOCKS` / `MAX_DEPTH = 4` / `rounds.py` 必须在场；**docstring 的换行不许藏掉一个依赖**）。

**回归**：`test_prefix_stage` 30 · `test_spec_ab` 17 · `test_spec_yield` 16 · `test_sidecars` 全过 · `test_render_pages` / `test_quant_ab` / `test_readme`(60 路径) / `test_weight_bytes` / `test_percept_api_doc` 全 OK。
## 阶梯第 3 格的代码**在没有 GPU 的情况下写完了**：`r9700_vllm/spec/prefix_stage.py`（2026-12-09）

rung 3 是第一个**花代码而不是花旋钮**的格子，所以它的决定在笔记本上检查，不在机器上检查。**`r9700_vllm/spec/prefix_stage.py`**：把「浅层验证」变成 Qwen4-35B-A3B 上可能的东西——**一层前缀**。

**三个决定，都是 boot 会在中途做错的那种**：

1. **切在哪一层不是自由参数。** 引擎**已经**在若干层 id 上停下、发出 drafter 训练时用的隐状态——DFlash2 包 `[19, 23, 27, 31, 35]`、DMTP 草稿 `[0, 10, 20, 30, 39]`。**已经被捕获的边界不需要第二条 capture 路径**（穿过 `qwen4_exp/amd`），而那条路径正是这格贵的那一半。所以 `choose()` 先取被捕获的边界，**并且说它取的是哪一种**。
2. **那两个包的 tap 不在注意力层上，而这没关系**：19 % 4 == 3 是 `linear_attention`，捕获隐状态并不要求某个注意力层跑完。真正值得偏好的是**紧跟 `full_attention` 的切点**（QSA 的 indexer 记账在那里是完整的）——**这是它打印出来的偏好，不是它强加的围栏**：DFlash2 的 19 照样被 honour，只是同时列出 `clean cuts are [0, 4, 8, 12]`。
3. **一个会写的浅层趟会「静悄悄」污染它要判决的那个块**：被污染的块**照样产出 token**，只是错的，而接受率数字**看起来合理**。所以隔离是默认（`R9K_SHALLOW_ISOLATE=1`），`=0` 被写成**测量开关而非生产开关**。

**判决带标尺**：`MIN_USABLE = 0.60`，源码里注明「Not tuned」；低于它的判决输出的是「**rung 4 在这一层上不划算**」，而不是诱导你把阈值调到能过。`agreement()` 按**块**算而不是按 token——**丢一个 token 的块仍然提交七个**。`accepted_prefix()` 停在第一个分歧处。

**故意不算的部分**：前缀趟是否**够快**。20 层前缀不是半趟——**0.90 ms 的 graph 重放下限是按图算的，不是按层算的**（`g15-findings.md`）。所以 rung 3 先量 agreement，速度问题留给 rung 4。

**上机命令**（窗口从此开在一份计划上，不开在一条注释上）：

```bash
python3 -m r9700_vllm.spec.prefix_stage
```

它打印：切点 19 与它的理由 · 50% 的栈 / 39 个合法切点 / 其中 10 个 clean · 隔离规则原文 · 标尺 · 重放下限的警告 · 计划 JSON · **以及这一格必须产出的两个数、按顺序**：先 agreement（`usable()` 当裁判），再**每次 graph 启动的被接受 token 数**（`bench/spec_yield.py` 已经在印这个单位）——「**在 agreement 上赢、在成本上输的前缀趟，就是 rung 4 的答案是『不』**，而这值得带着回执路径写下来，不是留着不说」。切点非法时**退出 2** 并给出 `R9K_SHALLOW_CUT`。

**本机**：`tests/test_prefix_stage.py` **30 项 OK**——层模式（40 层 / 间隔 4 / 10 个 `full_attention`；换间隔不假设）、合法切点 vs clean 子集（**子集永不是超集**）、无模式时降级而不崩、切点来源（dflash2 / dmtp / first-legal / requested / refused 各带理由）、**tap 在 GDN 层上要列出 clean 切点**、太小的模型要给出路、meter（按块、`accepted_prefix` 停在分歧、无全深度是**点名的缺口不是 0**、`usable` 带标尺与理由）、knob 默认值 + 垃圾值被忽略而非抛出、隔离方向、计划（`clean_cuts` 长度、refused 不带 `shallow_share`）、**CLI 打印与退出码**、以及**出处**：两个包的 tap 若在源码里移动了而 `CAPTURED` 没跟上 → 测试失败；LoopMax 那句 `shallow_steps` 拒绝必须在场。

**回归**：`test_spec_ab` 17 · `test_spec_yield` 16 · `test_sidecars` 全过 · `test_render_pages` / `test_quant_ab` / `test_readme`(60 路径) / `test_weight_bytes` / `test_percept_api_doc` 全 OK。
## 阶梯第 1 格的窗口：**`bench/spec_ab.sh`** —— 三臂、拒绝式预检、差值自己打印（2026-12-09）

[reaching-16.md] 的 rung 1 是「一个下载加一根旋钮」，但旋钮背后是一个窗口。它现在与 `quant_ab.sh` 同形：**能在没有 GPU 的情况下检查的都先检查，能以后比较的都带环境落盘。**

**三臂**：`mtp2`（生产基线，唯一不是「boot 新东西」的臂）· `dflash7`（DFlash2 自己的块：锚 + 7 提案 = 8 行，**这台机器上从没 boot 过**）· `dflash5`（同一份包窄一个提案，因为 **PixelML 量过 N=5 最快而 N=7 接受更多**，`serve/native.sh` ~803——**如果这在我们机器上也成立，成立的理由就是「验证比多出来的 token 更贵」，而那正是反对加宽到 16 的整条论证**）。臂的身份**从环境读出**，不从谁敲的 label 读。

**boot 之前的拒绝，每条都带修法**：包里没有 `config.json` 或没有 `model.safetensors`（并给出该拉哪个仓库）· 两个 drafter 同时存在 · **第一趟开图的 dflash 臂**（aux capture 往编译区里的 Python dict 追加，dynamo 可能 graph-break）——它不只拒绝，还说**哪一趟才是图的臂**：「graphs 那趟是**第二**趟，第一趟没过之前它的结果没有意义」。

**不猜的部分**：包的 `config.json` 里**自己的块宽**被读出来，并对照 `DFLASH_N`；包若用别的名字声明块宽，就打印「没找到宽度键，`DFLASH_N` 跟随 native.sh 的默认」——**这是 note 不是 failure**。故意收窄的宽度（N=5）打印「legitimate arm (PixelML's N=5), not a mistake」。

**差值自己打印**（`COMPARE=`，与 `longwave.py --compare` 同一条规则）：`MAL 2.190 -> 4.660 (+2.470, +112.8%)`，两列并排、**两次的宽度都标出来**；若引擎报告的宽度不同，它说**「这是两个不同的 drafter，不是同一台机器的 before/after」**。零轮次的一边是**点名的 SKIP**：「a zero is not a 1.0」。结尾固定两行：「**compare MAL against MAL**；某个臂若在别处被引成 tok/s，那是另一个工具的数字，需要自己的回执——这个文件不带吞吐。」

**`PREONLY=1`** 回答「这一臂能不能 boot」而不花掉 boot。**`DRY=1`** 把整个脚本连它要写的 `index.json` 一起演练，然后删掉 tempfile——**DRY 的意思是「这台机器上什么都不写」，不是「哪里都不写」**。

**回执带出身**：`arm_env` / `git` / `plugin_version` / `drafter` / `draft_tokens_per_step` / 侧车见证（走**共享的** `serve/lib/sidecar-count.awk`，所以回执与 `STATUS` 不能对「up」有第二种解释）。

**DRY 演练当场抓到两个真缺陷**：(1) `drafter   (width: 2)` —— `DFLASH` 为空时打印成空白，现在写 `<none: the native MTP head>`；(2) **label 与环境不符**（`dflash7` 而 `DFLASH` 未设）会产出一张**贴了没跑过的 drafter 的标签**的回执 → 现在是回执旁边的 NOTE。附带一条 bash 陷阱写进注释：**`${var:-<...the target's...>}` 里的 `'` 会开启一个属于展开本身的引号段**，解析器接着找到文件末尾——所以那句话里没有所有格。

**窗口落在笔记里**（第 7 节），不在对话里：拉包、两趟命令、`tail -40 ~/logs/sidecars-launch.log`。`tests/test_spec_ab.py` 17 项：三臂身份、label 不符、缺包、两 drafter、首趟图、无宽度键、故意收窄、**把 heredoc 里的比较程序原文抽出来跑**（真实配对 → `+112.8%` 与「two different drafters」；零轮次 → 点名 SKIP 且**不出现 `+nan`**）、回执字段、它调用的工具存在、路径存在、以及**笔记里有这套 runbook**。

**本机**：`test_spec_ab` 17 OK · `test_spec_yield` 16 OK · `test_sidecars` 全过 · `test_render_pages` / `test_quant_ab` / `test_readme`（60 路径）/ `test_weight_bytes` OK。
## 阶梯第 0 格落地：**每次验证被接受多少 token**，而且它跟着每次 launch 一起走（2026-12-09）

[reaching-16.md] 的 rung 0 不是「回去算一下」——它需要有人叫它，否则它就是上一次那样：没人量。**`bench/spec_yield.py`**：两次 `/metrics` 快照夹住一个贪心请求，打印**两列**。

**为什么是两列，而不是一列**：vLLM 0.33.0 自己的 docstring（`vllm/v1/spec_decode/metrics.py`）把平均接受长度定义成 `1 + accepted/drafts`，「conventionally including bonus tokens」；而 DFlash2 卡片的 AL 与 LoopMax 的 τ 都是**这个**表。但 `accepted/round`（不含 bonus）是**另一列**，而 `notes/` 里那个 2.21 **当初写下时从没说清是否含 bonus**。所以两列都在，注释里写明「不要拿一列去比另一列的公开数字」——**这个仓库已经犯过一次把两个表当同一个的错**（llama.cpp 的 mean accepted length 对 vLLM 的 accepted tok/step）。

**引擎可以自己说自己的话**：`spec_decode_num_accepted_tokens_per_pos` 的**标签个数就是 `num_speculative_tokens`** → 打出来的块宽是**引擎的报告，不是这个脚本的假设**。而且它是在**所有快照的并集**上算的：一个还没服务过任何东西的引擎不会发出 per-position 计数器，冷启动的 `/metrics` 上读宽度会报 0。

**三个 SKIP，三句不同的话**：端口不答 → 退出 2，给出**能产出它的两条命令**；引擎在答但没有任何 spec 计数器 → 退出 4，**什么都不当 yield 打印**（「空窗口读成 1.0 会看起来像健康测量」），并给出 `MTP=2` / `DFLASH=...` 两条起法；某个 workload 零轮次 → 逐条点名说原因。**`--dry` 打印计划且不碰网络**（测试里断言「服务端看到的请求数没变」），`--out` 写回执，把两列 + 每个对照的出处一起存。

**对照表带着配置和硬件出现**（「一个不带配置的对照是谣言」）：DFlash2 汇总 AL 4.354/4.664 标着 40,960 上下文 / **GB300 TP1** / 2,430 次调用；LoopMax τ 13.04/14.82/21.17 标着**一张 H200**、环式目标、**不是我们的模型家族**；我们自己那格标着「bonus 是否含入从未确定」；以及 `MTP=0` 的 1.0 一行——**没有这一行的 yield 数字不是一个测量。**

**它有人叫**：`serve/lib/after-up.sh` 长出 `spec_yield()`，和 `pages()` 同一个形状——**在两种模式里都跑**、`AFTER_UP_SPECYIELD=0` 点名 by-hand 命令、`SIDECARS=off` 仍然量（没有组不等于没有引擎）、`DRY/METAONLY` 什么都不量、**引擎还在预热不是失败**、判决落在**同一个** `$HOME/logs/sidecars-<label>.log`。`tests/test_sidecars.py` 47 → 51（检查 55-58）。

**文档只命名代码，不重述策略**：`serve/cpu-sidecars.md` 新增一段（为什么是 accepted tokens per verification round 归 [reaching-16.md] 所有，块宽归工具所有，**这一页只拥有「什么时候跑」**），README 的渲染段落指过去。`tests/test_readme.py` 仍然过 60 条路径。

**本机验证**：`tests/test_spec_yield.py` 16 项（算术 / 解析 / 三个 SKIP / 回执 / `--dry` 不发包 / 提示词与 `drafter_selftest.py` 同源 / 计数器名与 0.33 pin 同源 / 对照必须有出处）；`test_sidecars` 全过、`test_render_pages` / `test_quant_ab` / `test_weight_bytes` / `test_percept_api_doc` OK；`test_webui` 441 ok / 10 FAIL + 同一个 UnicodeDecodeError，**与 HEAD 的失败集逐行相同**。真实输出形状：`prose 201 tok 100 rounds width 2.00 accepted/round 1.190 MAL 2.190 per-pos 0.59 0.59`。
## 调研「怎么干到 16」：**加宽是错的杠杆，续写才是**（2026-12-09）

接着 [loopmax-drafter.md] 的问题：我们是 2.21 / 步（`MTP=2`），LoopMax 是每次 graph 启动 13-21。**全部有出处**：LoopMax 的 runtime 真代码、vLLM 0.33.0 的 `spec_decode` 目录、DFlash2 检查点的模型卡、我们自己的 `serve/native.sh`、以及本仓已记下的两个测量。没有 GPU、没有 boot。

**§0 我们在哪（有回执）**：2.21 被接受 / 步 · 派发下限 0.90 ms @ ~400 节点（2.1-2.4 µs/节点，50-800 稳定）· eager 对照 66 ms/步 / 1,990 launches → **每被接受 token 付掉约 0.41 ms 纯派发**，这就是加宽要赢的数。

**§1 把 8 加宽到 16 是错的杠杆——而且有人量过最优点**（就在 `serve/native.sh` 第 ~803 行，来自 PixelML，说的是**这个** drafter）：**「N=5 最快，尽管 N=7 每步接受更多。」** 块的边际 token 要花更宽的 drafter 一趟 + 更宽的验证一趟 → **16 宽已经过了这个 drafter 家族被证明存在的最优点**。

**§2 8 宽那一格：能下载、是给我们这个模型的、而且已经接好但从没 boot**

`RadixArk/Qwen4-35B-A3B-Dflash2`（208★ · 69.5k 下载 · Apache-2.0 · 12-07 修改 · 单个 BF16 safetensors）：`DFlash2DraftModel` 5 层因果 GQA / 395,158,784 参数 / hidden 2048 / 16 query 头 / 2 KV 头 / 滑窗 2048 / 草稿 KV 5,120 B/token · **验证宽 8 = 锚 + 7 提案** · selector rank 256 top-k 16 · aux 层 `[19,23,27,31,35]` · 需要目标提供 embedding / head / tokenizer / 模板。

它的发布接受长度（40,960 上下文 · **GB300 TP1** · NVFP4 目标 · `--speculative-use-block-verification` · 并发 64 · SpecForge `9d585d67`）：GSM8K 5.535/5.800 · MATH-500 5.017/5.385 · AIME 3.982/4.329 · HumanEval 4.519/4.933 · MBPP 4.521/4.817 · MT-Bench 2.785/3.008 · **汇总 4.354 / 4.664**（2,430 次调用）。**汇总 4.35-4.66 对我们的 2.21。**

而这一格已经在仓里：`DFLASH=$HOME/models/Qwen4-35B-A3B-Dflash2 DFLASH_N=7 bash serve/native.sh`（快的那格是 `=5`），两条它自己写下的注意事项：`TRITON_ATTN` 是**强制**的（默认后端死在 KV 布局协商：QSA 声明 `BLNHC/BLHNC`、ROCM_ATTN 声明 `LHBNC/LBHNC`），以及**第一趟必须 `EAGER=1`**（aux capture 在编译区里往 Python dict 追加）。原话：「Nothing here has been BOOTED yet -- the first boot is G22 S2.」→ **第一格是一个下载加一根旋钮，不是一个项目。**

**§3 16 来自续写而不是宽度——这才是 LoopMax 的真机制**（`rounds.py` 真代码）：`BLOCK_WIDTH=16` 行 / lane / 块 · 一趟 = **front** 图（drafter + 浅层 + 每块判决），**最多 `depth-1` 次 extend**（≥ 半数 lane 拿到 ≥ `MIN_MATCH` 个匹配草稿就继续给块），然后 **finish**（一次全深度过所有块）· `LOOPMAX_BLOCKS` 默认 **2**、`MAX_DEPTH=4` → **每轮 16-64 个 token**，`=1` 关掉分层验证 · 按 lane 数（1/2/4/8/12/16）和 prompt slab 尺寸分别捕获图。**我们的 2.21 是「每步一块」的构造；LoopMax 的 13-21 是「每轮几块」。**

**§4 唯一要我们自己发明的东西**（`target.py` 原话）：`raise ValueError("LoopMax requires a looped target with a shallow verification depth")` —— 环式模型上「浅」是免费的（同一叠层少跑几轮），**Qwen4-35B-A3B 没有这个概念**（40 层 = 10 `full_attention` + 30 GDN 间隔 4，无反复叠层）→ 它的浅层得**发明成一个层前缀趟**，而且要和三件我们已经打过的仗共存：QSA 的布局对（就是上面强制 `TRITON_ATTN` 的原因）、drafter 训练所依赖的 HyperConnection aux capture、以及 KV 池定尺寸之后才捕获图（而这台机器的瓶颈就是节点数）。**唯一的未知：前缀趟能不能保住足够的判决——一次 boot 能回答。**

**§5 两条让移植比我们昨天估计的更便宜的发现**：(a) **LoopMax 的 runtime 是 Python + Triton**——整个仓库只有一个 `.cu`，而判决逻辑本身是 10 行 Triton；我们的插件已经在发 Triton speculator。(b) **vLLM 0.33.0 三个钩子都已经在**：`num_speculative_tokens` **决定块宽**（`draft_token_ids.view(-1, self.num_speculative_tokens)`）· **`parallel_drafting`**（「Parallel drafting (e.g. DFlash) samples num_speculative_tokens rows」一趟出 N 行）· **`custom_class_proposer.py`**（`speculative_config.model = "module.MyProposer"`，实例化后直接交给 runner，只要一个 `propose()`）。同目录已经发着 `dflash.py` / `eagle.py` / `gemma4.py` / `step3p5.py` / `fly.py` / `ngram_proposer*`。**所以 16 个提案在 vLLM 里是不需要动引擎就能表达的——墙在 drafter 和 verifier，不在接口。** 真要训练更宽的 drafter，SpecForge（DFlash2 卡片自己引的那个 harness）支持 DFlash / DMTP / P-EAGLE / DSpine 且有公开配置。

**§6 阶梯（最便宜的一格在前）**

| 格 | 做什么 | 得到什么 | 花多少 |
|---|---|---|---|
| 0 | 用回执已有计数器算 AL / graph 启动 | 我们自己在这个单位上的基线 | **不 boot** |
| 1 | `DFLASH_N=7` 然后 `=5`，`EAGER=1` | 我们机器上宽 8 的 AL；PixelML 的最优点在 gfx1201 上成不成立 | 两次 boot，各一根旋钮 |
| 2 | 同样但 `EAGER=0` | DFlash2 到底能不能在 graph 下跑 | 一次 boot |
| 3 | 发明层前缀浅层；等宽下比前缀判决与全深度 | 续写到底划不划得来 | 一次 boot + 一个新模块 |
| 4 | 每轮串 2-4 块（`LOOPMAX_BLOCKS` 语义） | **每轮 16-64 个 token** | `rounds.py` 的移植 |
| 5 | 训练 16 宽的 drafter | 唯一需要训练的路 | 一个 SpecForge 窗口 |

**预期管理（别夸大）**：动单流（节点受限、13.3% 带宽）最多，中等并发次之——而对 4×256k 那格 3.2 tok/s **一点用都没有**，那格是 prefill 串行化，根本不是派发（[quant-ab-window.md] §4）。
## 评估 `haiquanlu/LoopMax`：**不是能落地的东西，但给了我们一个没量过的单位**（2026-12-09）

`LoopMax: Aggressive Speculative Decoding for Looped Transformers`（arXiv 2612.11533，2026-12-07，NUS，Apache-2.0，43★，12-04 建仓 / 12-08 最后推送——**四天新且仍在动**）。82 个文件，70 个在 `loopmax/` 下。从仓库树、两份 README、arXiv 记录与 `pyproject.toml` 读出来，**没有 clone、没有 GPU、没有训练**：这是一次阅读，每句话都标了来源。

**它是什么**：给**环式（looped）transformer**做的投机解码——把同一叠层反复应用几次的模型（Ouro-1.4B/2.6B、Huginn-3.5B）。两招都冲着「缩短被接受前缀」那个失配去：**目标替自己起草**（drafter 复用目标的**冻结权重**与 **final-loop 前缀 KV 缓存**，只训练自己的注意力投影，损失 0.1 CE + 0.9 概率 L1，语料是目标自己重生成的回复），一次浅层并行给出 **16 token 的块**；**验证也是投机的**（浅层过一遍目标并允许 drafter 续写，一次全深度过一遍验证多个块）。单请求路径把整个窗口做成**一次 CUDA graph 启动**，≥8/16 一致就继续长。H200 上 greedy 的 τ：**13.04 / 14.82 / 21.17**（对 DFlash 4.53–6.92×、LoopSpec 3.38–3.69×）。serving 是 **SGLang 0.5.23 插件**（走 `sglang.srt.plugins`，「no SGLang file is modified」）；训练按 8 卡 / 全局 batch 64 写，4 卡路径有文档。

**为什么仍然跟我们有关（三条）**

1. **它用的正是我们立论的那个工程主张**：「注册进引擎自己的扩展点，不改引擎文件」。我们走 vLLM 的 `vllm.general_plugins`，它走 SGLang 的 `sglang.srt.plugins`。两边都是 Apache-2.0，**移植没有许可问题**——与 [dmtp-port.md] 的结论同形。
2. **它的计量单位是我们从没量过的单位**：我们的天花板是 `num_speculative_tokens=2` 加一个 bonus → **每次引擎步 2.21 个被接受 token**，而这台机器的瓶颈是 graph 节点数（~2.3 µs/节点、数百节点、单是 HyperConnection 一条链就 ~400 个），单流解码只用到本机带宽的 13.3%。LoopMax 的**每次 graph 启动**能出 13–21 个被接受 token。**「每次 graph 启动被接受的 token 数」才是节点数受限机器上的那个数，而这个仓库里没人给过我们自己栈的这个数。**
3. **如果环式 Flash-Next adapter 哪天真落下来，这是第一个该移植的东西**——`looped-qwen38-flash-next.md` 的结论是那个 adapter 花掉了我们最缺的资源（解码算力）、丢掉了 MTP，而「目标自己在浅层起草」正好是那条反对意见的答案。

**为什么今天帮不上（四条）**

- **模型家族不对**：LoopMax 的目标**是**环式的；Qwen4-35B-A3B 不是（40 层 = 10 `full_attention` + 30 GDN，间隔 4，没有反复应用的共享叠层）→ **没有 final-loop 前缀 KV 缓存可复用**，它的核心机制在这份权重上无处附着。
- **没有我们模型的 drafter**，且训练是**一个窗口而不是一根旋钮**：4×32 GB 对 8 卡 / 全局 64 的配方，还要冻结目标常驻。
- **只有 SGLang**：82 个文件里 `vllm` 命中 **0 次**。表达成 vLLM 的 spec-decode 算法是**真移植**（有先例：`spec/dmtp_draft.py`），不是开 flag。
- **没有任何 AMD 痕迹**：root 与 SGLang README 里 `rocm|amd|hip|gfx` 命中 0；一个 `.cu`（`solo_window.cu`）+ `triton>=3.7,<4` 只钉 `x86_64` Linux。与 `looped-qwen38-flash-next.md` 在另一个项目上发现的缺口同形：ROCm 路径写了、没有实测、只有 H200 数。

**判决与最便宜的一步**：**不是 drop-in，这个季度也不是候选。** 记它有两理由——**每次 graph 启动的被接受 token 数**这个标尺，以及环式 adapter 成真时的第一移植对象。下一步不花 GPU 也不训练：读 `loopmax/sglang/runtime/rounds.py`（25 KB）、`drafter.py`（5 KB）、`target.py`（15 KB），只回答一个问题——**块+续写的协议能不能走 vLLM 自己的投机接口而不需要新 kernel？** 能，它就变成与 `R9K_DENSE_MXFP4` 同类的 opt-in 候选臂；第一个测量就是 LoopMax 让比较变便宜的那个：我们 MTP 头与 `spec/dmtp_draft.py` 的**每次启动被接受 token 数**。

**不管移植与否，真正的行动项不是 LoopMax**：我们自己的 drafter **在这个仓库里没有任何 per-launch yield 数字**，而所有对外比较都在引 tok/s。`bench/` 用回执里已有的计数器（`spec_decode_num_accepted_tokens_total / vllm:iteration_tokens_total`）就能算出来，**不需要新的 boot**。
## 文章：那格空白的 256K 满窗口吞吐**写进去了**，中英两侧同步（2026-12-09）

`~/Documents/r9700-outreach/2026-12-07-qwen4-35b-a3b-4x-r9700.md`（126 行，仍在仓库外——编辑向素材不进仓库）。改了三处，每处都是「同一个句子在三种地方说三遍」的收口：

1. **实测表格新增两行**，带配置与回执路径：4 路 × ~261k 同时在场 = **3.2 tok/s 聚合**（每流中位 4.1 [2.5..207.0]，TTFT 82.1 / 109.3 s，墙钟 110.3 s）；8 路 × ~148.5k = 12.5 tok/s。两行都点名「生产形状（TP4 + graphs + MTP=2）」与 `bench/longwave.py` 的回执文件。
2. **限制第 2 条从「吞吐结论尚未测量」改成实测**，并把**为什么差 490 倍**写在句子里：28 / 55 / 82 / 109 s 是间隔约 27 s 的等差级数 → 四个 prefill 在 `--max-num-batched-tokens 8192` 之后实质串行化，每条流的解码速率是在其余各条仍在 prefill 时被采样的。结论是这个深度受限于 **prefill 管线**，**不是 KV 容量、也不是本文别处那种带宽形状**（池仍有 9.09 个满窗口请求）。收在一句可引用的话上：**「从短波表里引一个『256K 下的 tok/s』，描述的是另一个区——本文两处口径都给出，不做统一。」**
3. **英文摘要同步**：`8 x ~148.5k gives 12.5 tok/s and 4 x ~261k gives 3.2, against ~1,570 at 32 x 300`, 原因是 `TTFT arrives as an arithmetic series ~27 s apart`。原来那句「short-wave, not full 256K」的限制描述已经**比事实弱**——现在它不再是「没测」，而是「测了，而且在另一个区」。

**没动的**：MTP 头的条件句（`notes/qwen4-mtp-head-2026-12-07.md` 说等数回来再写，现在仍未 graft）；4-bit dense 的 ~3% 与 GSM8K 190/188 也还没进文章——它们属于「要不要成为默认」那一节，等 dense 那格 4×256K 补完再一起写，免得半张表进正文。
## dense 那臂欠的那格：`longwave.py --compare` 把差值**打印**在测量旁边，`LW_COMPARE` 一条命令走完（2026-12-09）

base 的 4×256K 全窗格已经有了（**3.2 tok/s 聚合**，TTFT 28/55/82/109 s 的等差级数 = 四个 prefill 实质串行化），**dense 没有对应的一格**。于是「4-bit dense 要不要成为默认」这一个问题仍然是半张表。

`bench/longwave.py` 新增 `--compare <receipt>`，`bench/quant_ab.sh` 新增 `LW_COMPARE=`（默认空），于是机器上是一条命令：

```bash
R9K_DENSE_MXFP4=1 MODEL_DIR=$HOME/models/<pack> \
LW_COMPARE=bench/results/longwave-base-20261208/longwave-256k.json \
bash bench/quant_ab.sh dense LONGWAVE=1
```

**为什么是打印而不是抄表**：两个终端里各跑一次、再人工把数字抄进笔记，是**没人能重算的差值**。现在差值就在测量旁边打印。

三条设计取舍：

| 情形 | 行为 |
|---|---|
| 两边波数不同（base 三波，dense 可能只有两波） | 按 `(preset, wave)` 精确配对优先；配不上时**回落到两边各自最新的已测波**，并标注是回落——**手抄的表会默默拿第 2 波比第 3 波** |
| 窗口或 `max_tokens` 不同 | 打印 WARNING：「256k 的数与 131k 的数是**不同区**，不是前后」——`e44ceec` 犯的就是 262k 窗口里塞 334k 词 |
| 某臂那一波有失败请求 | 点名：「4 worker 的波实际只跑了 3 个，它的聚合数是**一台不存在的机器**的数」 |

**它要判决什么**：若 dense 在 4×256K 的变动**超过**它在并发处的 ~3%，则崩塌不纯粹是 prefill 串行化，`--max-num-batched-tokens` 不是全部故事；若不动（c32 的 3% 与 188 vs 190 都指向不动），则 4-bit dense 在这里是**显存**决策而不是吞吐决策，文章里诚实的那句话是：**主干占 78% 权重字节换来的带宽余量，是这个区花不掉的**。

**演练**：`DRY=1 R9K_DENSE_MXFP4=1 LONGWAVE=1 LW_COMPARE=… bash bench/quant_ab.sh dense` 打印的正是 `… longwave.py … 8x131072,4x262144 256 3 --compare bench/results/longwave-base-20261208/longwave-256k.json`。**真机验证**：桩 serve 上跑通，两条 WARNING 与两行差值都按设计打印。

**测试**：`tests/test_quant_ab.py` 18 → **26 条**（命令点名的 knob 两边都存在；`--compare` 指向的那份 base 回执确实被文中引用；差值不许**安静**地跨区比较；失败请求要点名；缺波要回落而不是静默；步骤有成本行；**判决的两种可能都要写明**）。写测试时自己抓到两处：`"different regimes"` 是**句子不是 token**（warning 是跨行 f-string，源码里没有这个连续串），以及成本行的差值在**下一列**，`[^|]*` 永远匹配不到。
## 按 130:4000 上实际生效的注册，改了 About 页的 LiteLLM 说明（2026-12-08）

两条文档位点此前都停在 2026-12-03 的「按 LiteLLM 文档核对」形态：`serve/cpu-sidecars.md` 的注册示例写的是 `sensevoice` / `r9700-tts` 两个示例名和 `<box>` 占位地址，About 页的「Registering both in LiteLLM」贴板只有 yaml、没有一个字讲**经代理调用时会发生什么**。

2026-12-08 两条行实际注册到 192.168.1.130:4000（`asr-zh` → `openai/sensevoice` 带 `mode: audio_transcription`；`tts-zh` → `openai/matcha-zh` 不带 mode，`api_key: none`），并对着这个代理做了端到端：TTS 出一条 22.05 kHz 单声道 WAV，**同一条 WAV 走 ASR 转写回来是对的**（「你好这是一条测试语音」）。yaml 本身与贴板模板本来一致——名字没改，改的是另外两件此前没人写下来的事：

**代理会注入自己的默认值，而盒子恰好对其中两个说不**（这是「经代理」这层独有的事，直连门的 curl 两个都不需要）：

- `speech` 在 litellm 侧**强制要 `voice` 字符串**——没有它请求在门口就被拒（`'voice' is required to be passed as a string for OpenAI TTS`），根本到不了 8080。盒子单说话人，收到什么 voice 都忽略。
- `transcriptions` 默认发 `response_format=verbose_json`，而 verbose_json 要词级时间戳、`TASK=align` 又是停着的——**400**。调用方必须显式带 `response_format=json`（或 `text`）。

**改动**：`serve/cpu-sidecars.md` 的注册示例换成实际生效的 yaml（`asr-zh` / `tts-zh`、192.168.1.120:8080 实地址），新增「经代理的两条规则」段落和一对经代理的 curl 示例；`serve/lib/percept-usage.py` 的 litellm 贴板尾部追加同一事实的 8 行注释（仍在 68 列内、不引入新 marker，`mode:` 仍只出现一行）；`tests/test_webui.py` 与 `tests/render-about.mjs` 各钉一条：贴板必须点名 `voice`、`response_format` 和那个代理地址——**贴了 yaml 之后怎么调用，才是那条 400 里唯一缺的东西**。

## 先记上：**上游 2026-12-07 动了 MTP 权重，而我们的 pack 在它之前**（2026-12-07）

两条独立来源，同一天：上游 `Qwen/Qwen4-35B-A3B` 推了 `Update MTP weights (1207)`（`e45bb952`，12:22:50 UTC，现为 main HEAD——从 `hf-mirror.com` 的 commits API 读到，本机连不上 huggingface.co）；`danielhanchen` 在 `unsloth/Qwen4-35B-A3B-GGUF` 的 **#66**（置顶）贴出 llama.cpp 单卡实测：**draft-2 接受率 0.49 → 0.68**、draft-3 0.16 → 0.54、平均接受长度 2.51 → 3.07、192.1 → 220.8 tok/s。

**我们的位置**：`849378c8` **不在上游最近 12 条提交里** → 本机的 drafter 权重是**更新前**那一版。这不是缺陷，是**测量条件**——而它正好压在这个仓库喊得最响的那个数（~200 tok/s 单流、2.21 tok/step）下面。

**新增 `notes/qwen4-mtp-head-2026-12-07.md`**，写清四件「不能假定」的事：他们的表是 llama.cpp 单卡，我们是 vLLM 0.33 TP4；**`mean accepted length` 不是我们的 `accepted tok/step`**（同量级但**不同的计量器**）；12-07 那个 R9700 基准站的引擎是否已含此更新**无人记录**（他们用 `--mtp --mtp-drafts 2` / `--spec-draft-n-max 2`）；**更新后的头还没在我们机器上 graft 过**——「一切来自两个来源与一份回执的解读，不是一个测量」。

**接进上机手册**（`notes/quant-ab-window.md`）：新增 **step -1**「先确认 drafter 是不是上游 12-07 那版」，§0 表新增一行，§2 成本表新增「~5 min + 一次 boot」，§3 新增失败模式——**两臂接受率差得超出量化该解释的范围时，先查 MTP 头，再怪臂**；§4 新增条件：**四个数必须取自同一个 MTP 头**，而我们已发表的 200 / 2.21 取自更新前那版。**比较规则**：换了头之后两臂都重取，或都不换——**旧头的臂与新头的臂不是同一台机器**，与「零 resident 快照 vs 组起来时测的」是同一条规则。

**测试**：`tests/test_quant_ab.py` 11 → **18 条**（笔记存在且点名两个 rev；**引用了它要据以行动的表格数字**；拒绝把两个计量器等同；手册在测量**之前**先问；新步骤有成本行；换头列为失败模式；**笔记不许宣称它还没做过的测量**）。

文章侧只记下、暂不改：`~/Documents/r9700-outreach/…md` 里 ~200 / 1,502 仍然成立，需要补的是那一句「MTP 头是 2026-12-07 之前那版，上游后来动了它」——**等数据回来再改，免得写「已更新」而其实还没量**。
## 启动之后**页面自己会被渲染**：`after-up.sh` 的 `pages()` 尾挂，`AFTER_UP_PAGES=0` 可拒（2026-12-07）

`tests/render-pages.sh` 上一轮才被 `setup.py` 步骤 6 问到一次——而**页面渲染唯一能诚实回答的时刻是 launch 本身**：页面起来了、引擎在应答、而渲染器读到的载荷就是**这一次** launch 的。此前它只在「有人手动跑」或「有人回答了 setup 的提问」时跑，**唯一值得检查的那个时刻欠着任何东西**。

现在 `serve/lib/after-up.sh` 里新增 `pages()`，在 sidecar 组起来**之后**跑 `tests/render-pages.sh`，**判决和组的 bring-up 进同一个 `$HOME/logs/sidecars-<label>.log`**——一次 `tail` 回答两个问题。

**它是尾巴，不是闸门**：一个因为「自己的 monitor 渲染不出来」而死掉的 launch，是在教人跳过 monitor。所以

| 情形 | 行为 |
|---|---|
| 没装 node | `render-pages.sh` 自己打印 SKIP 并 exit 0，launch 无感 |
| `AFTER_UP_PAGES=0` | 打印跳过 + 手跑命令（`bash tests/render-pages.sh`） |
| `SIDECARS=off` / `NOSIDECARS=1` | **仍然渲染**——没有组不等于没有引擎；日志写「the pages still owe a render」 |
| 没有 `tests/render-pages.sh`（部分 checkout） | 打印跳过，不装作检查过了 |
| `DRY=1` / `METAONLY=1` | **什么都不渲染**——什么都没起来，就没有可对的东西 |
| 分离 waiter vs `AFTER_UP_FOREGROUND=1` | **两条路径都跑**（`native.sh` 的 `exec` 之后没人能替它跑；`relaunch.sh` 的前台路径同样） |

**实测**（本机，无 GPU）：`SIDECARS=off` 路径下日志结尾是 `-- both pages rendered clean`；`AFTER_UP_PAGES=0` 打印 `pages: skipped (AFTER_UP_PAGES=0); by hand: bash tests/render-pages.sh`；`DRY=1` 日志里**没有任何 render 行**且指向 `serve/sidecars.sh DRY=1`。

**测试**：`tests/test_sidecars.py` 40 → **47 条**（(41) 渲染器确实被点名、(42) 两种模式都跑且调用只在 `pages()` 里定义一次、(43) 文件头写明 knob 与「为什么是尾巴」、(44) 组关掉仍欠渲染、(45) 判决进同一份回执、(46) 拒答时打印手跑命令、(47) 预览什么都不渲染）。顺手把该文件**撞号的检查编号**理顺：after-up 段 27–33 顺延到 48–54，新段占 41–47。

**文档不再复述代码**：`serve/cpu-sidecars.md` 的表格段落新增「同一个钩子渲染两页、进同一个文件」以及那三种「打印而非静默」的跳过；`README.md` 的页面段新增一条命令 `bash tests/render-pages.sh`、它的三个载荷来源、以及 after-up 的挂载点，并把**宽度预算**（24 字符/最紧列、被剪的 slot 必须有 tooltip）指向 `notes/webui.md`。`tests/test_readme.py` 仍 PASS（59 条路径全部存在）。
## Monitor 页的宽度预算：四个 slot 的尾巴搬进 tooltip，`tip()` 成为 `slot()` 的邻居；一份不需要机器就能渲染的载荷（2026-12-07）

`tests/render-pages.sh` 开始调两个渲染器之后，顺手把 `serve/web/monitor.{html,js,css}`（630 / 2010 / 272 行）按 About 的同一套办法梳了一遍。四个带（Now / Recent / Requests / Hardware），harness 按 markup 声明收 slot 清单，所以清单不会跟页面走散。

**决定它的数字**：四联卡最紧的一列是 **24 个字符**，最宽是 44。`class="slot"` 用 `nowrap` + 省略号换卡片高度——**超宽的行不是换行，是被剪**，而剪掉的那截除了搬去别处没人拿得到。本机实测 4 个 slot 越界：

| slot | 原来 | 现在 |
|---|---|---|
| `waiting` | `0 waiting · 0 preempted in the window · 27 since launch · 3 swapped` **55** | `0 waiting · 0 preempted` 23 |
| `prompt-toks` | `11,240 prompt tok/s read (credited at request end) · 4.1% served from cache` **45** | `11,240 prompt tok/s` 14 |
| `gate-flow` | `inflight 0 · polls 4,210 · prem 7` **33** | `inflight 0 · prem 7` 19 |
| `req-rate` | `5.2/min at the end of the ring` **28** | `5.2/min` 6 |

被吃掉的两条正是要紧的：`waiting` 的省略号吃的是**能预感疼痛的那两个数**（一次抢占等于整段 re-prefill：本机上最早那两次是 160k 提示 + 池满 100%，代价 20.9 s / 30.2 s 首 token 和 14.8 / 3.4 tok/s 解码），`prompt-toks` 吃的是「vLLM 什么时候才记 `prompt_tokens_total`」这个前提——180,066 token 的 prefill 全程读 0 tok/s，然后在单个 2 s 轮询里读成 89,580。**一个读者需要先相信才需要的前提，最不该放在省略号后面。**

于是把文件自己注释里写着的约定真的执行了：**屏上短，其余进 title**。`serve/web/common.js` 里 `slot()` 旁边新增 `tip(id, tail)`——首次调用时把 **markup 自己的 title** 存为 base 再追加（从元素当前 title 追加会每分钟长出 45 条从句）。**durable 的句子留在 `monitor.html`**（`waiting` 的窗口限定、`prompt-toks` 的记账时机），只有轮询期算出来的东西才追加（capacity/deferred 拆分、since-launch 总数、swapped、cache 占比、req/min、polls 数）。

结果：**没有一个 slot 超过 24 字符**，而且 harness 新增一条规则把它钉住——**超长且无 title 的行是 BAD**，因为剪掉是无声的。

**一份不需要机器的载荷**：`tools/monitor-fixture.py --synth` 补上字段级兜底补不了的四样——journal 行、卡、轮询环、引擎版本——外加 About 那一半的 `argv`/`env`/`config._all`/`meta`，所以**一份载荷现在同时证明两页**。12 行覆盖每个 `LEN_BANDS` 带 + 一条被抢占的 160k + 一条 503 + 一条命中缓存的重复；环是快 90 / 慢 360 点，1 h 按钮才有东西可变；4 张卡里含 `c3:00.0`，因为 fault 块点了那个 bus 而 harness 会因「没有卡行带这个 bus」报 BAD。它**只填缺口**：活机器自己的卡、环和版本仍然优先——同一条命令在机器上给真判决，在机器外给完整判决。有 `--synth` 之前，空笔记本会为**渲染完好的页面**报 4–5 个 BAD；之后 `bash tests/render-pages.sh` 在没有 GPU、没有 serve、没有 journal、没有 venv 的机器上 `render: ok` 退出 0。

**记录**：`notes/webui.md` 新增「2026-12-07 — the Monitor's width budget」一节（宽度预算、搬了什么、为什么是这四条、synth 载荷的构造理由）。**测试**：`tests/test_render_pages.py` 9 → **16**（合成载荷带两页的块、故障点名 bus 必须有卡行、两条环长度必须不同、只填缺口、两页 harness 退出 0、**被剪的行必须有去处**、两个越界 slot 不再 BAD）；`tests/test_webui.py` 更新 3 条检查并把 `(credited at request end)` 的归属改到 markup，**本机 451 条可跑检查，FAIL 集合与 HEAD 完全一致**（12 个都是本机环境：无 `ps` 输出解码、无 GPU）。
## 页面渲染能力**有人叫了**：`tests/render-pages.sh` 一条命令渲染两页，setup 步骤 6 欠它——**和 sidecar 是同一类缺口**（2026-12-07）

**缺口形状完全一样**：`tests/render-about.mjs` 和 `tests/render-monitor.mjs` 用 node 的 `vm` 把资产 JS 对着载荷跑，**不需要浏览器、GPU 或 venv**，能力一直在——但**几周里没有任何东西调它们**。上一轮修的 CPU sidecar 组是「能力存在，没人叫它」，这是同一个句子的另一个主语：**没人跑的页面检查会烂掉**，因为「最后一次手动跑」就是「最后一次有人知道页面还渲染得出来」。`notes/webui.md` 记着两个 ReferenceError 把整张卡刷空而屏幕上没有任何报错——正是这个 harness 能抓、静态解析看不见的类别。

**`tests/render-pages.sh`**（新增，可执行）：一条命令渲染两页，按顺序决定对着什么跑——**活着的答案**（从 `serve/lib/ports.sh` 读门端口，再回落 8080）→ **保存的 fixture**（`$HOME/logs/pages-fixture.json`，由 `tools/monitor-fixture.py` 从活机器上倒出来，因为 journal 里留着 serve 已经逐出内存的行）→ **两者都没有**：SKIP 并打印**两条能产出它的命令**（不是道歉）。`DRY=1` 打印计划、什么都不碰。

**缺前置条件永远不是失败**：setup 会在 node 没装、launch 还没起来的机器上调它，而**一个因为「可选证明不可用」而死掉的 setup，是在教人传 `--yes`**。所以没 node / 没在跑的 serve / 载荷不对页，三种都是带命令的 SKIP + exit 0。

**顺手抓到两类假 BAD**（都是「同一行、每次都报」的噪音）：

1. **载荷对不上页**：拿 About 载荷喂 render-monitor，它会去读一个不存在的块然后为**一页渲染完好的页面**报 BAD。现在先**嗅探**（About 看 `argv`/`env`/`meta`，Monitor 看 `requests` 块），对不上就 SKIP 并说明 fixture 该从哪来。
2. **「clean」盖在刚打印的 BAD 上面**：fixture 路径下的 BAD 现在算**提示**而不是判决——**对着活载荷的 BAD 才是页面缺陷**，因为那时载荷就是「这台机器此刻在干什么」。本机验证：`tools/monitor-fixture.py` 对着**没有 serve、没有 journal** 生成 4.5 KB fixture，产出 5 个 BAD，而那一页渲染得完美。总结句现在按 `clean/ran` 说实话。

**接线**：`setup.py` 步骤 6「host tests that need no GPU」现在会问「render both pages and check them?」，`--check` 打印它会跑什么，跳过时打印**手跑的完整命令**。新增 `tests/test_render_pages.py`（9 项，stdlib，**本机全绿**）：脚本存在且解析、点名两个 harness 与两个资产、**setup.py 确实叫它**（「调用者才是整个修法」）、跳过理由必须是**命令而不是道歉**、`DRY` 不碰任何东西、PATH 剥掉 node 时 exit 0 且带安装行、About 载荷只渲染 About 而 SKIP 另一页、Monitor 载荷不许虚构判决。

本机：9 绿；连同此前 `test_percept_api_doc` 18、`test_sidecars` 40、`test_quant_ab` 11、`test_weight_bytes` 19 全绿，`render-about.mjs` 对两种载荷 `render: ok`。
## About 页整体清晰度：API 参考搬进 Connect 卡、标题不再少数路由、harness 的 BAD 重新变贵——**本机 `render: ok`**（2026-12-07）

**先能测了。** `tests/render-about.mjs` 用 `vm` 跑 about.js，**不需要浏览器**：造一份诚实的 About 载荷就能在笔记本上把整页渲染出来。第一次跑通时它报 2 个 BAD（载荷缺 mm 的 live 行），补上 `--language-model-only` 后**两种载荷都是 `render: ok`**——「新增的 API 参考真的出现在页面上」这句话从此有见证。

**清点（本机量出来的）**：451 行 / 9 张卡 / 16 个粘贴窗格 / 7 个折叠区。最大的两张是 Connect（155 行 / 6 窗格 / 418 词）和 Perception（111 行 / 10 窗格 / 345 词）。

**四处不清晰，四个修法**：

1. **卡标题少数了路由**：写 `two HTTP endpoints`，而 front 实际答**四条**——两个端点 + `/v1/models` + `/health`。而 `/v1/models` 恰好带 `accepted_ignored`（调用方从 200 里唯一读不到的东西）。标题是**唯一保证被读的那句散文**，所以它不许少数。改成 `four routes — two endpoints plus /v1/models and /health`。
2. **同一句话三个出处**：`http-audio` 块的注释重复了参数说明。改成**指向** API 参考——「第二份参数表就是会在其中一处变旧的那份」。curl 留着（可贴性没损失）。
3. **API 参考搬进 Connect 卡**（用户选的方案 b）：它此前在感知卡里、离页面 66% 处、还要点两层折叠，等于在教读者「调用问题的音频那一半在另一张卡里」。现在它和 LiteLLM 配置并列在**调用方本来就会去的那张卡**上，`<details id="api-ref">` 自己可折叠；about.js 用 `col("api-ref", ...)` 在**该载荷没有描述感知层时整块隐藏**（「一份描述没在跑的 front 的文档，是关于虚无的文档」）。感知卡留一句指向，不再重复。
4. **harness 的 BAD 会被训练成噪音**：每次渲染都报 7 个空 Copy 按钮（embed/rerank 的列被 CSS 按列撤掉，对用户无害），**同一行、每次**——而真 BAD 长得一样。现在它从 markup 里读包含关系：按钮属于哪张 `<section>`、哪个 `<details>`，那层被隐藏就不算缺陷。零感知层的载荷现在报 `6/6 on screen · 17 off screen or empty by design`，而不是 10 个假缺陷。

**新检查 `tests/test_percept_api_doc.py` 从 16 项到 18 项**：参考必须**在** Connect 卡里、**不在**感知卡里（「搬回去就是一次被悄悄反转的决定」）、感知卡标题必须写出四条路由、以及 `col("api-ref", ...)` 必须存在。写这条检查时顺手抓到自己的一个 bug：`ABOUT_HTML.split(marker)[1]` 没有右界，于是**后面每张卡都算进这张卡**——「不在感知卡里」那条因此恒真。现在 `card()` 用自己的 `</section>` 收口。

本机：`test_percept_api_doc` 18 绿；`test_percept` 121 绿 + 1 条既有失败（本机无 sherpa 二进制）；`test_sidecars` 40 绿；`test_quant_ab` 11 绿；`test_weight_bytes` 19 绿；`render-about.mjs` 两种载荷 `render: ok`。
## About 页的 ASR/TTS 从「贴什么」升级成 **API 文档**：每个端点一份参数表、响应体和全部状态码，且由 front 自己的表生成（2026-12-07）

**症状**：那张卡回答的是「我贴哪一行」，不是「我能发什么、会回来什么」。一个从别的服务集成过来的调用方要的是后者——请求形状、每个参数在哪一层（form 还是 json）、是否必填、响应体长什么样、以及 400/401/404/413/415/429/500/502/503 各自**凭什么**出现。旧的 curl 块对这些一句话都没说。

**做法：生成，而不是手写。** `serve/lib/percept-usage.py` 新增 `api_blocks()`，两个端点各一份参考（`api-asr` / `api-tts`），**从 `serve/percept-api.py` 自己的表里读**：`MODELS` / `ALIASES` / `IGNORED` / `TTS_MAX_CHARS`。所以「front 不再读某个字段」和「页面还在文档里写它」不能同时存活。卡片里它排在 recipes 前面（按 URL 进来的读者先要参考），并且有自己的 `<details>`——2×40 行，贴命令的人不需要在命令前面看到参数表。

**新检查 `tests/test_percept_api_doc.py`（16 项，stdlib，无 GPU / 无浏览器 / 无机器）**，把三个集合钉成相等：

* **无幽灵参数**：文档里的每个名字都是 front 在该路由上真的读的字段——**包括 accepted-and-ignored 的那几个**（`language`/`prompt`/`speed`/`voice`），因为「静默失效」是唯一一种调用方从 200 里看不出来的失败；
* **无幽灵状态码**：文档里的每个码都被 raise 过，且被 raise 的一个不少；
* **无幽灵模型 id**：文档里的 id 正好是 front 对那个任务的表，别名要点名。

**它第一跑就抓出四个真缺陷**（全是生成器侧的）：

1. **`_wrap` 是个 no-op**——它只折 `indent != 0` 的行，而所有调用方都传了默认 0，于是参考以 **71-82 列**进了 68 列的窗格：一行在 flag 内部自己折行，正是宽度规则要防的事。
2. **413 和 502 没写**——front 在两个地方 raise 413（`--max-upload-mb` 512 的上传上限），`status_from_failure` 还会返回 502；文档里都没有。「没写进参考的上限，是调用方会**撞上**而不是**读到**的 413」。
3. **状态行的续行缩进等于前缀长度**，把 68 列的行做成 75 列，然后 `_wrap` 重排并把对齐一起带走——`  400  ` 后面的描述掉到第 2 列，读起来像下一条状态。现在 `_row` / `_line` 要求**续行缩进 == 前缀长度**，这是唯一能在重排后活下来的形状。
4. **长前缀把续行推到第 47 列**：合法、仍在 68 以内、但没法读。新增一条「续行不得深于 20 列」的检查，专防这一类而不是防宽度。

**顺带修好的两条既有检查**：`tests/test_percept.py` 的固定 id 清单（现在 `api-asr`/`api-tts` 在最前）和「只有 http- 块带 `{{}}` 标记」那条——规则改成「**恰好是 about.js 会用 `psub()` 填充的那些块**」，因为按前缀拼写命名的规则已经不再描述事实。

本机可跑：`test_percept_api_doc` 16 项全绿；`test_percept` 121 项绿、1 项失败（`tts reports an rt factor`，**本机没有 sherpa 二进制**，与本次改动无关，stash 前后同样失败）。
## 启动方式梳理：CPU sidecar 组现在**每条启动路径都会带**，判定收在 `serve/lib/after-up.sh` 一处（2026-12-07）

**症状**：手启的服务只有引擎和 Monitor 页，embed / rerank / 感知页一个都没起来。**根因不是 sidecar 坏了，是没人叫它**：`serve/sidecars.sh` 的头部写着「hand-started launch 会在自己的输出末尾打印同一行」，但**四个入口里没有一个打印任何东西**——全仓只有 `setup.py` 的 step e 会调它。于是 `serve/native.sh`（生产路径）、`serve/native-flashnext.sh`（它的 shim）、`serve/serve.sh`（docker 27B/Flash-Next）、`bench/relaunch.sh`（自称「唯一认可的重启方式」）四条路径都只到引擎为止，而 `stop.sh` 那半边从来是对的——**下去的次序有人管，上来的次序没人管**。

**为什么不能直接「在启动器末尾调一下」**：`serve/native.sh` 以 `exec vllm serve` 结尾，它启动的东西不可能排在引擎之后；`serve/cpu-sidecars.md` 的次序规则（上：引擎先、CPU 后；下：monitor、门、sidecar、引擎）因此必须由**观察者**实现，而不是由启动者实现。所以新增的钩子是一个**detached waiter**：它自己轮 `/health`，等到再交给 `serve/sidecars.sh`——「带什么上来」的权威仍然是 sidecars.sh，after-up 只负责判定「这次启动欠不欠」。

**四条路径的接线**（`tests/test_sidecars.py` 第 26-33 项钉住）：

| 入口 | 引擎 | 页面 | sidecar 组 | 怎么带 |
|---|---|---|---|---|
| `./setup.sh` / `setup.py` | 是 | 是 | **是** | 原有 step e，`--no-sidecars` 可拒 |
| `serve/native.sh`（+ `native-flashnext.sh` shim） | 是 | `WEBUI=same` 进程内，否则 `webui.sh` | **是** | `exec` 之前放一个 detached waiter |
| `serve/serve.sh`（`27b.sh` 是它的配方） | 是 | `WEBUI=1` | **是** | 同一钩子放在最后一行，容器已起 |
| `bench/relaunch.sh` | 是 | 按 `WEBUI` | **是**，前台 | 调用方等的是「完整实例」而不是「已加载实例」 |

**跳过要说出口，不要静默**：`SIDECARS=off` / `NOSIDECARS=1` 打印手启命令并 exit 0（启动不该继承一个没人要的组的失败）；`DRY=1` / `METAONLY=1` 什么都不起（预览占了端口，下一次真启动就撞——2026-11-04 那一课）；同一 label 的第二个 waiter 撞到锁而不是撞同一组 core range，锁是 `mkdir`（任何本仓跑着的文件系统上都原子、不需要守护进程清理），超过 `AFTER_UP_STALE`（900 s）的**陈旧锁被接管**而不是被尊重，因为硬复位中途死掉的机器没有别的出路。输出进 `$HOME/logs/sidecars-<label>.log`。

**功能验证（本机，无 GPU）**：detached 路径真跑通——`AFTER_UP_DELAY=0 SIDECARS_WAIT=4` 下 waiter 起、日志里出现它自己的等待理由（「sidecar 在 load 窗口里被拉起来要付 checkpoint 流的 swap I/O，页面那时也没东西可读」）、`REFUSED: the engine never answered /health in 4s; nothing was started.`、`-- sidecars.sh exited 1`、以及一行指向 STATUS 和日志的修复提示，**退出后锁被释放**。加上 8 项新的源码/行为检查，`tests/test_sidecars.py` 从 25 项到 33 项，全绿。

**反方向也接上了：测量前 sidecar 的状态现在是文件，不是记忆。** `bench/quant_ab.sh` 在取第一个数字之前先跑 `serve/sidecars.sh STATUS`，结果随回执一起存成 `sidecars-status.txt`，`index.json` 里带 `residents` / `processes` / `names` / `requested` 四个字段。计数走新的 `serve/lib/sidecar-count.awk`（读 STATUS 自己的 `N instance(s)` 行，取 `$(NF-1)` 那个位置——`printf` 的第四个参数是 `"1 instance(s)"`，所以数字在词**前面**，读 `$NF` 拿到的是字符串，读固定列号则在 cores 为 `-` 或端口缺失时崩掉），这样**回执和 STATUS 不可能对"什么叫起来了"给出两个答案**。一个数字没有见证"当时什么在共享机器"，就是在等着被人重新质疑——而组恰好就在引擎旁边花 core range 和 pinned RAM，`probe32.sh` 因此才把功率采样 gate 在 `gpu_busy_percent` 上而不是绕着波次采样。`SIDECARS=off` 也会写文件（「按请求没带组」是一条**条件**，不是缺口）；零 resident 时打一条 WARNING，说清「与同样方式取的另一臂可比，但与组在起来时记录的旧数字不可比」。检查再加 3 项（25 → 36 项），含 fixture 对 awk 的三项断言（residents 3、processes 4、名字表；0 行算 skip 不算 resident）与空输入 `0 0` + exit 0。

**`serve/cpu-sidecars.md` 现在也有那张表**：新增「Who brings the group up, and who did not」一节，把四条启动路径 × 是否带组 × 怎么带写进那份文档自己（它是 CPU 预算和次序规则的所在，而缺口恰恰是「谁在叫它」没人写）；L0 那行的 `Default at launch` 从「run by setup.py after /health」改成「from every launch path via serve/lib/after-up.sh after /health; SIDECARS=off declines」。检查再加 4 项（36 → 40 项）：那份文档必须**点名** after-up 和 sidecar-count 而不是复述策略，必须写出三种跳过与 waiter 日志的去处，必须写出「取数字之前先取 STATUS 的见证」——**文档和代码是一个主张的两个副本**，所以它由测试守着。

**上机窗口手册落盘：`notes/quant-ab-window.md`** —— 三条命令、每步代价、五种失败模式的读法、要带回来的四个数字、以及窗口关掉时停在哪。它是这套东西此前唯一还存在于对话里的部分。同时新写 `tests/test_quant_ab.py`（11 项，stdlib）：**手册点名的每个旋钮都必须真的存在**——`QUALITY/GSM8K/LONGWAVE/COMPARE/DRY/ARMS/BASE/MODEL_DIR` 对着 `bench/quant_ab.sh`、`--selftest/--arms/--model` 对着 preflight、`--dry/--compare/--conc` 对着 weight_bytes、`-W1` 对着 longwave，外加「`R9K_DENSE_MXFP4` 是 opt-in，所以三条启动器里谁都不许默认打开它」（回滚段落不是散文）。

**这套测试当场抓出三个真 bug 和一条假声明**：

1. **`quant_preflight.py` 根本没有 `--selftest`**——手册写着「5/5」，那是我当时手动对着 `/tmp/fakepack` 跑的五个检查，不是工具的能力。补上：合成 config + **稀疏 15 GiB 分片**（`truncate`，笔记本上零磁盘），跑同一套 `check()`，并断言流量算术复现手册引用的数字。selftest 自己设 `R9K_DENSE_MXFP4=1`——一个要 dense 臂却不在环境里要它的自测只能报 BAD 并 exit 4，那对真机是诚实的答案，对「测这个测试」是错的。
2. **`weight_bytes.py --dry` 的 `MODEL_DIR` 默认值是未展开的字面量 `$HOME/models/...`**，直接 `open()` 失败；而 `--dry` 恰好是最需要在**没有包**的地方跑的模式。现在展开 `expandvars/expanduser`，缺包时回落到 preflight 的合成 config 并**在 stdout 上声明**「下面这些是算术不是测量」。
3. **`--dry` 只打印裸字节数**（`3657072640.0`）和 `0.7799`，手册引用的却是 3.406 GiB / 78.0%——每个读者都得自己重做除法，而除法做法不同的人会得到不同的数字。现在并排打印 GiB 与百分比。
4. 顺带：`index.json` 此前**没有 `arms` 字段**（回执说不清预检被要求相信哪些臂），补上；以及 DRY 排练现在会把真实运行会写的那份回执打印出来再删掉——**只在测量成功时才被走到的回执格式，是没人见过它失败的格式**。'

测试总数：`test_quant_ab.py` 11 项、`test_sidecars.py` 40 项、`test_weight_bytes.py` 19 项，全部无 GPU、无 torch。


## G22 S5：graphs 臂**跑通了**，而它给出的答案是**不**——DFlash2 吃掉 21% KV 池、吞吐还低 4-6%，深度漂移又回来了（窗口 2026-12-05，停 02:57:33 → 生产应答 03:24 = **26.5 分钟**，两次启动）

**前两次 graphs 死因从轮子里读死了，不是猜的**：`vllm/compilation/wrapper.py` 在 wrapper 的 `__init__` 里就 `compiled_ptr: Any = self.forward`（那一刻**内部模型正在构造，插件钩子还不存在**），随后 `self._compiled_callable = torch.compile(compiled_ptr, fullgraph=True, ...)`，而它的 `__call__` 分发到这个（`VLLM_USE_BYTECODE_HOOK` 下之后直接走编译字节码）。所以**graphs 下任何 `forward` 级补丁——实例或类——都不在调用链上**；eager 永远发现不了，因为没有编译 wrapper 时 `self.forward` 就是分发点。可达钩子是 `type(inner).__call__`，所有调用方（含 `cudagraph_manager.run_pw_graph`）都经过它。层级捕获仍在编译图**内部**运行（dynamo 首次调用才 trace，那时 install 已完成），用原地 `copy_` 写预分配缓冲——这正是轮子自己从编译 forward 里取数据的写法（`_mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)`）。绿色启动的日志证据：`this model is compile-wrapped; hooking __call__ (forward is captured at construction by compilation/wrapper.py and would never be reached)`。

**生产形状启动（CTX=256k、graphs、`DFLASH=… DFLASH_N=7`、drafter 后端 TRITON_ATTN）**：`GPU KV cache size: 2,290,404 tokens … 8.74x`，对比生产 `2,899,840 / 11.08x`——**drafter 拿走 609,436 token 池，-21.0%**。目标 FULL graph → `Capturing model for DFlash2 speculator` → `Capturing dflash2 CUDA graphs (FULL)` → `Application startup complete`，`17*23 -> 391`。

**探针流量下的接受率（S3 那个数字就此退休）**：整个 probe32 负载下 `drafts 54,351 / draft tokens 380,457 / accepted 65,673` = **每验证步 1.21 个**；逐位置 **58.8/31.5/15.9/7.9/3.7/2.1/1.0%**。所以 S3 的 4.80 是「从 1 数到 60」那种流量买到的，不是均值。对照：MTP=1 是 0.812 accepted/draft，MTP=2 因位置 1 掉到 43.5% 而 0 增益。DFlash2 确实起草得更好——但 1.21 仍低于「5 层 drafter × 7 槽」在本机的回本点。

**生产形状吞吐变差**：`@16 x300 = 779.5 / 796.0 / 798.9`（单流 51.4-53.9）对 **MTP=0 生产基线 830-841**（单流 51.9-52.4）——**慢 4-6%**，而且这已是 graphs（drafter 成本最好摊薄的配置）。`@32 x300 = 768.8-798.8`，单流 ~36（MTP=0 的 @32 基线仍未测，所以 c16-vs-c32 的问题照旧）。

**漂移回来了**：`ple_history_gate 48 16 160` 控制组就动了 **12/48**，闸门自身报 INCONCLUSIVE——但 12/48 是 MTP=1 的 13/48 指纹，不是 MTP=0 的 4/48。短答案仍干净：`MODE=answers REPS=6` = `agreement 1.00、14/14 identical、moved-and-wrong 0`。和 G19（状态 dtype 本来就是 float32）、G11（残余抖动是 MoE top-k 近平手翻转）合起来，模式现在**自洽：本族任何 drafter 都会重开深度漂移，与 drafter 架构无关**。

**G22 的判决写在会被找到的地方：在这个 pin 上不是生产候选。** 接受率涨了（0.812 → 每步 1.21），但在 gfx1201 上 5 层 drafter × 7 槽的代价高于回报：KV 池 -21%、c16 吞吐 -4..6%、外加 12/48 深度漂移。**`MTP=0` 仍是默认**。G22 改变的是诊断：杠杆在引擎每步成本（G15——RDNA4 上的 MoE/QSA/AR/GDN），不在 drafter。能力不删：`DFLASH=<dir>` 一个开关，启动器会自动带对 drafter 后端，整条路径已启动并被测试钉住——G15 若改变步进经济学，这条臂一次启动就能重新定价。本窗口未做：`R9K_TARGET_LMHEAD=off` 接受率对照臂（判决已定，只会细化一个本就不成胜果的数字）、以及 MTP=0 的 @32 基线。

测试：`tests/test_dflash2_support.py` 新增 3 项——挂钩必须落在 `__call__`（ compile-wrapped 时）、轮子确实在构造期捕获 `self.forward` 并经 `_compiled_callable` 分发、以及缓冲原地 `copy_` 与轮子 `_mtp_hidden_buffer` 同一写法。全部 PASS。

## G22 S2-S4 **上了机器**：DFlash2 在本族跑通，**每验证步接受 4.80 个 token**（MTP=1 是 0.812），短答案闸门 14/14 不动；graphs 臂死在我们自己的记账写法上（窗口 2026-12-05，停 02:17:09 → 恢复应答 02:52:34 = **35.4 分钟**，四次启动）

**第一堵墙不是我们的代码**，是 KV 布局协商：`No KV cache layout satisfies every supported set: [['BLNHC','BLHNC'], ['LHBNC','LBHNC']]`——目标侧 QSA 声明 `BLNHC/BLHNC`（`qsa_cache.py:756`），drafter 选了 ROCM_ATTN 声明 `LHBNC/LBHNC`（`rocm_attn.py:237`），交集空即硬错。**解法是配置旋钮**：drafter 自己的 attention 后端——`--speculative-config` 里加 `"attention_backend": "TRITON_ATTN"`（TRITON_ATTN 不声明布局=任意可用，交集回到 QSA 那一对）。启动器已把它与 `DFLASH=` 一起带上。

**插件路径在真实引擎对象上证明可用**（S1 遗留的启动未知）：四个 rank 都打印 `DFlash aux capture installed on Qwen4ExpModel (40 layers, hc_count=4 hidden=2048)` 与 `layers set to [20, 24, 28, 32, 36]`；dummy 臂池 1,099,077 @32k、`Application startup complete`、drafter 在起草（78 draft tok/s）。另有一条不能糊弄的 warning：`no KV cache group could be identified as the draft model's`——标注只认 `non_causal_multi_token_decode` 或 MTP 尾层回退，DFlash2 两者都没有，于是 `kv_cache_coordinator.py:129`「保守地把**所有**组都标成 eagle 组」，last-block drop 会作用到我们的 QSA 与 GDN 组（前缀缓存代价，非正确性）。后续该自己标注 drafter 组。

**S3 真权重（eager, 32k）**：11.38 GiB/worker、33 s、池 1,107,558，答案正确（391、鞋厂周数 3）。`/metrics`：drafts 551、draft tokens 3,857（每步 7）、**accepted 2,647 → 每验证步 4.80 个**；逐位置接受 **97.1/95.1/86.0/79.9/61.5/36.7/24.1%**——不是 MTP=2 那种位置 1 掉到 43.5% 的悬崖。两个诚实的保留：探针是「从 1 数到 60」这种重复性文本，4.80 是乐观点；且这是 eager，**吞吐没涨**：@16x300 = 322.9/339.5/342.9，单流 ~23.3，与 MTP=1 eager 的 329-330（单流 21.4）持平——5 层 drafter × 7 槽 + 8 行验证把收益吃掉了。
**但启动标准站在我们这边**：drafter 臂上 `MODE=answers REPS=6` = `mean agreement 1.00, 14/14 identical, moved-and-wrong 0`（MTP=1 才是历史闸门 13/48 那个）。深度闸门（160 深）对 7-token drafter **仍未跑**——这仍是开放的正确性问题。

**S4 graphs @256k（生产形状）两次都死，原因都在我们这边**：`model_runner.py:2050 assert isinstance(model_output, tuple)`（发生在 `determine_available_memory → profile_run → _dummy_run`）。①捕获把 `forward` 包成**实例属性**：编译路径下轮子的 compile wrapper 在构造期绑定 forward，包装被绕过（eager 永远发现不了）→ 改为**类级**打补丁并用 `__r9k_aux__` 防重复包裹。②类级装上、层也 set 了，仍是同一断言：`PIECEWISE` 路径走 `cudagraph_manager.run_pw_graph`（编译后的 model），**dynamo 会丢掉以 Python dict 记账的返回链**。当晚就写了修法、**尚未启动**：`AuxCapture` 预留每捕获层一个 `[rows, hidden]` bf16 缓冲，层包装只做原地 `buf[:T].copy_(mean)`，`finish()` 返回 `(out, [buf[i][:T]…])`——编译区里无 Python 状态、无分配，步宽超出预留就报错而不是偷偷再分配；缓冲代价 5×rows×2048×2 B（约几十 MB/rank）。`tests/test_aux_capture.py` 按新 API 重写并全 PASS；`test_dflash2_support.py` 新增「必须在**类级**安装」的钉——因为一旦有人改回实例属性，故障形态就是「eager 过、graphs 死」。

窗口未做完：graphs 臂端到端（带缓冲捕获）、7-token drafter 的深度漂移闸门、`R9K_TARGET_LMHEAD=off` 的接受率对照臂（见 S1c：目标 argmax 走 mxfp4 shadow 头而 drafter 用原生头打分）、以及标注 drafter KV 组让 last-block drop 别作用到 QSA/GDN。**生产已回到已知形状**：池 `2,899,840`，验证回答 `window closed`、`stop`。

## G22 S1c：DFlash2 drafter **已落盘并逐张量对照过**（仍然没停机）——下一堵墙不在 drafter 权重上

`tools/hf-lfs-fetch.sh`（把 Qwen4 那个抓取脚本一般化并**进仓库**；这台机器上装成 `~/hf-lfs-fetch.sh`：Hub API 走 LAN 代理、字节走 `us.aws.cdn.hf.co` 直连、sha256 对齐 tree API 的 LFS oid，并写 `.r9700-fetch.json` 溯源 sidecar）拉到 `~/models/Qwen4-35B-A3B-Dflash2`：4 个文件 753.7 MiB，`model.safetensors` 的 sha256 `50dd263e…dc9d` **与 Hub LFS oid 完全一致**。顺手修掉抓取器一个 bug：非 LFS 小文件返回 `307 -> /api/resolve-cache/...`（**相对** Location、同一主机），按 LFS 那套重定向逻辑处理就成了垃圾——现在相对重定向会重建 URL 并**经代理**取（这台机器直连 huggingface.co:443 不通）。

**checkpoint 与轮子里的 DFlash2 是同一代**（81 个张量，**395,158,784 参数，全 BF16**，键名顶层 `layers.N.…`）——这是 S1 之后最大的未知：

| 包里张量 | 消费它的轮子模块 |
| --- | --- |
| `fc.weight [2048, 10240]` | `DFlashQwen3Model.fc`，而 `_get_dflash_fc_input_size` 的 10240 = 5×2048 来自**同一个** `get_eagle3_aux_layers_from_config`——所以 **drafter 的 `fc` 宽度与我们的捕获层 (20,24,28,32,36) 不可能漂移** |
| `candidate_selector.{predecessor,successor}_codebook [248320,256]`、`.hidden_projection.weight [256,2048]` | `CandidateSelector`（`selector_rank 256`、`selector_top_k 16`）——一个词表上的 top-k 边打分器，这就是 DFlash2 不是「小 transformer」的原因 |
| `layers.N.attention_conv.base_kernel [2,2,2048]`、`.kernel_projection.weight [512,2048]`（`mlp_conv` 同对） | `DFlashGroupedConv`（`conv_kernel_size 2`、`conv_group_size 16`） |
| **没有** `embed_tokens`、没有 `lm_head`（`has_embed_tokens: false`） | `dflash/utils.py` 的 `maybe_share_target_embed` + `get_target_lm_head` 共享目标的——所以这个包**只对这一个目标正确** |

TP4 + 真实目录的 config 探针：通过。`aux layers this boot will demand: (20, 24, 28, 32, 36)`、`drafter fc in_features: 10240`。**下一堵墙不是 drafter 权重**，而是本族 spec-decode 的状态路径（PLE/GDN；上游 Qwen4Exp RecoverSSM `#58863` 仍 open）以及启动本身。

**顺带发现一件会改变 S3 读法的事**：启动器默认 `R9K_TARGET_LMHEAD=mxfp4`，即目标自身 logits 走我们的 **mxfp4 shadow 头**，而 drafter 共享的是**原生** `lm_head`（`get_target_lm_head` 取 `language_model.lm_head`，shadow 不动它）。于是验证会比较「bf16 头打出的提议」与「mxfp4 头取的 argmax」——不是错误，但它正好落在接受率的比较点上，所以 **S3 要跑一个 `R9K_TARGET_LMHEAD=off` 臂**，再谈接受率低是不是 drafter 的问题。

测试：`tests/test_dflash2_support.py` 新增 5 项（sidecar sha 对 LFS oid、`fc [2048,10240]`、candidate_selector/grouped-conv 部件齐全、无 embed/lm_head、395,158,784 全 bf16），共 29 项全 PASS。

## G22 的 S1b：**补丁写完了**（不需要停机）——allowlist 拆掉、AMD 侧 aux 捕获写出来，CPU 探针现在**越过 config 层**

接上一条的判定（三块拼图），当天把两块代码写完并测了。生产没动，没有窗口。

**新代码**：
- `r9700_vllm/utils/auxcapture.py`——故意**不依赖 vLLM**，因为这个特性的风险不在 monkeypatch，而在「喂给 drafter 的是哪块张量、按什么顺序交回去」。`hc_stream_mean` 与上游表达式逐字一致；`AuxCapture` **保留 drafter 包自己的拼接顺序**（它的 `fc` 是按自己顺序训练的 `fc(cat(aux))`，不是引擎层序），拒绝越界/重复 id，并在某步捕获数量与请求不符时**抛错**——这就是「轮子把层循环挪了」的漂移探测器。
- `r9700_vllm/spec/dflash_target.py`——**AMD 侧**捕获（上游 #66787 只有 nvidia 那份）。包每层 `forward`，取**入参** `hidden_states` 的流均值（它就是 L−1 的输出，pre-mix、pre-PLE），因此轮子的 3 元组层契约和模型循环**一行都不动**；把内部 model 的 forward 包成 runner 断言的 `(hidden_states, [aux...])`；**PP>1 直接拒绝**，不假装带 relay。
- `r9700_vllm/spec/dflash_allowlist.py`——为本族 admit `method=dflash`（`dspark` 仍拒绝：它的自适应验证与 GDN 后端不兼容）。只有在 **AST 证明**那句拒绝是 `verify_and_update_config` 的最后一条语句时才吞掉；若将来 pin 在其后追加校验，补丁**改为重抛**而不是跳过校验。对我们这个轮子的真实源码做了该判定并钉成测试。
- 两个 R9k arch 类都覆盖 `set_aux_hidden_state_layers`（绕开 `EagleModelMixin` 断言）与 `get_eagle3_default_aux_hidden_state_layers`（**抛错**：drafter 吃猜出来的默认层是静默半接受率 bug，所以包必须自带 `dflash_config.target_layer_ids`）。
- `serve/native.sh`：新增 `DFLASH=<dir>`（`DFLASH_N` 默认 7 = 包 block 8 减一），`DFLASH`+`MTP` 同时请求拒绝、目录无 `config.json` 在拿卡**之前**拒绝、graphs 开着时给出警告。

**实测（CPU，插件已加载，dummy/TP1/eager）**：过去死在 allowlist 的 config 探针现在**通过**——`Resolved architecture: DFlash2DraftModel`、draft max-model-len 1048576→8192、日志 `r9700: Qwen4Exp spec-method allowlist admits method=dflash`，并且调度器自己警告 `max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings`（这条警告本身就是杠杆：chunked-prefill 批量 2048 配每序列 8 个 draft 槽很紧，而且它自己说了）。

**仍未验证（只有启动能说）**：`install()` 在真实 arch 类上是否跑到；本族的 PLE/GDN 状态路径能否扛住 7-token draft 块（上游 Qwen4Exp RecoverSSM `#58863` 仍 open）；drafter 754 MiB 在 TP4 下是否干净加载；池/graph 池代价；以及唯一要紧的数字——**每验证步接受 token 数**与漂移闸门。S2 现在是一个开关：`CTX=256k MTP=0 EAGER=1 DFLASH=$HOME/models/Qwen4-35B-A3B-Dflash2 EXTRA='--load-format dummy' bash serve/native.sh`（需要 HF 下载 754 MiB，两件事都等用户点头）。

**测试**：新增 `tests/test_dflash2_support` 之外另加 `tests/test_aux_capture.py`（均值表达式、拼接顺序、layer 0 语义、每条失败路径、AST fail-closed 规则含对真实轮子源码的判定），`test_dflash2_support.py` 再加 6 项盯我们自己这一半。全部 PASS；`test_qwen4moe_shim` 另钉 `DFLASH` 臂的启动形状（默认行仍不带任何 drafter）。

## G22 的 S1 做完了（纯 CPU，**没有消耗停机**）：DFlash2 的墙比我们以为的低——插件能承载，缺的只有三块

读完 `#66787` 的**真实 hunk** 并对着安装轮子探针，结论从「要写一堆模型侧代码」变成「三块拼图」。（notes 里 G22 节的「S1 done」。）

**上游的捕获本身很小**：解码层里 ~50 行（`_hc_stream_mean` = `hidden_states.unflatten(-1, (hc_count, hidden_size)).mean(dim=-2)`，在**层入口**取，所以它就是「上一层在原生宽度上的输出」，且**早于**本层的 PLE 加法），模型里 ~40 行——而那 40 行大部分是 **PP=1 时我们不需要的 PP 管道**（slot keys、`pack_local_aux_hidden_states`、`supports_aux_hidden_states_over_pp`、`spec_decode_needs_target_embed`）。

**这个轮子已经有**（全部实测，不是推断，已进测试）：

| 部件 | `0.32.0+rocm723` 的状态 |
| --- | --- |
| runner 为我们的 method 打开 aux | `v1/worker/gpu/model_runner.py:299-307`：`("eagle3","dflash","dspark","extract_hidden_states")` → `use_aux_hidden_state_outputs = True` |
| aux 层来自 drafter 包 | `get_eagle3_aux_layers_from_config` 读 `dflash_config.target_layer_ids` 并 **+1**（capture-after 语义）。用真实包探针：`[19,23,27,31,35]` → **`(20,24,28,32,36)`** |
| speculator 消费它们 | `dflash/speculator.py:383-385`：`combine_hidden_states(torch.cat(aux_hidden_states, dim=-1))`，与包里 `5 x 2048 -> 2048` 的 `fc` 对齐 |
| 目标声明了接口 | `amd.model.Qwen4ExpForConditionalGeneration.supports_eagle3` **已经是 `True`**（MRO） |
| drafter 侧怪癖 | **早就是我们的**：`r9700_vllm/models/dflash.py`（230 行，`ARCHS` 里覆盖 `DFlashDraftModel`/`DFlash2DraftModel`；fp8 drafter 的 fused context-KV 反量化、`R9K_DRAFT_W4`） |

**缺的就三块**：(1) allowlist（`model_executor/models/config.py:951`）2 行，与我们 `mtp_allowlist` 同形；(2) `amd/model.py` 解码层在捕获层吐 HC 流均值——**不需要上游那套 4 元组改签名**：HC 均值可以从层的**入参** `hidden_states` 算（它就是 L−1 的输出，pre-mix、pre-PLE），包装器保持现有 3 元组返回，模型循环不动；(3) 内部 model 收集 aux 列表并返回 `(hidden_states, aux)`，且层集合可设置——**不需要继承 `EagleModelMixin`**：`isinstance(holder, EagleModelMixin)` 断言在协议的**默认** `set_aux_hidden_state_layers` 里，而我们本来就注册自己的 arch 类（`R9kQwen4ExpForConditionalGeneration`，`r9700_vllm/models/qwen4_exp.py:349`），在子类里覆盖该方法就干净绕开。实测 `amd.model.Qwen4ExpModel.__bases__ == (Module, TorchCompileWithNoGuardsWrapper)`：今天没有 mixin，所以**只补 allowlist 会在断言上死**——这就是 S2 dummy 启动预期看到的第一个新错。

判定：**插件可承载**，约 120-180 行 + 测试，用的都是仓库里已有机制（`_qsa.install(self)` 这类实例安装器、PLE embedding 那类类替换）。

**两个陷阱记在墙上**：
- **捕获源是 drafter 专属的。** `#66787` 说 DFlash2 训练时吃的是 **HC 流均值**；PixelML 的 serving README 对它们的 DeepSpec DFlash 说反话——「learned HC contraction 绝不能被 raw HC-stream mean 取代」。混用会让接受率**静默**减半，正是 `#66787` 记录的旧 PP relay 失败模式（2.59/2.75 vs 1.92/2.04 accepted tokens）。
- **aux 不免费**：每 token 每步多 5×2048×2 B = 20 KiB 输出（8,192-token batch 下 ~168 MB 瞬时），再加上 drafter 的 5,120 B/token KV 与 754 MiB bf16 权重，而且改变 CUDA graph 捕获内容。S2 必须重测 KV 池与 graph 池，别假设现在的 `2,899,840` token 还在。

测试：`tests/test_dflash2_support.py` 新增 6 项（runner 开 aux、speculator 消费 aux、断言在默认方法里、amd 模型仍无捕获、+1 换算存在、**实测捕获层 = (20,24,28,32,36)**），全绿。S2 需要 drafter 权重（HF 754 MiB）和一个启动窗口——两件事都等用户点头再做。

## 凌晨的 GitHub 扫描：三件事改计划——#71659 **已合并**、NVFP4 QSA **写入 kernel 已合并（纯 Triton）**、以及 AMD 侧带 RDNA4 kernel 的 **Octave 3-4 bit KV**（2026-12-05）

**1. `vllm#71659 [Model] Add Qwen4 MoE` MERGED（2026-12-04T17:23Z，+5,437/−836，95 文件）。** 原生 `qwen4_moe` 进 main，顺手把我们手工做的东西也带上了：`vllm/renderers/qwen4.py`(+169)、`vllm/parser/qwen4.py`、`reasoning/qwen4_engine_reasoning_parser.py`、`tool_parsers/qwen4_engine_tool_parser.py`、Rust tiktoken、`tests/models/qwen4_exp/test_qsa_amd.py`(+171)、`amd/ops/qsa.py`(+176/−12)。后续 `#71879`（原生 Python tokenizer、不用 `trust_remote_code`）在排队。**我们的 shim（arch 名缺口）和 G8 的 `--chat-template` 变通从今天起有了退役日期**——但**没有任何 release 包含它**（最新 release 仍是 0.34.0，2026-11-16），所以 pin 决定不变，但**理由变了**：不是「PR 未合并」而是「release 还没带」。已在 `notes/upstream-0.34-audit.md` 追加 Addendum：0.35 一发布就重新问一遍，那时 shim 与模板变通是**可删除**而不是必须维护，唯一成本仍是 ROCm-10 平台迁移。

**2. NVFP4 QSA 的写入 kernel 已经被合并：`vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py`（+561，来自 #71659）。** `qsa_store_nvfp4_cache`：「Write post-RoPE K or V as packed E2M1 plus one E4M3 scale per 16 values」，而且是**纯 Triton**：`scale = clamp(amax/6, 2^-9, 448)` 编成 e4m3；非有限块写 scale byte `0x7F` + 全零 code；页维度 `head_dim//2 + head_dim//16`。对照结果：**我们 P1 契约逐位正确**（把上游那种交替中点比较写法当参考，4,011 个采样 + 精确 tie 点全等，已进 `tests/test_nvfp4_kv.py`），两处差异按上游补齐（上限 448，NaN→`0x7F`）：`r9700_vllm/utils/nvfp4.py` 现在有 `E4M3_MAX`，并在 docstring 里把 scale 规则从「我们的选择」改成「上游合并实现所定」。G18 的形状因此变了：**P3 不再是设计题，是移植题**；P4 仍是我们自己的——上游的读取端是 FlashInfer PrimTS（NVIDIA-only）。

**3. 上游 main 的 AMD QSA 原生支持 fp8，并带一个 3-4 bit KV、**有 RDNA4 原生 HIP kernel**：Octave。** main 的 `amd/qsa.py`：`_QSA_CACHE_DTYPES = (auto, bfloat16, fp8, fp8_e4m3, octave_k3v4, octave_k3v3, octave_k3v3_compact)`；`docs/design/rocm_octave.md`：3-4 bit/值，RDNA3/CDNA3/RDNA4 原生 kernel（RDNA4 用 WMMA，`rocm_octave_rdna4_attn.py`），每 (token, KV head) 槽字节 **196 B @3.06 b/值、216 B @3.38、248 B @3.88**；decode、**MTP verify**、短续块都走 packed cache 的 split-KV kernel，并且与 QSA 组合（QSA 的 `customize_spec` 委派给 Octave 后端）。**这正面撞上 G18 的路线**：我们的 NVFP4 页是 144 B/侧 = **288 B 每 K+V token/head @4.5 b/值**——位更多，但比 Octave 的 248/216/196 B **更大**，而且 Octave 的 kernel 已存在、我们的还要自己写。它不在我们 pin 里（pin 只有 `turboquant_*`，且我们的 QSA 后端拒绝）。已把选择写进 open items：写 `r9k_qsa_attn_f4` 之前，比「移植已合并的 Triton writer + 自写 4.5-bit reader」vs「为一个更密、kernel 已有的格式追 release」。

**4. G22（DFlash2）多两个见证，其中一个就在我们这张卡上。** `harsha-gouru/qwen4-vk`（2026-12-04 建）：**单张 R9700 32 GB** 的独立 C++17 + Vulkan 1.3 引擎，41 个 GLSL compute shader 用 RDNA4 Wave64 subgroup 与 `VK_KHR_cooperative_matrix` WMMA，把官方 FP8 safetensors 打成 GPU 原生 NVFP4/FP8 权重，Layer-1 Engram n-gram 表 mmap 在 CPU（0 GiB VRAM），并同时接 **`RadixArk/Qwen4-35B-A3B-Dflash2`（就是我们探针的那个包）** 和官方 1 层 MTP 做无损投机，带 RAM/SSD 两级 KV。`mxfp0/Qwen4-35B-A3B-NVFP4-RTX-5090` 在 SGLang 上跑同一 drafter。上游 aux 捕获 `#66787` 仍未合并（现 +435/−10）**且仍只有 nvidia 路径**。

**5. 同一天活跃的 ROCm/RDNA4 工作，几条落在我们热路径上：** `#61848 [ROCm][Distributed] Enable custom all-reduce on RDNA4 over PCIe peer-to-peer`(+386/−23) —— 我们现在是 `disable_custom_all_reduce=True` + 自带 `r9k_ar`/`r9k_ar4`；`#71992 [Perf][ROCm][Qwen4Exp][3/N] No Triton JIT during serving for GDN state gather/scatter`；`#64325 [ROCm][Perf] Defer GDN spec decode state stores in the Triton MTP kernel`(+403) —— 就在我们 G11 漂移那台机器下面；`#66130` FlyDSL MXFP4（open，+2,756）；`#69191 FlyDSL FP8 extend kernel`(+1,458)；`#52869` gfx12 AITER MoE dispatch；以及 **#71689 MERGED：`[ROCm][CI] Add GPQA eval entries for gfx1151 and gfx1201 (R9700/Navi48)`** —— 上游 CI 从此点名我们这张卡。另有 `#71999 [Bugfix][Qwen4Exp] Pass quant_config to the MTP lm_head`：我们 pin 的 `amd/mtp.py:409` 确实没传 `quant_config`，但插件早就换了自己的头（日志：`r9700: MTP draft LM head -> mxfp4 shadow (62080 x 2048 per rank)`），所以受影响方式不同——重开 MTP/G22 前先读它，别把池损失算到 MTP 头上。

**6. 今天新建的 R9700 专用项目（只当见证，不采用）：** `harsha-gouru/qwen4-vk`、`anpao47/qwen4-35b-a3b-r9700-opt`（llama.cpp Vulkan RDNA4 kernel fusion + 「4-gate certification」晋升门，`-ctk q8_0 -ctv q8_0` KV、`--spec-type draft-mtp`、Engram Q8_0 在 CPU RAM）、`muhammadn/amdgpu-rs`（给 R9700 写 Rust amdgpu 驱动）、`NeuralNotwerk/vllm_r9700_mod`。仍活跃：`kr4ckhe4d/local-llm-benchmarks`(★19)、`drwolfen/deepseek-v4.1-flash-r9700-affinity`(★7)。其中两个都把 Engram/n-gram 表放主机内存——正是我们 `plebudget` 预检要盯住的那笔账。

代码侧只有一处（可无 GPU 验）：`r9700_vllm/utils/nvfp4.py` 补齐上游的 448 上限与 NaN→`0x7F`，`tests/test_nvfp4_kv.py` 新增 3 项（含与上游 e2m1 舍入的逐位等价性）。测试全绿。

## 看了 `Maxrio9/Qwen4-Basalt-NVFP4`：引擎不能用（Blackwell-only），但它把**真正能动的速度杆**指出来了——不是 MTP 加深，而是 **DFlash2 drafter**，而且**我们 pin 里已经有加载器**，只有一行白名单拒绝（gate G22，2026-12-04，全程 CPU、零 GPU、零权重下载）

`Maxrio9/Qwen4-Basalt-NVFP4` 是引擎 **Basalt**（`jesdga95/basalt`，2,768 star、MIT、C++/CUDA）的 **recipes + receipts 仓库**：2,641 文件里 2,592 个是收据。Basalt **只支持 NVIDIA Blackwell `sm_120`/`sm_121` + CUDA 13**，明确写了 Ampere/Ada/Hopper 不支持 —— 所以我们这台 4×R9700 用不上，它是见证人和方法学来源，不是引擎候选。（Qwen4 支持当天刚进 Basalt 上游：PR `#1263`，32 commit，+16,284/−396。）

**它的并发曲线给了 c16 平台一个我们没有的透镜。** `gate_pass.json` 里有 c1/c4/c8/c32/c64：RTX PRO 6000 96 GB 是 c1 e2e 329.32 / decode 493.03；c8 e2e 551.71 / **decode 1,215.40**；c32 e2e 624.63 / decode 1,707.09；c64 **e2e 678.53 / decode 2,114.45**，37,306 MiB，0 OOM。两件事：(1) 他们**分开报 e2e 和 decode**，我们 `probe32` 报的是 e2e，c8 时 decode 表是 e2e 的 2.2 倍，所以「我们 c16 聚合 ~840 vs 他们 c64 e2e 679」这类比较必须先说清是哪个口径；(2) 他们 e2e 从 c8 到 c64 只涨 **1.23x**，而 decode 涨 **1.74x** —— 即使步成本低得多的引擎也在 prefill/step 侧饱和。这是「c16 平台是步成本（G15）而不只是批上限」的第二个独立见证。

**他们用 `--kv int8`，不是 4-bit KV** ——哪怕卡有原生 FP4 tensor core、包是 NVFP4 权重。也就是说「checkpoint 为 NVFP4 KV 做过 QAT」（G17）不等于已知最快的服务栈在用 NVFP4 KV。这不推翻 G18（int8 和 fp8 都是 8 bit，可能只是他们 kernel 只支持 int8），但「4-bit KV 显然是赢」这句话目前没有任何人在这个 checkpoint 上演示过；我们测到的 +49.1% 是**分配**增益，不是速度。

**顺带两个包的事实**：`RadixArk/Qwen4-35B-A3B-NVFP4`（35 文件，`architectures: ["Qwen4MoeForConditionalGeneration"]`，有 `hf_quant_config.json`）—— 证实了我们 shim 的 `qwen4_moe -> qwen4_exp` 映射就是未来包的形状，而且 **gate G6（`hf_quant_config.json`）第一次有了真实靶子**。不要和我们的 `Qwen/Qwen4-35B-A3B-FP8` 混：那是 NVFP4 **权重**，gfx1201 上没有 NVFP4 线性快路（`vllm#66130` 加的是 FlyDSL **MXFP4**，仍未合并，MXFP4 ≠ NVFP4），下它花 ~30 GB 换不到任何东西。

**方法学可直接抄**（他们的发布门槛）：出厂频率 + 全程 NVML；**`temperature=0` 贪心 token-ID 位一致，且同时在 c=1 和 c=4/c=8 并发下**对钉住的控制构建与自己的 `--spec 0` 基线都 100% 一致；冷启动匹配 A/B/A（或 A/B/B/A）括号，候选必须赢过两侧对照；收据与 SHA 进仓库、私有校准数据不出。这正是我们 2026-10-04 那次 Radiance 过载测出 18/900、21/960 错答时**他们没测过**的那道门。另外他们有我们 G18 P5 该抄的量化质量梯子：按 prompt 类别（code/prose/structured 及 8k）记 `ppl`、`kl_mean/kl_p95/kl_max`、`top1_agree`、`ppl_ratio_vs_reference`、`greedy_prefix_match`（其 int8 KV 臂：`kl_mean 0.026`、`ppl_ratio 0.985`、`top1_agree 0.934-0.961`）。还有个坑映射到我们身上：他们引擎的 `--answer-room auto` 会在 200 token 截断思考并强制每请求重新 prefill 8,392 token，把 TTFT/decode 全弄脏 —— 我们的对应物就是 `reasoning_effort`（G13）必须钉死。

## G22 打开：DFlash2 才是这个家族的 drafter 路线，我们 pin 里已经有它

因为 G21 刚量到 **MTP 加深是死的**（深度 2 相对深度 1 是 0%），而世界上那些 Qwen4 大投机数字用的都不是加深 MTP：

* `RadixArk/Qwen4-35B-A3B-Dflash2`（HF，2026-12-03 建）：**为这个 target 训练的 drafter**。395,158,784 参数、单个 bf16 safetensors（~754 MiB）、5 层因果 GQA（16 q / 2 kv，head_dim 128）、sliding 2048、`block_size 8`（锚点 + 7 提案）、selector rank 256 / top-k 16、aux 目标层 **`[19, 23, 27, 31, 35]`**、drafter KV **5,120 B/token**、max positions 1,048,576。
* **我们的 wheel 已含全套**：`model_executor/models/registry.py:636` `"DFlash2DraftModel": ("qwen3_dflash2", "DFlash2Qwen3ForCausalLM")`、`model_executor/models/qwen3_dflash2.py`、`v1/worker/gpu/spec_decode/dflash2/speculator.py`（Triton，不是 CUDA-only），按 drafter 架构在 `spec_decode/__init__.py` 分派。生产日志本来就是 **`Using V2 Model Runner`**，我们的 `R9kQwen4ExpMTP` 已经走的就是这套 speculator 框架（`Capturing model for speculator...`）—— 不是另一条引擎路径，就是我们正在走的那条。
* CPU 侧配置探针（`EngineArgs(...).create_engine_config()`）把目标、drafter 都解析成功了，然后死在 `model_executor/models/config.py:951`：`NotImplementedError: Qwen4Exp speculative decoding supports only its native MTP checkpoint and linear n-gram proposers`。

上游已有完整的 blocker 地图与补丁：`vllm#56088` 列五个 blocker，`PixelML/deepspec-qwen38-flash-next`（MIT）公开三个 diff + 8 KB adapter overlay。对着**我们的 pin** 逐条判定：blocker 1（V1 runner 无 PLE 输入）**moot**，我们跑 V2；blocker 2（`get_mtp_target_hidden_states()` 返回 None 未防护）在我们 wheel 里**这个访问器根本不存在**（只有 `deepseek_v4*`），不是我们的 blocker；blocker 3（`sample_from_anchor` 抛错）存在但 DFlash2 包不含该 key，不触发；**blocker 4 就是撞到的墙**（修 PR `vllm#56295` needs-rebase、`vllm#66787`）；blocker 5（adaptive verification 与 GDN 后端结构不兼容）只有 `dspark` 的 `enable_adaptive_verification` 会走到，不用自适应验证就不绑。

不是 bug 而是缺特性：目标必须交出**训练时那套 HyperConnection 边界的 aux hidden states**。`vllm#66787` 就是它，而且它的措辞正是陷阱：旧捕获「captured states that do not match the HC-mean inputs used to train the DFlash2 drafter」——**捕错了不会崩，只会把接受率静默砍半**。它的独立验证数字才是开这个门的理由：官方 FP8 包、DFlash2 K=4、4×H200 TEP4，**平均接受 2.59 / 2.69 / 2.74 / 2.75（C1/C4/C16/C64）**，三次重复一致到 ±0.03；错误捕获下只有 1.92 / 2.01 / 2.04 / 2.04。对照我们 G21：MTP=1 是 **0.812 accepted/draft**（深度 2 塌掉）。`PixelML` 还量到 `num_speculative_tokens=5` 最快、`7` 接受长度最高但更慢 —— 和我们 G21 同一课（更深不更好），但用的是一个真的好的 drafter。

**体量与新发现的坑**：`#66787` 改动是 `vllm/models/qwen4_exp/**nvidia**/model.py` **+109/−8** + `config.py` +4/−2 + 309 行测试 —— 也就是说**上游只给 NVIDIA 路径写了捕获，我们用的是 `amd/model.py`，AMD 侧没人写**。PixelML 的 overlay 也是 6 文件 12 hunk、基于 9 月的旧布局（`vllm/v1/spec_decode/dflash.py`），我们 pin 已重命名为 `v1/worker/gpu/spec_decode/dflash/speculator.py`，不是逐行能套。再加上 spec decode 在我们的 GDN/PLE 栈上正是 G11 漂移的那台机器：我们 pin 有 `--use-replayssm`，但 RecoverSSM ops 只有 `kimi_k3`，Qwen4Exp 的是未合并的 `vllm#58863`。所以任何 drafter 臂都必须重跑漂移门（`ple_history_gate`、深度 `MODE=answers`），不能只看吞吐。

新增 `tests/test_dflash2_support.py`（纯 CPU，12 项全绿）：钉住「pin 里有 DFlash2」「allowlist 仍拒绝」「RecoverSSM 只有 kimi_k3」「我们自己已经 patch 过 `SpecDecodeBaseProposer.__init__`（`mtp_allowlist`）」，并在上游合并 #56295/#66787 时故意失败报警。下一步 S1（读 diff 对着本 wheel 判断插件能否承载）**不需要停机窗口**。

## G19 关门：`MAMBA_SSM=float32` 量了三次开机，结论是**我们自己记错了一件事**——这个家族的 GDN 递归状态**早就是 float32**（2026-12-04，停 16:01:40 -> 恢复回答 16:31:05 = 29.4 分钟，三次开机）

计划原本是：f32 状态若压住 G11 残留，就把 MTP=1（实测 +48% 聚合、+52% 单流）重新打开。两个 Radiance fork 都把
`state-cache-dtype: f32` 写进无损配方，我们据此认为「他们有、我们没有」。开机日志先给了异常信号：**池字节完全不变**
（`GPU KV cache size: 2,902,889`，`Padding mamba page size by 0.76%` 也与基线一字不差）。

不碰卡，在 CPU 上直接问 wheel 就结束了：

    Qwen4ExpForConditionalGeneration.get_mamba_state_dtype_from_config(vllm_config)
      mamba_ssm_cache_dtype="auto"     -> ['torch.bfloat16', 'torch.float32']
      mamba_ssm_cache_dtype="float32"  -> ['torch.bfloat16', 'torch.float32']

**conv 状态 bf16、递归状态 f32，默认就是 f32**；`CacheConfig` 把 `auto` 自己解析成 float32。我们此前的 bf16 记录来自读通用
calculator（`mamba_utils.py:104-110`，0.34 audit 那节），而这条路不是本家族走的路。另外我们的 GDN kernel 本来就两种都吃
（`r9700_vllm/models/gdn.py:110,146`：`state.dtype in (torch.float32, torch.bfloat16)`）。

既然开了机，数字就记下来，它们把假设关掉而不是推迟：

| 门 | MTP=0 默认 | MTP=0 +f32 | MTP=1 默认 | MTP=1 +f32 |
|---|--:|--:|--:|--:|
| 历史门（48 探针，深度 160） | 4/48 | **3/48** | 13/48 | **12/48** |
| 效果门 `MODE=answers` REPS=6 | 14/14，m-w 0 | 同 | 同 | 同 |
| scalpel（深度 64 / 192 流不同数） | 0/16, 2/16 | 0/16, 2/16 | — | — |
| @16 聚合 | 835-841 | 834-846 | 1,238-1,262 | —（池 2,425,332 vs 2,428,333） |
| 功耗（忙时中位） | 178 W | 181 W | 201 W | — |

**收获是少了一个开放问题，而不是一项增益**：Radiance 的 f32 状态是**平价**，不是优势；MTP 的「启用钥匙」假设死了——drafter 在深度
160 的 12-13/48 漂移与状态 dtype 无关，因为那些会漂移的运行本来就在 f32。主要嫌疑仍是 `ROUTED=1` 看到的 MoE top-k 近平手翻转，
通往机制的路仍是 G15。

顺带两条工程修正：(1) `gdn.py` 的 dtype 日志一开始加在了 `onepage_state_dtype_from_config`，但 qwen4_exp 走的是
`get_mamba_specs_from_config` —— 生产日志里那句是 "one-page GDN state not applied at the model level"，所以那条日志永远不会出现；
现在改成在分支之前无条件打印（下一次开机起可验证）。(2) `logger.info_once` 用参数做去重键，**传 list 会 `TypeError: unhashable
type: 'list'`** —— 这类 once 日志的参数必须是可哈希标量/字符串。窗口 29.4 分钟，三次开机，生产已恢复（`prod-35b-256k-mtp0-g.log`，
池 2,899,840，实测回答 `f32 was already on`）。

## 第四个同 GPU 见证：`WANAB3/r9700x2-extreme`（Radiance 2.4.0，Flash-Next 家族，2×R9700）——**它没有并发数据**；而并发数据我们自己 2026-10-04 就有，而且那才是「换引擎」真正的门

核实过：建 2026-12-02、推 2026-12-04、4 star、Apache-2.0、Radiance 2.4.0 的 fork（分支 `mod/r9700-extreme`）、2,374 文件。目标与
machddev 那个不同：**「优化 Qwen3.8-Flash-Next IQR-V4（113.32 GiB）在 2×R9700 TP=2 上的单流投机解码吞吐」** —— 也就是我们
上一个生产家族，因此可与我们的 Flash-Next 收据直接对照。

**「有没有并发数据」：没有。** 所有测量都在 **`max-num-seqs=2`**（一处 =1），文档明说目标是单流；没有 c4/c8/c16/c32 扫描，没有过载
正确性测试。文中「4-stream `hc==4`」是一个 all-reduce kernel 内部的 wave 并行度，不是服务并发。它诚实给出的东西：贪心 256 tok
平均 286.37 -> **355.91 tok/s（比 pre-mod +27%、比 stock Radiance 2.4.0 +24%）**；16K/32K prefill 7,988 -> **9,288 / 9,255
（+16.3/+16.5%）**；49-token TTFT 冷 42 ms、热 ~30 ms；以及一个比上一个 fork 更硬的无损校验台：5/5 贪心 SHA 位一致、
`r4d_selftest` 100%、`chain_scalar_audit` 0 新增违规、改写的注意力 kernel `0 of 921,600 bf16 differ`。它还把自己的归因（含失败）
免费交出来：`M=20480, n=384` 已 **VRAM 带宽绑住**（多行批量尝试被 revert）；GQA-12 decode kernel 做到 **0 VGPR spill / 0 private
memory** → 长上下文 QSA decode **+19.7 tok/s (+8.6%)**；AR gather 批量 **3.31×**（30.09 → 9.09 us/call）；decode/MTP 批量上传
240 KiB → 7.75 KiB。四条里两条正好落在我们自己的 kernel 上（`kernels/r9k_qsa.hip`、`r9k_ar.py`/`r9k_ar4.py`）。

**它们跳过的并发数据，我们 2026-10-04 就自己测过（`notes/radiance-test-run.md`，Radiance 1.0.4，2×R9700，我们的客户端、我们的发布
检查清单），而且两面都不客气。** Flash-Next，两卡，210 W / −42 mV：radiance 赢在 KV 池 **489,544 vs 183,202**、启动 **82 s vs
~8.5 分钟**、TTFT p50 **141 ms vs 463 ms**；我们赢在 BetterBench 合并解码 **97.3 vs 72.6**、prefill 2k/8k/16k/32k
**2,149/3,511/3,834/3,784 vs 468/838/1,251/1,426**（3–4×）、16 客户端 25 分钟 soak **239 服务/39 out tok/s/中位 104 s vs 72/10.6/359 s**；
GSM8K 持平（95.83 vs 95.60）。并发聚合 c1/2/4/8：它们 48.7/76.0/106.1/143.2，我们 87.8/108.8/116.9/113.8 —— 每一档我们都更高，
但它们随并发上升更快（我们的 vLLM 在 c4–8 就平台化，与今天 G20 的 c16 平台发现同类）。
**而它们的两个失败都是并发下的正确性：严格 sanity 在 conc 9 有 18/900 错、conc 16 有 21/960 错，conc 1 是 0/40；我们 0/900、0/960。**
有损 `wht6` 归约线能解释一部分（换成 `tp-wire: exact` 后降到 1/180、5/160，仍不为零）。

**于是把「要不要换引擎」的判据钉在这里：门是过载下的正确性，不是又一个吞吐数。** 2026-12 的两个 fork 都没跑过这种测试（都停在
`max-num-seqs` 2–16、单流），所以它们不能证明 1.0.4 那个问题已修。任何将来评估必须先跑 conc 9/16 的严格 sanity + 25 分钟混合
soak，再谈吞吐数字。

**下一步收益随之重排（都写进 notes 开放项）**：G19（`MAMBA_SSM=float32`）成为收益/成本最好的一臂 —— 两个 fork 都把
`state-cache-dtype: f32` 写进「无损」配方，而我们默认 bf16；若它压掉 G11 残差，MTP=1 就可重新成立，而 MTP=1 是实测 **+48% 聚合
（835-841 → 1,238-1,262）、+52% 每流（52 → 80）**，代价 16% 池。G15 白拿到目标清单（上面那四条里两条在我们 kernel 上）。
NSEQ=32 的收益期望变小：WANAB3 在 2 卡、`max-num-seqs=2` 就有 355.9 单流（178/卡），我们 4 卡 102（25/卡）—— 差距是每卡 step
效率，不是队列深度，所以那次开机只值「把判别做掉、然后不再想它」。另有一条最尖锐的带宽教训也是 Radiance 自己的：8 卡
`expert_tiered` 下专家面只有 45% 常驻时，单流解码 **152 → 42.6 tok/s（28%）**，并发救不回来（八流 56 对 405）—— 正是 G15 在找的那堵墙。

## G21, measured: speculative **depth 2 is 0% over depth 1**, and the per-position acceptance counters say why. The window also replaced the reason we hold MTP=0 with a harder true one (stop 15:31:22 -> answering 15:52:01 = 20.6 min, three arms in one window)

The question was "why aren't we running MTP=2", and the honest precondition was that **depth 2 had never been booted on this
family**. So it got booted -- and to make the comparison worth anything, the same window re-ran MTP=1 and restored MTP=0:
three arms, same day, same shape (`TP4 CTX=256k graphs`), same probe and gates
(`~/logs/g21-mtp2.log`, `~/logs/g21-mtp1.log`, `~/logs/prod-35b-256k-mtp0-f.log`).

- **@16 aggregate**: MTP=0 835.1 / 839.2 / 840.9; MTP=1 1,261.6 / 1,238.1 / 1,257.6; MTP=2 1,228.4 / 1,246.6 / 1,236.0 --
  **depth 2 is 0% (arguably −1%) against depth 1**.
- **Power (busy==100 median)**: 178 -> 201 -> **217 W a card**. Speculation spends real energy.
- **KV pool**: 2,902,889 -> 2,428,333 (-16%) -> 2,383,309 (-18%); full-context concurrency 11.07x -> 9.26x -> 9.09x; graph pool
  1.36 -> 1.70 GiB.
- **The decisive number comes from the engine's own counter** `vllm:spec_decode_num_accepted_tokens_per_pos_total`: depth 1
  accepts **0.812** tokens per draft (all at position 0); depth 2 accepts **1.242**, split **position 0 = 80.7%**,
  **position 1 = 43.5%** -- conditional on the first having been accepted, the second draft survives 53.9% of the time. The
  reused MTP block is **about half as good on its second pass**, which is exactly what the wheel warns at boot
  (`config/speculative.py:1381`: "running multiple times of forward on same MTP layer, which may result in lower acceptance
  rate") -- now with numbers.
- **One of my predictions died**: I argued depth 2 could reach `p + p^2 = 0.89 + 0.79 = 1.68` accepted/draft. Measured **1.24** --
  the bound was ~35% optimistic, and the +0.43 token it does buy is fully eaten by the extra MTP forward and the wider verify
  slot: throughput -1%, power +8%, pool -1.9%, graph pool +0.14 GiB.
- **The production decision number, previously missing: MTP=1's answer-level verdict.** `MODE=answers` REPS=6 at MTP=1 is
  **indistinguishable from MTP=0** (agreement 1.00, 14/14 bit-identical, moved-and-wrong 0) -- same at MTP=2. The drafter was
  never costing short-answer correctness. Its measured cost is 16% of the pool, 23 W a card, and movement at **depth**
  (history gate 13/48 vs 4/48).

**So the reason for MTP=0 changed, to a harder one.** The old reason ("answers move") is a scalpel. The question became: is our
traffic short? Read out of the request journal we already keep (`~/logs/requests-8180.jsonl`, 6,410 rows over 12-03/12-04), after
dropping the output lengths our own probes produce (300/1200/160/64/400/128/200...): **2,784 chat rows, p50 = 184 output tokens,
p90 = 1,485, p99 = 6,306, max 65,536; only 35% finish by 128 tokens, 60% by 256, while 54% run past depth 160 and 15% past
1,024.** The drafter's instability sits at ~160 -- on the majority of real traffic. **MTP=0 stays the default**, and
`serve/native.sh` now states "54% of real requests run past the depth where the drafter moves answers" instead of "answers
move". Stated honestly: the raw journal is dominated by our own benchmark traffic and the length-cluster filter is approximate,
so these are estimates -- but p50 ~184 > 160 is not near the boundary.

**And a logging gap that just blocked a decision we wanted to make with data**: `requests-8180.jsonl` rows carry `path: null`
and `model: null` (written by the webui shim the launcher starts, `serve/native.sh:859/871`; the gateway's own rows at
`serve/gateway.py:862` do carry them). So "which model / which endpoint / which client" is unanswerable from the ledger, and I
had to subtract benchmark traffic by output-length clusters. Small fix, no window: populate `path`/`model` in the shim's tap row.
The rest of the row is good (usage, first_token_s, queue_s, boot id). The depth-2-only QSA knob
`index_share_for_mtp_iteration` stays unmeasured and is now low priority: with position-1 acceptance at 43.5% and depth 2 at 0%,
it is only worth a boot if it *raises* acceptance. Production restored on MTP=0 (pool 2,902,889, answered `mtp measured`).

## G20, a window spent on `AITER=1`: **0%** -- paired against a same-day baseline, nothing attached, and the effect gate unchanged. The window paid for itself with a different fact instead: **we are already at the throughput plateau at c16** (stop 15:06:53 -> answering 15:19:22 = 12.5 min)

Booted the production shape with `AITER=1`, then tore it down and re-ran the identical shape the same day so the comparison is
paired rather than remembered (`~/logs/g20-aiter.log` vs `~/logs/prod-35b-256k-mtp0-e.log`):

| | AITER=1 | baseline |
|---|---|---|
| `probe32` @16 x300 | 824.4 / 834.9 / 845.5 agg (51.7-52.9 per stream) | 835.1 / 839.2 / 840.9 (52.3-52.6) |
| @32 x300 / @32 x1200 | 840.7-848.3 / 825.8-826.2 | 835.3-845.1 / 823.5-825.8 |
| power (busy==100) | median 178 W a card (n=268) | median 178 (n=266) |
| KV pool / graph pool | 2,903,905 / 1.36 GiB | 2,902,889 / 1.36 GiB |
| `MODE=answers` REPS=6 | agreement 1.00, 14/14 identical, moved-and-wrong 0 | identical |
| depth curve 9k-131k | prefill 13,342-12,166, decode in noise | prefill 13,866-12,268 |

**Nothing visible attached.** `[aiter] import [module_aiter_core]` prints in both boots (the library imports regardless of the
flag), the all-reduce dispatch is unchanged (`PYNCCL` chosen, `AITER_CUSTOM` in the potential list but not selected, our
`r9k_ar`/`r9k_ar4` installed either way), and the plugin registration line is **byte-identical** between the two logs
(`md5 430fb68b`). **A guess I made during the window was wrong and gets retracted**: I said enabling AITER would also flip our
own RDNA4 patches on -- it does not; `patch:glm5next_rdna4` and the `indexer:aiter-gate` / `prefill-logits:aiter-triton` lines
appear with the flag off too. The aiter seams in the wheel that could touch this model
(`mamba/gdn/qwen_gdn_linear_attn.py:76`, `fused_moe/oracle/fp8.py:499`, the `rocm_aiter_fusion` passes) moved no number, which
is consistent with our plugin owning this model's hot paths -- consistent, not proven; G15 is what proves it. **Launcher
default stays off**; the arm stays for when RDNA4 AITER kernels actually exist for these paths (aiter#9015, #7558) or a pin
brings the newer `amd-aiter`.

**The finding nobody asked for, and it changes the next arm.** With `--max-num-seqs 16`, **`@32` and `@16` give the same
aggregate** (835-846) while per-stream falls 52.5 -> 38.9; single-stream decode is ~102 tok/s, so c16 = **8.2x of a possible
16x**. Two readings stay open and the G20 window cannot separate them: (a) the batch cap binds, so `NSEQ=32/64` could raise the
aggregate; or (b) MoE weight bandwidth binds -- 256 experts/layer at 8/token means batch 16 already touches up to 128 experts a
layer and batch 32 nearly all 256, so weight traffic scales with batch and aggregate flattens. The `NSEQ=32` boot is the
discriminator. What it does **not** do is weaken the Radiance comparison: their c16 -> c64 x1.55 says their engine is *not* at a
plateau at c16, which is a step-cost statement (G15), not a batch-size statement. Also newly on the record for this family:
**median 178 W a card busy** (the ~299 W median in `notes/context-256k.md` is the other family -- do not cross-compare).

Production is back on the known shape and verified answering (`aiter off`, `finish: stop`, pool 2,902,889); a paired baseline
`probe32` was re-run on it afterwards, which is where the right-hand column above comes from.

## We had it wrong: **AITER and FlyDSL are installed on this box**, and the pinned wheel gates RDNA4 by name -- new arm `AITER=1`. Plus the answer on moving the vLLM pin: no, and the reason is upstream state, not our plugin

**The correction.** `notes/qwen4-35b-a3b.md` has been carrying "AITER is not installed on this box
(`find_spec('aiter')` -> False, no `flydsl` either)". It is installed: **`amd-aiter 0.1.24.post1` and `flydsl 0.3.4.1`
in `~/venv-r9700`**. The probe ran against the wrong interpreter -- these imports need
`LD_LIBRARY_PATH=$HOME/opt/openmpi/usr/lib/x86_64-linux-gnu`, the same missing path that fakes out ~60 tests (documented in
the box checklist). Same class of mistake, different symptom.

**What is better than merely present: the wheel knows this architecture.** `rocm_aiter_ops.is_rdna_aiter_enabled()`
(`vllm/_aiter_ops.py:2139`) is "library present + `on_rdna4()` + the user enabled aiter", and its docstring states that on
gfx12 **only aiter's Triton kernels exist (no CK build)**. Every probe behind
`is_rdna_gdn_triton_kernels_available()` resolves in the installed wheel --
`aiter/ops/triton/conv/causal_conv1d_update_single_token.py`, `aiter/ops/triton/gated_delta_net/`, and
`fused_rms_gated_fp8_group_quant` (`ops/triton/quant/fused_fp8_quant.py:396`) -- i.e. the GDN half of this model (30 of its
40 layers) plus its fp8 quant fusion. Sub-flags default ON under the umbrella (`_LINEAR`, `_MOE`, `_RMSNORM`);
`sparse_indexer_topk_backend` and `LinearBackend` both accept `"aiter"`. And **upstream's AMD recipe column for this exact
model sets `VLLM_ROCM_USE_AITER=1`** (we noted that column weeks ago and read it as an unusable knob because of the same
false premise). Added: **`AITER=1`** launcher arm (exports the env, announces it on stdout, pinned by a DRY assertion in
`tests/test_qwen4moe_shim.py` both ways: present when set, absent by default). Measured on this box: **nothing yet** -- the
boot is the gate, so it needs a window.

**What speed we can promise, now written down instead of implied** (new section in the notes, TP4/256k/graphs unless said
otherwise): *measured* -- graphs already in production (3.8x per stream), `MTP=1` **+49-51% aggregate** (830-837 ->
1,243-1,251 at c16) at the cost of 13/48 vs 4/48 answers moving, and nvfp4 KV **+49.1% pool** (capacity, not decode);
*arm exists, unmeasured* -- `NSEQ` 16 -> 64 (our own ceiling; the only same-model curve is Radiance's x1.55 aggregate to
c64 while per-user falls 61 -> 23.7) and `AITER=1`; *kernel gap, no local number* -- the 1.7x decode gap to Radiance,
which cannot be priced until gate G15 profiles one decode step. `MAMBA_SSM=float32` (G19) is listed as **not** a speed
lever, explicitly, so it stops being asked about.

**And the pin question.** Checked rather than remembered: v0.34.0 is still newest (2026-11-16), and **all three PRs we
would upgrade for are still open** -- #71659 `[Model] Add Qwen4 MoE` (12 commits, +5,437/-836: the native `qwen4_moe` tree
that would retire our shim), #66130 FlyDSL MXFP4 linear for gfx1200/1201 (+2,596/-15, wants FlyDSL >= 0.4.0 while we carry
0.3.4.1), #71090 RDNA serving fixes (+162/-13). So an upgrade delivers none of what we want. What it costs is already
quantified in `notes/upstream-0.34-audit.md`: the plugin is the cheap part (**18/18 pieces attach, import clean**, one patch
`spec:mtp` lost its target); the expensive part is that the 0.34 wheel is `+rocm100` pinning `torch==2.13.0+rocm10.0.0`
plus gfx1201 SDK packages, against this box's **ROCm-7.2 python userspace on a ROCm-10.1 system and a 7.1.9 KMD** -- a
multi-GB platform migration, priced there at 5-30 min downtime for a smoke pass and 3.5-5 h across two windows for a
publishable paired run (`--block-size` 16 -> 64, KV-after-capture sizing, MTP acceptance, paired GSM8K all re-measured).
**Decision: hold `0.32.0+rocm723`; spend the next windows on `AITER=1` and `NSEQ=64`, which are arms on the pin we ship.**
Production untouched (TP4/256k/graphs/MTP=0, pool 2,902,889).

## Third set of same-model receipts: `machddev/radiance-r9700-qwen4` (Radiance 2.4.1, 2×R9700 TP=2) decodes this model **1.73x faster on half the cards** -- and one flag in its losslessness recipe is something we were never setting (gate G19)

Read the repo rather than the README. Created **2026-12-04T12:02:55Z**, pushed 53 s later; a full import of Radiance 2.4.1
(upstream `codeberg.org/StillDeadcode/radiance`, HTTP 200, own history through 2.4.0/2.4.1 on 2026-11-29) plus **two** tuning
commits: 45 files, **+3,939/-424**. Every file its README's optimization table names was actually touched (`r4d_hc_bf16.hip`
+701/-179, `qwen4_dflash2.h` +247, `r4d_fp8_layout.cpp` +129, `r4d_rows.cpp` +88, `r4d_moe.hip` +73/-21, `r4d_ar_entry.hip`
+41/-5, attention kernels +8/+4/+57, `gemm_8a8_prefill` +39/-38), and it ships **raw JSON receipts**, so the numbers are
readable rather than pictured.

They are **not** serving the FP8 pack as shipped: rotated **int8** experts (`codes=i8 group=128 scale=bf16 transform=fwht128
rule=search` -- Hadamard rotation, no fp4 hardware required), `qsa_qk`/`ple_key`/`ple_value` in bit-exact **bf16x12**, HC
matrices bf16, `lm_head` int8, an MTP draft head as **u2 candidates + exact top-8 rerank** against `output.weight`, the PLE
n-gram table kept **verbatim in host RAM** (our 19 GiB pinned table, same choice), vision tower in host RAM (our
`MM_TP_MODE=data`, same conclusion). Serving: **bf16 KV + f32 GDN state**, `tp-wire: exact`, `deterministic: true`,
`prefix-resume: exact`, 131,072 context, 128 seqs, MTP-3.

Their depth sweep is protocol-shaped like `bench/depth_curve.py`, so it compares row by row (them: 2 cards, TP2, bf16 KV; us:
4 cards, TP4, fp8 KV, graphs, MTP=0). At 124,069 prompt tokens: **168.5 vs 97.2 tok/s decode, 16,565 vs 12,268 prefill, 7.49 vs
10.68 s TTFT** -- half the cards, twice our KV bytes per token. Credit split honestly: their *unoptimized* baseline already
decodes at 157.84 tok/s, so the gap is mostly the engine; this fork's two commits buy +8% decode / +19% prefill on top. Second
independent witness (after sincoice) that our gate **G15 -- MoE/step cost on gfx1201 -- is the wall**, and it is still unmeasured
on our side.

**Grading their "0ULP lossless" headline: evidenced for one arm, asserted for the fast ones.** Only `16a_final_0ulp_oracle.json`
has oracle fields (`oracle_max_logprob_diff: 0.0`, `oracle_mismatches: []`), and that is a no-spec run at short/4k contexts;
`nospec.json`, `mtp3.json` and `dflash2.json` -- which produce the advertised numbers -- carry **no oracle fields**, and the
"bit-exact inference requires deterministic reduction ordering, full-precision accumulation of recurrent states..." line is
prose in the suite metadata. Reassuring but not proof: three decode trials of 170.63 / 170.61 / 170.60. Their oracle probe is the
same instrument we built (`max_logprob_diff`), now seen as a release gate a third time.

**The actionable finding is a flag we do not set.** They keep GDN state in f32 and name full-precision recurrent accumulation as
a requirement. In our wheel, `mamba_ssm_cache_dtype="auto"` resolves the recurrent state to the **model dtype (bf16)**
(`model_executor/layers/mamba/mamba_utils.py:104-110`; the fp32 default belongs to `kda_state_dtype`, a different calculator),
and `serve/native.sh` passed no `--mamba-ssm-cache-dtype`. So 30 GDN layers accumulate state across the whole sequence in bf16
here -- a candidate contributor to the G11 residual and to the MTP=1 drift. Added: **`MAMBA_SSM=float32`** as a launcher arm
(pinned by a DRY assertion in `tests/test_qwen4moe_shim.py`: the flag appears when set, and the default launch line is
unchanged), and **gate G19** to measure it: `MODE=answers` + `ple_history_gate` + first-token logprob spread + the KV cost (the
mamba page is ~536.6 KB today, so f32 roughly doubles that share). Needs a window.

Also recorded as open rather than planned: our **`--max-num-seqs 16` per engine** ceiling means c32+ simply does not exist in our
numbers while theirs runs to c128 (their optimized MTP-3: c16 977, c32 1,259, c64 1,516, c128 1,709 with every user above 21.2
tok/s) -- an `NSEQ=64` arm is config only; `RadixArk/Qwen4-35B-A3B-Dflash2`, an 8-token block-diffusion drafter for this exact
model whose benefit barely decays with depth (293 -> 245 tok/s across 0.6K-124K vs no-spec 180 -> 168), **existence unverified**
(would need Hugging Face; not fetched); and rotated int8 as the step below fp8 that RDNA4 can already do. One tension stated
plainly: they serve bf16 KV on 2x32 GB at 131k and publish no KV pool size, so nothing here challenges the G18 line -- our fp8
and nvfp4 work is about 256k-1M context and concurrency, which their config never attempts. Production untouched (still
TP4/256k/graphs/MTP=0, pool 2,902,889).

## fp4 KV P2, measured on the box: **+49.1% pool** -- and two of my own predictions died in the process (window: stop 14:19:31 -> answering 14:27:36 = 8.1 min)

`r9700_vllm/compat/qsa_kvf4.py` (registered in the plugin, pinned in `compat/gate.py`, `tests/test_qsa_kvf4.py` 11/11 CPU-only)
whitelists nvfp4 on the AMD QSA backend, runs the layer constructor past the three bf16 guards, and publishes the packed page
through `AttentionBackend.customize_spec` (`num_head_slots = 2*num_kv_heads`, `state_content_bytes = 144`, following
`flashinfer.py:432-445`). Two things the fp8 patch did not need: skipping `FlashAttentionBackend.supports_kv_cache_dtype`'s
flash-attn probe (which says no to nvfp4 and is irrelevant -- QSA "consumes manager pages directly and does not use FA4 paged
attention", `amd/qsa.py:75-78`), and an import-order dance (`amd.qsa` alone deadlocks on a circular import in the model
package). It is **unbootable for real traffic on purpose**: it raises unless `--load-format dummy`, and the launcher refuses
`KVDTYPE=nvfp4` before taking the GPUs from production. Without `customize_spec` the core sizes an nvfp4 page at 1024 B/token
(measured on this wheel), i.e. as if nothing were packed.

Then the probe, two dummy boots at identical settings (`CTX=32k EAGER=1 TP=4 util 0.96`):

```text
fp8    attention block 1056   Available KV cache memory: 17.81 GiB   GPU KV cache size: 2,509,549 tokens
nvfp4  attention block 1056   Available KV cache memory: 17.81 GiB   GPU KV cache size: 3,742,105 tokens
```

* **Block size 1056 for both** -- and 1056 in every boot of this family we have (production 256k, G4 graphs, both probes). The
  448 -> 896 -> 1792 ladder in the entry below was fitted to Flash-Next's page sizes; this family's mamba page is ~536.6 KB
  (`Padding mamba page size by 0.76% to ensure that mamba page size and attention page size are exactly equal`). Likely why the
  format does not move the block: that decision sees the spec *before* `customize_spec` packs it, where fp8 and nvfp4 both look
  like 512 B/token. Recorded as a reading, with a testable consequence (hook applied earlier -> nvfp4's block ~1864).
* **Pool +49.1%**, not the predicted 1.60x and nowhere near the 1.78x the format ratio suggests: 7,620 -> 5,110 B/token/rank,
  a saving of 2,510 while the format accounts for 2,240; the ~270 B remainder is left unexplained. The ratio is low because the
  GDN recurrent state and the bf16 indexer caches do not shrink -- over a third of the pool at TP4. Extrapolated to 256k
  production: **~4.33M tokens**, to be re-measured with real weights.
* **Allocation works at the real shapes**: four ranks logged `QSA main KV cache as nvfp4 (144 B per side per head at head_dim
  256) -- ALLOCATION ONLY`, `init engine ... took 15.86 s`. The +49.1% is the patch working, not the core.

Production restored to TP4/256k/graphs/MTP=0 (pool 2,902,889, verified answering). Next: P3, the e2m1 writer in
`models/qwen4_exp/amd/ops/qsa_prepare.py:_to_dst_dtype`, gated byte-for-byte against `r9700_vllm/utils/nvfp4.py`; real weights
stay refused until P3+P4 exist.

## Getting fp4 KV under way (gate G18): a tested contract before any kernel, and arithmetic that predicts block size 1792

*(Falsified the same day by the entry above: the block size is 1056 either way, and the pool gain is 1.491x rather than 1.60x.
Kept as written because the prediction, not just the result, is the record.)*

Instruction: *get fp4 working* — not keep explaining why it is hard. Step 1 is built, and it deliberately needs no kernel and
no GPU window: `r9700_vllm/utils/nvfp4.py` is the NVFP4 KV layout and arithmetic as pure torch, and
`tests/test_nvfp4_kv.py` is **19 checks green**, four of them drift guards against the installed wheel.

**The wheel turns out to know more than we assumed, which is what de-risks this.** The layout is written down twice
(`torch_utils.py:556 nvfp4_kv_cache_full_dim = head_size//2 + head_size//16`, scales are **e4m3** not UE8M0; and
`deepseek_v41/common/ops/cache_utils.py:45`: "512 e2m1 values packed two per byte (**even element in the low nibble**), then 32
e4m3 scales of 16 dims each"). A **Triton NVFP4 KV reader already exists in a platform-common file**
(`cache_utils.py:592 _dequantize_and_gather_k_nvfp4_kernel`) — not AMD code, but Triton runs on ROCm, and the pool layer
(`v1/kv_cache_interface.py:104 KVQuantMode.NVFP4`) is platform-agnostic too: **only our backend's kernels are missing**. The
encoder trick is there as well (`mxfp4_utils.py:275-318`, float32→packed e2m1, RTNE per OCP MX, `evens | (odds << 4)`). Two
things to stop leaning on: Triton 3.8 has no fp4 element type, and `torch.float4_e2m1fn_x2` here is **storage-only** (cast and
dequantize both raise `NotImplementedError`), so torch cannot be the reference.

**Predictions pinned before writing code, from page math that already reproduces our logs** (the attention page must be ≥ the
449,828 B GDN page): bf16 → 448 observed, fp8 → 896 observed, **nvfp4 → 1792 predicted**. Capacity in our own units — of 5,986
B/token/rank, 5,120 is QSA KV and 866 is GDN state that does not shrink — gives **~3,746 B/token/rank and a pool of ~4.64M
tokens, 1.60x**, not the 1.75x a naive "everything halves" guess suggests. That is the number to promise.

**The steps, each with its cost:** P1 done (contract + tests). P2 mirror `compat/qsa_kvfp8.py` for nvfp4 past
`amd/qsa.py:113,190,273`, then a **dummy-load boot** (`EAGER=1 --load-format dummy CTX=8k`) to confirm 1792 and the pool math —
fails fast, before any kernel exists. P3 writer in `amd/ops/qsa_prepare.py:_to_dst_dtype` (uint8 destination, per-16 amax →
e4m3 scale, e2m1 RTNE codes). P4 reader `r9k_qsa_attn_f4` in `kernels/r9k_qsa.hip` (same geometry as `_f8`, e2m1 unpack in the
stage load). P5 the ladder that decides it: bf16 → fp8 → nvfp4 through `MODE=answers`/GSM8K/needle plus pool and tok/s, and
nvfp4 becomes the default only if `moved-and-wrong` stays inside the fp8 baseline's noise.

Two things refused rather than faked, and two bugs caught by writing the test: `nvfp4_4over6` is named in the wheel but ships
no encoder anywhere, so `quantize()` raises instead of guessing a scale rule (a guessed encoder would agree only with itself,
forever); and whether the QAT'd checkpoint wants a per-tensor **global** scale above the per-block e4m3 scales is a *reading*
(the KV layout ships only per-block scales and the pack ships no KV calibration), recorded as such and settled by P5. The test
caught a `dequant` that returned the block view instead of the flat vector, and a guard that clamped the division while still
**storing a zero scale byte** — a zero e4m3 scale silently zeroes 16 values regardless of their codes, which is exactly the
kind of bug a kernel written first would have shipped.

## Verified: this checkpoint is **QAT'd for a native NVFP4 KV cache** -- and on RDNA4 that makes 4-bit KV a kernels problem, not a quality problem (gate G17)

Asked whether our KV is fp4, I checked instead of arguing, and the answer came back in two halves.

**The claim behind the question is true.** vLLM's own recipe page for this repo (`recipes.vllm.ai/Qwen/Qwen4-35B-A3B`,
`date_updated` 2026-12-04), section *Native NVFP4 KV cache*: *“The model is trained with quantization-aware training for a
native NVFP4 KV cache (`--kv-cache-dtype nvfp4`), about 3.6x smaller than BF16 K/V; the QSA indexer cache uses FP8
(`--attention-config.indexer_kv_dtype fp8`).”* The pack corroborates by absence: no `fp4`/`e2m1`/`nvfp4` string in any of its
json/py/md, and **no KV scale tensors in the weight map at all** -- whereas the Flash-Next pack ships
`kv_calibration_report_mtp.json` + `model-kvscales.safetensors`. Dynamic per-block scales are exactly the case where nothing
is shipped for the cache.

**Our box cannot use it, and this is the part that was worth measuring rather than reading.** Called at runtime against the
pinned wheel, the AMD QSA backend (`models/qwen4_exp/amd/qsa.py:70`) answers: `auto` True, `bfloat16` True,
**`fp8_e4m3` False, `nvfp4` False, `nvfp4_4over6` False, `mxfp4` False**. So `--kv-cache-dtype nvfp4` is not a flag we forgot
-- it is refused -- and **the fp8 KV serving production today exists only because `R9K_QSA_KVF8=1` walks e4m3 past those guards
and then swaps the dtype** (`r9700_vllm/compat/qsa_kvfp8.py`: upstream gives us the Triton *writer*, we wrote the *reader*
`kernels/r9k_qsa.hip`). Upstream's own hardware table agrees: `hopper`/`blackwell` pass `--kv-cache-dtype nvfp4`, while the
**`amd` column passes no KV dtype at all** -- only `--max-model-len auto --monokernel` (`--monokernel` does not exist in
0.32.0) and `VLLM_ROCM_USE_AITER=1`, which is upstream turning AITER on for *this model* on AMD while `find_spec('aiter')`
is false here.

**It also corrected a prior I wrote the same day.** Earlier I dismissed 4-bit KV as “where per-block scales and quality start
to bite”, citing the weight-side KL ladder (Q8_0 0.0359 vs Q4_K_M 0.1252). For a model **QAT'd at 4-bit KV**, that ladder is
not evidence: a 4-bit cache is *nearer* its training distribution than the fp8 we run. The obstacle is kernels.

**What it is worth, in our own measured units:** 3.6x under bf16 against our 2x is ~1.8x under what we run -- at 5,986
B/token/rank the TP4 pool would go 2.90M tokens to roughly 1.7–1.8x, the same capacity class `TP=2 DP=2` bought today
(1.97x) and paid 5x in decode for. Precursors before writing a kernel, both cheap: boot bf16 KV
(`R9K_QSA_KVF8=0 KVDTYPE=`) and read the quality *slope* bf16 → fp8 with `MODE=answers` + GSM8K; and if a 4-bit page is ever
written, match **NVFP4**'s layout (e2m1 + a scale per 16 values) because that is what was trained, not an MXFP4 guess. Also
noted as unused: `--attention-config.indexer_kv_dtype` exists in our config (`config/attention.py:88`) but only `minimax_m3`
reads it in 0.32.0, while qwen4_exp's cache class lists `fp8_e4m3` as an optional compressed indexer cache that our patch
deliberately leaves bf16 -- an unmeasured lever.

## Reproducibility is a scalpel, not a standard: a verdict-level gate (new `MODE=answers`), a production baseline of 14/14, and the DP2 verdict moved to throughput (window: STOP 13:22:45 -> answering 13:39:50 = 17.1 min)

The correction came from outside and it was right: I had disqualified the `DP=2` arm partly because a repeated probe
returned **6 distinct first-token logprobs (-2.43 … -1.23)**. That is a statement about the numerics. **What decides a launch
is whether the same question gets the same answer, and whether that answer is right.** So `bench/greedy_stability.py
MODE=answers` is the verdict-level sibling of the logprob scalpel: 14 checkable questions, `REPS` greedy repeats each, and per
probe `agree` / `correct` / class (`steady`, `benign` = reply moved but still correct, `DEFECT` = a repeat got it wrong),
summarised as **`moved-and-wrong`** — the only quantity worth paying throughput for.

**Baseline for the production shape** (TP4, 256k, graphs, MTP=0, `reasoning_effort=low`, 14 questions x 6 repeats):
**agreement 1.00, replies bit-identical 14/14, 14/14 correct, `moved-and-wrong` 0.** Against that, the residual G11 (4/48
answers move at depth 160) is shallow at short answers — and **whether those 4 moves change correctness has never been
measured**, which is exactly what the MTP=0 default should have been decided on. New open item: re-run `MODE=answers` plus
`bench/ple_history_gate.py` under `MTP=1` and compare `moved-and-wrong`; if the moves are benign, the default was wrong and
~1.5x per-stream decode is handed back.

A trap worth pinning, because it nearly wrote a false record: the first `MODE=answers` graded raw `/v1/completions`
continuations and pulled the last number out of a thinking span, reporting **6/14 questions wrong** on a serve that answers
`17-3 -> 14`, `f(9) -> 27`, `February 2026 -> 28` correctly through `/v1/chat/completions` with the reasoning split out. The
mode now uses the chat path, extracts from `content` only, and prints the reasoning-token cost per probe.

**DP=2 (eager + `ENGRAM_EADP=1`) measured: loses on speed, wins on KV.** Up in 3.5 min, no OOM (pre-flight printed the honest
arithmetic — one table sharded across TP x DP, 4.77 GiB a rank, worst case 19.07 GiB; host never below 35.4 GiB available).
**Gate G14's claim is confirmed**: each engine reports `GPU KV cache size: 2,864,165 tokens`, so the box holds **~5.73M tokens
= 1.97x the TP4 pool**, at **6,242 B/token a rank** (two ranks an engine ≈ 12.5 KB/token) against **23,946 B/token at TP4** —
the KV duplication is gone, exactly as predicted. Throughput is the verdict: single-stream decode **13-14 tok/s vs 97-102**,
`@16` aggregate **170-171 vs 830-837**, `@32` 339-342, TTFT at 131k 13.68 s vs 10.68, prefill 9.6-11k vs 12.3-14.5k. Eager
costs more than DP saves. Production is back on TP4/256k/graphs/MTP=0 (pool 2,902,889).

## TP2 x DP2 booted and was OOM-killed at graph capture: the pre-flight believed a flag instead of the box, and now it doesn't (window: STOP 13:04:26 -> answering 13:17:16 = 12.8 min)

The G14 arm went up: `CTX=256k TP=2 DP=2` brought **two engines** to life (`ApiServer_0/1`, `EngineCore_DP0/DP1`,
`Worker_DP*_TP*`) with all four ranks loading weights at **11.59 GiB a worker in 70.1 s** — so the topology, the DP flags
and the KV argument are not the problem. It died at **13:08:30 inside `Capturing CUDA graphs (PIECEWISE)`**: kernel
`VLLM::Worker_DP invoked oom-killer`, worker exit -9, and at the kill the kernel's summary read **~90 GB anon + ~79 GB
shmem/mapped on a 93 GB box**. Production was restored to the known shape (TP4, 256k, graphs, MTP=0, pool 2,902,889
tokens) at 13:17:16.

What was wrong was my pre-flight, not just the config. It printed `PLE table 19.07 GiB x 1 = 19.07 GiB pinned host
(shared-per-node)` because `dp_shared_memory` resolves to ON at DP>1 — and the box still ran with **four ranks each
holding a 9.54 GiB shard (38.15 GiB)** plus TP2-sized weight shares plus a per-engine graph-capture cost. So:

* `dp_host_plan` now judges `worst_bytes = max(promised, per-rank x ranks)` and reports both (`pinned_per_rank`,
  `pinned_all_ranks`); `tests/test_plebudget.py` asserts the arm does **not** fit at 23 GiB free, and that
  `ENGRAM_EADP=1` (one 4.77 GiB shard a rank) does.
* `serve/native.sh` **refuses DP with graphs on**, quoting this measurement, with `DP_GRAPHS=1` as the override for
  anyone who wants to relive it. The graph pool is per engine, and one engine at 256k with graphs already had this box at
  75.5 GiB used.
* The retry that is still alive is `EAGER=1 ENGRAM_EADP=1 TP=2 DP=2` — graphs off removes the per-engine capture cost,
  EADP turns the replica into a shard, and together they fit in 23 GiB. Untried. The KV claim that motivated the arm
  (TP4 storing a two-head KV store twice: 5,986 B/token/rank against the 5,120 bound) is untouched by this failure.

## The native launcher is `serve/native.sh` now -- the name that said "flashnext" was a wrong claim at the entry point

`setup.py:recipes()` builds the `--launch` list by **globbing `serve/*.sh` and printing each file's name plus its own head
line as the claim**. So the entry point was offering `native-flashnext.sh` for a launch that brings up **Qwen4-35B-A3B**, on a
script that also knows the `qwen4moe` and `nemotronh` packs (it picks the family from the pack's sidecar, not from its own
name). That is not cosmetics: whoever picks a launch is reading a claim.

So `git mv serve/native-flashnext.sh serve/native.sh`, with the header rewritten to say what it actually is (the native path
-- stock vLLM wheels in a venv plus the plugin, no container, no root; today Qwen4-35B-A3B at 256k with graphs). Two things
keep history runnable, because this repo's notes and changelogs are meant to be executable, not just preserved:

* `serve/native-flashnext.sh` survives as a **compat shim**: it says so on stderr and `exec`s the real launcher with the same
  arguments and environment, so `STOP=1 bash serve/native-flashnext.sh` and every `MODEL=... bash serve/native-flashnext.sh`
  ever written still works. It is in `recipes()`' skip list, so the launch list shows one honest name instead of the same
  engine twice under two claims.
* `COMPAT_RECIPE` + `recipe_resolves()` map the old name (and the short form), so a **stored configuration**, `.r9700-state
  /launch.json`, or a command copied out of a note resolves instead of dying with `no serve/...`.

What was deliberately **not** rewritten: the 43 CHANGELOG and 24 PROGRESS lines, the measured-attribution lines in
`notes/*.md`, and the `.r9700-state` alert/fault logs. Those records carry the name they were written under; the shim is what
keeps them live.

Pinned by tests: the list contains `native.sh` and not `native-flashnext.sh`; `recipe_resolves` maps the old and short forms;
and a DRY run through the old path prints the notice and produces an **identical launch line** to `native.sh` for the same pack
and knobs. The rename also caught a silent one: `tests/test_served_names.py` reads the launcher **by path**, so it read the
shim and went red three ways at once -- a guard that had been asserting against the real file for months.

## The TP2 x DP2 arm is wired, and the pre-flight that comes with it refuses the boot this box cannot afford (new `DP` env, `tools/plebudget-check.py`, `tests/test_plebudget.py`)

Gate G14 pointed at one experiment: this checkpoint has two KV heads, so on TP4 a rank holds at most one of them (5,120
B/token at fp8) while our own boot measures **5,986 B/token/rank** -- TP4 stores this model's KV twice across four cards. At
TP=2 that duplication goes away, and sincoice's 24.18 GiB a card with a full 1,050,624-token window reproduces to **23.5** by
the same arithmetic, which is the existence proof that the weights fit. So `serve/native-flashnext.sh` now takes `DP`:
`TP=2 DP=2` emits `--tensor-parallel-size 2 --data-parallel-size 2` (0.32.0 defaults the local DP size to the global one,
`arg_utils.py:2494`, so one flag is enough on a single node), and the default launch keeps its old command line byte for byte
(`DP=1` adds nothing).

**The thing that can kill this boot is host RAM, not VRAM.** The pinned n-gram table this family carries is **19.07 GiB**
(`ngram_vocab_size_base` padded to 10,000,384 x `ple_embed_dim` 2048 x fp8 -- which is exactly the 19.08 GiB total / 4.77 GiB a
rank the boot prints, and no, `heads_per_ngram = 8` does not multiply it, the lookup reduces heads). **DP replicates that
table per replica** unless told otherwise; the wheel does tell itself otherwise (`resolve_dp_shared_memory`: sharing is on
whenever `cpu_offload`, DP>1 and `use_thp` is off) and `/dev/shm` here is 47 GiB, so the default TP2 x DP2 plan costs 19.07 GiB
once. But our own `ENGRAM_THP=1` silently cancels the sharing, and then the boot wants **38.15 GiB against 23.45 available**.
`tools/plebudget-check.py` now runs before the GPUs are taken, prints the arithmetic, and refuses: measured on this box today,
with the THP arm, it produced exactly that refusal. Three ways the table can be paid for are now reachable and compose into
**one** `--engram-config` (three separate flags would each overwrite the last): `ENGRAM_THP`, `ENGRAM_DPSH=0/1`, and
`ENGRAM_EADP=1` (`embedding_across_dp`: one table sharded across TP x DP, 4.77 GiB a rank, no `/dev/shm` needed).

`tests/test_plebudget.py` is the new gate. It pins the table size to the boot log, pins the DP sharing decision to the wheel's
own `resolve_dp_shared_memory` and ETP width (drift guard, skipped when no engine is importable), and pins the two numbers the
G14 decision rests on: our 5,986 B/token/rank against the 5,120 single-head bound, and their 24.18 against our 23.5.

Two of my own errors died in writing it. **GB vs GiB**: the previous entry's 10.75 GiB is really 10.02 GiB, so their box lands
at 23.5 rather than 23.9 against the reported 24.18 -- still close enough to trust, now stated honestly. **A invented
"contradiction"**: I had coded `use_thp` + DP>1 as illegal; it is not, it is the wheel's own default resolution (sharing off
under THP). The gate caught it, and the real refusal is about fit, not legality.

Still UNMEASURED. The recipe, when a window is available: `MODEL=$HOME/models/Qwen4-35B-A3B-FP8-shim CTX=256k TP=2 DP=2 bash
serve/native-flashnext.sh` -- and remember `--max-num-seqs` is per engine, so `@16` per engine is 32 slots box-wide.

## Two traps in the test suite, both paid for once: sixty gates look dead without `LD_LIBRARY_PATH`, and the gateway's orphan check was a coin flip

Running the whole suite to check the commit below nearly produced a false incident report. **Without
`LD_LIBRARY_PATH=$HOME/opt/openmpi/usr/lib/x86_64-linux-gnu`, every test that imports vLLM dies on `OSError:
libmpi_cxx.so.40: cannot open shared object file`** -- about sixty files, and it reads exactly like the box's Python
environment regressed overnight. Those libs are not in `ldconfig`; the launcher exports them
(`serve/native-flashnext.sh:213`) and several tests say so in their own docstrings, but nothing gathers that knowledge in one
place, so `notes/qwen4-35b-a3b.md` now carries it as step 5 of the box checklist. The other half of the same lesson: **do not
run all 94 files over a live serve** -- a chunk of them want a GPU (`test_conv1d_mixed_step.py` replays a real
`causal_conv1d_fn` step) and the sweep had not finished after 20 minutes while production held the cards.

The suite also surfaced a real flake, now fixed: `tests/test_gateway.py`'s orphan-capture assertion failed **3 times in 6**,
always with the same signature (`capture_wanted 3, capture_stored 2, capture_orphan 0`). Ordering, not loss: the door relays the
final byte of an answer and *only then* files the capture (`serve/gateway.py:1109-1113`), so a client that reads
`/api/capture` the instant the response closes can miss a row that was going to exist. The check now polls that endpoint for up
to 5 s and still fails if the orphan never shows up -- which is the bug the check exists to catch. **8/8 green after the
change**, was 3/6.

## Two other boxes ran this same checkpoint on this same GPU, and their books now audit ours (new `bench/depth_curve.py`, and our KV bytes per token have an independent witness) (new `bench/depth_curve.py`, and our KV bytes per token have an independent witness)

No GPU window taken -- all of this was read or measured against the live serve.

`bench/depth_curve.py` (new) steals its protocol from [boxwrench/qwen4-35b-a3b-wrench](https://github.com/boxwrench/qwen4-35b-a3b-wrench)
(0 stars, Apache-2.0, but it carries receipts: `llama-bench-vulkan0.md`, `results/speed.md`, two agentic task runs with
graders): streaming, filler unique per probe so the prefix cache cannot flatter it, greedy, 128 output tokens, one pass per
depth. They ran **one** R9700, llama.cpp Vulkan (`model: qwen4 (#33626)`), Q4_K_M, `-ngl 99 -c 131072 -fa on --jinja
--reasoning-effort low`, 26.9 GB during a 100K request. We ran it on production (4xR9700, fp8, graphs, **MTP=0**):

| prompt tokens | our TTFT | our prefill | our decode | their TTFT (1 card, Q4_K_M) | their decode |
|---|---|---|---|---|---|
| ~0 | 0.04 s | -- | **102.1** | 0.35 s | 75.5 |
| 9.3K | 0.67 s | 13,866 | 100.9 | 4.05 s | 73.7 |
| 32.8K | 2.27 s | 14,485 | 98.6 | 16.74 s @37K | 73.4 |
| 131K | **10.68 s** | 12,268 | **97.2** | **69.19 s** @122K | 63.8 |

Four cards against one, fp8 against 4-bit, chat-less against `--reasoning-effort low` -- said out loud because otherwise the
ratio is a brag. What it does say: single-stream decode holds ~100 tok/s to 131K depth (5 % over the whole window, the linear
attention doing what it claims), prefill is 12-14.5k tok/s (~3.1-3.6k a card, ~1.5x their per-card pp), TTFT at 128K is 6.5x
better. And the number to keep for operations is theirs: **one R9700 plus llama.cpp serves this model at 64-75 tok/s in 26.9 GB
with a ~12 s start** -- a real single-card fallback shape if we lose a card. Also pinned: our single stream (102) against
`probe32.sh @16` (52 a stream) is the cost of width, not a regression.

Then [sincoice's blog](https://blog.i8i8.xyz/posts/daily-tests-2026-12-04-qwen4-35b-a3b-fp8-1m-tp2) (body only readable out of
`/rss.xml`; the page is client-rendered): **2xR9700, TP=2, hand-written C++20/HIP engine, 1,050,624-token context, 24.18 GiB a
card, 8.2 s warm start, GPU page-fault increments strictly 0**, and a **632-question** same-suite result where this 35B scores
**540/632 = 85.44 %** against a 125B Qwen3.8-Flash-Next at 84.81 % while emitting **51.9 % fewer output tokens** and finishing
the suite 1.53x faster -- independent support for the production swap we already made, and a template for our G9 (fixed
question list, count correct, count output tokens, wall-clock, publish the page-fault delta).

**Where their book audits ours (new gate G14).** Our own boot logs: 16.19 GiB a rank / 2,903,905 pool tokens = **5,986
B/token/rank**. The model's theory is 10 x 2 KV heads x 256 x (K+V) x fp8 = **10,240 B/token** with no duplication; with two KV
heads a TP4 rank can hold at most one head (5,120 B), so **we store this model's KV twice across four cards** (the ~0.9 KB over
account is GDN state). Their side, from the other direction: 1,050,624 x 10,240 B = **10.02 GiB** over two cards = 5.01 GiB a
card, plus ~18.5 GiB a card of fp8 trunk+MTP = **23.5 against their reported 24.18 GiB a card** -- inside 0.7 GiB, which is what
a drafter's rows, activations and graph pools would plausibly eat. Two engines, two boxes, agreeing that closely -- so the
consequence gets an experiment arm instead of a comment (see the entry above: it is wired now).

**Correction to this entry as first written:** it said 10.75 GiB and 23.9, because it mixed GB with GiB. The arithmetic above
is what `tests/test_plebudget.py` now pins.

**New gate G13, measured on production:** per-request `chat_template_kwargs {"reasoning_effort": ...}` is honored (`low` = 3
reasoning tokens, `high` = 11, `xhigh` = out to the cap, anything else rejected) -- but **`off` is not off**: 3/3 probes came
back with empty `content` plus a 3/48/51-token reasoning span and `finish_reason: stop`. Front ends should send `low`, not
`off`, until the cause (template vs `qwen3` parser) is pinned. New gate G15 records that every MoE kernel number in this
conversation (their 63.51 -> 12.50 ms block-FP8 [128,128] core; davetha's 21.1 -> 4.2 ms) is somebody else's measurement and we
have never measured our own step cost.

Two traps eaten on the way, recorded so the next person does not: streaming `/v1/completions` returns **no usage at all**
without `stream_options {"include_usage": true}`, so the first version of the depth curve printed zeros in every derived
column; and filler length must be calibrated from measured `prompt_tokens` rather than counted in words -- that run's
"131072-token" depth was actually about half that.

## Stability over throughput: MTP is off by default on this family now (13/48 -> 4/48), and the residual is the MoE top-k flipping at near-ties

Fourth window of the day: STOP 11:07:09 -> answering 11:31:10 = **24.0 min**. The arm was `MTP=0`, chosen because
gate G11's divergence begins at generated token 2 -- the first draft/verify step.

| @16 x300, 256k, graphs | aggregate | a stream | KV pool | greedy instability |
|---|---|---|---|---|
| MTP=1 (acceptance 89.2 % isolated, 80.1 % cumulative) | 1,243-1,251 | 80.3-81.2 | 2,428,333 | 13/48 answers move |
| **MTP=0 (production now)** | 830-837 | 51.9-52.4 | **2,903,905** | **4/48** |

`bench/greedy_stability.py` at MTP=0 reads **maxlogp 0.000000 at every depth** -- so the 0.43-nat first-token
wobble we had blamed on prefill was the draft/verify path all along -- with 0/16 streams differing at depth 64 and
2/16 at 192. `bench/ple_history_gate.py` drops 13/48 -> 4/48. The drafter was earning ~1.5x per-stream decode and
49% aggregate, and costing 19.6% of the KV pool (draft rows must be resident); the user's call on 2026-12-04 was
answer stability, and `serve/native-flashnext.sh` now defaults this family to `MTP:=0` with that trade written
into the comment and pinned by tests (`MTP=1` remains a one-flag opt-in; the pack ships exactly one mtp layer).

**The residual is not the drafter.** Booted `ROUTED=1` (`--enable-return-routed-experts`) and repeated one probe 6
times: it returned **two distinct expert routings** -- `routed_experts` is a base64 `.npy` of shape
`(tokens, 40 layers, top-8)` uint8 -- and exactly two first-token logprob values, while five other probes were 1/1
on both. The MoE top-k is flipping at near-ties. (First analysis attempt diffed the base64 *characters* and
produced nonsense; the note records the decode recipe so nobody repeats that.)

Two measurement traps we nearly ate: the first two `probe32.sh` samples on a cold MTP=0 boot read 485/528
aggregate and only the third onward is the 830-837 steady state; and the OpenAI-shaped `logprobs.content` this
engine does not return made a probe report deltas it had never measured.

## Gate G11 gets a localization: greedy divergence starts at generated token 2 -- the first draft/verify step -- and the arms to prove it are now one env each

Follow-up to the 13/48 finding, no window taken for the measurement (the two probes run against the live serve).

`bench/greedy_stability.py` was reading the wrong fields -- this engine's `/v1/completions` returns
`logprobs.token_logprobs` and a per-position `top_logprobs` **dict**, not OpenAI's `content` list -- so its first
run reported a clean bill of health it had not measured. Fixed, plus the `routed_experts` field the engine already
returns (null unless booted with `--enable-return-routed-experts`, which is the MoE-routing evidence G11 needs).
With the fields right:

* `max_tokens=1`: 3 of 4 probes bit-identical across 8 repeats, the fourth spread over 6-7 values, max |delta|
  **0.43 nats** -- prefill is usually repeatable, sometimes not.
* deeper: at depth 192, **14/16 streams differ with median first-differing token = 2**. Divergence is born at the
  first draft/verify step, not in prefill, and it is not a length effect (the same filler at 13/61/205/781/1,549/
  3,085/6,157 tokens is identical at every length except 3,085; 3/16 probes unstable with no relation to
  `ptok % 64/128/256`).

That fingerprint -- correct first token, divergence from the second, MTP on a hybrid model with an ACTIVE PLE
 table -- is what **vllm#55357** reports on this architecture tree. This repo ruled that bug out for the
Flash-Next family because `ple_layer_ids=None` there and the stride counters passed (`notes/multimodal-input.md`,
`PROGRESS.md`); **the 35B has PLE ACTIVE, so that ruling does not carry over**. Hence the order: `MTP=0` first.

Launcher envs added so an arm is a boot rather than a mid-window edit (both pinned by
`tests/test_qwen4moe_shim.py`, which DRY-runs the launcher): `ROUTED=1` -> `--enable-return-routed-experts`,
`ENGRAM_THP=1` -> `--engram-config {"use_thp": true}` (the wheel's knob for pinning the 19.08 GiB n-gram table in
transparent huge pages). While pinning them, one existing fact got pinned too: `MTP=0/off/none` really does mean
no drafter (vLLM rejects `num_speculative_tokens: 0`) and the default boot really does carry MTP=1 for this family.

If `MTP=0` reads `maxlogp=0, streams differ 0/16`, this stops being a bug hunt and becomes a trade the user makes
with their eyes open: 89.2 % draft acceptance against answer stability.

## A GitHub sweep on this family and this card: one of our own records about the pinned wheel was wrong, a new gate says the serve is not greedy-reproducible (13/48), and four upstream items are named as the throughput gap

No window taken -- this was reading plus live-serve probing. Three outcomes.

**1. `vllm#62675` (PLE n-gram padding for piecewise graph replays) IS in the pinned wheel.** Two of our notes say
it is missing (`notes/bug-causal-conv1d-oob.md`, `notes/qwen4-35b-a3b.md`) and the launcher used that as the
reason to keep `CTX=1m` eager. The installed build disagrees: `vllm/models/qwen4_exp/amd/model_state.py` sizes and
refreshes `ngram_context` and `ple_query_start_loc` to `input_batch.num_reqs_after_padding`, the post-fix form
(merged upstream 2026-11-08). The guard now reads "never booted at that depth", not "blocked by a patch gap", and
the note/test comments that repeated the old claim were corrected rather than left as folklore.

**2. New gate `bench/ple_history_gate.py` -- and it found something worse than what it was looking for.** Its
first version shared one filler across probes and reported 14/48 "changed" answers in the *control*; that was my
error (run 2 is a prefix-cache hit where run 1 was a miss), and it is documented in the file so nobody repeats
it. Fixed -- unique-per-probe, stable-across-runs haystacks plus a warmup pass -- the burst adds nothing
(**13/48** control vs **14/48** after a 16-way burst): no history dependence, no PLE stale tail. But the control
alone moves 13 of 48 greedy answers: same prompt, same server state, twice in a row, different sentence. That is
gate **G11**, open, and the next window owes it two restarts (MTP=0, then eager) to attribute. Suspect MoE
routing/GEMM borderline top-k flips, not attention.

**3. Four named upstream levers, quoted not measured:**
* **vllm#71659 "[Model] Add Qwen4 MoE"** (open, +5,437/-836) adds `qwen4_moe` natively on top of Qwen4Exp -- what
  our shim fakes -- plus `qwen4` reasoning/tool parsers (our G8 becomes a parser name), **AITER QSA indexer
  scoring and fused GDN prefill on AMD**, NVFP4 QSA KV (NVIDIA-only), new `csrc/qwen4_exp/` kernels.
* **AITER is not installed here** (`find_spec('aiter')` false) while AMD's own CI for **gfx1201** runs GPQA with
  and without it (#71689) and AITER is landing gfx1201 attention configs (aiter#9015) and fused_moe fixes (#7558).
* **#66130 FlyDSL MXFP4 linear for gfx1200/gfx1201** (dense linears, needs FlyDSL >= 0.4.0, reported passing on an
  R9700) -- a Flash-Next-pack lever.
* **#71090** gfx11 RDNA serving fixes include a **gfx120x QuickReduce descriptor** correctness fix and
  **prefix_prefill unroll=1 above head 128 (1.4-1.5x at head 192/256)** -- our QSA head_dim is 256, and our wheel
  still ships that autotune block commented out.

Calibration from people measuring the same card: `SlyBase/vllm-sly-radiance` (hand-written MXFP4 + DFlash2 spec
decode) claims ~154 tok/s single-stream Qwen3.8-27B on one 32 GB card; `mattbucci/2x-R9700-...-sglang` reports 792
tok/s aggregate at 32 concurrent on **two** R9700 at 256K -- ~396 a card against our 35B's ~312. Their named
levers are custom MXFP4 kernels and a better draft algorithm. `boxwrench/qwen4-35b-a3b-wrench` runs this same
checkpoint as Q4_K_M on one card under llama.cpp Vulkan, which is both a quality cross-check and a fallback shape.

## G4 settled the other way round: graphs are not a risk to tolerate on this family, they are 3.8x, and 256k is now its default window

Third window (STOP 09:35:17, production answering 10:00:33 = **25.3 min**), aimed at the two things the first 35B
serve left open: the window was 32,768 where the serve it replaced ran 262,144, and gate G4 (graphs vs eager) had
never been measured on a checkpoint with an ACTIVE PLE table.

Booted both arms at `CTX=256k` and measured with `bench/probe32.sh`:

| @16 x300 | aggregate | a stream | KV pool | boot |
|---|---|---|---|---|
| eager | 329-330 tok/s | 21.4 | 2,700,483 tokens | 3.1 min |
| graphs | **1,243-1,251** | **80.3-81.2** | 2,428,333 | 4.4 min (load 41.6 -> 55.0 s) |

**3.8x** for 10 % of the KV pool, 1.56 GiB a card of graph pool and ~1.2 min of boot. The PLE piecewise-replay
shape that vllm#62675 covers -- `ple_layer_ids: [2]` active, unlike the sibling's `None` -- did not bite under
graphs at this depth: a needle at **106,094 prompt tokens** retrieved correctly in both arms (cold 106k prefill
9.81 s eager / 8.95 s graphs = ~11-12k tok/s; the same haystack re-sent took 0.62 s, so prefix caching works at
106k depth). Cost stated plainly: host RAM goes 56 -> **75.5 GiB used / 18.3 avail** with graphs, the tightest
this box has ever read.

So the family default is now `CTX:=256k` with graphs ON, and the test pins both halves (a DRY launch must carry
`--max-model-len 262144` and must NOT carry `--enforce-eager`) -- because a default that quietly falls back to 32k
is an 8x window cut nobody notices until a long request is truncated. `CTX=1m` keeps its `EAGER=1` guard: never
booted at that depth.

Two findings that will bite anyone benching this family:

* **`bench/needle_long.py` cannot size a haystack for this checkpoint.** It wants `tokenizer.json`; this pack is
  tiktoken (`tiktoken.model` + `encoding_qwen4.py`, no `tokenizer.json`, no `vocab.json`), and the fallback path
  tries `Tokenizer.from_pretrained(<local dir>)` -- i.e. it would reach for the network to count tokens for a pack
  that is on disk. Depth here was measured with the serve's own `usage.prompt_tokens` instead.
* **Exact-output parity is the wrong gate with reasoning + MTP.** At `temperature=0` content agreed on all 8 short
  probes and retrieval passed at all 3 depths across arms, but the reasoning spans did not hash-match -- not even
  between two runs of the same arm. Compare content and task pass. Related: with the reasoning parser on, a small
  `max_tokens` gives `content: ""` and `finish_reason: length` -- three of my eight probes looked broken until the
  budget went to 512. That is a serving-surface fact for clients that cap output tightly.

## Qwen4-35B-A3B is what the four cards are serving now; the two rewrites that blocked its load are questions asked per checkpoint, and a chat template turned out to be the difference between a working serve and a 400

Second window on the same gate list (STOP 08:59:59). Three boots:

1. `R9K_MTP_MLP` at its default -> `Layer mtp.layers.40.mlp.experts has no parameter 'w2_weight_packed'`. The
   draft pass re-quants the MTP experts fp8-block-128 -> MXFP4 because tcclaviger's 640-wide experts cannot shard
   by 128 at TP2; a stock-Fp8 draft MoE's parameter is `w2_weight_scale_inv`, so handing it packed MXFP4 is a load
   failure, not a variant. Host had reached 51.6 GiB used by then -- weights and the pinned table were fine.
2. `R9K_MTP_MLP=off` -> loaded clean: `Model loading took 11.43 GiB / 43.2 s` a worker, `Available KV cache
   memory: 16.82 GiB` -> `GPU KV cache size: 1,965,351 tokens`, and `/v1/completions` answered like a model with
   real bytes: `The capital of France is Paris…`, `17*23 =` -> ` 391`.
3. `/v1/chat/completions` 400'd: *"you must provide a chat template"*. That is gate **G8**, and it is not the
   remote-code story this file expected: the pack ships its template ONLY under `tokenizer-compat/` (no top-level
   `chat_template.jinja`), and the tokenizer vLLM builds with no remote code (`TokenizersBackend`, vocab 248,077)
   carries none -- while `trust_remote_code=True`'s `Qwen4Tokenizer` (248,320) *also* carries none. The launcher
   now defaults `--chat-template $MODEL/tokenizer-compat/chat_template.jinja` for `FAM=qwen4moe`; the compose step
   links that subdir, so it resolves from the composed dir.

Both rewrites -- the scale rename and the MTP pack-up -- are now predicates in `r9700_vllm/utils/scales.py`
keyed on the resolved quant, with raw-env overrides (`R9K_SCALE_RENAME=0/1`, `R9K_MTP_MLP=mxfp4|off`) so a gate
can run either arm. Production stayed safe while that changed: the Flash-Next pack resolves
`compressed-tensors`, so it gets both rewrites exactly as before; the 35B resolves `fp8`, so it gets neither.
`tests/test_scale_rename.py` grew the MXFP4 half (30 checks) and `tests/test_qwen4moe_shim.py` now DRY-runs the
launcher against a fake pack: the `--chat-template` flag must be present when the pack has a template and must not
be invented when it does not.

**Serving with no `R9K_*` overrides at all**, the plugin states its own decisions in the boot log:
`scale-name rewrite ... OFF for the target pass (resolved quant='fp8')`, same for the draft, and
`MTP expert re-quant fp8-block128 -> MXFP4 is OFF (resolved quant='fp8', R9K_MTP_MLP='')`. Config:
`CTX=32k` / `--max-model-len 32768`, `NSEQ=16`, `MTP=1`, `--enforce-eager`, served name `Qwen4-35B-A3B`.

**First measured numbers for the family:** single stream **~28 tok/s** (400 tokens / 14.2 s), MTP acceptance
**215/241 = 89.2 %** at the one draft position (which settles the ledger's "start at MTP=0, measure acceptance at
1" for 1), **30.5 GiB a card**, host **52.3 GiB used / 41.6 avail** -- pinned PLE 19.08 of it, the rest page cache
over 56 GiB of shards, which is why this file's ~38 GiB host estimate read low by ~14 GiB.

**Said plainly, because it is a real regression:** the serve this replaced ran `--max-model-len 262,144`; this one
is 32,768, and neither 256k nor 1m has ever been booted on this family. The window and G4's graphs question are
the next window's agenda.

**Downtime for the day:** 08:20:24-08:35:08 and 08:59:59-09:22:11 = ~29 min.

## The 35B's first gate run costs 14.5 minutes of production, a console script that had been missing for two days, and a rename this repo wrote for a different pack

Took the window to run `notes/qwen4-35b-a3b.md`'s checklist on the box. `Qwen/Qwen4-35B-A3B-FP8` (56.05 GiB, 33
shards) pulled, composed through `tools/qwen4moe-shim.py`, and booted. What came out:

**G1 (arch wiring, `--load-format dummy`) is green.** The composed dir resolves to the stock classes
(`transformers...Qwen4ExpConfig/Qwen4ExpTextConfig/Qwen4ExpVisionConfig`, `architectures
['Qwen4ExpForConditionalGeneration']`), the plugin attaches through the stock class names as designed, and the
boot log settles the question this file left open about the 10M-row n-gram table:

```
Resolved Engram configuration: EngramConfig(cpu_offload=True, ...)
Initialized AMD PLE embedding ...ngram_embedding: quantization_method=Qwen4ExpPLEFp8EmbeddingMethod,
    weight_dtype=torch.float8_e4m3fn, weight_device=cpu, pinned=True        (all four ranks)
Model loading took 11.4 GiB memory and 34.4 s          a worker
Available KV cache memory: 16.97 GiB -> GPU KV cache size: 1,982,099 tokens  (60.49x at 32k)
/v1/models -> ['Qwen4-35B-A3B']                                              one name, no alias
```

so the PLE table is pinned host by vLLM's own default (no flag passed), and the measured KV is **8.97 KiB/token a
rank** against the 10.2 KB this file estimated. Two of this file's own numbers were wrong: the fp8 n-gram table is
**19.08 GiB** (128 shards of `[1,250,028 x 128]` F8_E4M3 = 20,480,458,752 elements at 1 B; 4.77 GiB a rank), not
20.5; and "head_dim 256 (Flash-Next: 128)" is backwards -- the pack this box serves every day declares
`head_dim: 256`, the 128 is GDN's. Also new: `config.json` carries no `auto_map`, but `tokenizer_config.json` and
`processor_config.json` do (`Qwen4Tokenizer`, `Qwen4VLProcessor`), and the launcher only adds `--trust-remote-code`
for `FAM=nemotronh` -- gate G8.

**G2 (real load) failed, and it was ours.** The pack names its expert scales
`...experts.N.gate_proj.weight_scale_inv`; `r9700_vllm/models/qwen4_exp.py` rewrote every `.weight_scale_inv` to
`.weight_scale` **unconditionally**, a compat rename written for the tcclaviger Flash-Next packs whose layers are
compressed-tensors. Stock `Fp8Config` with `weight_block_size` builds `w13_weight_scale_inv` and
`w2_weight_scale_inv`, so the stream arrived with a name no parameter had:

```
AttributeError: Layer language_model.model.layers.0.mlp.experts has no parameter 'w13_weight_scale'
  for checkpoint weight 'language_model.model.layers.0.mlp.experts.0.gate_proj.weight_scale'
```

four workers, after the 56 GiB had already been read off disk. The policy is now `r9700_vllm/utils/scales.py`
(vllm-free, so `tests/test_scale_rename.py` runs on stdlib alone -- 19 checks), keyed on the engine's resolved
quant: `fp8`/`deepseek_v4_fp8` (read off this wheel's registry, and the test re-derives that list from the wheel
when one is importable, skipping rather than passing when none is) keep the checkpoint's own names; everything
else keeps the historical rename. Production provably unchanged: the live serve resolves
`quantization=compressed-tensors` -> rename ON; the 35B resolves `quantization=fp8` -> OFF. `R9K_SCALE_RENAME=0/1`
forces either arm for a paired run; the draft pass (`mtp_weights`) asks the same question.

**And the landmine under it.** The first relaunch in two days died at `exec` with `No such file or directory`:
`~/venv-r9700/bin/vllm` had been gone since 2026-12-02 01:43 -- the `cp -al` + `pip uninstall` incident recorded in
`notes/upstream-0.34-audit.md` removed **both** paths the dist RECORD lists, the restore put back the package and
nobody regenerated the script, and a running engine never calls the launcher again. Recovered byte-identically
against the RECORD (190 bytes, sha256 `74061828...4792`), the audit snippet is now in that note, and
`serve/native-flashnext.sh` refuses in pre-flight (before `STOP`, before the recipe file, before `exec`), telling
package-gone from script-gone. Rehearsed both ways on the box.

**Window:** STOP 08:20:24 -> production answering 08:35:08 = **14.5 min** (dummy boot + failed real load + the venv
recovery inside it + restore). One thing logged for next time and not yet explained: the restored production
reports `811,623 tokens / 5.99 GiB a card` at util 0.96 where `notes/native-4xr9700.md` records 892-915k.

**And the suite was already red on this box, from the merge, not from any of the above.** `tests/test_webui.py`
(the perception-URL check that arrived with the audio-endpoint commit) reads the port map as
`. serve/lib/localenv.sh; . serve/lib/ports.sh; r9k_port PERCEPT` and wants a digit; `localenv.sh` prints its
"local env: ..." notice on **stdout**, so on any box that has `~/.config/r9700-stack/native.env` the answer is
`local env: ...\n8095` -- not a digit, and the About page's front URL renders empty. The notice goes to stderr
now: a source-then-echo caller captures stdout as a value, and no launcher captures it (its own log carries both
streams, so the line is still printed exactly once per process tree). Rehearsed: that command answers `8095`,
`DRY=1` still says `local env:` once.

## a request that sends no max_tokens was granted the rest of the window; a launch knob now caps what a request may commit

Stock vLLM's default commitment for a request is **the rest of the window**: four arrived on 2026-11-16 with
prompt 515-532, were each granted **261,612-261,629 tokens**, each ran 3,196-4,214 s at `finish_reason=length`,
and 1,046,516 tokens of resident rows in a 902,153-token pool took aggregate decode down to 8.9-51.7 tok/s
(`serve/gateway.py:136-143`). The door's own docstring had already named that fix and ruled itself out of doing
it -- token arithmetic is what the engine can do and a byte pipe cannot (`serve/gateway.py:441-444`). This is the
engine-side knob: `serve/native-flashnext.sh` now passes

```bash
--override-generation-config '{"max_new_tokens": 8192}'   # MAX_NEW_TOKENS=; 0 puts no flag on the line at all
```

and vLLM folds it in as a hard `min()` (`config/model.py:1869-1887` carries the name, `serve/utils/api_utils.py:195-204`
folds it) -- so it clamps the client that sends nothing **and** the client that asks for 200k, on
`/v1/completions` and `/v1/chat/completions` alike, with no request body ever read in this stack. 8,192 is the
only judgement in the change, and it sits above the longest legitimate ask this box has measured: the 3,000-word
essay benches (~6k tokens once thinking is counted, `bench/ds41/ledger/workload.py:18`) and the OCR paths, which
cap themselves at 800 (`bench/mm_ocr_ab.py:147`). What it buys is wall clock: an uncapped collapse now ends in
seconds with a visible `finish_reason=length`, not in hours with a wedged pool.

The three faces that must not drift are wired: `tools/recipe-check.py` counts the flag (`JSON_FLAGS`) and the
knob (`OPERATOR_KNOBS`) so a serve left running from a probe of it cannot look like production -- with 0 and
"flag absent" normalised to the same state -- and the Monitor's restart hint replays `MAX_NEW_TOKENS` from the
meta, because a hint that omits it silently restores an uncapped serve while the page describes a clamped one.
`tests/test_webui.py` pins the gate in all four directions and both spellings of "cap off"; on a box without
the machine-local `native.env` that file dies before reaching those pins (as it does at this revision), so the
pins ride here **unproven on this machine**, not proven green.

**The number and the clamp are in the tree, and neither has run on the box.** The three tests that confirm or
drop 8,192 are P1's (a) no-`max_tokens` request ends at 8,192 with `usage.completion_tokens == 8192`, (b) a
request that asks for 200k meets the same clamp, (c) the 3,000-word essay bench unchanged -- **drop the cap if
(c) regresses** (`notes/repetition-loop-proposals.md`); the queue and the analysis behind it are in
`notes/repetition-loop-{defenses,proposals}.md`.

## the Monitor's CPU sidecar row becomes one line per sidecar

The two CPU serves sat on the first screen as two cards in a content-sized row, and the row's own CSS comment
recorded what that measured: two tracks of **661/661 px** at a 1400 px viewport -- each card about two thirds
air (`tests/measure-monitor.mjs` Q4 called it "a hole inside the card" when it was 4-up, and auto-fit shrunk
the hole without closing it). The operator's word was to put the sidecars on one line each. That is what the row
is now: one column, and each card a flex row on one shared baseline --

```
● /v1/embeddings · CPU   1,112 tok/s   · -t 15 · -c 8192   · busy 0.0 · def 0.0   · rss 1.54 · host 85.3
● /v1/rerank · CPU       1,014 tok/s   · -t 16 · -c 4096   · busy 1.0 · def 0.0   · rss 1.12 · host 85.3
```

The five parts ride on fixed flex bases (name 216 px, rate 120 px, each slot 148 px, the last growing to the
right edge) so the two lines form a ladder the eye can read across, and -- the page's own rule for number lines
-- a number that changes width moves nothing around it. The middle dot between the parts is printed in CSS
(`\00b7`), not typed into the markup. Past a part's base it ellipsizes and the full text rides in its title, like
every slot elsewhere on the page; below the 980 px breakpoint the parts wrap onto a second line rather than
ellipsize a whole measurement away. Nothing about what the row says changed: same watcher numbers, same
per-entry hiding rule (a box running one serve hides the other's line), same "not drawn here" note outside the
section, same ids -- which is why the JS is untouched apart from one comment, and the change is CSS plus one
class removed from two elements.

Honesty about the geometry: puppeteer is not installed on this machine, so the AFTER widths above are CSS
arithmetic (bases + gaps inside a 1294 px line), not a re-measurement; the 661/661 before is the file's own
recorded browser measurement. `tests/test_webui.py` pins the new shape in source -- one column, baseline flex
row, middle-dot separator, no `slot--lead` border cut through the line -- and its hole rule now names the two
honest shapes for a short row: tracks sized by contents (auto-fit) or one line per item (one column). The
render harness gained a per-entry sidecar check in the gate row's style: the line is FILLED while
`/api/sidecars` answers for that sidecar, HIDDEN while it does not, and no part of a visible line holds a
placeholder the page never wrote.

## the perception layer gets a URL: two OpenAI audio endpoints that wake a model per request and say what that costs

The layer has been reachable one way since it shipped: `TASK=asr INPUT=clip.wav bash serve/percept.sh`. That is the
right shape for a layer that should hold nothing between files, and it is not something LiteLLM, the OpenAI SDK, or
any other client that speaks a base URL can use. So there is an HTTP front now: `serve/percept-api.py`, started by
`serve/percept-api.sh` (same shape as `serve/percept-watch.sh`), on the port map's new `PERCEPT` row (**:8095**,
loopback), in `serve/sidecars.sh`'s `auto` group and stopped by `stop.sh`. `serve/gateway.py` routes
`/v1/audio/transcriptions` and `/v1/audio/speech` to it -- exact paths, not a `/v1/audio/` prefix, so a typo like
`/v1/audio/transcriptions-x` still gets the engine's 404 rather than a 404 from a server the client has never heard
of. It owns no model, no cores and no state between requests: each request shells to `serve/percept.sh`
(`TASK=asr|tts`, `INPUT`/`TEXT`/`OUT`/`OUT_TXT`/`LOG`/`JOURNAL`), which stays the one owner of the core pinning,
the mmap-first model paths, the `MemAvailable` floor, binary resolution and the run journal. A resident model
server would have been a second copy of that list, and a copy is what goes stale.

What a reader can do that they could not before: point a proxy at the box and transcribe or synthesize, from
another machine, without anyone logging in to run a command.

```bash
curl -s http://<box>:8080/v1/audio/transcriptions -F file=@clip.wav -F model=sensevoice   # -> {"text": "..."}
curl -s http://<box>:8080/v1/audio/speech -H 'Content-Type: application/json' \
     -d '{"model":"matcha-zh","input":"开放时间早上九点至下午五点。"}' --output speech.wav
```

The address in both lines is the door's, never the front's: the front binds loopback. On this box that door is
**:8080** -- the port map and `serve/gateway.sh` both land there, and a box runs a door at all only if its
machine-local file declares `GATEWAY_PORT` (`serve/lib/ports.sh` gives `DOOR` no repo default on purpose).
`serve/gateway.py`'s own 18080 is a fallback for a box that declares nothing, so dial the port `GATEWAY_PORT` says,
which is what the About page does: it prints the origin it was served from rather than a number this file typed.

The ids are the launcher's own (`sensevoice` / `firered` / `aed` / `auto`, and `matcha-zh` for TTS; `whisper-1`,
`tts-1`, `tts-1-1106` accepted as aliases and not listed by `/v1/models`, because a listing that showed both would
make one capability look like two), and an id this front does not answer is refused with the list of the ones it
does -- a front that quietly ran `sensevoice` for a config that said `aed` would report accuracy the box never paid
for.

**The cost, stated rather than discovered.** Nothing is resident between requests, so every request pays the model
wake: 237 MB read for the SenseVoice row, 776 MB for the firered row, 1.2 GB for the aed one. 432.3 s of real
speech is **81 s** on the sensevoice row (5.3× realtime) and **348 s** on the aed row; TTS is 7.2 s of speech in
1.64 s (4.4×), out as a 22.05 kHz mono wav. There is no streaming and no partial result -- the answer is the whole
transcript when the run ends -- so a client with a 60-second HTTP timeout gives up on a long file while the run
continues, and the run still writes its ledger row. One `asr` run and one `tts` run at a time (asr and tts share
cores 64-79, diarize owns 48-63); the launcher owns no lock, so a busy family queues a bounded number of requests
and then answers **429 with `Retry-After`** rather than letting two runs halve each other's throughput.

Fields the real API offers that this front cannot honour are accepted, named back in `X-R9K-Ignored` and listed by
the front's root answer under `accepted_but_ignored` instead of being silently dropped: `voice` (one speaker:
`matcha-icefall-zh-baker`, SID=0) and `speed` (the launcher passes no `--speed` to `sherpa-onnx-offline-tts`) on
TTS; `language` (SenseVoice tags the language itself) and `prompt` (no decoding prompt exists in the sherpa path)
on ASR. `response_format` is `json|text` for ASR (`verbose_json` refused -- `TASK=align` is parked, sherpa's
aligner is GMM/MFA with no Chinese lexicon), and the VAD segment bounds are stripped in **both** of those: which
one a caller picks changes how the text is wrapped, not what it reads, and the timestamped form stays only in the
run's artifact. TTS takes `wav|pcm` (`mp3`/`aac` refused -- the model emits a wav and this layer owns no encoder).
A PCM16 mono WAV goes to the launcher untouched; anything else is ffmpeg'd to 16 kHz mono, because the launcher's
rate probe is Python's `wave` and reports "unknown" for mp3/flac/m4a -- and the ffmpeg is the front's own
dependency, so a box without it answers a non-WAV upload with a 415 that names the format rather than a decode of
garbage.

LiteLLM, checked against its own docs on 2026-12-03: an audio-transcription deployment is registered with
`model_info: {mode: audio_transcription}`, the curl form is `--form 'file=@…' --form 'model="…"'`, and for the
OpenAI-SDK path `api_base` must end in `/v1`. This repo already measured the `mode` line's other half on litellm
1.109.1 (the 2026-11-15 embedding entry): without `model_info.mode` the calls still work, but the proxy
health-checks the deployment with a chat completion and the engine answers that the model does not exist -- and the
audio front, which answers two audio paths and 404s everything else, is the same shape of answer to the same probe,
so an ASR deployment without its `mode` reads as broken in the proxy while it is serving. For text-to-speech the
docs give `model: openai/tts-1-1106` with an `api_key` and spell no `mode:` anywhere, so the TTS row says exactly
that and invents nothing. Registration and the worked curl lines are in `serve/cpu-sidecars.md`
("HTTP front (:8095)"), which also now carries `PERCEPT 8095` in the port-map line.

## Looped Qwen3.8-Flash-Next gets re-scored from its own published traces and stays out: the technique is real, and it spends the one thing we do not have

Asked whether `alesha-pro/Strata@feat/looped-qwen4exp` plus `alesha-pro/Looped-Qwen3.8-Flash-Next` is worth bringing
in. It is not a retrain: a **268 MB FP32 overlay** (70.2M params, 0.056 % of base) that runs layers **16..31** of
Qwen3.8-Flash-Next more than once (`T=1..8`, `T=2` = 48 layers behaving as 64), plus a real `vllm.general_plugins`
package whose `SlicedLoRALinear` wraps vLLM's own parallel linears and proxies `quant_method` -- so it stacks on a
quantized checkpoint instead of fighting it. MIT, 0.33 GB total, and it publishes **731 x 2 per-item eval traces**,
which makes its claim checkable. So we checked it (zero GPU):

```
livecodebench_v6       n=175  136 -> 150   +18/-4   z=2.98     (their +8.00 pp: real)
humaneval_plus_direct  n=164  138 -> 131   +1/-8    z=2.33     (their -4.27 pp: also real)
humaneval_plus_think   n=164  135 -> 136   +5/-4    z=0.33     (noise)
their aggregate        +29/-22                       z=0.98    (not distinguishable from noise)
```

Token/truncation claims reproduce too (direct 250.8 -> 220.6 avg, LCB 26,116 -> 17,379, 64k caps 30 -> 11). Read the
shape, not the headline: a long-horizon-coding specialist that regresses on short direct answers, and their own
wall-clock columns show the -34 % token saving does **not** repay 33 % more compute per token when outputs are short
(HumanEval+ wall +74 % think, +61 % direct, against LCB -5.1 %).

Cost on our line (Expected, arithmetic on `notes/decode-step.md`): `T=2` is +33 % of ~12.5 ms of per-layer work =
**+4.1 ms on a 16.4 ms step**, about -25 % tok/s; and the plugin's `WeightsMapper` maps `"mtp.": None` -- **the looped
model has no drafter at all**, so our `num_speculative_tokens=2` goes with it (their Strata engine needed explicit
`dflash_bridges` at layers [5,15,25,35,45] to keep drafting alive under a loop; nobody has done that for vLLM's MTP).
Stacked: ~2.5-3x slower per token than the line we run.

Version was not the blocker, and that is worth writing down because it refutes an assumption: with the package merely
on `PYTHONPATH` (no install, devices hidden), `build_qwen4_exp_classes()` binds fine under **both** our interpreters --

```
LoopedQwen4ExpModel -> vllm.models.qwen4_exp.amd.model.Qwen4ExpModel   (0.32.0+rocm723 and 0.34.0+rocm100)
```

-- i.e. it takes their ROCm branch and lands on the stock class our own plugin wraps. Which is the actual problem:
`R9kQwen4ExpForCausalLM` contributes `construction_scope()`, ten installers (qsa, ple_conv, hc, router, hc_mix,
shared, route, fold, pipe, memsnap), the checkpoint-name compat, the quantized heads and three GDN state-sizing
classmethods, and the looped container defines none of it. A faithful port is ~40 lines **plus** re-validating ten
installers against a trunk whose layers now run more than once.

**Decision: not introduced.** `notes/looped-qwen38-flash-next.md` keeps the recipe (`ckpt_final.json` verbatim), the
re-score (with the exact command, since their traces are public), the cost arithmetic and the port inventory, so a
future 0.34/ROCm-10 window can run it as a *third arm* -- `T=1` with `VLLM_LOOPED_CKPT=none` as the identity control
first, long generations only, MTP off and reported separately.

## vLLM 0.34.0 gets audited against this box without touching a card, and the one thing that broke was my own command

0.34.0 shipped 2026-11-16 and the pin is still `0.32.0+rocm723`. The last release audit (`notes/vllm-0.33.md`) was a
hand-read 107-commit diff. This one is a command: **`tools/vllm-compat-probe.py`** imports each of the 18 things
`r9700_vllm.register()` attaches, one piece per process, with `HIP_VISIBLE_DEVICES`/`CUDA_VISIBLE_DEVICES` forced
empty -- because the engine holds all four cards at 0.96 and this box has a documented amdgpu SVM / GPU-fence wedge
(`notes/load-oom-svm-wedge.md`). With `--apply` it also calls each piece's own `register()`/`patch()`/`install()` and
keeps the `r9700:` stderr line explaining a refusal, which is where the finding lives. Run twice and read the rows
that change; the hidden-device confound is identical on both sides.

Staging was `cp -al ~/venv-r9700 ~/venv-034` (2.7 s, no disk) plus the release wheel, which is not where the index
says it is (`/rocm/0.34.0/rocm100/vllm/` 404s; the file lives under the commit directory
`/rocm/62d4bc3c.../rocm100-wheels/`). Then:

```
~/venv-034/bin/pip uninstall -y -q vllm        # deleted vllm from ~/venv-r9700
```

A copied venv's console scripts still carry the **shebang of the venv that made them**, so that pip resolved the
production `site-packages`. One `cp -al` restored the tree from the clone's hard links; verified by `import vllm`
(0.32.0), identical `_C` / `_C_stable_libtorch` byte sizes, and the running engine never restarted or blinked.
**In a copied venv, only `<venv>/bin/python -m pip` is safe** -- `sys.prefix` comes from `pyvenv.cfg` and is right,
the script shebang is not.

What the audit says (`notes/upstream-0.34-audit.md`, production engine up the whole time):

- 0.34.0+rocm100 **imports clean against the torch we already have** (`2.13.0+git733fca1`, `torch.version.hip`
  7.2.53211): `_C`, `_C_stable_libtorch` and our `R9700Platform` plugin all load. Loads is not serves.
- **18/18 pieces import clean on both vLLMs.** Exactly one verdict changes: `spec/mtp_rocm.py` declines on 0.34 --
  `vllm.v1.spec_decode.llm_base_proposer` is gone, and `allowed_attn_types` appears nowhere in the 0.34 tree, so the
  ROCm-only allowlist the patch appended to is gone with the spec-decode rewrite. Either our patch retires (the
  restriction went with it) or `num_speculative_tokens=2` fails at setup on 0.34; only a launch says which.
- `compat/mm_last_turn` declined at first for a reason that was not vLLM moving: 0.34 makes `orjson>=3.11.6` a hard
  dep and the chat-serving module imports it. With orjson present it applies at the same seam
  (`render_chat_request`, line 258 -> 265) -- that patch is what keeps a history-replaying client from re-encoding
  every old picture and from a `400` on the turn that adds a fifth.
- **The cost of 0.34 is not in our plugin**: 98 of its requirements are already satisfied (transformers, numba,
  fastapi, an identical triton string); what is missing/mismatched is the ROCm-10 Python stack --
  `torch/torchaudio/torchvision ==2.13.0+rocm10.0.0`, `rocm-sdk-device-gfx1201`, `amdsmi 27`, `amd-aiter 0.1.28.post1`
  (0.62 GB), `runai-model-streamer 0.17.1`. This box runs a ROCm-7.2 Python userspace on a ROCm-10.1 system and a
  7.1.9 KMD today, so `+rocm100` is a Python-side ROCm migration, not a wheel swap.
- Verdict: **pin stays**. Port work is two lines plus a dep; the gate's "untested on 0.34.0" warning printed on every
  0.34 row and must stay un-satisfied until a launch validates it. Machine state left behind: `~/venv-034`.

`tests/test_vllm_compat_probe.py` (9 checks, no vLLM needed): the table may not name a module that is gone, may not
fall behind `register()`, must hide every card from its own subprocesses, and must not count "apply function returns
None" among the patches that declined.

## the perception dot stops calling a 7-hour-old benchmark accident the same red as "the last thing I tried failed"

Asked why the Perception card showed a red dot, the answer was one line in the page:

```js
if (per.fail_24h) $("percept-dot").className = "dot dot--off";   // red
```

and three rows in the ledger: `rc=255`, `wall=0.01 s`, all at 12-01 08:26, on `aishell4/.../slices/0006,0054,0109`.
0.01 s of wall with rc 255 is sherpa never having started -- the run where `serve/percept.sh` was edited while a
benchmark was exec'ing it per item. The newest run (12:53) was `rc=0`. So the dot was accurate and useless: it could
not tell "the layer is refusing now" from "something failed earlier today".

**The rule moved into the aggregation** (`state_of()` in `serve/lib/percept-stats.py`), because the Monitor and the
layer's own page must not hold two versions of it:

```
off    the newest run failed, or a failure landed inside the last 60 min      -> red
warn   failures exist in the 24 h window but the newest run answered; or nothing ran at all
live   runs in 24 h, none failed
idle   no run in 24 h            (an on-demand layer being idle is not a fault)
```

The summary now carries the numbers that let each surface say it in its own language -- `state`, `state_why` (Latin,
for the web font), `last_rc`, `fail_60m`, `fail_newest_age_h` -- and `serve/percept-watch.py` composes the Chinese
sentence from those fields instead of pasting an English clause into a Chinese page:

```
:8181  dot--warn  "ledger state: warn -- 3 failure(s) in 24 h, newest 7.2 h ago; the newest run answered (rc 0)"
       slot:      "3 failed · 43 since the ledger opened · newest 7.2 h ago"
:8094  台账状态：有旧失败（24 h 内 3 条失败，最近一条在 7.2 小时前；而最新一次运行是答上了的（rc=0））
```

**A second thing the ledger was hiding:** one tts row from 06:54 carries `wall_s = -1,796,108,085,939` -- a
millisecond/second mix in an early launcher. `rc=0`, so it was not a failure; `rt` was null, so it never reached the
RTF mean; per-engine wall sums only cover asr, so it reached nothing. Four accidents, not a rule. Now `_wall()`
rejects anything negative or non-finite, every sum uses it, and the rows are counted and named:
`wall_invalid_24h: 1`, printed on both surfaces as "已从所有求和里剔除并在此点名". `rt` is deliberately untouched --
the guard is about wall, not about quietly hiding rows.

**And the two-process problem, measured rather than assumed:** the page sidecar restarted and shows `state: warn`;
the engine's own port shows red, because its plugin imported `percept-stats.py` when vLLM started hours earlier and
its payload carries no `state` at all. The page's fallback is the conservative reading (any failure in the window =
red), and the dot's title says so -- `ledger state: off -- conservative reading: this payload reports no ledger
state` -- instead of asserting a state the payload never reported. It becomes amber at the next engine restart.

Tests: 12 new in `tests/test_percept.py` (all four states from synthetic ledgers, the recency fields, the Chinese
sentence built from numbers, the negative-wall guard with sums, `rt` unaffected, `state_of` surviving a row with no
`ts`), 3 new in `tests/test_webui.py` (the dot reads `per.state`; the fallback is labelled; the failure slot carries
the age and names an unusable `wall_s`). Sweep green except one flake worth recording:
`test_gateway`'s "an answer that carries no readable id is kept as an orphan and counted" failed once with
`{capture_wanted: 3, capture_stored: 2, capture_orphan: 0}` and passed on the immediate rerun -- a
timing-dependent assertion about capture ordering, not a capture bug; recorded rather than chased by a retry loop.


## the engine restarts, and the engine's own port finally answers the two questions it had been silent on

The merged plugin page lives inside the running vLLM process, so every page change since the freshness work --
`data-assets`, versioned asset URLs, ETag/304, and the perception block -- was live on the page **sidecar** (`:8181`)
and the door (`:8080`, which proxies the sidecar) while `:8180` kept answering "no" to both. Restarted the engine to
close that gap.

Sequence, with the numbers:

```
15:21:45  door /api/gate inflight 0, engine running 0 / waiting 0   (idle: the cheap moment)
15:21:55  STOP=1 bash serve/native-flashnext.sh  -> "leftover vLLM processes after STOP: 0"
          VRAM per card 32,172,892,160 -> 59,916,288 B (the ranks really went away)
15:22:0x  DRY=1 bash serve/native-flashnext.sh   -> arg-for-arg identical to the live cmdline
          (only difference: the running process was `python3 .../bin/vllm`, the script execs `.../bin/vllm`)
15:22:12  bash serve/native-flashnext.sh         -> pid 1032098
15:25:03  /health 200                             (~2 min 51 s: 4x TP load, compile cache warm in
                                                   VLLM_CACHE_ROOT=~/vllm-native-cache, three graph-capture
                                                   rounds of 5-6 s each, "Application startup complete")
```

What landed, measured on both ports after:

```
:8180 mode=merged  assets=8538f3f46273  perception keys=17 runs24h=43 usage=6 model_rows=5
:8181 mode=observe assets=8538f3f46273  perception keys=17 runs24h=43 usage=6 model_rows=5
:8180/monitor  data-assets="8538f3f46273"  5 versioned /web refs
               monitor.js: ETag "ca7e7886d919457a5685" + no-cache -> If-None-Match 304
               ?v=ca7e7886d919 -> public, max-age=31536000, immutable
```

Functionally: engine chat 200 with content and reasoning both populated (31 tokens), `spec_decode_num_accepted_tokens_total`
moving (MTP=2 still live), `/v1/models` = `Qwen3.8` at 262,144, through the door chat/embeddings/rerank/monitor all
200, `MemAvailable` 30 GiB, and `render-monitor` BAD=0 on **both** :8181 and :8180 -- the merged page now passes the
same harness as the sidecar page.

The browser pass over `:8180` is also what shows the fleet design holding: there the sidecar and gate rows stay
hidden and the two band notes appear, naming the reason ("this port answers no /api/sidecars ... the door and the
page sidecar do"), and the two 404s happen once per page visit rather than once per tick. Leaving the fleet read out
of the engine process is the decision, not an oversight: `Hub.api` is synchronous, the plugin calls it from an async
FastAPI route, and a watcher fan-out with 4 s timeouts would park vLLM's own API-server event loop -- the exact
failure class measured at the door on 2026-11-15 (`/api/sidecars` 1245 ms -> 203 ms after moving it off the loop).
And the merged page is the page that disappears when the engine is down, which makes it the wrong place to watch the
CPU serves that outlive it.

One trap worth recording, because it cost me the engine's log for ten minutes: `serve/native-flashnext.sh` prints
`(log: $HOME/logs/vllm-HHMMSS.log)` but never redirects there -- its last line is `exec "$VENV/bin/vllm" ...`, so
the engine inherits **the caller's** stdout. `setup.py` is the caller that redirects; a hand-typed
`LOG=x bash serve/native-flashnext.sh` prints a path it will not write to. The running process's log is now at the
path its launch line promised (`~/logs/vllm-restart-1522.log`) -- `mv` of an open log is safe, the fd follows the
inode.


## the Monitor page gets re-laid out, and the biggest hole was a band that was not there at all

Asked to tidy the Monitor the same way the About page was tidied, the first act was to measure it in a browser
(`tests/measure-monitor.mjs`, optional like the About tool) rather than read the stylesheet. Five questions, each
answered with boxes: does a grid row leave a hole, do sibling cards' slot ladders land on the same y, does any slot
wrap, is any card mostly empty, and does the page error.

**The hole was not a card: it was a whole band.** The page polls `/api/sidecars` and `/api/gate`, and only
`serve/gateway.py` answered them. A Monitor on this box's page port asked for both every tick and took a 404 from
each -- **six 404s in three polls, in a console nobody reads**, while the "CPU serves sharing the port" row stayed
hidden and the gate strip too. On the machine where embed, rerank and the door are all running. So:

- `serve/lib/fleet.py` is the read: fan out to the watchers' `state.json` concurrently and off the loop, a dead
  watcher becoming an **entry with an error** rather than a missing row; `mirror_url()` for the gate, because the
  gate's counters live in the door's process and a port that does not run the door does not get to describe it;
- `serve/webui.py` answers both routes (fed by `R9K_FLEET` / `R9K_GATE_URL`, which `serve/webui.sh` builds from
  `r9k_sidecar_state` and `r9k_port DOOR` -- the same map the door builds its own list from); nothing configured
  means the routes stay unanswered, because an empty list and no route look the same to a card and mean opposite
  things to an operator;
- `serve/gateway.py` now calls the same module (`fleet.state_pairs / fetch_states / Cache`), so the door and the
  page sidecar cannot drift into two claims about the CPU serves;
- the page backs off a route that is absent (retry in 30 s) and, while it is absent, **says why the row is missing**
  in the band above where the row would have been.

Measured after: `/api/sidecars` and `/api/gate` answer 200 at :8181, the sidecar row appears (two cards at 661 px,
ladders identical), and the browser console is clean -- `errors: none` at 1400, 1100, 980 and 820 px.

**Four layout findings, all measured:**

| what the browser said | what it now is |
|---|---|
| the perception row was **one card across 1336 px** (tracks `[1336,0,0,0]`): one number, three lines, the right two thirds of the Now band empty | four 323.5 px cards -- runs / speed / which ASR answered / which rules fired -- from fields `/api/status` already carries; the `section.perception` auto-fit override is gone |
| the Now row's cards were **62% filled**: only the KV card had a waveform, and it set the row height (172.6 px) | every card has a waveform from the same history ring (`running`, `gen_tok_s`, `drafts_per_step`), each anchored at 0 so a sliver reads as a sliver; fill 88/87/87/88 |
| five slot lines in that row were `.small` **without** `.slot`, so they wrapped ("Generation" came out two lines tall at 1100 px and shifted its ladder) | all `.slot`: the page's own rule -- a fixed line that ellipsizes -- now holds for every card in a 4-up row |
| the requests panel's ten facts in three columns ended in a **248 px row inside a 765 px area** | `#req-facts>:last-child:nth-child(3n+1){grid-column:1/-1}` -- the odd item spans the row |

Two things the measurements caught in my own fixes: putting the sidecar row's "+1 watcher not drawn here" line **inside**
the section turned the row from `661/661` into `323.5 ×4` with two columns empty -- the explanation opened the hole it
was describing, so it lives outside the grid now; and the line matches payload entries **by the route they front**,
not by index, because the perception watcher arrived in the list without anything moving in the page and an index
turns a row into a claim about order.

Honest edges, still open: the gate row's second card is 72% filled rather than 100% -- the first card carries the
gate's waveform and the blob publishes no per-poll *holds* series, so the line that fills the space is a line of
counters the door already answers with (`inflight / polls / prem`), not a chart invented to fill space; the door's
own use of `fleet.py` needed a restart, which happened on 2026-12-01 at 15:11: `STOP=1 bash serve/gateway.sh &&
bash serve/gateway.sh` -- down 3 s, `sidecars=3` in its own startup line, and after it `/health` `/api/sidecars`
`/api/gate` `/monitor` `/about` all 200 through the door, `chat`/`embeddings`/`rerank` 200 with the door's key,
`/api/sidecars` answering in 20 ms off the TTL cache, and `/api/status` reached through the door carrying
`perception` and the asset fingerprint (the door forwards the page sidecar's ETag and `Cache-Control` unchanged).
What stopping the door prints: **9 `RuntimeError: coroutine ignored GeneratorExit` lines** plus "Task was destroyed
but it is pending" for the in-flight client tasks -- counted again 60 s into the new process's life, still 9, so it is
the old process's teardown and not a leak. It is what a clean `SIGTERM` looks like in this log, worth knowing before
the next time someone reads a traceback and starts a bisect; and labels in
other rows ("Decode · total this launch", "Hardware: page faults ...") wrap at the 248 px four-up width between 980
and ~1212 px -- pre-existing, recorded, not touched here.

New pins in `tests/test_webui.py`: the entry grammar and the failure-is-an-entry rule; `mirror_url` returning None
rather than synthesizing a gate; three polls collapsing into one fan-out; the sidecar answering both routes and
staying unanswered when unconfigured; the door delegating to `fleet` (with its old inline `urllib` fetch asserted
absent); the route backoff and the two band notes; four perception cards with no grid override; three new
waveforms; the five `.slot` classes; the extra-watcher line outside the grid; the facts span rule.


## the Alerts card sat in half a row because a CSS comment was written with `#`, and the rest of the page had two standards for one thing

Asked why the About page still read as untidy after the perception card was fixed, the answer was two independent
bugs with the same shape -- a rule that silently did not exist, and a rule that existed twice.

**1. The Alerts hole was a comment.** `about.css` carried

```
# Alerts is a full-width row of its own at the end: ...
.about .c-alert{order:9;grid-column:1/-1}
```

CSS has no `#` comment. The parser read `# Alerts is a full-width row of its own at the end ... .about .c-alert` as a
**selector**, matched nothing, and dropped the rule. The card ran at `order:0` with `grid-column:auto`: first item in
the grid, one column wide, leaving a **661 x 806 px hole** to its right. Nothing else about the card was wrong -- the
form, the state rows and the note were all fine. A dropped rule looks exactly like a layout decision.

**2. The paste panes had two standards.** `.code-grid` (curl, agent-config, LiteLLM) sat at a 26rem floor while
`.code-grid--percept` got a 34rem floor and the 68-character wrap cap. So the perception blocks were re-wrapped and
**the agent-config block kept a 111-character line in a 638 px pane** -- wrapping mid-token, in the block whose
caption says "paste this, edit nothing". Measured: agent-config 111, curl 78, litellm-yaml 88, litellm-py 95, in
1294 px panes that fit 175 characters and displayed half a column. One rule now, one cap, everywhere.

**3. Found while measuring:** `.ep-cell{padding-right:72px}` reserves a corner for the Copy button, but
`position:absolute;top:8px;right:8px` was written only for `.code-block`. In the family grid the button fell into
normal flow: `Qwen3.8` on one line, `Copy` on the next, left-aligned, 72 px of reserved cell beside it.

What changed:

- one `.code-grid{...}` rule for every pane on the page (floor 34rem, `grid-auto-rows:1fr`, the flex item being
  `.code-block` rather than the `pre`); the `--percept` modifier is gone;
- the LiteLLM pair moved into a `code-grid` instead of two full-width panes;
- every paste block re-wrapped at 68 characters -- and the cap is now checked against the **rendered** text in
  `tests/render-about.mjs`, so an interpolation that expands past the cap fails instead of passing a review of the
  source;
- the Alerts and This-page cards split into a state column and a control column (`.ctl-cols`, collapsing at the same
  76rem the facts pairs use), and the This-page card spans, because a half-width card at the end of the grid leaves
  another hole;
- one label track for every facts list (`--facts-label:124px` in `tokens.css`), with the labels that were too wide
  shortened -- "Upstream this page dials" -> "Dials upstream", "Root (curl, /health, /metrics)" -> "Root URL",
  "Serves behind this URL" -> "Behind this URL", "What the engine's config says" -> "Engine config says",
  "Whose command line this is" -> "Whose command line", "The running serve accepts" -> "The serve accepts", plus
  four more -- and the config dumps keeping a 16rem track, because their labels are engine keys
  ("enable_mamba_shared_prefix_checkpoint" measures 246 px and is not shortenable).

Measured after, in the browser: every grid row full at 1400 px and 1200 px (1336 and 1322 of the available width,
cards paired `model|mm`, `config|launch`); no code line wraps; no facts label wraps; all ten panes 638 px with a
widest line of 68 against a capacity of 84 (71 at the floor itself); Alerts 806 -> **496 px**, This page 414 ->
**311 px**. Sweep green: 18 test files, `render-about: ok`, `render-monitor: 0 BAD`.

New pins, because a screenshot nobody re-takes is not a regression test: every CSS line that starts with `#` must
contain a `{` (that is what separates an id selector from prose in the wrong language); the card orders and spans are
packed through the same arithmetic the browser uses, so a leftover half card fails the check rather than showing up
as a hole; there is exactly one `.code-grid{` rule and no `--percept` left in CSS or markup; `.ctl-cols` exists in
both the stylesheet and the markup; label and value lengths stay inside their tracks.

Two honest edges. On the **sidecar** port the family grid still shows one 1140 px column, because the status payload
carries no fleet block for the embed/rerank serves -- that gap is already recorded in `tests/test_webui.py`, and the
grid drops to chat alone instead of inventing columns. And shortening labels is a wording change: the harnesses now
look for the new strings, so they follow the wording rather than the meaning -- which is the same trade the
percept-usage captions already make.


## the About page's command row gets re-laid out twice: the first pass was arithmetic, the second one got a browser

**Pass one, arithmetic.** The perception call blocks landed as six columns in one auto-fit row at the existing
26rem floor. Against that floor: 416 px - 28 px of pane padding = 388 px, `pre.code` is 12px/1.6 monospace at
~7.2 px per glyph -> ~54 characters a line, and 40 of the 44 usage lines were longer (up to 104). With
`white-space: pre-wrap` and `overflow-wrap: anywhere` that is not wrapping, it is a command breaking *inside a
filename*: a pane reading `meeting.16k.diar` / `.txt` is a command nobody copies even though the Copy payload is
intact. So: hard-wrap at 60, floor 30rem, two blocks open and four behind one `details`, drop the inherited
`pre.code` `min-height: 180px`. Card height, computed by hand: ~800 px. Verdict on the box: **still not tidy.**
The arithmetic had answered the wrapping question and nothing else.

**Pass two, a browser.** puppeteer plus a Chrome headless build under `~/opt`, and because the box has no sudo,
13 `.deb`s (`libatk`, `libatk-bridge`, `libcups`, `libxcomposite/xdamage/xfixes/xrandr`, `libgbm`, `libasound`,
`libatspi`, `libavahi-client/common`, `libxi`) extracted locally and put on `LD_LIBRARY_PATH`. At a 1400 px
viewport the numbers that were actually wrong come out, and none of them were in the arithmetic:

- **panes in one row were 296.6 px against 315.8 px** -- a one-line step. Every number in that row is legal CSS;
  it still reads as a broken grid.
- the panes were 638 px wide while 60-character text filled ~60 % of each line: the tidy wrap had left a third of
  every pane empty.
- the facts list was one 170 px / 1106 px pair, so its values started at x=241 while the panes started at 53 and
  709 -- a third, unrelated column -- and short values left the whole right half of the card empty.
- of its 11 rows, one (the ledger path plus its Copy button: 442.5 px of content in a 450 px column) wrapped to
  two lines and made that row taller than its neighbour.
- **the card was 1027 px tall, not the ~800 px the previous entry asserted.**

What the fix is, and where it is pinned:

- **wrap cap 68 characters, floor 34rem.** 34rem = 544 px -> (544-28)/7.22 ~ 71 characters, and auto-fit seats two
  columns only when each clears the 544 px floor (2x544+18 = 1106 of a 1294 px inner width, i.e. viewport >=
  1212), so "two columns" implies "capacity >= 71" and a narrower column can never expose the cap. Widest line
  measured 68, capacity 84 at 1400 px: ~81 % filled, blocks 8-12 lines instead of 9-15.
- **bottoms aligned by construction**: `grid-auto-rows:1fr`, `.code-col` as a flex column, and -- the part a second
  measurement was needed to see -- `.code-block` as the flex item, not the `pre`. `flex:1` on the `pre` alone does
  nothing, because the Copy button makes `.code-block` the actual child. Measured after: 258.3/258.3 and
  239.1/239.1/239.1/239.1.
- **the facts list shares the panes' column edges**: two pairs per row, label track 124 px (widest label measures
  104.1 px, so 170 px was 66 px of slack stolen from the value column that needed it), value column 496 px, 12
  rows so the pair grid's last row is not half empty. It collapses to one pair per row at the same width the
  panes go one column (76rem), because a second pair aligned to nothing is the original defect with extra steps.
- card: **1027 px -> 776.9 px** at a 1400 px viewport.

`tests/measure-about.mjs` now carries the measurement so those numbers can be re-derived instead of trusted; it is
optional (skips with a one-line explanation when puppeteer is absent) and the sweep does not run it. The static
pins stay in `tests/test_webui.py`, which does run: the 68 cap and the 34rem floor together, the `grid-auto-rows`
plus wrapper-flex pair, the four-track 124 px facts template, values <= 62 characters when they carry a Copy
button and <= 68 otherwise, labels <= 18 characters at 124 px, an even row count, the open/folded split, and six
wired Copy buttons. Measured verdicts at 1400 / 1200 / 1100 / 860 px: rows aligned, no wrapped code line, no
wrapped facts value, `SAME EDGES` in every case. Sweep green: 18 test files, `render-about: ok`,
`render-monitor: 0 BAD`.

The lesson is narrower than "measure instead of guessing": arithmetic against the stylesheet is a claim about the
stylesheet. The wrapping diagnosis was right and survived; "tidy" was never in those numbers.

## the pages can now answer "am I the new one?", and the first answer I gave was wrong in a checkable way

Asked whether the About page had picked up the perception blocks, the honest answer took four reads on the box:
md5 the bytes the port serves against the files on disk, compare the process start against the mtimes of the
Python (import-time) and asset (per-request) files, then add "the server is current; a tab you had open before
is not". None of it was on screen. Answering it also produced a wrong claim: `curl -I` on an asset printed no
`Cache-Control`, which I recorded as "the routes send no cache header". They had been sending `no-cache` all
along -- `serve/webui.py` has no `do_HEAD`, so `curl -I` got a 501 and the grep read an error response as an
answer. A missing method and a missing header look identical to a grep.

No build step was added, because there is no bundler here and none is wanted. What was added is a content
fingerprint:

- every `/web/` reference in a served page carries `?v=<sha256 of those bytes>`, so a changed asset is a
  different URL and cannot come back from cache; a reference to a file that is not there stays unversioned, so
  the 404 that follows says what is missing instead of hiding behind a hash of nothing.
- `page()` sends an `ETag` and honours `If-None-Match` -> 304. `immutable` is granted only to a `?v=` that still
  matches the file (checked, not believed). A page load that changed nothing now costs a 304 instead of re-sending
  139 KB of `monitor.js`, 40 KB of `about.js` and three stylesheets.
- the pairing that answers the question itself: `/api/status` reports the fingerprint of the files on disk right
  now, the page carries the fingerprint it was loaded with (`<html data-assets>`), and `assetsStale()` puts a
  footer line naming both stamps when they differ. Match: silence. No fingerprint from the serve: silence,
  because "cannot tell" is not "up to date". No HTTP header can do this part -- the tab already ran the old script.
- `asset_response()` is shared with the in-serve plugin, so freshness is not one rule per port; `do_HEAD` exists
  now for the static routes, because `curl -I` is what an operator reaches for first.

`tests/test_webui.py` gains nine checks against the sidecar it starts (ETag + `no-cache`; 304 on `If-None-Match`;
every `/web/` reference versioned; matching `?v=` immutable and `?v=deadbeefcafe` not; HEAD headers with no body;
the HTML stamp equal to what `/api/status` reports -- over the keyed `/api/*` path, since the pages are open and
the API is not; both pages calling the comparator; and two unit checks that a missing asset is left unversioned
and that the stamp follows the bytes rather than the name). `tests/render-about.mjs` and `tests/render-monitor.mjs`
drive the pairing both ways. Live: the sidecar on `:8181` serves ETag\'d, versioned assets and reports the
fingerprint; the engine\'s own port (`:8180`, merged mode) does not yet, because that page code lives inside the
running vLLM process and restarting the engine was never on the table for a page change -- the full account,
including what that silence means, is in notes/webui.md.


## the About page finally says how to call the models that take no request

The About page answers "how do I call this box" for the engine, the embedder and the reranker — three curl blocks,
a LiteLLM pair, an agent config. The perception layer has no port, so the page had nothing at all about diarize,
asr, tts, `aed`, or the punctuation pass: a reader who has never run the launcher cannot guess `TASK=asr
ASR_ENGINE=aed INPUT=clip.wav`, and cannot guess which of the four ASR rows to ask for. Six copy blocks now sit under
the curl blocks — diarize (with the clustering flag and both measured outcomes), asr default (the VAD rule, `PUNCT=0`),
the hard-cases row (`aed`, with `firered` and `auto` next to it as the measured losers), TTS, the meeting recipe end
to end, and one block of every knob — each carrying the measured cost in its own comments (10.3x diarize, CER 7.4 %
against 15.1 %, 82.5 % reach at ±5 s, 4.4x TTS).

- **`serve/lib/percept-usage.py` holds the commands; `serve/lib/percept-models.py` holds the file table.** Both are
  read by three surfaces now: the layer's own page (`:8094`), the About page, and the Monitor's perception card.
  The table moved out of `serve/percept-watch.py` rather than being re-typed, keeping the two rules it learned the
  hard way (first launcher assignment wins; cores are read from the task's own branch), and the model sizes on the
  page come from `stat()` so a model fetched after the serve started changes the page instead of making it stale.
  A group that is absent is stated **inside its own command block** — a command that would refuse, printed without a
  word, reads as a broken box rather than as a capability this box lacks.
- `asr-auto.py`'s recipe became **data**: `MEETING_DIAR_EXTRA` / `MEETING_ASR_ENGINE`, from which the Chinese recipe
  sentence and the Latin command blocks are both built. Two renderings were forced by a font: the web assets ship a
  Latin subset, so the About page cannot print the Chinese sentence, and its TTS example is a placeholder rather
  than a Mandarin sentence.
- Two new kinds of check: `tests/render-about.mjs` now rejects the rendered page if the knobs block advertises a
  variable `serve/percept.sh` does not read, or if a Copy button carries something other than what is on screen;
  and `tests/test_webui.py` fails if the page types a command of its own, if a block the module emits has no column
  or button in the markup, or if any runtime string needs a glyph the subset lacks — the static glyph check cannot
  see runtime strings, which is exactly how this card could have arrived full of boxes.
- The About grid gained a full-width row (`section.c-percept`) placed directly under Connect, because both answer
  "how do I call this thing" and neither answers the other. The height accounting in that stylesheet's comment is
  now explicitly marked stale rather than quietly restated.


## the perception layer gets a live surface on the Monitor, and the ledger arithmetic stays one file

Asked whether the meeting/retrieval runs have real-time metrics, the honest answer was *yes, on `:8094`, and they are
all `rt`* — the engine-port Monitor had nothing for this layer at all, and the layer is on demand, so there is no port
to poll between files. What was missing was not a rate; it was the three measured facts that were being acted on. The
ledger cards now carry them:

```
24 h per engine:   sensevoice 18 (rt 2.6x, 131 s audio / 19 s wall, 3 fails) - firered 1 - not recorded 4
auto escalated:    0 in 24 h        VAD taken: decoded directly 2 / through VAD 0        tags: yue x2
```

- **per engine, counting the engine that ANSWERED** (7-25 CER points per accent group between the profiles, so "which
  one is answering" is not a detail); **`auto` escalations**, which is a cost readout — measured on this box the rule
  fires on everything, so a rising count is the bug rather than the feature; **the VAD choice** (40 CER points on
  meeting slices); and the recognizer's own language tags, which were the diagnosis for the far-field speaker. A row
  that predates those fields renders as `not recorded` / `未记录（旧行）` instead of `?`.
- **The arithmetic moves to `serve/lib/percept-stats.py`** and both surfaces read it from there: the layer's own page
  (`:8094`) and a new perception card on the Monitor on the engine's port (`:8181`). That card rides `GET /api/status`
  — the payload the page already polls, so no new endpoint and no extra poll — and it keeps answering when the engine
  is unreachable, because the CPU layer does not depend on the GPU one. Its link is built from the port map
  (`PERCEPT_PAGE`, from `PERCEPT_WATCH`), never guessed. Extracting the shared module made the truncation case
  explicit: the launcher appends with `>>`, so a half-written last line is expected, and the reader skips that line
  rather than losing the ledger.
- **the meeting recipe gets the same one-source shape as the recommendation**: `asr-auto.py --recipe` (the constant
  names `DIAR_EXTRA=--clustering.cluster-threshold=0.9` and `ASR_ENGINE=aed`), printed by `sidecars.sh STATUS` and by
  the page, so forgetting either flag stops being silent.
- Two things the tests caught on the way, both worth keeping as rules: the Monitor's web assets are **Latin-only** —
  the body font ships a Latin subset, so a CJK string in `monitor.js`/`monitor.html` draws a missing-glyph box (the
  glyph check flagged 90 code points at once). The shared module therefore keeps the *data* value language-neutral
  (`"unknown"`) and each surface labels it in its own language. And a one-card row inside a fixed 4-up grid reads as
  three missing serves, so that row is sized by its contents in CSS.
- Tests pin the arithmetic (per-engine counts, escalation attributed to what answered, the unknown-row case, a
  truncated line costing one row and not the ledger, the Chinese surface labelling while the data key stays Latin) and
  the direction of the wiring (STATUS asks `asr-auto.py`; it does not carry a copied sentence). `serve/webui.py`'s
  payload gains the summary, checked against a synthetic ledger and against a box that has never run the layer.


## the cut bars go from nearly-no-op to the default, because both ASR profiles measured the same direction and neither regressed

The previous entry introduced the silence cuts with strict bars and reported honestly that they barely fired: on a
39-minute far-field meeting, 25 dB relative / −40 dBFS absolute finds **1 cut in the 24 segments over 20 s**, so the
measured effect of that default was one segment. Loosening to 15 dB / −30 dBFS finds 39 cuts in 21 of them, and the
whole pipeline was then re-run on both profiles — same meeting, same diarization at `cluster-threshold=0.9`, same 40
probes taken from the corpus's own annotation:

| profile / cut policy | lines | longest line | reach ±5 s | reach ±2 s | MRR ±2 s | boundary (median / worst) | verbatim | ASR wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sensevoice`, no cuts | 269 | 81.0 s | 77.5 % | 70.0 % | 0.761 | 0.4 / 8.5 s | 7.5 % | 354.7 s |
| `sensevoice`, strict bars | 270 | 81.0 s | 77.5 % | — | — | 0.5 / 8.5 s | 7.5 % | 321.6 s |
| `sensevoice`, shipped bars | 308 | 25.2 s | **80.0 %** | **72.5 %** | **0.779** | **0.2 / 4.5 s** | 7.5 % | 354.3 s |
| `aed`, no cuts | 269 | 81.0 s | 80.0 % | 75.0 % | 0.808 | 0.4 / 12.3 s | 20.0 % | 1542.3 s |
| `aed`, strict bars | 270 | 81.0 s | 82.5 % | 77.5 % | 0.820 | 0.3 / 12.3 s | 22.5 % | 1550.8 s |
| `aed`, shipped bars | 308 | 25.2 s | **82.5 %** | **77.5 %** | **0.826** | **0.3 / 4.5 s** | **25.0 %** | 1728.7 s |

What that says is uncomfortable for a headline metric and good for a user: **the cuts do not move reach** (`aed` is
82.5 % / 77.5 % either way — those +1-probe steps are inside the noise of a 40-probe sample and are reported as
unresolved) **—they move the tail.** The worst-case timestamp error drops 12.3 → 4.5 s, which follows mechanically from
the longest line going 81.0 → 25.2 s, and it is the number that decides whether "jump to it" is usable. Verbatim
findability on `aed` rose 20.0 → 25.0 %, the opposite of what chopping words would do, and 11 % more text came out of
the same audio, for +11 % wake (1728.7 s against 1542.3 s on a 39-minute meeting).

So 15 dB / −30 dBFS is now the shipped pair (`--split-drop-db` / `--split-floor-db`, `SPLIT_DROP_DB` / `SPLIT_FLOOR_DB`
still override; the sensitivity curve is in `serve/cpu-sidecars.md`: 1 cut in 24 segments at 25/−40, 15 in 10 at
20/−34, 39 in 21 at 15/−30, 41 in all 24 at 10/−26). The strict pair is one flag away, kept because it is exactly the
thing to reach for if a corpus shows word-chopping — the test fixtures now state both behaviours instead of asserting
the old default: the strict pair will not chop a room's noise floor into pieces, and the shipped pair does, "stated,
not hidden".

## segment granularity, measured: the cuts exist, the shipped bars almost never fire, and letting them fire halves the timestamp error

The diarizer's segments are turns, not sentences — at `cluster-threshold=0.9` the longest was 81 seconds and 15 of 270
record lines were over 30 s. That costs the record twice: one recognition over 81 s of far-field audio returned nothing
(3 of 269 segments), and a retrieval hit inside an 81-second line pins a listener to a minute-wide window instead of a
sentence. `tools/meeting-record.py` now cuts long segments at their own silence (20 ms frames; silence must be ≥ 0.35 s,
at least 25 dB under the segment's loudest frame **and** under −40 dBFS; no cut may create a stub shorter than half the
cap; `--max-segment`, `--split-drop-db`, `--split-floor-db`, `--split-gap`). Measured on the same meeting, same
diarization, same 40 probes:

| cut policy | lines | longest line | reach ±5 s | reach ±2 s | boundary error (median / worst) | ASR wall |
|---|---:|---:|---:|---:|---:|---:|
| no cuts | 269 | 81.0 s | 77.5 % | 70.0 % | 0.5 / 8.5 s | 354.7 s |
| shipped bars (−25 dB, −40 dBFS) | 270 | **81.0 s** | 77.5 % | — | 0.5 / 8.5 s | 321.6 s |
| `SPLIT_DROP_DB=15 SPLIT_FLOOR_DB=-30` | 308 | **25.2 s** | 80.0 % | **72.5 %** | **0.2 / 4.5 s** | 354.3 s |

The middle row is the honest headline: **the shipped thresholds find 1 cut in the 24 segments over 20 s**, because a
far-field meeting does not go quiet. Its ±1-probe differences are inside the noise of a 40-probe sample and are
reported as unresolved. The last row is not noise: longest line 81 → 25 s, boundary error halves (median 0.5 → 0.2 s,
worst 8.5 → 4.5 s), strict-tolerance reach 70.0 → 72.5 %, nothing worse, ~10 % more wake, 11 % more text recovered.
The sensitivity is measured rather than guessed: −20 dB/−34 dBFS finds 15 cuts in 10 segments, −15 dB/−30 dBFS finds 39
in 21, −10 dB/−26 dBFS finds 41 in all 24. The looser pair is documented as the recipe for tighter timestamps and left
off by default, because a looser bar is a bar that can cut a word and one meeting is one meeting.

Nine new checks pin the splitter's arithmetic, and one of them caught a real bug: the silence test was
`max(relative, absolute)`, which asks for neither — a frame passed if it was under whichever bar was higher — so a
track with a noise floor would have been chopped into noise; it takes `min()`. The fixtures now assert both directions
(a room with a noise floor stays whole; the same file cuts once the floor is lifted above that noise), that cuts land
inside real silence rather than inside the tone, that no piece comes out under half the cap, and that with three
silences in 60 s the tool reports the pieces still over the cap instead of inventing a cut. A second bug the first
real run caught: applying the cuts mutated the segment list it was iterating (`list.remove` on a segment that had
already produced two pieces), which is why the tool now rebuilds the list from the cut edges.

## `aed` becomes the profile to ask for in the hard cases, and the auto rule that tried to avoid choosing gets measured

Which ASR profile a caller should request is now stated by scenario, in one file —
`serve/lib/asr-auto.py --recommend`, echoed by `serve/sidecars.sh STATUS` and the `:8094` page — because three
surfaces quoting three copied sentences is how a measured claim becomes three claims. The recommendation:
`sensevoice` for clean/near-field speech (15.1 % CER on 80 real mobile utterances, 5.3× realtime), **`aed` for
meeting, far-field and accented speech** (7.4 % CER on the same bytes, better or equal in every accent group:
Jiang-Huai 7.7 vs 22.3 %, Southwestern 8.5 vs 36.4 %, Ji-Lu 0.0 vs 6.7 %; and in the 39-minute meeting 80.0 % of
probes reached against 77.5 %, 90.6 % right-voice against 83.9 %), and `firered` stays fetched-but-not-recommended.

`ASR_ENGINE=auto` was built to answer "what if the caller cannot know the audio": run the light profile, read the
language tag it already emits, and escalate when that tag is outside zh/en/ja/ko — the only signal free before paying
for a second decode. **It does not work on this box, and the numbers say so.** The tag is constant: 80/80 real
KeSpeech utterances (nine accent groups, clean read Mandarin included) and 2/2 clean synthetic Mandarin clips came
back `yue`. So everything escalates: 434.7 s of wall for 432.3 s of audio against `aed`'s 347.9 s and
`sensevoice`'s 81.0 s, with CER identical to `aed` per accent group — both decodes paid, nothing learned. The
mechanism stays (it is where a signal that discriminates would plug in, and the printed tag is a genuine
diagnostic: on the meeting corpus it flagged exactly the far-field speaker whose Mandarin decoded at 4 %), but the
saving is gone from every surface that could re-sell it: the DRY plan line prints `MEASURED: the tag is yue for all
Chinese audio here, so this fires on everything and costs both decodes`, every escalated run prints it again, the
recommendation string refuses to list `auto`, and a test pins that the measurement travels with the sentence.

Journal honesty while in there: `engine` now means what the caller asked for (what the bench and the page group by)
and the run additionally records `engine_final` and `escalated`, so an escalated run cannot quietly disappear into a
profile's cost column — the previous wiring put the final engine in the `engine_first` slot and would have
mis-attributed 40 runs. The recommendation and the rule also moved out of the shell into `serve/lib/asr-auto.py`
(10 new checks in `tests/test_percept.py`: the tag table, "no tags means no decision", the plan line, the journal
field names), `serve/percept-watch.py` now inventories the AED pair as its own optional group so the page can say
whether escalation is even possible on this box, and `bench/asr-profile-compare.sh` honours `JOURNAL=` — without it
the per-run provenance (which engine answered, what the tag was) was deleted with the temp dir, which is how one
round of this analysis had to be repeated.

## the whole layer on one meeting, judged on the promise it makes: find the sentence, get the voice

The perception layer's claim has always been "searchable record", not "publishable transcript" — and until now no
measurement tested that claim. `bench/meeting-e2e.sh` runs the pipeline exactly as a caller would (diarize the
39-minute AISHELL-4 meeting with `cluster-threshold=0.9`, cut the diarizer's own segments, recognize each through
`serve/percept.sh` with the current VAD policy, index the result), and `bench/retrieval-score.py` scores it against
**40 probes taken from the corpus's own annotation, never from the transcript being scored**:

| profile | verbatim findable | found within ±5 s | ±2 s | MRR | right voice | ASR wall |
|---|---:|---:|---:|---:|---:|---:|
| `sensevoice` | 3/40 = 7.5 % | 31/40 = **77.5 %** | 28/40 = 70.0 % | 0.823 | 26/31 = 83.9 % | 355 s (6.6×) |
| `aed` | 8/40 = 20.0 % | 32/40 = **80.0 %** | — | 0.853 | 29/32 = 90.6 % | 1542 s (1.5×) |

Diarization takes 228 s of the total, so the default profile turns a 39-minute meeting into a speaker-attributed,
searchable record in ~10 minutes of one pinned core range (`aed`: ~30), with `pswpout` unmoved. Three findings that
change how the layer should be used:

* **Ctrl-F is not the interface.** The exact sentence appears verbatim 7.5 % of the time (20 % for `aed`); fuzzy
  matching finds it 77.5 %. A UI over this must rank by similarity — a find bar fails on nine of ten realistic asks.
* **The ranking is right, the score is not.** Median best-match Dice 0.28 while the winning line is the correct one,
  because Dice punishes length and the diarizer's segments are not sentences (one 81-second line contains a
  10-character probe plus everything else said). The scorer now prints a length-insensitive containment score beside
  it (median 0.60 / 0.80) — better as a confidence, slightly worse as a ranking (70.0 % vs 77.5 %), so both are shown
  and neither is called the answer.
* **The misses are short segments, not long ones**: winning lines under 8 s found 17/25, 8-30 s 11/11, over 30 s 4/4 —
  and the last row is partly an artifact of a window metric, which is why ±2 s is printed beside ±5 s. And here the
  accuracy profile is much closer to breaking even than per-sentence CER suggested: +2.5 points of reach, +4 points of
  right-voice, double the verbatim rate, no empty lines, for 4.3× the CPU — search tolerates wrong characters.

New tooling: `tools/meeting-record.py` (diar artifact + wav → `record.jsonl`/`record.txt`, calling the launcher for
every stage rather than reimplementing it), `bench/retrieval-score.py`, `bench/meeting-e2e.sh`, plus tests that hold
the scorer's arithmetic (`tests/test_retrieval.py`) and the artifact parsing. Bugs the tests caught before any number
was believed: `rr, top_scores = [], 0.0` silently swapped two accumulators; an MRR computed as
`1 + count(scores > best)` is always rank 1, so it now finds the first line that actually lands in the reference
window; the probe builder passed `sys.argv[2]` where the TextGrid was `sys.argv[1]` (with `python3 - a b c`, argv[0]
is `-`) and built a probe tuple in an order that did not match its own format string. One process lesson repeated
itself and is now worth stating in the file: a run killed with `pkill` did not clean up (the `EXIT` trap does not fire
on SIGTERM), and its leftover step wrote a stale `FileNotFoundError` into a log shared with the next run — kill
cleanly, and give concurrent runs separate output paths.

## a real meeting says the VAD stage, not the model, was the wall — and the fix is one line of policy

The corpus work last entry made one question answerable: can this layer transcribe a **meeting**? Sliced by
AISHELL-4's own ground-truth turn boundaries (62 slices, 351.7 s, cross-talk excluded), `TASK=asr` answered **65.4 %
CER with 35 of 62 slices returning nothing at all**, and with the voice-activity stage skipped: **25.6 % CER, 62/62
answered**. For the accuracy profile: 60.4 % → **13.6 %**. The recognizer hears far-field conference speech; the silero
VAD in front of it was discarding it. `VAD` is therefore `auto`: an input under 30 s is treated as already segmented —
which is what diarization hands back — and decoded directly, longer inputs keep the VAD, an unmeasurable input keeps the
VAD, and every run prints and journals the choice. Re-measured on the KeSpeech sample under the new default: `aed`
11.9 % → **7.4 %**, `sensevoice` 19.3 % → **15.1 %**, all 80 answered.

Things the same corpus ruled out, at the cost of running them: averaging the conference device's 8 mics — the cheap
beamformer — is much worse (86 % CER, 23/62 answered), because unaligned delays cancel the speech. Per-speaker error
spreads from 17 % to 97 % and neither input level (0.54-0.93 % of full scale for every speaker) nor filler density
(0-4.2 % of reference characters) explains it; the cheapest signal that did is the model's own language tag —
SenseVoice marks the 97 % speaker `<|yue|>` (Cantonese) and then decodes his Mandarin at 4 %. Tags go into the journal
(`langs`) so that diagnosis is one grep away, and the no-VAD path's metadata object is now normalized into transcript
text instead of landing in the artifact (`_asr_normalize`), because a caller asking for a transcript must not be handed
`{"lang": …}`.

Corpus properties worth knowing before blaming a model: **41.4 % of the meeting's turn windows contain another
speaker** even though only 7.2 % of frames are multi-speaker — so `tools/meeting-corpus.py` writes a cross-talk-free
`manifest.solo.tsv` and says how many slices are which; and `bench/asr-score.py` now prints `answered n/m` next to CER,
because an unanswered slice is a detection failure, not a mis-transcription, and folding them together is how a
42 %-silence problem spent most of an afternoon looking like a bad model.

Two process lessons, both paid for: a DRY line hardcoded a binary name and once printed the VAD wrapper for a `VAD=0`
run (it names the resolved candidate now), and **editing a script a running harness execs once per item corrupts the run**
— a half-written launcher cost one slice of a comparison, and editing the bench itself while it ran killed it before its
scorer ran. `bench/asr-profile-compare.sh` snapshots the launcher's mtime at both ends and appends a WARNING if it moved.
New tests hold the auto rule (short → no VAD, long → VAD, unmeasurable → VAD, explicit override wins), the metadata
normalization, the journal's `vad`/`langs` keys, and the scorer's answered split.

## real audio arrives, and two of this file's own conclusions do not survive it

The perception layer had been measured on audio it made itself. That stopped being defensible the day the ASR profiles
disagreed, so two corpora with reference text came in, with readers that are tested (`tools/speech-sample.py`,
`tools/meeting-corpus.py`): one 437.5 MB **KeSpeech** test shard sampled into 80 real mobile-app utterances — 432.3 s,
1166 reference characters, round-robin over **9 accent/dialect groups** — and one **AISHELL-4** meeting (apache-2.0),
2341 s far-field, 6 speakers, with an RTTM and a TextGrid. No ffmpeg and no torchaudio exist here, so decoding is
libsndfile through `pip install --target ~/opt/pylibs soundfile`, outside the engine's venv.

**ASR, on real audio:** `sensevoice` 19.3 % CER, `firered` (CTC) 15.4 %, **`aed` 11.9 %**, for 84.8 / 187.3 / 340.2 s of
wall over the same 432.3 s. The per-accent split is the finding: on clean read Mandarin the light model is the best of the
three (2.2 %), and on Southwestern / Jiang-Huai / Lan-Yin the heavy rows buy 10-25 points. So the previous entry's
"the accuracy profile does not earn its cost" is narrowed to the **CTC** row — which is the one that was fetched and
measured then — and `ASR_ENGINE=aed` (encoder 817 MB + decoder 417 MB, `--fire-red-asr-encoder`/`--fire-red-asr-decoder`)
is added as the third profile rather than swapped in as the default, because the audio this layer has actually been asked
about is clean and short and the cost is paid per file. The synthetic mode stays, with its variance printed: the same three
sentences scored sensevoice 4.4 % once and 7.0 % the next, because **the box's own TTS is generative** and 114 characters
move by whole points between runs.

**Diarization, on a real 39-minute meeting:** sherpa's shipped `cluster-threshold=0.5` answers **70 clusters for 6 speakers**,
misses 50.6 % of the speech frames and scores 54.0 % frame error — while the same default on a 300 s excerpt of the same
room answers 8 clusters at 20.9 %. The failure grows with file length, i.e. clustering drift, so a long diarize run is not
"the same thing, slower". `cluster-threshold=0.9` answers 8 clusters at 21.3 % and finds 98.2 % of the speech frames;
`num-clusters=6` gets the headcount exactly right and scores **worse** (30.6 %) because forcing K merges across speakers;
and 0.9 is not free — the 26-second four-voice control file stays correct at 0.5 and 0.7 and **merges two of the four at
0.9**. There is no default that is right on both, so `serve/percept.sh` takes `DIAR_EXTRA` and prints a `note:` with both
measured outcomes when a recording is longer than 300 s and the caller said nothing. Two numbers are always printed side by
side (`frame error` and `presence-only`), because the layer reports one speaker per frame and 7.2 % overlap puts a floor
above zero on the set metric — quoting one number would blame the model for the interface.

Also: the TextGrid reader had a bug that produced a plausible wrong number first (empty-text intervals are gaps; a loop
gated on segments-kept walked off a tier and reported a 6-speaker meeting as 2 speakers with "100 % of speech overlapped"),
`bench/asr-score.py` and `bench/diarize-score.py` were split out of the shell benches so the arithmetic is testable
(`tests/test_asr_scorers.py`: an empty diarize answer must score 100 %, a missing artifact must be announced as all-error
rather than absorbed), and `tests/test_corpus_tools.py` holds the tier-boundary case. KeSpeech's HF mirror declares **no
license**, so it is marked local-measurement-only in the docs; AISHELL-4 is apache-2.0.

## the second ASR profile gets fetched, measured, and loses; the punctuation hole closes

The accuracy profile the previous entry left as a sentence is now on disk and measured, and it did not earn its place.
`serve/percept.sh` grew `ASR_ENGINE=sensevoice|firered` — one binary, one pinned range (64-79), two model sets
(`--sense-voice-model` vs `--fire-red-asr-ctc`) — and `bench/asr-profile-compare.sh` scores both against audio whose text the box
knows (its own TTS, since there is no corpus here with a reference transcript): over 114 characters of clean read Mandarin,
**FireRedASR2-CTC int8 (776 MB unpacked) answers with 7.0 % character error against SenseVoice-Small int8's 4.4 %**, at 2.4× the wake
cost and 2.6-2.9× realtime against 6.3-7.7×. Its documented strengths are dialect coverage (普通话 + 20 多种方言) and real-world audio,
and this machine has neither, so no measurement here licenses swapping the default: the fetch stays available as a flag, the default
stays SenseVoice, and if the zh bar ever moves the row to try is the **AED** variant (838 MB), not the CTC one measured here. Reputation
is not acceptance, and this file says so in the same voice it uses for everything else.

SenseVoice emitting no punctuation — the thing the previous entry noticed — turned out to matter for the layer's actual purpose: a
transcript of a meeting comes back as one long run of clauses with no sentence to jump to. The CT-transformer punctuation model
(64.7 MB, zh+en) now runs by default, **per segment** rather than once over joined text, because a segment boundary *is* a subtitle cue
boundary and one joined pass would punctuate across a speaker change; that costs a measured 264 ms per segment (one model load each) on
top of the transcription, which is why `PUNCT=0` exists. The punctuated text goes to a second artifact, `<input>.asr.punct.txt`, with the
timestamps preserved line for line — "开放时间早上九点至下午五点" came out "开放时间，早上九点至下午五点。".

Both new files are optional state, and the page renders them that way: `serve/sidecars.sh STATUS` reports whether the accuracy profile
and the punctuation pass are present, and :8094 lists them as an optional profile so a box without them shows a missing *capability*
rather than a broken task. That distinction caught a bug on the way: the launcher assigns `ASR_MODEL_DIR` in two case branches, and the
page unfolding the **last** assignment reported the default profile's models as missing — first assignment wins now. `ASR_ENGINE=nonsense`
refuses instead of falling back silently, the fetch needed `curl -C -` twice because the proxy drops connections at these sizes, and
`tests/test_percept.py` covers both profiles' flag spellings, the line-for-line punctuation mapping, `PUNCT=0`, and the journal's new
`engine`/`punct`/`punct_ms` keys.

## the perception layer grows asr and tts, the flag spellings get checked against the binary, and the L2 choice is made on measured cost

`serve/percept.sh` now answers four tasks (`diarize`, `asr`, `tts`, `align`) and three of them run: fetched 304 MB of models and one
sherpa-onnx v2.0.3 shared install, then measured on this box with the standing launch serving — 26 s of four-speaker audio diarized in
1.94 s (13.5×), the same audio transcribed in 1.77 s (14.8×), 7.2 s of Chinese speech synthesized in 1.64 s (4.4×). The end-to-end check
is the cheapest one there is and it earned its keep: TTS synthesizes a sentence, ASR reads it back — one character wrong in 27, and no
punctuation, because SenseVoice emits none. **Nothing in the layer had ever been run before, and the first thing running found was a
typo**: `percept.sh` built its diarize command as `--segmentation-model/--embedding-model/--num-threads`, which are not options in
v2.0.3 (`--segmentation.pyannote-model`, `--embedding.model`, per-stage `--*-num-threads`), so the first real run would have died on an
unknown option and read as a broken pipeline. The spellings now come from the shipped binary's own usage text and
`tests/test_percept.py` holds them, together with the 16 kHz the models demand ("Expect sample rate 16000. Given: 22050" — and the TTS
side answers at 22050, so the TTS→diarize loop stops at step two without it; the launcher resamples, says which route it took, and the
test measures the sample rate *inside* the run because the launcher deletes its temp file on exit).

The doc used to plan L2 around a second runtime ("SenseVoice GGUF runtime is single-binary with built-in FSMN-VAD"). It was wrong about
the arithmetic: sherpa-onnx is already required for diarization, and the one install already speaks SenseVoice, FireRedASR2, Qwen3-ASR,
Paraformer, Whisper, VAD, punctuation, diarization and TTS — so the ASR path costs no new binary at all, and the machine-local file now
names `SHERPA_HOME` with each task taking its own executable from `$SHERPA_HOME/bin` (the launcher also puts `$SHERPA_HOME/lib` on
`LD_LIBRARY_PATH`, because a shared build that cannot resolve libonnxruntime looks like a broken model). The TTS pick moved from Kokoro
to Matcha zh-baker on measured cost rather than taste — sherpa's own RTF table has `matcha-icefall-zh-baker` at 0.391 against
`kokoro-multi-lang-v1_0` at 3.191 on a Raspberry Pi 4, at 75 MB against 350 MB — and an L2 that holds nothing between files pays that
gap on every wake, in the load window that is swap-I/O bound here. It carries a caveat the model's own README states and the docs now
repeat: the data-baker corpus is non-commercial. Fetching it surfaced one more trap the docs warn about in prose and no directory
listing shows: Matcha needs its vocoder downloaded separately (`vocoder-models/vocos-22khz-univ.onnx`).

**align stays parked, and the page says so instead of faking it**: sherpa's own `--fa` aligner is GMM/MFA whose lexicons do not cover
Chinese, and Qwen3-ForcedAligner-0.6B has no CPU runtime here — running it through the venv would be a large anon commit, which is the
2026-11-01 red line this layer exists to respect. L2 is also deliberately *not* resident: nothing between recordings should hold memory,
so `serve/sidecars.sh STATUS` grew on-demand rows (what each task stats, its core range, how fast it last ran) and
`serve/percept-watch.py` stats all three tasks' file sets instead of the diarize pair only — which required unfolding the nested
`$ASR_MODEL_DIR` in the page's `expand()`, because a page that stats a literal "$MODEL_DIR/..." reports an existing file as missing.
Against the acceptance protocol, with `bench/soak-percept.sh` (new) holding diarize+asr+tts busy through the whole of `bench/probe32.sh`:
−0.8 % at @32×300 and −0.5 % at @32×1200, `pswpout` 0 pages, MemAvailable bottoming at 30 GiB — and at @16 the delta sits inside that
row's own run-to-run spread, so it is recorded as unresolved rather than quoted as a cost.

## the ports become a map, the CPU sidecars become a group, and the group becomes part of a launch

Every socket in the stack used to carry its own number, and the NAMES disagreed worse than the numbers did: `PORT`
is the engine's port to `serve/webui.sh` and *this sidecar's* port to `serve/embed.sh`, and `WATCH_PORT` meant 8091
to `serve/embed-watch.sh` and 8094 to `serve/percept-watch.sh`. So the box's machine-local file — which is the right
place to say `PORT=8180`, because the engine moved there on 2026-11-15 so the door could own 8080 — was being read
by `serve/embed.sh` as an instruction about the embedder: `bash serve/embed.sh` pointed llama-server at the 27B
checkpoint directory on the engine's socket, and then, since `-f` on a directory is false, tried to `hf download` a
0.64 GB GGUF onto that path, exiting 0 on the way to failing. `serve/lib/ports.sh` is now the one place that says
what binds what (DOOR, ENGINE, MONITOR, EMBED, EMBED_WATCH, RERANK, RERANK_WATCH, PERCEPT_WATCH), in one resolution
order everywhere (typed value → machine-local file → repo default), with derived rows computed at read time
(`MONITOR = ENGINE+1`) and provenance printed per row so "which of my three places set this" is answerable. A map
that no longer fits is a refusal that names both sides and the file to fix — a door declared onto the engine's port,
`EMBED_PORT=8092` standing on the reranker's socket, one typed `WATCH_PORT` moving both watchers — instead of a bind
error one process wins and the other reports as a health loop congratulating a dead pid. `serve/lib/localenv.sh`
grew `LOCAL_ENV_DROP` for the names a launcher must not inherit (embed.sh drops `PORT` and `MODEL`: those two spell
the GPU launch, not the 0.6B serve); a value the caller typed still wins, because the keep-list runs on the
environment rather than on the file. `serve/sidecars.sh` is the group — both 0.6B serves, their two pages, the
perception layer's page, and the standalone Monitor page whenever the door's `PAGES` names that port, because a
`PAGES` nothing starts is a `/monitor` that 502s — and it is a **default**: `setup.py` runs it after a launch answers
`/health` (`--no-sidecars` declines, `--sidecars LIST` picks), which is the only place the ordering rule in
`serve/cpu-sidecars.md` can be enforced, since every GPU launcher ends in `exec vllm serve` and cannot start what
comes after itself. Its guards are evaluated out loud (engine answering first, `MemAvailable` above `MEM_FLOOR`, one
core range per serve, one port per name) and every component it will not start prints the reason and the command
that fixes it, with the skipped names kept in `.r9700-state/sidecars.json` for the page to show; `STATUS` re-reads
the guards without starting anything, and `STOP=1` goes back through each launcher's own `STOP=1`, so no second
copy of a kill pattern exists. `serve/embed-watch.sh` takes `WATCH_OF=embed|rerank` instead of a port typed at the
call (the old `EMBED_PORT=8092 WATCH_PORT=8093` recipe moved a map row, which is exactly what the map now refuses),
both watchers grew the one-page-per-port guard `serve/embed.sh` learned on 2026-11-15, and `serve/gateway.sh`
builds its own `SIDECAR_STATE` from the map, so the `/diarize` card is there without an env edit. `./stop.sh` prints
the map in its header, stops the standalone page under `--embedding` when the launch carries its pages merged
(otherwise that flag leaves half the group up), and counts the perception watcher in its honest tail. On this box
the eight names are now declared in one block in `native.env` instead of scattered across three comments. New:
`tests/test_sidecars.py` — 27 checks over the map, the regression above, the derived rows, the refusals, the
group's guards and the ordering rule — and `tests/test_setup.py`'s launcher-block test now sources the map, because
the page port's default lives there and a copy of the arithmetic in a test would be a second copy of a default.

## the opt-in capture gets a disk journal, because the RAM ring dies with the door's next restart and analysis wants the pile

The byte tap (`GATEWAY_CAPTURE` + `X-R9K-Capture: 1`) kept the last fifty rows and nothing older: one restart of
the front door -- which this file's own history says happens -- and the pile an analysis needs was gone. So
every stored capture now ALSO appends one JSON line to the file `GATEWAY_CAPTURE_FILE` names: whole prompts and
answers (`GATEWAY_CAPTURE_DISK` bytes per side, the disk copy's own ceiling, usually above the display copy's,
because an analysis wants the 64 KB prompt and not the 2 KB the page asked for), the same truncation flags the
RAM row carries, orphan captures included with `id: null`. The two rules the feature lives by: the file is
bounded (`GATEWAY_CAPTURE_FILE_MAX`, default 64 Mi -- at the ceiling the door stops appending and counts it, a
journal nobody pruned must not fill this box's disk by itself), and a journal that will not write is counted
(`capture_file_err`) and never fatal -- the client already has its answer, and the pipe to the model is not worth
interrupting for a failed append. The journal is self-describing at `/api/gate` and at the index page; `jq` and a
`for` loop read it back. `tests/test_gateway.py` (1d) gains the line-per-capture check, the none-for-a-request-
that-did-not-ask check, the disk-cap-what-it-kept check beside the untouched 64-byte display copy, the unwritable
path staying non-fatal, and the bounded-ceiling count -- 6 new checks on the door's own subprocesses.

## the OCR pre-pass is deleted: its premise was the vision tower's sharding, and `bench/mm_ocr_ab.py` keeps the recipe

`r9700_vllm/compat/mm_ocr_pass.py` (in the tree for one commit, `6cc716c`) cut a request's pictures into their TEXT
LINES, asked about each line on its own with thinking off, and pasted what came back into the prompt as a labelled
block. It worked as designed -- under `MM_TP_MODE=weights` a dense Chinese card went CER 96.8%/100% with repetition
collapses to 32.3% with none -- and it was deleted the same day the flag above was found, because with the tower
replicated every arm of the bench is already CER 0.0%: the pass bought nothing and cost 40-90% more wall time on the
turn that carries a picture, while rewriting user prompts and installing a wrapper on the request path. Equal-height
band cuts (the shape it started with) measured WORSE than the baseline (99.8% / 8.5 s), which is worth recording since
it is the obvious first guess for how to cut a page. What stays is the measurement and the method: `bench/mm_ocr_ab.py`
does the whole thing client-side -- PIL line segmentation, one ask per line, the text as an ordinary text part -- so
the experiment can be replayed against any live engine without a plugin. `R9K_MM_OCR` is gone from both launchers and
from the plugin's registration and gate table.

## `MM_TP_MODE=data` -- pictures were unreadable because the vision tower was being sliced across the four cards; replicated, the same request reads character-exact (CER 32.3% -> 0.0%)

The entry below is the one that blamed the pixel band, and it was wrong about the cause: the stroke soup it fixed a
symptom of is what a **broken vision encoder** looks like from the outside. vLLM's default
`--mm-encoder-tp-mode weights` splits each ViT layer across the TP ranks; on TP4 this box was running a quarter of a
Qwen3-VL tower per rank -- 27 blocks, hidden 1152, 16 heads so head_dim 72, bilinearly interpolated position
embeddings, 3D RoPE, and three `deepstack` feature maps the LM adds to its first layers. `MM_TP_MODE=data` replicates
the tower on every rank and splits the pictures instead, and that single flag turns the failure off. Same cards, same
asks, temperature 0, thinking off, everything else in the launch byte-identical, both directions re-run: long
transcription of a dense Chinese card is CER 96.8%/100% with repetition collapses (pre-pass off), 32.3% with the
per-line read-out pass on, and **0.0% with 0/4 collapses under `data`** -- `机器学习模型识别 / 合同需在月底前签署 /
本季度销售额增长 18.6%`, 0.38 s, in the plain engine path. Ruled out first, each by measurement: the quantized pack
(the visual tensors are BF16 and unquantized, 333/333), the other engine's mmproj (identical tower: same 27 blocks,
patch 16, merge 2, mean/std 0.5, projection 2560, and the same class vLLM builds at
`vllm/models/qwen4_exp/amd/model.py:871`), the resample filter (bicubic/lanczos/box/nearest), image-token count
(1,020 vs 3,080), the drafter (`MTP=0` changes nothing; acceptance ~54%, so upstream's MTP+PLE index bug is not this
build), fp8 KV, the sampler (`no_repeat_ngram_size` 2/3/4 and `repetition_penalty` up to 1.15 change the shape of the
junk and keep it junky), and the language (text-only dictation of the same lines is exact). Nobody upstream reports
an RDNA4 vision-encoder *accuracy* bug; the nearest is vllm-project/vllm#49851, multimodal failing to load on
gfx1201, whose fix from vLLM's ROCm maintainer was `--mm-encoder-tp-mode data`. Price, from the pair of boots: 0.65
GiB of KV per rank -- 6.55 GiB / 887,983 tokens / 3.39x becomes 5.9 GiB / 797,453 tokens / 3.04x. The 1,024-token
floor below stays for now and now looks unnecessary; retest at the checkpoint's own `shortest_edge` before changing
it. The pre-pass above (implemented, measured, then deleted the same day) is what made `weights` mode answerable at
all. Full write-up, including what is claimed and what is not: notes/multimodal-input.md.

## `MM_MIN_PIX` -- a picture arriving under ~1,024 image tokens reads as stroke soup, and a 400 x 300 thumbnail costs 1,099 prompt tokens with the floor on

The report was 汉字认不出来 again, with a TIME-cover image attached: the model described the LAYOUT perfectly (red
frame, the head, the barcode area) and rendered every word on the page as repeated thin strokes (`l l l l`). The
same card drawn by hand fails the same way, and the variable that decides the outcome is how many image tokens the
picture arrives with. A 1,400 x 560 card (765 image tokens) reads `i il i il i il i`; the identical card at
2,800 x 1,120 (3,062 tokens) reads `机 器 学 习 模 型 识 别 | 合 同 需 求 月 底 前 签 署 | 本 季 度 销 售 额 增 长 18.6%`.
The checkpoint's own `shortest_edge` -- which `serve.sh` and `native-flashnext.sh` had taken over as `MM_MIN_PIX`
-- is 65,536 px, i.e. **64 tokens**, and a client that resizes pasted pictures down sends screenshots in at
450-800 tokens, straight into the cliff. llama.cpp warns about exactly this ("Qwen-VL models require at minimum
1024 image tokens to function correctly on grounding tasks"), and Strata -- serving the same base model from a
GGUF and a BF16 mmproj -- runs its GPU picture reader at `max_tokens: 1024` and measures **CER 12.1% at a 300-token
cap against 1.66% at 1024** on dense pages (their #5443). `MM_MIN_PIX=1048576` asks for the same floor here.

Measured price on this box: a 400 x 300 picture goes from ~120 to **1,099 prompt tokens** (0.82 s), a
1,200 x 400 to 1,127 (1.07 s).

The other edge moved the same evening: `MM_MAX_PIX` goes back from the checkpoint's own 16,777,216 px to
**4,194,304 px**, because the top of the band is where the reading degrades too -- a 6,878-token picture answered
`杌杌杌杌杌杌杌杌` per line, and the 4,096-token ceiling costs 4,107 tokens and still repeats. Halving the ceiling
halves what the encoder may hold, and the boot line hands that back as a number: *"Encoder cache will be
initialized with a budget of 8192 tokens"* where it read 16384. So what ships is a **band** -- 1,024 to 4,096 image
tokens, both edges the model's, `k` oversized pictures of one turn sharing the budget at ~budget/k so k=4 lands on
the floor rather than under it. Nothing else had to be paid: the drafter (`MTP=2`) and the fp8 KV cache were each
disproved as causes of the collapse by turning them off and re-running the same probes, so the box runs them
exactly as before.

What the floor does NOT explain, said plainly because it is the other half of the complaint: asking for a LONG
transcription collapses into a repetition cycle (`机机机机…`, a period-2 `机会机会…`, `I A I I A I…` on an English
card, or 2,500 generated tokens with an empty `content` at `finish_reason=length`), while asking for ONE line off
the same picture is exact 5 runs out of 5, and dictating the same three lines as plain TEXT is exact every time.
Turning the drafter off (`MTP=0`, a spelling the launcher had to learn because vLLM rejects
`num_speculative_tokens: 0`) and putting the main KV cache back to bf16 (`R9K_QSA_KVF8=0 KVDTYPE=`) leaves the
collapse **unchanged** -- so it is neither the drafter nor the fp8 KV, and vllm#55357's MTP+PLE index bug is
already fixed in the 0.32.0 wheel this box runs. Numbers, probes and the four PNGs kept for the cross-engine A/B:
`notes/multimodal-input.md`.


## `R9K_MM_HISTORY_IMAGE` -- a follow-up question about a screenshot was reaching the model with no screenshot in it, and the filter that did it said nothing

Asked from a Mac about 汉字认不出来, the tree already had an answer written for it -- the previous day's
`MM_MAX_PIX` raise, on the theory that the old 4,194,304 px per-image cap had blurred the text. Re-measuring on the
live serve says that theory is wrong and that a different failure was hiding behind it. The cap is not involved: a
lone screenshot is never resampled now (+458 image tokens for 1,200 x 400, +4,000 for 3,200 x 1,280), and the same
text drawn at **16 px and at 256 px** (63 -> 4,000 image tokens) is read no better bigger -- the 256 px row was the
worst of five sizes. What was happening is `mm_last_turn.py` doing its job to the letter: a chat client replays the
transcript, the screenshot rides in the message it was attached to, the follow-up is plain text, so the strict
last-turn rule hands the model a request with **no picture at all** -- 232 prompt tokens for the screenshot and its
question in one message, **84** for the same question one turn later, which is the question alone. The model then
either says it cannot see one (*"我当前没有看到可读取的图片内容"*) or invents a same-family glyph (猫 read as 猛, a
sentence as 冗冗冗), which from the client's side is exactly "cannot read Chinese". Three changes, one knob:
**a turn that carries no picture keeps the newest replayed one** (`R9K_MM_HISTORY_IMAGE=N`, default 1, `0` restores
the strict rule) -- bounded by the engine's own `--limit-mm-per-prompt` count cap and by the per-turn pixel budget,
so the worst case grows by exactly one picture; **nothing disappears in silence** -- every message that loses
pictures carries a text part saying how many, where before only an image-only message got that note, so "看这张截图"
stayed and the screenshot behind it did not; and **the log answers "did it fire on that turn"** -- every
image-bearing request logs dropped/kept at INFO with running totals instead of one INFO line per launch and DEBUG
after, and the nothing-left case is a WARNING naming the knob. Both launchers bake the default above their
env-recipe print, as `R9K_MM_LAST_TURN` is, and `serve/serve.sh`'s docker line passes it through.
The measurements also retire two claims this tree was quoting: the same character drawn at 260 px answers 偏旁 犭,
右边 苗, 拼音 māo, 11 画, 小猫, and 四选一/是·否 3/4 and 6/6 -- so vision, mm positions and the CJK vocabulary all
work and only the see-it-write-the-glyph step does not; and putting the image *before* the text in one message turned
`猛` into `猫` on an identical request, which is owed a probe of its own. Side finding, and a trap for anyone
re-checking this: the host has **no CJK font** (`fc-list :lang=zh` empty) and `bench/mmvl.py` looks for DejaVu only,
so every Chinese image this repo generates for itself is tofu.

## `./update.sh --restart` brings a running launch back up on the pull -- green checks first, an asked answer second

An update has always ended at an offer, never at a restart: the contract said a running launch is untouched,
so updating meant reading the report, typing the stop line it suggested, then typing the launch line. The
flag keeps the contract exactly where it was -- WITHOUT it nothing changes -- and where it does change,
three rules carry the incidents that made this repo distrust a scripted restart: the stop happens only when
this run's own checks said no FAIL (bad() now records what said FAIL, because the running launch is the one
thing on the box that demonstrably works and a red check means the tree you are restarting into is
known-broken); the stop is the recipe's OWN `STOP=1 bash serve/<recipe>` -- the command stop_wedge has
proved against ranks that ignore SIGTERM, with the same RESTART_STOP_WAIT poll before anything loads onto
the cards, because the 11-14 fault left ranks up for eleven minutes and restarting into those is two
launches fighting for four cards; and the restart goes back through `setup.py --yes --launch` with the
record's config, flags and pages choice -- the decision the watcher's crash restart already makes -- so the
/health wait, the context check, the gateway bring-up and the watcher arming are the tested ones rather than
a second launch nothing tests. The answer is asked with ask_no: --yes does NOT answer for this one, because
what is about to go down is a working box; a declined answer says the stack keeps running the old pull.
Building this surfaced an old bug in the watcher's own restart: launch.json records the WEBUI spelling
("1") but --webui parses the name (side), so restart_launch handed a side launch to argparse as
`--webui 1` -- invalid choice, the child died at once and the watcher still logged a RESTARTING line.
The cmd is now one pure restart_cmd(rec) with the mapping, shared by the watcher's restart_launch and this
path, and tests/test_setup.py pins it -- including this record, since the bug was invisible from inside
restart_launch alone.

## The non-git branch of `./update.sh` ends where its own sentence says it ends

The branch that tells a copy "not made with git ... Download the newest one" printed its advice and then
kept going: the build-repo print, then the exec of `setup.sh --update`, against a checkout its own message
had just declared unfetchable -- while its sibling branch (git installed? no) had always stopped with
`exit 1`. The asymmetry is not a regression: the guard has had no exit since the file was written
(cbc607e), and the pull it warns about is the one thing a fall-through run cannot do, so the checks that
followed only re-reported a stale state the advice said to throw away; the one useful thing the fall-through
did, `buildrepo()` noticing "this copy has no git origin", setup.py:1882, stays reachable from any real
checkout. The second edit is the guard's own eye: `[ ! -d .git ]` reads a linked worktree as "not made
with git" because a worktree keeps `.git` as a FILE, and the false sentence there is worse than in the
copy case -- the worktree is a checkout that COULD pull itself, and it silently did not. Both probes now
test the entry (`[ ! -e .git ]`, and the build-repo one likewise), which is the honest test for "was this
made with git", and `tests/test_update.py` runs the non-git branch in a temp copy and pins that it exits
1 before the build-repo print, before the exec.

## The stack gets one way down: `./stop.sh`

Every launcher already answered `STOP=1`, but stopping the whole stack by hand meant knowing the ORDER (the
monitors poll, so a watched thing stopped first spends its last seconds printing errors nobody asked for; the
front door should close before what it fronts goes down), the GRACE (the engine's STOP is a `-9` by necessity --
the ranks ignore SIGTERM -- but it should not be the FIRST move), and the SESSION (the tmux pane is the liveness
probe the next launch asks, and a bare pkill leaves the corpse that cost this box 17 minutes on 2026-11-15).
`./stop.sh` walks monitors, door, sidecars, engine in that order, TERM first with the launchers' own patterns
read out of their own files, and ends with an honest count -- "stopped" and "stopped with four ranks still
holding the cards" are different sentences. `--embedding` / `--engine` stop one half and leave the door up for
the other; `--check` previews without touching anything. The sidecar walk reads the `TASK` block out of
`serve/embed.sh` rather than keeping a list, so the reranker is stopped without a name in this file, and
`serve/gateway.sh` grew the one `PAT=` line it was missing -- the door had been the only process the honest
tail could not count. (`stop.sh` itself is older than this tree: it came from the `PROFILE=eg2` experiment on a
side branch, and the design it guarded was superseded by this one; what survived the comparison is this file,
rewalked for the door. `tests/test_stop.py` pins the couplings.)

## A pool is a boot reading, and a restart can bring the page back answering with nothing in it

The standing launch was restarted to pick up the Monitor plugin (merged mode imports `webui` at engine start, so the
page on the engine's port is frozen at boot). Three things came out of it, all recorded in
[notes/context-256k.md](notes/context-256k.md) and [notes/webui.md](notes/webui.md):

- **The KV pool moved between boots of one command.** Byte-identical argv (the `DRY=1` launch line diffed against
  `/proc/<pid>/cmdline` of the running serve), same box, same cards: 902,153 tokens / 3.44x twice, and 887,983 /
  3.39x the third time -- 1.6%. The README's current-state rows now say what a launch printed rather than what the
  configuration has, and keep the dated readings beside them.
- **A missing `WEBUI=same` does not fail; it serves an empty page.** vLLM loads every plugin in its group by
  default, so the plugin logged itself as loaded and `/api/requests` answered 200 with `rows: 0`, no `lengths`, no
  `journal` and no error. It also left `R9700_WEBUI_JOURNAL` unset, so five minutes of real traffic was never
  journalled. Fixed where that fact belongs -- this box's machine-local env, with a comment naming the failure.
- **My instrument was wrong before the docs were.** Checking the merged page for `band_tok` against
  `/api/requests` found nothing and nearly caused a true claim to be rewritten: `lengths` rides the **status**
  payload (`serve/webui.py:3077`) in both implementations. After the restart both pages report the same band
  masses.

The `_restored` stamp then passed its first live test: the merged page holds one row from its own launch
(`source: engine`) and 99 from the launch it replaced (`source: journal`, "restored from the request journal of an
earlier launch (1795002184-2159531)") -- the case that sentence was written for, which the old boot-based test got
backwards.

Recorded, not yet fixed: `STOP=1 bash serve/native-flashnext.sh` clears the ranks with `pkill -9 -f 'vll[m] serve'`.
The bracket protects the pattern from matching `pkill` itself, not from matching any process whose command line
mentions the serve -- run from a wrapper that did, it SIGKILLed the wrapper (exit 137, no output). Needs
pgrep-then-kill excluding this shell and its parent, and a test that the caller survives.

## A request row that has no body has to say who did not keep one, and the only process that could is the door

Opened on the live box: `chatcmpl-95c0b444afff244f · null` with Input / Output / Reasoning / API response all empty,
and the note still claiming "The request body as it arrived." Same class as a cap printed without an answer: the
pane was reporting a lookup that found nothing, when nothing on this topology had ever kept a body.

- The payload **already carried** the reason (`input_note`); the page read it only under `detail.source ===
  "engine"`, and `source` is a key of `/api/requests` (the list) that never appears on the `/api/requests?id=`
  detail payload -- so that arm had never run, for any row, on any page. The pane now takes its sentence from the
  payload, and `detail-title` stopped interpolating `value.path` raw (an engine-stats row has no path, and the word
  "null" was in the heading).
- Why no path: read the dataclass, not the docs -- `vllm/v1/metrics/stats.py:288` `FinishedRequestStats` carries
  `request_id`, token counts, timings, finish reason; **no text, no path, no model**. On this box the Monitor list
  is the serve's own journal, attached read-only, so the sidecar never held those bodies either.
- Three arms, three sentences (engine stats / attached journal / journal of an earlier launch; relay rows keep
  bodies). The live box caught two wrong labels immediately: `boot` cannot mean "carried over" (a live row carries
  its own boot, and a boot is `<seconds>-<pid>`, so two journals opened in the same second share one -- every live
  row was labelled "restored"), and "restored from an earlier launch" is a claim about a dead launch when the
  writer is the **live** serve. `replay()`/`absorb()` now stamp `_restored`, never journalled or listed.
- Bodies are now possible at all: `GATEWAY_CAPTURE=<bytes>` + the request header `X-R9K-Capture: 1` make the door
  tap that one request -- the only process that pipes both directions. Bounded twice (bytes per side, last
  `GATEWAY_CAPTURE_KEEP` rows in RAM), indexed by the id in the engine's own answer, kept even when the connection
  died (`state: "incomplete"`), read back at `/api/capture`, which is **keyed by exception** because those rows are
  prompt text. A request that does not ask pays one header regex and is stored nowhere. The tap keeps a separate
  >= 2 KiB index head, because the id lives past the framing and a 32-byte cap would have stored rows nothing
  could ever ask for.
- Found by a test, fixed as a bug: `Records.start` stored `body[:CAP]` and `get` concatenated a str marker, so a
  bytes body would 500 the detail pane; it normalises now and the check feeds it bytes on purpose.
- A boot is `<seconds>-<pid>`, so two journals opened in the same second of one process share it -- the same
  collision that mislabelled the live rows, and it had also made the boot check pass only when the clock happened to
  tick. The test now declares the boots apart and asserts the watched row and the replayed row separately.
- The recipe "send X-R9K-Capture: 1" was printed twice under an empty pane (page fallback + sidecar sentence); the
  payload now says in a field (`says_capture`) that its own sentence covered it, and the page branches on the field
  rather than re-reading prose for a substring.
- The endpoint shipped broken and the running box could not show it: dispatch did `await capture_page(...)`, an
  await on a synchronous page function, so every read raised. The live gateway process predated the edit, and
  `gateway_capture()` swallows the failure -- which renders as "the door was asked and has no capture", the same
  sentence an uncaptured row gives. What caught it was the first test that fetched the page at all. Now
  `return capture_page(...)`, like `admin_page` beside it; the live gateway was restarted onto the fixed code
  (engine untouched) and re-verified end to end.
- The render harness's card arithmetic check required `N x M = headline` at a flat `max(0.05, 3%)`, which an idle
  box cannot satisfy however correct the card is (`170 x 0.003` printed for a fan-out of 0.0036). The bound is now
  the uncertainty the printed precision allows, pushed through the product rule; and because a sabotage run (fan-out
  off by 8%) showed BOTH bounds were blind at that precision, the harness prints that its check is inert rather
  than passing quietly.
- Live: an opted-in 102-byte request came back with `path=/v1/chat/completions`, `model=Qwen3.8`, `bytes_out 811`,
  the prompt intact and the model's `reasoning` extracted (`content` was `null`: the whole 24-token budget went to
  thinking). A row that did not ask says so, names the file and its writer, and adds that the door was asked and
  has no capture. Sidecar restarted; engine untouched, so the merged page on the engine's port keeps the old
  sentence until the next restart. `tests/test_gateway.py` 90 -> 100, `tests/test_webui.py` +21.

## The two context histograms start sharing a bar scale, because each one scaling to its own maximum made two full-width bars mean different things

The card's own thesis is that a prompt's row count is traffic and its uncached tokens are work -- and it drew both
histograms as **counts only**, letting the reader rank bands by the quantity the card says is the wrong one. This
box's list says how wrong: across the 100 rows in view, uncached `1k-8k` held **67 rows / 158,726 tokens** and
`64k-128k` held **2 rows / 167,217 tokens**. Two rows: 3% of the list, 44.5% of everything the engine computed. As
counts side by side, that band reads like a footnote.

- `_dist` now publishes the bands summed in tokens (`band_tok`), from the same loop that counts them; the page
  prints rows / % of rows / tokens / % of tokens per band. Both masses are checked to add up to the total printed
  above them, and `tests/render-monitor.mjs` recounts them from the rows the page was fed (exactly in fixture mode;
  live mode fetches the summary and the rows a moment apart and one 100k-token row makes any tolerance on a mass
  comparison meaningless -- the harness says so rather than loosening the number).
- One bar scale across both cards (`scale = biggest band in either`, stamped as `data-scale`), with a harness check
  that the two cards agree. Amber keeps meaning "more than one 8,192-token step of prefill".
- Bands are aligned grid rows with one axis line instead of a wrapping run of chips, and the axis and the rows are a
  **single CSS grid rule** -- an earlier draft wrote the column template twice, which would have made "the columns
  line up" a claim resting on two strings staying equal.
- No `band_tok` in the payload (older sidecar, or the merged page: `serve/plugin/r9700_webui` does
  `import webui as W` at engine start) means **em-dashes and `data-mass="none"`**, not zeros. Live on this box: the
  sidecar restarted and shows the masses; the engine was not touched, so its own page on :8180 keeps the dashes
  until the next restart. `tests/test_webui.py` covers the shared scale, the masses summing, the axis/row grid, and
  the none-is-not-zero rule.

## The key goes on the front door, not on the engine, because the engine's `--api-key` guards four prefixes and sits in `ps`

The entry above removed the door's exposure of the control plane. This one puts the credential decision in the same
place, for reasons measured on this box rather than assumed:

- the box already has exactly one socket on a LAN address -- from a LAN address, `:8180` (engine), `:8181` (the
  Monitor sidecar), `:8090`/`:8092` (the two `llama-server` sidecars) are connection-refused, `:8080` is the door;
- `bench/` and `tools/` already aim at the door: ten of their defaults say `localhost:8080`, and the two that say
  `127.0.0.1:8180` (`bench/itl.py`, `tools/soak-mixed-step.py`) are the fault-hunt tools that bypass the door on
  purpose. So keying at the door and keying at the engine cost the benches the same thing -- they would all have to
  send a header -- while an engine key costs a restart (4 min of weights) and hands the Monitor sidecar a model
  credential, which is the opposite of 2026-11-15's lesson that the page has to answer when the engine cannot;
- vLLM's `--api-key` is a **command-line argument**, so it is readable by every local user through `ps` /
  `/proc/<pid>/cmdline`. The door reads its key from a mode-0600 file (`GATEWAY_KEY_FILE`) and never puts it in argv.

`serve/gateway.py` now groups what it forwards -- **DENIED** (the 23 control-plane paths, whatever the key), **OPEN**
(`/health` for `setup.py`'s watcher, `/metrics` for the door's own gate poller, the Monitor's page and its data
endpoints: the page whose job is to survive a wedged engine is the wrong place for a credential question), and
**KEYED** for everything else, so a new engine route is protected by being unknown. `/api/notify` is keyed by
exception rather than swept in by the `/api/` prefix, because it writes the webhook that pages a phone.
`/tokenize` and `/classify` are keyed because `GUARDED_PREFIX` never covers them. The check is a constant-time
digest compare on the header bytes the door has already read: it does not parse a body, and the hop-cost check
("hop must be < 2 ms") still passes. `tests/test_gateway.py` 65 -> **90 checks**.

It ships **observing**, exactly like the admission gate: with `GATEWAY_KEY` set and `GATEWAY_KEY_ENFORCE` unset the
request still reaches the engine and the door counts it in `auth.counts.auth_would401` **and names the paths**
(`auth.unkeyed_paths`) at `/api/gate`, because a key that silently 401s the LiteLLM hosts in front of this box is an outage, and the decision
to enforce should be made on that list. The blob reports the key as a length and a source (`file:...`, or
`GATEWAY_KEY (in argv: readable by ps; use GATEWAY_KEY_FILE)`), never the value.

The key asks **remote** peers; a request that arrived on loopback is exempt unless `GATEWAY_KEY_LOCAL=1`, for the
same reason the control-plane rule is loopback-shaped -- a local process that wanted the model uncredentialed
already has `127.0.0.1:8180`, so keying it at the door chooses which loopback door to present a credential to
rather than adding a boundary. While writing that check the rule had to be widened: loopback is a **net**, not one
address (`127.0.1.1` is this host's own name on `lo`, `::ffff:127.x` is the same in v6), so a rule naming
`127.0.0.1` would have refused a request that came from the box.

Door-only keying spends the depth it gave up on one invariant -- the backends are loopback-only -- and nothing in
this repo enforced that invariant: `setup.py`, `tools/recipe-check.py`, `serve/native-flashnext.sh` and
`serve/lib/localenv.sh` contain no check of the bind, and the box had been carrying `HOST=0.0.0.0` in its
machine-local file until 2026-11-19, rescued from applying only because a later line set `HOST` again. So:

- `serve/native-flashnext.sh` **refuses** a non-loopback `HOST` (exit 1, naming the door and the four guarded
  prefixes) unless `ALLOW_LAN_ENGINE=1` says it out loud, in which case it WARNs about what is being walked past;
- `tools/recipe-check.py` gained an **exposure read**: which of *our* ports sit on a non-loopback address (not
  every listener -- `ss -ltn` on this box lists 80-odd, including sshd, `127.0.0.54:53` and the engine's own rank
  sockets on `192.168.1.120`, and a report that sweeps them in hides the one fact that matters), what the door
  says about its own key, and what the engine does with an uncredentialed `/v1/models`. On this box: `0.0.0.0:8080`
  and nothing else, engine answers 200 with no credential, door reporting its key state. Given a saved payload it
  prints `exposure: NOT ASKED` rather than reassuring anyone that nothing is exposed -- same rule as the launch
  flags: what was NOT measured has to say so whichever verdict came first;
- `tests/test_webui.py` had two checks that asserted the old posture with a fabricated `HOST=10.20.30.40` ("a
  machine-local env beats the repo default" and the `METAONLY` record of it). They are now driven by `127.0.1.1`
  -- legal, and it proves the rule is about the net -- and three new checks cover the refusal: nonzero exit, no
  `launch:` line, and the override printing what it walks past. Plus one live check that the exposure read finds
  exactly one of our sockets facing the LAN, and that it is the door.

Live on this box as of 2026-11-19, engine never touched (checked in flight first: one request was running -- seq
95932, 103,302 prompt tokens / 423 completion, 3.3 s -- and it had finished before the door restarted). The key is
48 hex chars in `~/.config/r9700-stack/gateway.key`, mode 0600, named in the machine-local file as
`GATEWAY_KEY_FILE`, with `GATEWAY_KEY_ENFORCE=` deliberately empty and a comment saying what has to be true before
that is worth flipping. The door's first line now reads `auth: keyed by default, open=15 exact + ['/web/'] prefix;
asked of remote peers only (loopback exempt...); key=set from file:...; observing`. Measured through it: a peer on
`192.168.1.120` asking `/v1/models` with no credential got 200 and was counted (`auth_would401 1`,
`unkeyed_paths {"/v1/models": 1}`), the same request with the key counted `auth_ok 1`, `GET /get_world_size`
through the door is still 404, and the LiteLLM hosts on .200/.222 reconnected by themselves on new ports. The
enforcement decision is now a reading off `/api/gate` rather than a guess about what those hosts send.

## The front door stops forwarding the engine's control plane, because `--api-key` does not guard it

`serve/gateway.py` routes "everything else" to the engine. Enumerating the installed wheel's route table (0.32)
rather than reading the docs showed what that hands a client who can reach the door: vLLM's `--api-key` guards
exactly four prefixes -- `GUARDED_PREFIX = /v1 /v2 /inference /cohere` in
`entrypoints/serve/middleware/authenticate.py` -- and the engine's control plane is registered outside all four:
`/sleep`, `/wake_up`, `/pause`, `/resume`, `/abort_requests`, `/reset_prefix_cache`, `/reset_mm_cache`,
`/reset_encoder_cache`, `/release_kv_cache_memory`, `/start_profile`, `/stop_profile`, `/update_weights`,
`/start_weight_update`, `/start_draft_weight_update`, `/finish_weight_update`, `/update_weight_version`,
`/init_weight_transfer_engine`, `/shutdown_weight_transfer_engine`, `/weight_checker`, `/weight_info`,
`/collective_rpc`, `/get_world_size`, `/is_scaling_elastic_ep`. A door bound to a LAN interface therefore offers
"stop the model", "wipe the cache everyone is hitting" and "run code on the ranks" with no credential in the way.

Those paths now answer **404 from the door, with the engine never contacted** -- the check runs before the
admission gate's accounting and before an upstream connection exists, and it is counted apart from the gate's
holds (`/api/gate` now carries `admin: {paths, GATEWAY_ADMIN, denied}`; the gate's holds are a KV-pressure story
and an auth-shaped refusal inside them would make the Monitor row lie about both). `GATEWAY_ADMIN=1` forwards
them, and then only to a loopback peer -- the peer is read from the socket at connect time, because no header can
change which socket a request arrived on. The operator's way in stays an ssh tunnel. Read-only diagnostics
(`/version`, `/load`, `/server_info`, `/tokenizer_info`) still go through: the Monitor and `setup.py` need them.

`tests/test_gateway.py` grows 17 checks (48 -> 65): each control-plane path returns the door's 404 with
`type: gateway_admin`, the fake upstream's request log proves none of them got through, the refusal count is
readable where the Monitor can see it, the read-only diagnostics still route, and an `ADMIN=1` door does forward
(so the escape hatch is real rather than documented). The hop-cost check is untouched and still passes: the rule
reads headers the door has already read, never the body.

`~/.config/r9700-stack/native.env` (box-local, not in the repo) carried the same contradiction the door was about
to expose: its 2026-11-15 block says "the engine, both CPU sidecars and the Monitor page are now reached through
ONE address", and yet `R9K_WEB_BIND=0.0.0.0` had the webui sidecar answering on every interface -- which is what
`ss` still showed -- and a stale `HOST=0.0.0.0` from before the door survived only because a later `HOST=127.0.0.1`
overrode it. Both are fixed and the comments now say the current reason instead of the reason from before the
door existed: one LAN surface (the door on 0.0.0.0:8080), everything behind it loopback, the Monitor reached at
`http://<box>:8080/monitor`. `DRY=1` on the two launchers confirms it: sidecar `--bind 127.0.0.1`, door
`GATEWAY_BIND=0.0.0.0 ENGINE=http://127.0.0.1:8180`.

**Live as of 2026-11-19, with the engine never touched.** Checked first that nothing was in flight
(`vllm:num_requests_running 0`, `waiting 0`, `kv_cache_usage_perc 0.0`; 8080 held four idle keep-alive
connections from 192.168.1.200 and .222 -- LiteLLM's warm sockets, not requests in flight), then restarted the door
and the sidecar through their own scripts. Confirmed after: `ss` shows exactly one of our sockets on a LAN address
(`0.0.0.0:8080`, the door) with 8180 / 8181 / 8090 / 8092 all on `127.0.0.1`, and from the LAN address those four
answer *connection refused*. Through the door from the LAN address: `/v1/models` 200 (`Qwen3.8`), `/monitor` 200,
`/api/status` 200, `/v1/embeddings` 200 (dim 1024), `/v1/rerank` 200. Control plane through the door: `/sleep`,
`/reset_prefix_cache`, `/collective_rpc` → 404 `gateway_admin`, `/api/gate` counting `denied: 3`, and
`/health` on the engine still 200 -- the refusal happens before an upstream connection exists. The door's own log
line starts `control-plane=not forwarded (23 paths)`. Clients reconnected by themselves: four new ESTABLISHED
sockets from .200 and .222, different ports, no client-side change.

Three checks in `tests/test_webui.py` were pinning the old posture (they demanded `HOST=0.0.0.0` in the box file and
`0.0.0.0` binds for the sidecar) and failed, correctly: the box file had been carrying `HOST=0.0.0.0` rescued only
by a second `HOST=127.0.0.1` later in the file, so the check was passing on ordering rather than on the box being
loopback-behind-a-door. They now assert the topology instead -- one address exposed (the door), engine and pages
loopback, no line that would re-expose the engine if the file were tidied -- plus a live check that the running door
refuses a control-plane path (a read-only one, `/get_world_size`, so the test can never put the model to sleep even
if `GATEWAY_ADMIN` is ever set).


## The README says which machine every number came from, and it lost a sixth of its length doing it

Documentation and measurement-provenance pass; no kernel, launcher or plugin code changed.

**Two machines, one legend.** The file had been accumulating numbers from three hosts -- the release-gate box
(VM100: eight R9700, 210 W a card, -42 mV, a KVM guest with emulated PCIe switches whose 120 V feed holds eight-card
runs to a -500 MHz SCLK offset), the older Gen3 test box, and this repo's own four-card native box (Gen5, no docker,
**no power cap**, ~299 W a card at `gpu_busy_percent` 100) -- without ever printing the difference in one place. There
is now a legend table at the top of `Speed`, the front-matter note points at it, and every Speed subsection carries
its box and its power in the heading ("the 210 W gate box", "the native box, uncapped"). Card count is now stated as a
deployment shape rather than a machine: the same 4-card launch was gated on the first box at 210 W and run on the
second uncapped, and the 225-against-186.7 disagreement between them is recorded with the reason rather than averaged.

**The gate table names the tag each number came from.** The old rows were undated ranges: `216-222` for the 27B and
`210-225` for Flash-Next whose low ends exist in no release note, and GLM's KV cell still said 176-210k four releases
after `KVMEM 2.65` took the pool to **284,829**. Each row now names the tags its range spans, quotes the newest gate's
number, and says what the range moves with (`KVMEM`/`UTIL` for the pool; for GLM also an instrument change -- the
"single stream" column is the gate probe's mean over its four prompt types for the Qwen rows and a **decode-only
median** for GLM from v0.4.0 on, which is why v0.3.8 reads 100.0 and v0.4.0 reads 88.1 with no regression between
them). The 27B's last gate is v0.4.3 (217.1 into the same 367,494-token pool), not v0.4.2.

**The release figure says the same thing.** `docs/summary-page.py` now labels every decode bar with its machine and
clock condition (`210 W gate`, `210 W gate, -500 MHz`, `the native box, uncapped`) instead of tagging only DeepSeek
with the clock offset -- GLM's 100 tok/s sits at the offset too, and both eight-card rows are the capped box. Its
header said "vLLM 0.32 line, nightly 2026-10-25" two releases after the pin moved: it now says `image vLLM 0.33.0 ·
native venv 0.32.0`, which is also what the badges say. Its two model descriptions were wrong about the expert counts
(Qwen3.8-Flash-Next is a 512-expert MoE; GLM-5.3-Flash is the 288-expert one), and the SVG/PNG were re-drawn from the
corrected script.

**Cut, not deleted.** 1,204 lines -> 997, and the lines it kept carry their machine. The long real-traffic, native-262k, Monitor-forensics and deployment
sections are summarised here and kept in full in `notes/`: before any paragraph went out of the README, every number
in it was checked against `notes/`, and the two that lived nowhere else (the 15-minute 51.7 / 7,893 tok/s trailing
reading, and the `2.0 -> 8,481` stream-card jump that motivated the fixed-height note slots) went into
`notes/webui.md` first. `tests/test_readme.py` now fails on the shape failures this pass found rather than only the
links: unbalanced fences (one stray ``` had been swallowing 13 lines of prose and a note link), markdown links inside
a fenced block, in-page anchors that resolve to nothing, a superseded tag's figure embedded as the release image, and
backticked repo paths that do not exist.

**Prose.** The file mixed ` -- ` and `--`; body prose is em dashes now, with `--` kept only inside code and flags.
`v0.4.5` is tagged (annotated, on the release-notes commit) with a message that says what it is not: no eight-card
gate was re-run for it, and the live serve still answers `plugin 0.4.4`.


## This box serves Qwen3.8-Flash-Next again, and the 262,144-token profile finally has its honest name

Super VL 120B is parked, not reverted: its config sits in `~/.config/r9700-stack/launches-available/supervl-32k.json`,
`native.env`'s `MODEL=` names the Qwen directory again, and everything the model needed -- `quant/modelopt.py`, the
`r9k_relu2_quant_fp8` kernel, the native dense NVFP4 path, the Nemotron-H family block, `notes/nemotron-super-vl.md`
-- stays in the tree. Swap cost: `bench/gate.sh` PASS (procs 0, MemAvail 86.5 GiB, VRAM hi 0.06 GiB), boot to health in
240 s, then 1,136 tok/s aggregate at 16 streams and 9,513 tok/s reading an 8k prompt on the same four cards.

**The rename: `262k` -> `256k`.** 262,144 tokens is 256 x 1024; the old label rounded the token count in decimal and
then attached a `k` that means x1024 everywhere else in this repo. No value moved -- the window was always
`--max-model-len 262144` and every measurement in `notes/context-256k.md` was taken there. What changed: the
launcher's profile (`CTX=256k`, with `CTX=262k` still resolving and printing that it was renamed, so muscle memory and
dated notes get a correction rather than a refusal), this box's launch config (`launches/256k.json`, `name` field
updated, note records why), the note file (`notes/context-256k.md`, with a stub left at the old name so the dated
references in CHANGELOG and PROGRESS still resolve), and every label in README, `serve/webui.py`,
`tests/test_setup.py` and `tests/test_webui.py`. The dated prose in CHANGELOG and PROGRESS is left exactly as it was
written: rewriting a record to fix a label makes the record wrong instead of the label right. Three new guards in
`tests/test_setup.py`: the profile name and its stated window, the retired name resolving with the rename printed, and
no live file calling the profile `262k` unless the nearby text says it was renamed (a line-based version of that guard
failed on the README's wrapped parenthetical, so it reads a window of text now).

## Nemotron-3.5-Super-VL-120B-A12B serves on four R9700s: its NVFP4 experts convert to MXFP4 while loading, the MoE grew an ungated-MLP activation kernel, and the largest win was deleting a flag

The checkpoint is `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` (70 GB, `modelopt_mixed`, 512 routed experts,
top-22, a 1024-wide MoE latent, 40 Mamba2 + 40 MoE + 8 attention layers). ROCm has no NVFP4 MoE backend, so stock
serves its 40,960 declared routed-expert matrices (41,984 expert tensors on disk, the MTP block's 1,024 not listed in
the config) through a dequantizing emulation. `quant/modelopt.py` now registers
`modelopt_mixed` and hands those experts to the libr9k grouped MXFP4 x FP8 GEMMs, converting each expert in the load
path with the `nvfp4_to_mxfp4` helper `quant/nvfp4.py` already carried: no offline repack, no extra disk, 17.72 GiB a
card instead of 18.52, and **+18-22% on short / +12-17% on long generation** at identical settings (73 -> 86 tok/s at
MTP=2 with graphs on).

* **the blocker was the MLP shape, not the quantization.** Nemotron-H's MoE is `activation_without_mul` with
  `mlp_hidden_act=relu2` (vLLM `MoEActivation.RELU2_NO_MUL`): one matrix per side, no gate half, so libr9k's fused
  epilogue — `silu(g) * u` at `g = row*2I`, `u = g + I` — correctly refuses the layer. `r9k_relu2_quant_fp8` does
  relu^2 plus the per-row e4m3 quant over a single half, and its output bytes are **identical to vLLM's own reference**
  at I = 255/672/1024/2688. The wrapper advertises `RELU2_NO_MUL` only when the loaded `libr9k.so` carries the
  symbol, so an older .so falls back to stock instead of failing at the first decoded token.
* **`--enforce-eager` was costing 3x** — 27 -> 73 tok/s on the same weights and the same MTP, because 88 backbone
  layers of small GEMMs at one stream is a launch-overhead problem before it is a kernel problem. Single stream now
  runs **94-102 tok/s** at a 300-token generation and **442-462 tok/s aggregate at eight streams** (57-62 a stream),
  against **262-272** for the same model on stock experts: the conversion is worth +30% single stream and +68-72% on a
  full wave, because at one token a step the expert weights are a latency problem and at eight they are a bandwidth
  one. The MTP knee
  is 4-6 drafts (acceptance 2.62 at 2, 3.02 at 3, 4.73 at 10); `MTP=4` ships. The ladder is in
  [notes/nemotron-super-vl.md](notes/nemotron-super-vl.md).
* **the conversion is a requantization and is labelled as such**: block-16 e4m3 scales become block-32 e8m0, leaving
  the weights ~11% off an exact NVFP4 dequantization. A two-arm A/B on identical launches says the answer cost is zero
  at the resolution available: **GSM8K-200** (thinking on, conc 8) reads **193/200 = 96.5%** through the converted
  experts against **190/200 = 95.0%** on stock -- three questions out of 200, inside the sampling width -- and the
  needle at 30,073 tokens hits on both arms. What is not free is stated rather than hidden: this is not bit-exact
  serving of the checkpoint, and `R9K_DISABLE=nvfp4` puts the layer back on stock in one flag.

Two things the checkpoint demands that cost an hour each: `hf_quant_config.json` must be present in the model dir (the
MTP draft path reads that file rather than `config.json`'s `quantization_config`, and without it the launch dies on
`Cannot find the config file for modelopt_mixed`), and the launch needs `REASONING=nemotron_v3` plus
`--mm-processor-kwargs {}` — the Qwen parser and the Qwen `size` kwarg are both wrong for this processor.

* **the 83 dense NVFP4 linears came off the emulation as well, and the cudagraph size list was 20% short.**
  `quant/modelopt.py:_dense_native` serves `mixer.shared_experts.{up,down}_proj` from libr9k's native NVFP4 kernel —
  the ModelOpt twin of the path `nvfp4.py` already had for compressed-tensors: exact e2m1 codes, the per-tensor
  global scale as a per-row fp32 multiplier, fp8 activations, `R9K_MODELOPT_DENSE=stock|mxfp4|native`. Whether
  ModelOpt writes its block scales row major or in the CUTLASS 128x4 interleave is answered by a probe rather than
  by reading the loader: it runs the stock kernel and ours on the same rows for each candidate layout and keeps the
  one that agrees (0.1014 for row major at 1344x4096; the swizzled candidate is not even constructible there,
  because 1344 is not a multiple of 128). Separately, the decode batch is `NSEQ x (MTP+1)` rows -- 40 at NSEQ=8 and
  MTP=4 -- and the shipped capture list jumped from 32 to 48, padding 20% of every GEMM in the step. Adding 40 to
  `serve/native-flashnext.sh`'s default took an all-stock 8-stream wave from 262-272 to 306-328 tok/s. Net on this
  model: 93.9 tok/s a stream, 487-559 aggregate at eight streams, GSM8K-200 191/200 -- and said plainly: the dense
  kernel's gain sits inside this box's +-10% wave-to-wave spread, the size-list fix sits outside it.
* **three plausible assumptions about this model died in the measuring.** The Mamba2 projections are not bf16 -- the
  checkpoint's 113 FP8 entries *are* the backbone (`mixer.in_proj` / `mixer.out_proj` across 40 layers, plus the
  attention `q/k/v/o`), already served by `ROCmFP8ScaledMMLinearKernel`. TP4 is not on plain RCCL: the launch's
  `Using ['PYNCCL'] all-reduce backends` line names the sub-backends inside `CudaCommunicator`, while the plugin's
  one-shot N-rank all-reduce installs by default for `ws > 2`. And retuning the MoE tile configs for these shapes is
  worth 1-2.5%, not more -- `tuning/decode_moe_sweep.py` now takes `--w13 N,K --w2 N,K` so a checkpoint that is not
  Flash-Next can be swept at its own shapes. The trap worth recording: a plugin module that fails to import is only a
  WARNING (`r9700_vllm: modelopt_mixed not registered: NameError(...)`), the engine still answers `/health` and
  serves quietly on stock kernels, and one full measurement arm ran that way before the ten-second registration
  check -- `register()` then `get_quantization_config("modelopt_mixed").__module__` must print
  `r9700_vllm.quant.modelopt` (a bare import registers nothing) -- caught it.

* **the wave width, and one knob that went backwards.** Super VL came up at `NSEQ=8` because that is the Qwen
  recipe's number. At `NSEQ=16` -- capture list extended to cover 80 rows, the decode shape there -- 16 streams move
  the aggregate to **712-752 tok/s at ~48 tok/s a stream** (the Spark reference for 16 users is ~146 aggregate), 8
  streams stay where they were, and a 30k-token context still decodes at 18 tok/s with 16 in flight; the price is a
  smaller KV pool from the bigger graph pool (1,450,583 -> 1,102,970 tokens, still 33 requests deep at 32k).
  **`NBT=16384` is the opposite of what it sounds like**: cold prefill 6,787 -> 5,310 tok/s, TTFT 4.43 -> 5.66 s, and
  276k tokens of KV eaten by the higher activation peak. 8192 stays. And the measurement floor got pinned down: the
  single-stream column spans **93.9-112.3 tok/s** across launches that differ by nothing which should touch it --
  which is why the interleaved repeated-run harness moved from footnote to owed list.

* **the last big kernel lever got sized, and it is not big.** The plan was to profile the decode step, read the Mamba2
  conv/scan share, and decide whether a hand kernel deserved days. Engine-level tracing does not survive this model
  on this box: `--profiler-config {"profiler":"torch","torch_profiler_activities":["CUDA"]}` starts, the workers then
  stop progressing, and five minutes later EngineCore dies with `RPC call to sample_tokens timed out` leaving an empty
  trace directory (the same family as the old rocprofv3 complaint in `notes/decode-step.md`, harsher at 4 ranks with
  graphs). So the sizing went through a graph-timed standalone probe at the checkpoint's real shapes instead --
  `tuning/decode_mamba_probe.py`, shapes read from a safetensors header: `in_proj [18560,4096]` FP8 *with an
  `input_scale`, so static W8A8*, `conv1d [10240,1,4]`, `out_proj [4096,8192]`.
  At the shipped 16-stream/MTP=4 batch a mamba layer is **152 us** (in_proj 26.5 + conv1d update 4.9 +
  selective_state_update 98.6 + out_proj 22.1) -> **6.08 ms over 40 layers**, and the step there is ~70 ms. So mamba
  is **9% of the step**, the piece a hand kernel could replace (conv + state update) is **4.1 ms = 6%**, and a 2x scan
  would be worth 2-3% -- under this box's +-10% floor. **Dropped.** The subtraction does pin where the mass is: MoE
  GEMMs 16.5 ms (26%, from `tuning/decode_moe_sweep.py` at 1760 rows), mamba 9%, and ~45 ms still unaccounted --
  all-reduce at ~640 KB messages, MoE glue, the drafter's 4 draft passes, attention, lm_head. All-reduce has existing
  tooling, so it is next.

* **the communication ledger, and the rule that kills levers.** The engine calibrates its own collectives at every
  launch, and on this box (bf16, us a call, `RCCL / one-shot / two-shot`) it reads: 5K 23/7/10, 20K 37/8/9,
  40K 37/13/10, 80K 37/17/12, 160K 41/--/18, 320K 47/--/28, 480K 52/--/32, choosing `one-shot <= 20 KiB, two-shot
  <= 480 KiB, RCCL above, compressed (ar4, 4-bit) from 512 KiB`. Super VL's message is `NSEQ x (MTP+1) x 4096 x 2 B`:
  40 KB at one stream, 320 KB at eight, 640 KB at sixteen; the count a step is **88** (40 mamba `out_proj` + 40 MoE + 8
  attention `o_proj`; `shared_experts` are `reduce_results=False` and fold into the MoE's reduce) plus ~8 from the
  drafter. So all-reduce is **2.7% of the step at one stream, 3.6% at eight, and <= 7.5% at sixteen** (the 640 KB
  compressed point is unmeasured; exact at that size extrapolates to 55-60 us, and we run the compressed path, so that
  is an upper bound). RCCL is 1.7-3x worse at every size we use, i.e. the big win is already taken. Rule recorded with
  it: ceiling (what a perfect fix removes) vs this box's +-10% floor (~7 ms at a 70 ms step) -- under ~5 ms does not
  get engineering time, because it can never be shown. All-reduce, Mamba2 and MoE tiles all fail that test; the only
  remaining candidate with a possible >10% ceiling is the unaccounted mass (MoE glue at top-22 of 512 experts, the
  drafter's 4 passes, launch gaps), which wants a probe, not a kernel.
  Two tool gaps surfaced: `R9K_AR_HIST=1` instruments only the TP=2 `R9kAllReduce` (the TP4 N-rank/ar4 path we run logs
  nothing), and `R9K_ARN_CAL_SIZES_KB` silently drops probes above the scratch pool, so our exact 640 KB size is never
  probed. And the profiler verdict is final now: CUDA-activity-only, `record_shapes:false`, one 40-token request in the
  window -> request 500 after 300 s, EngineCore dead, empty trace directory. No per-kernel ledger for this model.

* **the MoE glue got probed too, and it fails the same test.** `tuning/decode_moe_glue_probe.py` times every non-GEMM
  move a MoE layer makes at this checkpoint's shapes (512 experts, top-22, `moe_latent_size 1024`, bf16 **replicated**
  `fc1/fc2_latent_proj`, relu2, grouped top-k with an `e_score_correction_bias`). A layer costs 89.1 us at one stream,
  98.7 at eight, 123.8 at sixteen -> **3.6 / 4.0 / 5.2 ms a step** = 11% / 5.8% / 7.5% of the step. The largest item is
  **`grouped_topk` at 42-51 us and nearly batch-independent** (the 512-expert scan/sort dominates) = 1.7-2.0 ms a step
  -- and it is *already* vLLM's fused fast path (`VLLM_USE_FUSED_MOE_GROUPED_TOPK` defaults on and its conditions
  `num_expert_group <= 32, topk <= 32, bias present` all hold here), so there is no flag to flip. Our own fused router
  cannot take it over: `R9K_MOE_ROUTE` defaults to `stock` and `moe/route.py` refuses any `scoring_func` that is not
  plain softmax. For scale, on Flash-Next that router does top-k + align in one launch at ~2.2 us. A glue project is
  therefore worth ~2.5-3 ms a step: under the bar. With this, the subtraction closes: at 16 streams of a ~70 ms step,
  MoE GEMMs 16.5 ms (26%), MoE glue 5.2 (7.5%), mamba 6.1 (9%), all-reduce <= 5.3 (<= 7.5%), and the remaining ~35 ms
  is a long tail of 1-3 ms pieces (attention, the drafter's 4 passes, lm_head, sampler/spec-rejection, launch gaps).
  **Nothing on this model has a 5 ms ceiling left** -- which is what "close to the box's limit for this checkpoint"
  looks like in numbers. Remaining gains are config-level and gated on the repeated-run harness.

* **the box's standing state is now a decision instead of a coincidence.** Until now the checkpoint came from whatever
  a hand-typed command carried: the launcher's default `MODEL` was the Qwen directory and `launches/262k.json`
  described Qwen, so a reboot or a bare `./setup.sh` would have brought back a different model on a box everyone
  believed was running Super VL. Now: the checkpoint is `MODEL=` in `~/.config/r9700-stack/native.env` (a box fact);
  the measured shape (MTP=4, NSEQ=16, MAXLEN=32768, capture sizes through 160, `nemotron_v3`, `pythonic`,
  `--mm-processor-kwargs {}`, `--trust-remote-code`) is a **`FAM=nemotronh` block in `serve/native-flashnext.sh`,
  chosen by grepping the checkpoint's `config.json`** -- because the launcher's own rule is that no measured number
  lives in native.env where `tools/recipe-check.py` cannot hold the engine to it; and `launches/supervl-32k.json` is
  the single file in the store (two files means a bare run *asks*, and with no keyboard it refuses). The Qwen launch
  is parked in `launches-available/262k.json`, one command from coming back. The watcher is armed on purpose:
  `restart_on_crash: true`, 3 per hour, probing :8180 rather than the :8080 door, with the fault ledger keeping an
  auto-restart from hiding a fault. `tools/recipe-check.py` passes on the live launch, and the launch through the
  stored config measured 99.1 tok/s at one stream / 709 aggregate at 16.
  Two test files became family-aware because the launcher did: `test_setup.py` grepped *the* `: ${MAXLEN:=...}` and
  asserted it equals README's 262144 (now each family's default is located in its own place and checked against its
  own README line), and `test_webui.py`'s multimodal fixtures assert the Flash-Next `size`-kwarg form (now they pin
  the family instead of inheriting the box's checkpoint -- an omni line is `--mm-processor-kwargs {}`, which the strip
  regex does not match, so a flip looked like a no-op). Neither was the change being wrong; both were the change being
  real. Still open on this box: one `test_webui.py` failure (About page, mm-ON payload) that predates all of this, and
  the fact that **the gateway has no model alias** -- a client asking for `Qwen3.8` gets an error, not Super VL.

* **the vision path got exercised, and it is bounded, readable, and expensive.** `bench/mmvl.py` generates its own
  test images (codes printed in the pixels to read back) and prices an image as a difference in `prompt_tokens`
  against the same text with no picture. The bound is the checkpoint's own -- patch 16, merge 2, `min_patches 1024`,
  `max_patches 13,312` -- so **every image arrives as 256 to 3,328 tokens**: +287 (200x160, floored and upscaled),
  +502 (800x640), +800 (1200x654), +3,313 (2560x1440, i.e. exactly on the cap), +4,973 for four pictures.
  Comprehension follows that bound: **ECHO-5150 and BRAVO-2288 read correctly** at 800x640 and 1200x654, while the
  3.7 MP page misreads CHARLIE-9915 as "CIARLE" and the upscaled 200x160 page reads the headline but not its 24 px
  code line -- the rule for clients is a crop, not a screenshot. Two more facts worth having: image turns need a real
  token budget (`max_tokens=900` gave `finish=length` with only the chain of thought emitted), and TTFT carries the
  encoder (0.92 s for the 0.8k-token page, **2.06 s** for the 3.3k one). Five images answer 200 rather than the stock
  400 and cost exactly the same four as a four-image prompt, because `compat/mm_last_turn.py` defaults on
  (`R9K_MM_LAST_TURN=1`) -- transcript replay does not re-pay for old pictures, and the stock refusal is unreachable
  while it runs. Video is refused as configured. And **the number a mixed service needs: 8 text streams alone are
  753.7 tok/s; inject four image requests and the text aggregate falls to 487.1 (-35.4%); inject four long-*text*
  requests with the same prefill volume and it falls to 542.2 (-28.1%)** -- so ~28 points of the hit is extra prefill
  and ~7 points is the encoder, repeated across two runs (-36.6%, -35.4%), outside the box's +-10% band. A text-only
  service should therefore run `MM=0` on purpose, and a mixed one should reckon with 4 x 3,328 = ~13.3k tokens of
  injected prefill per prompt.

* **asked how far the context can actually go, and the answer is latency, not memory.** The KV pool is not the limit --
  and raising `MAXLEN` makes it *bigger*: 1,099,694 tokens at 32,768, **2,846,376 at 262,144** (10.86x concurrency at
  the full window), **3,482,333 at 1,048,576** with `NSEQ=1 MM=0` (the checkpoint declares
  `max_position_embeddings = 1,048,576`, four times Flash-Next's). **With images ON, 1M does not boot**: the multimodal
  encoder-cache budget tracks the window rather than the mm limits (`a budget of 1,046,529 tokens`) and a worker is
  killed; vLLM 0.32 has no flag for it, so the image-enabled ceiling lies between 262,144 (fine) and 1M (not). What
  caps depth is time: cold needle runs hit at every tier -- 30k 5.72 s TTFT / 5,256 tok/s prefill / 18.3 tok/s decode at
  depth, 150k 59.8 s / 2,509 / 4.1, 250k 144.0 s / 1,737 / 2.4, 300k 198.3 s / 1,513 / 2.2, **600k 713 s / 842 /
  1.2** -- while per-card VRAM never moved off 29.5-29.8 GiB. So 600k is served correctly today, 1M holds but is
  unverified and image-less, and **262,144 is the value that costs nothing**; making it standing is a service decision
  (one client could then occupy the box for ~2 minutes, and `MAX_INPUT_TOKENS` is currently off) that would also need
  the launcher family block, the store file and the two tests moved together.

* **32k stays standing; 262k and 1m became launch options rather than folklore.** The Nemotron-H family block now takes
  `CTX=32k|262k|1m`: `262k` is the window whose KV pool *grows* (2,846,376 tokens, images on, NSEQ=16), `1m` is the
  checkpoint's own 1,048,576 and **turns images off by itself** with a printed reason (the encoder-cache budget follows
  the window -- that is a measurement, not a preference) at `NSEQ=1`; an unknown `CTX` exits 2 instead of quietly
  falling through, and `MAXLEN=` still overrides a profile. `tests/test_setup.py` now guards the block, the README
  lines and the **resolved argv**, resolving the profiles with `DRY=1` -- which is safe to do while the box is serving
  because the launcher guards every write on DRY. All 7 new checks pass and the live serve shows no recipe drift. Still
  open and now the only sharp edge: `MAX_INPUT_TOKENS` is off, so whoever runs one of the deep profiles is letting a
  single client occupy the box for minutes.

* **the box answers exactly one name, `SuperVL`, and there is no `Qwen3.8` alias -- what had gone stale was our own
  tooling.** Aliases were worked through properly before being declined: vLLM's `--served-model-name` takes a list,
  `check_model` accepts any entry and `/v1/models` advertises all of them, so `Nemotron-Super-VL-120B` (no quant suffix,
  so it survives a repack) and the upstream model-card id were both available, with the first entry canonical because
  the serving layer returns `base_model_paths[0].name`. One name shipped: every alias is a surface that has to stay true
  across a model change, and `Qwen3.8` would have kept a client believing in a model this box does not run. The claim
  that anything was broken was checked rather than assumed -- every log since the switch searched for vLLM's
  `does not exist` refusal, **zero hits**. What was actually stale: **sixteen files under `bench/` and `tools/` still
  posting `"model": "Qwen3.8"`**, whose 404s (which list nothing) read like a server bug in the middle of a measurement.
  All of them now resolve through `bench/served_model.py` -- `MODEL=` if set, else the first id on `/v1/models` -- and
  `bench/needle_long.py` additionally takes its **tokenizer** from the ModelCard's `root`, because an id from one model
  and a tokenizer from another mis-counts every tier and errors nowhere. Verified end to end: `eval.py selftest`,
  `warmup.py` and a 1,276-token needle tier all ran against `SuperVL` with no name given anywhere; `tests/test_served_names.py`
  now forbids a literal name in `bench/`/`tools/`, asserts `/v1/models` answers exactly one id equal to the launcher's
  `SERVED_NAME`, and proves the stale name is refused.


### The two figure surfaces the model was missing from, and the tool bugs that came with them

- `docs/summary-page.py` keeps the README's one-page release figure as data. It had no Super VL row at all; it now
  carries the model card, a decode bar at **94** ("94-112 across launches; stock: 27 eager, 73 graphs") and two fact
  rows (**712-752 tok/s** at 16 streams, **600,068 tokens** read cold). Its version pill still claimed `v0.4.2 ·
  2026-11-04` -- the tree has no tag past v0.4.4 -- so it reads `main · 2026-11-18`; canvas 1000 x 1382 → 1000 x
  1902, PNG re-rendered at 2000 x 3804. `tests/test_readme.py` failed on a literal `nbars == 4`, the wrong reason for
  a figure guard to fail, and now reads the row labels off the SVG and requires a gate label in each one.
- The Monitor-card figure is drawn from one kept `/api/status` poll, committed beside it -- and the committed poll was
  the Qwen-era 262k one. Re-captured on this launch (`bench/capture-cards.py 8 12000`): **2 running, 6 waiting, all 6
  for scheduling capacity, 0 deferred, KV 4.3% of a 1,099,694-token pool**, generation card 5.9 tok/s against 11,701
  prompt tok/s credited at request end, 3,802 tokens per iteration record, means of the last 1 s. The Speculation
  card's 100.0% accepted / 4.00 tokens a draft is a one-second window over a handful of drafts, and the caption says
  so instead of letting it read as a drafter result.
- **`bench/capture-cards.py`'s calibration prompt did not fit the launch it was calibrating**: `CALIB_FILLERS = 1500`
  is 36,429 prompt_tokens, a 400 on a 32,768-token window. It failed to stderr, fell back to a guessed tokens-per-
  repeat, every load request 400'd too, and the sampler kept a poll of an **idle** engine that would have been
  committed as the figure. It now reads the window from the serve (`served_model.window_of()`, the ModelCard's
  `max_model_len`), sizes the calibration prompt to a quarter of it and clamps the load to fit, printing the clamp.
- **The card drawer said "max context not in the recipe file"** about a serve that had stated 32,768 on `/v1/models`
  all along: it read only the launch record's `MAXLEN`. It now falls back to the payload's `lengths.window`, labelled
  as what it is.

## The admission gate is now observe-only: the door could not re-open, its hold bought nothing, and it was charging the traffic that was not the problem

The complaint was availability -- "long requests are being blocked, and the box feels less usable than before the
gate". The logs say the box really was unusable for ~80 minutes today, and that the gate was neither the cause nor
capable of being the cure. `GATE_POLICY` is a new knob and **`observe` is the shipped default**: the poller, the
harm signal, the 15-minute ring, `/api/gate` and the Monitor row all stay, and no request is held, refused or
delayed. `GATE_POLICY=hold` re-arms the intervention; `GATE_DISABLE=1` still removes the reading as well.

What happened, from `requests-8180.jsonl` + the engine's own 10 s stats: at 07:08-07:31 four requests arrived with
**no `max_tokens`** -- prompt 515-532, so vLLM's default commitment was the rest of the window
(`max_tokens_param` = 262,144 - prompt = 261,612-261,629), each decoding 3,196-4,214 s and finishing on length.
Four full-context rows are 1,046,516 tokens against a 902,153-token pool; the engine's boot line says *"Maximum
concurrency for 262,144 tokens per request: 3.44x"*. The pool then sat at 92-100% with 66-72 requests waiting, all
of them `reason="capacity"`, aggregate decode fell to 8.9-51.7 tok/s, TTFT put 79 of 2,029 requests over 640 s, and
`num_preemptions_total` went 165 → 296 in ten minutes. Across the launch, 27.2% of requests declared a commitment
over 200,000 tokens and the mean was 98,733 -- the pool holds 3.44.

Three measurements decided the mode:

* **the door cannot re-open, and not because a threshold was too low.** Neither way it closes has an end: the
  preemption window re-arms on every event (12.9 events/min x 20 s = **258 s of shut per 60 s of wall clock**), and
  the pool latch's release line (0.85) sits below the workload's steady state (kv p50 0.945, 69% of samples >= 0.92).
  §6's "a window, which ends" is true of one event and false of twelve a minute. Ring: 0.71 closed, an unbroken
  339 s run and still running.
* **holding an arrival cannot relieve harm that lives in rows already running.** Live A/B with the door shut, bogus
  model name so the engine schedules nothing: **5.019 s** through the gate for a 20 KB body, **0.002 s** direct to
  the engine, 0.003 s for a 73 B body. Counters: 28 held, 3 released, **25 expired** -- a 5 s tax on the long class
  that freed not one KV block.
* **the class it taxed and the class that harmed are different classes.** The four rows that filled the pool declared
  ~1.2 KB bodies each and passed the `GATE_SMALL_BYTES=8192` escape; the journal's per-request preemption counts say
  19 requests / 79 preemptions, every one prompt <= 1k (one victim 40 times), and **zero** across the 973 long-prompt
  requests, which were 94.8% prefix-cached and cost 7-37 s. `Content-Length` predicts the prompt; the pool is spent
  on prompt **plus output**, and with `max_tokens` unset the output half is unbounded.

Two things found while measuring, both now named where they live: `GATE_MAX_INFLIGHT` never counted the engine's
in-flight set (it counts the queue at the door -- the real sequence axis is `--max-num-active-seqs`), and a hold is
not interruptible, so a client that gives up at 2 s still has its request forwarded 5 s later (measured: the engine's
POST count rose after `curl -m 2` aborted) -- retries therefore buy the engine a huge request per give-up.

Observation got the numbers the intervention used to be the only way to see. The payload carries `policy`,
`policy_err`, `shut` (`{"frac": 0.71, "run_s": 339, "max_s": 464}` -- the door's duty cycle, because 900 strip dots
cannot say "effectively permanently shut") and the counters `gated_seen`, `declared_small`/`declared_big`,
`arrived_shut` with the same split: 4 arrivals through an observing door in a window whose harm signal was on 100%
of the time, `held 0`. The Monitor follows the payload rather than the page -- `Harm`/`Watch` and "Arrivals at the
door … while harm" when observing, `Held`/`Open` and "Holds at the door … held" when armed -- and the first-screen
strip says "Door watching · harm signal on · it holds nothing", since that strip exists precisely to keep "the
engine is slow" from being mistaken for "the door has not let mine in".

Held in tests: `tests/test_gateway.py` §(8) now runs the threshold checks against an **armed** door
(`GATE_POLICY=hold`) and adds the shipped-mode checks -- a big-body request met by the harm signal is served by the
engine with **no delay**, `held/held_now/expired/refused` stay 0 while `arrived_shut` counts, the duty cycle is
stated, the poller still runs, a misspelled `GATE_POLICY` observes *and says so*, `GATE_DISABLE=1` is proven
different (no poller, no ring), and the shipped default is read out of the source. `tools/monitor-fixture.py`
gains `--gate-observe`/`--gate-hold` so both wordings are rendered, and `tests/render-monitor.mjs` derives every
gate expectation from the payload's policy -- including that an observing door's headline unit is not "held" and
that its gloss states both the mode and how to arm it. Verified on this box against the live engine (pool 1.000,
harm on): a throwaway :18080 in observe mode answered the 20 KB body in 0.01 s, `held 0`, `arrived_shut 4`; it was
stopped by pid.

What this does **not** fix, stated rather than left to rot: the box is still oversubscribed by construction, and a
byte pipe cannot bound what a request commits. The levers are token-shaped and live where the token count is known
-- `--max-num-queued-tokens` / `--max-num-queued-reqs` (already installed in this vLLM, answering 503 and counted in
`vllm:admission_rejections_total`, which reads 0.0 on this box: installed and switched off), a cap on `max_tokens`,
and `--max-num-active-seqs` / `--long-prefill-token-threshold`. All of them need an engine restart, so none is
wired without a decision. notes/admission-gate.md §7 is the whole file.

## A restart moved the journal: the front door's request list froze at 02:11 with no error anywhere, and the fix exposed a second half-read

The engine was stopped and relaunched on purpose (2026-11-16, to carry the page payload that only an engine restart
can carry). Gauges came back, `/health` answered, the launch looked fine. The request list stopped at 02:11 — the
moment of the restart — and with it every card derived from those rows (crowding, context size). Nothing reported an
error, because nothing was broken in the sense of crashing: the page was faithfully following a real file that
nobody was writing to any more. The new launch journalled `~/logs/requests-8181.jsonl`; the standalone page was
still attaching `~/logs/requests-8180.jsonl`.

The name comes from the recipe's `WPORT`, whose old one-liner was `${WEBUI_PORT:-…}` — and this box's machine-local
file carries `WEBUI_PORT=8181` (the standalone page's port). In `WEBUI=same` there is **no second port** for that
name to mean: the pages, the recipe file and the journal all ride the serve's own port, which is what the comment
sitting directly above that line already said (it is the same bug that once made the merged About page lose its
recipe card). Merged mode now names after the serve's port whatever the environment says, and the launch prints
`note: WEBUI_PORT=8181 ignored — WEBUI=same has no second port` — a rule that fires silently is a rule nobody
remembers at 05:00.

Chasing why the tooling believed the wrong port found a second half-read, older and wider: after
`serve/lib/localenv.sh` moved every launcher's `LOCAL_ENV` default into one file, `launcher_local_env` kept looking
for the inline `LOCAL_ENV=${LOCAL_ENV:-…}` line. It answered None, `launcher_var` fell back to `${PORT:-8080}`, and
the launch record wrote **port 8080 on a box whose engine binds 8180**. Consequence one: `tools/recipe-check.py`
follows the record's port to reach the engine's own page, so it read the front door's payload (a sidecar's argv, a
sidecar's env) and printed "NOT the production recipe — 1 knob and 19 environment knobs differ" about an engine that
was carrying `#61174` and `R9K_GDN_PREFILL_MAX=1024` exactly as configured. Consequence two: `setup.py --watch`
probed `PORT or 8080`, i.e. the **door** — which only works because the gateway forwards `/health`, and which makes a
dead door indistinguishable from a dead engine in front of an automatic restart. Resolution order is now written down
once (exported `LOCAL_ENV` → launcher's inline default → the helper's), the watchdog's probe port comes from
`watch_port()` (record first, launcher second, 8080 last), and the watcher prints its answer at the claim:
`probing :8180 for this launch (session r9700-native-flashnext); restart on a known crash signature: yes (up to 3
per 60 min)`.

Four guards, all behavioural: `tests/test_setup.py` extracts the recipe's WEBUI_PORT block and **runs** it in four
combinations (merged+box-file → serve port; sidecar+box-file → that port; sidecar alone → `PORT+1`; merged alone →
`PORT`), compares the journal path each answering page source attaches (engine page and standalone page must name the
same file), checks `watch_port()`'s precedence, and requires the record's port to answer `/api/status` with the
**serve's** argv and not the gateway's. After the fix, `recipe-check` is green and provable again: `PRODUCTION
recipe (http://127.0.0.1:8180): every measured knob, every R9K_/R9700_ env name and every launch flag in the live
argv matches this tree's launcher`, with the engine's own page answering for the flags.

Two honest footnotes. A deliberate `STOP=1` re-evaluates the standing hardware claim and therefore **re-sends** it: a
second DingTalk message went to the group for an unchanged claim (`alerts.jsonl` 1 line → 2, `sent: true, errcode
0`) — dedupe-by-fingerprint versus always-recheck is left as an open judgement, written in notes/supervision.md.
And the mis-named journal from the two interrupted launches is left on disk (`requests-8181.jsonl`, 2 rows) rather
than deleted: it is what the drift looked like.

## Same rows, one ask later: the embeddings/rerank row is the **second** row of the first screen, not the last

The row moved up out of the Hardware screen and then, asked again the same day, moved up once more inside it: engine
counters, then the two CPU serve cards, then the four rates. The reading changes — embed/rerank is read with the
vitals (is it answering at all) and not underneath inference throughput.

What made this worth a commit rather than a drag: `second` is a claim about two neighbours, so the test now names all
three rows (`engine scr-now` before `id="sidecars"`, `id="sidecars"` before `grid--rates scr-now`, and the first
three sections all `scr-now`). It cannot slide back under the rates and it cannot be promoted into the rate cards.
Checked rather than assumed: the CSS has no positional coupling on that screen — the rows size themselves
(`section.sidecars` is auto-fit, the engine and rate rows are per-section grids) — so the order lives entirely in the
markup and the test, which is where a layout claim has to live to survive the next edit.

## The CPU serve rows moved to the end of the first screen — "is the embedder answering" is asked in the same breath as the four rates

The embeddings and rerank cards sat at the bottom of the Hardware screen — the fourth one — away from the
throughput numbers they are read next to. The ask (2026-11-16): move them to the end of **Now**. The reason they had been filed under
hardware was never that they are CPU work — it is the memory red line: the GGUFs map clean, but every serve's KV
pool is anon, and `Committed_AS` is what the 2026-11-01 wedge was about ([notes/load-oom-svm-wedge.md
](notes/load-oom-svm-wedge.md)). That reason does not move with the row: the memory half of each serve card is still
read against the card grid, which stays where it is.

What the move changed in the tests, since the layout is a set of claims rather than a preference: the Hardware pin
that used to read `gpus < watchdog < sidecars` (the previous plan) now reads `_scr[-2:] == hardware` with
`sidecars < band-hardware`, and a new pin says the sidecar row is the **last row of the first screen** — after the
rates row, before the Recent band. `_scr[:3] == [now, now, now]` is what fails if it drifts back down or gets
promised a place among the four headline rates it does not have. Nothing else moved: the cards, the chain behind
each, the engine-state/fault row and the death line are still the Hardware screen, and `GET /api/sidecars` is still
answered only by the gateway, so the row keeps hiding itself on the engine's own port.

A markup change needs a sidecar restart to reach the browser, and restarting it by hand bit once: with
`python3 serve/webui.py --port 8181 …` typed straight into a shell, the About page then said `env names: (0
whitelisted names set)` and `render-about` failed `facts-env` — correctly, because that block prints what the
*process* holds and a hand-typed start holds none of what `serve/webui.sh` sources from `serve/lib/localenv.sh`.
`bash serve/webui.sh` (it stops the old one itself) fills the block again: 6 names. Static files are read at
startup, so the restart is required; the launcher is what makes the restart not lose the box's own facts.

## The Monitor prints what a context costs — prompt sent and the part the cache did NOT have — and the front door's request list stopped being 8.9 hours old

The serve imposes no length policy, and that is deliberate: one port, one pool, `--max-model-len` is the only hard
edge, and the front door's single length-adjacent rule is a header read (`Content-Length <= 8 KiB` passes a shut
door). Which means the knob that decides how big a context gets is the **client's** — and a client cannot pick one
from a page that prints only throughput. So the Monitor gained a card that prints the cost instead of the server
gaining a limit: two histograms sharing their bands, one for `prompt_tokens` and one for `prompt_tokens -
cached_tokens`, plus the cold total, the prefill rate it was measured at, what that costs in step-seconds, and the
id of the biggest cold context in the list.

The second histogram is the whole point. `prompt_tokens` is traffic; the difference is work. Measured on this box
while building the card: one 186,739-token context cost **26.3 s cold and 0.69 s warm**; cold prefills of ~165k
**serialize** — the last of one, two and three of them saw its first token at 22 s, 47 s and 70 s (aggregate
decode barely moved: 17, 19, 22 tok/s) — and the six short data-processing requests running alongside waited
**0.8 s, 23 s and 45 s** for theirs. Through all of that the pool peaked at **18%** and
`num_preemptions_total` never moved once, and the launch's own prefix cache reused **79%** of queried prompt
tokens (41.79M of 52.80M). A length distribution that prints prompt size ranks the harmless rows and the expensive
ones in the same list; it cannot even see the difference between a 150k context that is already resident and one
that is not.

Three refusals, because the decision this feeds is "should I cap my client at 128k", and the easy implementation
biases that answer. A row with no `cached_tokens` is counted apart and kept out of the uncached histogram —
a missing count is not a cache miss. `cached > prompt` is clamped to zero and the clamp is reported. The seconds
estimate is measured from the rows themselves (`uncached / timings.prefill_s`) over only the rows big enough to be
throughput-bound: over ALL rows that division reads 1,600-3,050 tok/s on this box's journals (a 300-token prompt's
`prefill_s` is scheduling, not computing) and would overstate what a cold context costs by 2-5x; over rows at or
above one step (8,192 = `--max-num-batched-tokens`) it reads **7,220-8,314 tok/s**, which is the same number
[notes/context-262k.md](notes/context-262k.md) measured independently by a different route (7,238 above 160k).

What the card is for, stated in the numbers it prints: the launch boots with `GPU KV cache size: 902,153 tokens,
Maximum concurrency for 262,144 tokens per request: 3.44x`. Capping the client at 128k turns that same memory into
6.88x, and halves the worst-case per-request commitment (29% of the pool to 14.5%) — while changing the engine's
`--max-model-len` buys no memory at all (the pool is set by free HBM and `--max-num-batched-tokens`: 497,588
tokens at 32k, 902,153 at 262k, measured). The cold-prefill cost, which is what actually puts seconds in front of
everyone else, scales with the cap: ~23 s per ~165k, ~17-18 s per 128k.

Getting the card to describe the present needed a bug fixed first. The standalone Monitor ATTACHES the merged
monitor's journal read-only and **replayed it once, at startup** — so on 2026-11-16 the front door's request list
was showing rows **8.9 hours** old while every number above it updated every second (the engine's own journal tail
was 1.2 s old at that same moment). Anything derived from the list inherits that freeze, so the crowding chips and
this card would have described a launch that was not running. `Journal.follow()` now reads what the other process
appended: whole lines only (a line with no trailing newline is the one being written now, or the one a hard reset
cut in half, and waits a beat), byte offsets in binary (this journal carries non-ASCII model names; a character
offset drifts into re-reading or skipping rows), re-anchor near the tail when the file gets smaller (rotation),
and `Records.absorb()` dedupes on `(boot, seq)` so overlap is expected rather than doubled. `journal.followed` rides
the payload so "is this list live?" is answerable without watching the page move.

`tests/test_webui.py` pins the band edges, both exclusion rules, the clamp, the throughput-bound rate, the
follow/absorb rules (torn line, non-ASCII, rotation, dedupe, owned-journal) and the card's place at the top of the
Requests screen. `tools/monitor-fixture.py --sizes` builds a sample that COVERS the bands — the newest rows on this
box are 24-token pings, so a fixture of newest-N checks one band and lets the tail rot unchecked — and `--no-lengths`
renders a payload with no block so the card is proven HIDDEN rather than zero-filled. `tests/render-monitor.mjs`
recounts the chips from the rows the page was fed, not from the summary it was fed: the card's claim is that it
describes the list beside it.

## The Monitor re-planned into four screens — Now, Recent, Requests, Hardware — and the request rows cut to what a row has to carry

The hardware error row moved off the first screen at the operator's request, and with it the per-card sensors, the
chain behind each card, and the CPU sidecars. The order is now `Now / Recent / Requests / Hardware`, written into the
markup as four band headers plus a `scr-*` class per section, and pinned by `tests/test_webui.py` (unclassified
section, interleaved screens, or an alarm row creeping back above the fold is a failure) — because a layout that
exists only as an order in a file is a layout that drifts the first time someone inserts a row.

One part of the earlier plan did not move, and it is now cheaper than it was. The alarm row (engine state, driver
page faults, big-prefill exposure, preemptions) is the head of the Hardware screen — it is read to decide about a
CARD, not about a request. What stays beside the rates is one word, in the same strip as the freshness stamp:
`Answering / Loading / Gone / Wedged`, plus `Door open / Door held / Door off`. The reason is recorded rather than
argued: on 2026-11-15 those four headline rates kept printing plausible tok/s for 26 minutes after `/health` went
silent, while three ranks went on holding ~29 GiB each. A card costs 200 px of first screen; the word costs 18. The
gate row itself went to Recent — a 15-minute history strip and running counters are a window — while its current
state stayed upstairs, because after that same afternoon (180 polls of a shut door) "the engine is slow" and "the
front door has not let mine in yet" have to be distinguishable without scrolling.

Request rows were cut to what a row has to carry: time, its own prefill and decode tok/s, `prompt → output` tokens,
first token with its queue part, whole-request seconds, cache hits, its id, and marks only for things that change a
reading (state, `preempted n×`, `hit max_tokens`, crowding above 1.5 streams). Out: `prefill 12.3 s` and
`decode 4.1 s`, which restated a fact already one line above (the tok/s figures are computed FROM those spans; the
spans stay in the detail pane and the wall-clock split), and `HTTP 200` on every row of a healthy box. The Recent
screen gained a recent-set fact the page had never stated: how many of the retained rows did not finish, with
streaming rows explicitly not counted as errors.

`tests/render-monitor.mjs` now checks every rendered row against the payload that produced it — no span, no `HTTP
200`, id present, `all in` present, crowding chip present exactly when `shared_decode >= 1.5` — and the two strips
against the state payload: a wedged launch has to be `Wedged`, danger-coloured, with `STOP=1 bash serve/<recipe>` in
its title; a port with no gateway hides the door chip instead of inventing a state. Getting that harness to compare
rows against the right payload needed a list-only capture of `/api/requests`: the same path answers `?id=…` with ONE
request, and overwriting the list with a detail payload made the row checks match nothing and report a broken page
instead of a broken harness.

Found in the markup, both invisible in a browser: two elements with `id="down-line"` — `getElementById` answers the
first, so the second was an unreachable empty `div` — and that serve-down banner ("the serve is not answering, bring
it back with: …") sitting three screens down, inside the request list, where it had been since the 2026-11-03 outage
it was written for. It is now the first thing under the header, and no id may repeat in the file (comments stripped
before the check, so prose that names an id is not an id).

## A raised alert now reaches a phone: the alert channel lives on the About page, and the robot's answer is kept with the claim

The hardware alert from the previous entry was, on this box, a file plus a line in a log. `ALERT_CMD` was commented
out in `~/.config/r9700-stack/native.env`, so six events on `c3:00.0` over one boot were "known" in the precise
sense that nothing had to be done to learn them and nothing was done either. A claim that depends on somebody
opening the Monitor is a note to yourself, so the claim got a channel: a DingTalk robot, configured from
**About → Alerts**, sent by whichever program raised it.

One sender, `serve/notify.py`, imported by `setup.py` (raises at a death, before any relaunch) and by
`serve/webui.py` (configures, tests, reports). Two implementations of one POST is how a message ends up refused by
the robot's security-keyword filter while both programs believe they sent it. Keyword `R9700`, written into the
title **and** the body by the builder rather than by whoever wrote the prose.

What the robot's answer changes about the shape of the code: DingTalk returns **HTTP 200** for a message it then
refuses — the delivery is the `errcode` inside the body (`310000 keywords not in content`, a dead token, a rate
limit). So `sent` is decided by that number, and it is stored in three places a human can later check: the ledger
line in `alerts.jsonl`, `ALERT.json.notify` (which the Monitor reads), and `.r9700-state/notify-last.json` (which
the card reads). The Monitor's fault headline became `Hardware: page faults · pinged` / `· NOT pinged` /
`· no channel`, because a red card nobody could have seen is the failure mode of every monitor ever built.

The card (`About → Alerts`) is deliberately unable to show what it stored: `.r9700-state/notify.json` is written
`0600`, `GET /api/notify` answers **masked** (`host`, `path`, `token: withheld`, `@`-lists *counted* not listed — a
phone number on a status page is a second leak), and `POST /api/notify` requires the write token the page was given.
An empty webhook field means "the channel already on the box", because finding out that a keyword is wrong should
not require pasting the secret out of a chat window. `Send test` labels its own message as a test, so a channel
check at 03:00 cannot read as a new incident. `tools/fault-report.py --alert-test` asks the robot the same question
from a shell and prints its errcode; `--raise-if-due` now reports the delivery in the row it writes.

Found on the way, and fixed: `build()` ended with `H.hub = hub`, and `hub` resolves on the handler **class** — so a
second monitor built in the same process silently re-pointed the first one's socket at the second one's state. In
the suite that looked like an empty request list, and `curl` on the proxy's port answered `"mode": "observe"` from
an instance created 300 lines later. `build()` now makes a handler subclass per hub
([notes/webui.md](notes/webui.md)). The alert card also passed every static string check while its loader never
fetched `/api/notify` at all — card hidden, facts empty, `test_webui.py` green — which is why the checks now live in
`tests/render-about.mjs`, which asks whether the page actually wrote into the section.

Tests: a fake robot on loopback whose recorded body is the assertion (markdown, keyword in title and text, the
`@`-lists the operator typed), `errcode 310000` proving a 200 is not a delivery, `0600` on the channel file,
masking checked by absence (`access_token=` and the mobile must not appear in any element), the three
configured/refused/never-attempted card states, and `test_setup.py` holding that `setup.py` and the page name the
**same** channel files and that `oapi.dingtalk.com` appears in exactly one program in this tree.

## A death leaves a ledger line, a per-card rate becomes a hardware alert, and the page no longer dies with the engine

The 2026-11-15 wedge had three separate failures in it, and only the first one was the crash. (1) The launch log
stopped answering while three `VLLM::Worker_TP*` sat on ~28 GiB each, and `watch_dead()` asked only "is the tmux
session gone, or are there no ranks left?" — both no — so the record carried `died_at: null` for 26 minutes.
(2) Nothing connected the driver's `[gfxhub] page fault` lines to a claim about a card: `journalctl` held 11 fault
lines across **8 events on one PCI function** (`c3:00.0`), and the count sat in a log nobody re-read. (3) The
Monitor was merged into the serve, so the page that was supposed to report the wedge went down with it and was
visible only to a browser that was already open.

`setup.py` now keeps `.r9700-state/faults.jsonl`: one fsynced line per death — verdict and signature, uptime, the
front door's in-flight/gate counters, the ranks still holding, the driver's fault events with PCI function, ring,
read/write and UTCL2 client, and the restart decision — appended **before** any relaunch, so a serve that resets
itself cannot later claim nothing happened. `tools/fault-report.py` reads it (plus `alerts.jsonl` and the live
journal) and answers the long-term questions: deaths, rate, median uptime between them, and which fault shapes
dominate — currently `6 x c3:00.0 read / SQC (data) / ring 24` versus `5 x write / TCP / ring 40` from two bench
runs that are not this launch's problem.

A count becomes a claim when it names a card and an action: `HW_ALERT_N` events on ONE PCI function inside
`HW_ALERT_WINDOW_S` (3 / 7 days) writes a standing `ALERT.json`, appends `alerts.jsonl`, runs `ALERT_CMD` if the box
has a channel, and the Monitor's fault card stops counting and starts instructing — `Hardware: page faults`,
`6 events on c3:00.0 in 7 d`, *the fault follows the card, not the rank: swap it with a neighbour and see whether
the faults move; while unresolved, do not restart into it repeatedly*.

Auto-reset is armed (`WATCH_RESTART=1`, `RESTART_MAX=3` per hour, repeated in the stored launch config so a
hand-armed watcher and a configured launch cannot disagree — `watch_restarts()` lets the environment override the
record when it says so out loud), bounded twice: by the count, and by refusing to relaunch into a PCIe link below
its rated width. And the front door now serves the Monitor from a standalone sidecar (`PAGES=:8181`,
`JOURNAL_ATTACH` read-only on the engine's own journal), so the report survives the engine; `:8180/monitor` remains
the only page that can show the engine's resolved config, and the sidecar's About card says it is silent rather
than printing caps nobody answered. Two things that the move exposed, fixed with it: `serve/webui.sh` defaulted its
ports **before** sourcing the machine-local env file, so a box whose engine lives on 8180 got a sidecar pointed at
8080 — a monitor watching nothing, printing URLs for a port nothing listens on; and `tools/recipe-check.py` compared
whatever payload the front door returned, so once that was the sidecar it read `serve/webui.py --port 8181 ...` as
the serve's command line and reported 17 invented deviations ("no `--compilation-config`") on a box whose engine was
exactly as configured. It now names the payload its flag claim rests on, follows the engine's own page for the argv
when the front door is a monitor, and calls the flags **unprovable** rather than mismatched when nothing can answer.

Two more things the same afternoon. The gate's shut/open ring went from 180 polls (3 min) to **`GATE_HIST=900`**
(~15 min at the shipped 1 s poll), with the span stated in the payload (`hist_span_s`) and printed on the strip —
the question a busy afternoon leaves behind is "was the door shut at 15:05?", and a 3-minute ring could not answer
it. And all five launchers now source the machine-local env file through one file, `serve/lib/localenv.sh`, **before**
their own defaults, which is the order `setup.py` already read launchers in (`launcher_var`: environment → file →
default). A `${GATEWAY_PORT:-8080}` or `${LLAMA_SERVER:-…}` frozen above the sourcing used to outrank both the box
file and an operator typing `NAME=…`; the file is a default again, and the launcher prints the names it left alone.

## The admission gate stopped closing on a full pool; it closes on preemptions, and cheap requests pass a shut door

A batch of data-processing prompts (median 542 prompt tokens, **p95 105,058**, max 108,992) parked the KV pool at
0.87-0.90 with 14-17 requests waiting on scheduling capacity, while `num_preemptions_total` moved **once**. v1's
thresholds (shut at 0.85, re-open below 0.78, shut on `waiting >= 1`) read that as an emergency: the gate's own
history showed **180 of 180 polls closed**, and of 14 held requests **9** were admitted anyway after waiting the
whole 25 s ceiling. The door was a permanent 25-second tax on arrivals, and a door shut on a full-but-not-thrashing
pool protects nothing -- the KV is already held, and a second queue in front of the engine cannot free a block.

Shipped policy: close when the preemption counter **moves** (shut 20 s after the last event -- a window that ends,
unlike a pool line a resident batch makes unreachable) or when `kv >= 0.92`; hysteresis latches the pool axis only;
`GATE_WAIT` defaults to 0 because a queue is what saturation looks like, not what thrash looks like. Three escapes:
a request declaring a body <= 8192 B passes a shut door (header only, still no body parsed, no token estimate), at
most 8 are ever held before the gate admits instead of queueing, and the ceiling is 5 s because a bound reached by
9 of 14 holds is a delay. `notes/admission-gate.md` §6 has the ledger; `tests/test_gateway.py` now tests the shipped
defaults, not the tuned ones.

## Production moves to `R9K_GDN_PREFILL_MAX=1024`: a mitigation whose price was measured, not a fix

The knob decides per step whether the GDN core is ours or stock's `_forward_core`; the six device faults arrived on
mixed steps carrying ~300-600 prefill tokens, just past the old 256. Matched instrumentation: 256 hit four times in
45-536 s of the mixed-step soak, 1024 came through two 20-minute arms clean (routing proven by counters -- layer 0
logged 36-64 fallback steps instead of 348, and every survivor carried >1 024 prefill tokens).

Priced with `tuning/prefill_ttft.py`, whose 1300-token row is stock's path under both values and matched to 0.2 %:
**+45 ms TTFT at conc 1 and +48 ms at conc 8 for a 900-token prefill**, level with stock's at 610, decode untouched
(46.8 / 46.9 tok/s per request). Moved at 12:39.

Not claimed, and written down as not claimed: that the dodge is protective (the deciding arm -- a soak whose long
arrivals exceed 1 024 tokens, keeping stock's core in play -- was deferred in favour of uptime), and that the
uninstrumented control was ever reproduced: uninstrumented, 256 also ran 20 clean minutes, so the minutes-wide hit
rate is partly a property of the probe. If a fault returns with 1024 armed, the fingerprint is narrow -- the only
steps still reaching stock's core are prefills over 1 024 tokens.

## The device fault follows a physical card, not a rank: the card-order discriminator

`GPUS=3,0,1,2` (recipe knob → `HIP_VISIBLE_DEVICES`) puts a different card under rank 0, and the answer came back
in **45 seconds**: `[gfxhub] page fault` on **`0000:c3:00.0`** again, and the pid it named was **`Worker_TP1`** —
the rank now sitting on that card. Rank 0, meanwhile, was on `06:00.0` and was fine. So the six faults' one
constant is the **card**; the rank-0 code paths (sampler staging, draft-head output, "TP0 touches it first") are
ruled out as the carrier. Equal stage counts across the four ranks (63/63/63 each), 0 `BAD`, same read shape.

- **Made measurable rather than assumed:** `tools/gpu-rank-map.py` answers "which card does each rank actually
  hold" from KFD's per-process records (`/sys/class/kfd/kfd/proc/<pid>/vram_<gpu_id>`, owner ~28.8 GiB), with
  `gpu_id` → PCI read from topology `location_id`. `/proc/<pid>/fd` cannot answer it — every rank holds all four
  `renderD*` open for P2P.
- **Not separated, and no config change can separate it:** the silicon vs its slot/chain. `c3:00.0`'s own AER
  counters are all zero, so the link is likely not the mechanism; the box's noisy PCIe device is `0000:04:00.0`
  (BadTLP 579, Timeout 20) on the **`06:00.0`** chain — a different card, a different failure mode, recorded here
  so the two don't merge into one story.
- **What one more launch buys**, ranked: run `GPUS=1,2,3 TP=3` (a seventh confirmation *and* a mitigation, if the
  weights and KV pool fit); then physically move the card (silicon vs slot); `AMD_SERIALIZE_KERNEL=3` is now
  worth less, since naming the kernel of a card-local fault does not explain the card.

## A bug upstream already fixed, in the one buffer our step reads block ids out of: vllm#61174

Asked for a better approach than hand-written instrumentation, the answer came from upstream's history rather
than from more syncing. `git clone --filter=blob:none --depth=4000` of vllm (2026-09-15 → 2026-11-15, the window
since our frozen 0.32.0 wheel) and a log read of the files the fault window touches found
**`61bb5908` — "[Bugfix][Spec Decode] Clear stale shared block-table rows" (#61174, 2026-10-17)**.

- **The bug:** `BlockTables` keeps one **shared** `input_block_tables` buffer that every step's kernels read by
  row — including everything replayed from a captured piecewise graph at a padded batch size. `gather_block_tables`
  zeroed only this step's `num_reqs_padded` rows and `get_dummy_block_tables` only its own, so rows left by an
  **earlier, larger batch** survive into the next step. Upstream's test docstring: *"A smaller target batch must
  leave no stale rows for larger draft graphs."*
- **Why that is exactly this fault's shape:** a stale block id is a *valid* id — which is why every index in both
  dumps is in range by arithmetic (§7, arm E, and the new span rules) while the read still lands on an unmapped
  page; the fault is on the **scalar** path (`SQC (data)`), i.e. a kernel following a table entry rather than
  computing a bound; and it needs the batch size to *move*, which this box does constantly (cudagraph pad sizes
  1,2,4,8,16,24,32…; `running` swings 23→31 in seconds). The pre-fix code already carries the comment about
  writing mamba state "through the previous real step's (stale) block ids, which may point at blocks since freed
  and reallocated" — one function away from the changed one.
- **Proved on the box, not inferred:** upstream's own test file, copied to `tests/test_vllm_stale_block_table_rows.py`,
  **fails 7/7 against the wheel as installed** (stale rows holding `[5,5,5] [6,6,6] [7,7,7] [8,8,8]` and the `99`s
  from a dummy run) and **passes 7/7 after the patch**. Our `_gather_block_tables_kernel` is byte-identical to
  upstream's pre-fix copy, so the 60-line patch applies cleanly with `patch -p1`.
- **Carried visibly:** `patches/vllm-0.32.0-61174-clear-stale-block-table-rows.patch` + the unpatched reference
  copy + `patches/README.md`; `setup.py` gained `VPATCHES` / `venv_patches()` and the box walk now reports
  `venv patch applied / NOT applied` next to the version numbers, with the reminder that **a running engine
  predates a patch applied after its launch** (this box's patch landed 08:49:31; the live launch started 07:18:15
  and does not carry it). A host check also `--dry-run`s the patch against the saved original, so venv drift is
  caught there rather than during a fault hunt.
- **The search's negatives, so they don't get re-bought:** #59759 (retire stale Mamba spec blocks in checkpoint
  steps) is **already in our build** line-for-line; #62675 (Qwen4Exp PLE padding for piecewise replays) is missing
  but irrelevant — our checkpoint has `ple_layer_ids = None`; #63761 (int32 offsets in GDN prefill/checkpoint
  kernels) lands in files/paths we don't run, and our arithmetic is ~2 orders of magnitude from 2³¹.
- **Measured, and it is not the fix for the device fault.** Arm 1 — a launch carrying the patch, same shape as
  the 431-second hit (`R9K_GDN_DEBUG=1` layer 0, `--pop 16 --max-load 30 --period 1.0`) — **faulted again at
  250 s**, the fastest of the five: same card (`0000:c3:00.0`), same read shape (`PERMISSION_FAULTS: 0x3`,
  `RW: 0x0`, `SQC (data)`), same rank (`Worker_TP0`), 0 `BAD`, layer-0 stages 348/348/348 on all four workers.
  The patch stays (a real correctness bug, 7 failing tests → 7 passing, in the buffer the step reads block ids
  out of) and the fault stays open. What the five faults now line up to is a table with **no other condition** —
  kv 30 %→99.8 %, waiting 0→13, uptime 4 min→6.8 days, patch on or off — and one constant: **every fault names
  card `c3:00.0`, and every fault with a known rank names `Worker_TP0`**. The next experiment is the one that
  tells "rank 0's code" from "that card": `GPUS=3,0,1,2` and the same soak (§14).

## The mixed-step fault reproduces in 431 seconds, `DEBUG_ALL` names the layer (`layers.1`), and the box restarted itself

The fault family of 2026-11-14 20:59 and 2026-11-15 05:11 now has a reproduction that takes seven minutes of
synthetic load rather than a day of traffic, and the run exposed a second problem: when it hits, the box does not
just go down, it **stays** down in a way the watcher could not see.

- **`tools/soak-mixed-step.py`** drives the step both faults were on: a standing population of MTP-decoding
  requests, a **pair** of ~210-token arrivals every 1.0–1.5 s (a pair because one short prefill is under
  `R9K_GDN_PREFILL_MAX=256` and reaches our kernel while the pair exceeds it and reaches stock's — the door both
  faults went through), a 610-token arrival every 6 s (the 11-14 shape), prompts unique per arrival so prefix
  caching cannot dissolve the mixed step, and `--max-load` as a valve so `running+waiting` matches what the two
  dumps showed (25/0 and 31/13) instead of growing without bound — the first unmetered 2-minute smoke reached 37
  waiting, which is a different step shape from both faults. It aims at the engine on `:8180` and not the gateway,
  because the admission gate is built to suppress exactly this regime. It exits at the first failed request and
  prints the second to read the logs from; a clean run is recorded as the timed negative it is.
- **It hit in 431 s** (TEST launch `~/logs/TEST-gdnmixed-1115-0612.log`, `R9K_GDN_DEBUG=1` on layer 0, soak from
  06:21:22): `[gfxhub] page fault` on **the same card as both field faults** (`0000:c3:00.0`), `pid 499003` =
  `Worker_TP0`, again a **read** (`PERMISSION_FAULTS: 0x3`, `RW: 0x0`, `MAPPING_ERROR: 0x0`), at `0x0000748241794000`,
  and — new — `Faulty UTCL2 client ID: SQC (data) (0xa)`: the read came in on the **scalar** path, which is how a
  kernel reaches its own arguments and buffer descriptors. The driver printed no kernel symbol this time (ring 24),
  so the faulting kernel is unnamed. It died at `running=30`, `kv=37.5 %`, `waiting=0`: pool pressure is confirmed
  irrelevant, on the box this time and not only from the dump.
- **The guard passed on every step it saw**: 1150 `fallback T=` lines, 1150 `fallback core ok`, 1150 `fallback
  norm ok`, 0 `BAD` on the worker that died. So layer 0's stock `_forward_core` — its conv, its `torch.cat`, its
  norm — completed for every instrumented step including the last, and the worker's reported stack (surfacing at
  the sampler's `temperature.copy_to_uva` staged write, which vLLM itself warns is the detection point) names
  neither the culprit nor the GDN path. The two remaining hypotheses are now separated by a knob instead of by
  argument: `R9K_GDN_DEBUG_ALL=1` prints `T=`/`core ok`/`norm ok` on all 36 GDN layers, so a `T=` with no
  `core ok` names the layer, and a clean run to the fault takes GDN out of it entirely.
- **The layer-0 instrumentation does not mask it** — host reads of the index tensors plus stage syncs on every
  step, and it still faulted. The soak-plus-guard pair is a standing reproduction rather than a fragile one.
- **`R9K_GDN_DEBUG_ALL=1` then named the dying layer.** Second soak, same shape, hit at ~536 s: counting the three
  instrumented stages per GDN layer for the worker that died, 35 of 36 layers have equal counts and exactly one does
  not — **`layers.1`: 615 `fallback T=`, 614 `fallback core ok`, 614 `fallback norm ok`**. Its last word about a step
  was the `T=` (`fallback T=469 md=prefills=1 …`) while TP1/TP2/TP3 printed `core ok` and `norm ok` for the same
  step, and the raise site in that worker's traceback is the stage sync that brackets exactly that call —
  `r9700_vllm/models/gdn.py:633 torch.cuda.synchronize()` in `gdn_core`, under the compiled frame
  `__vllm_inlined_submods__5`. So: a kernel launched by **stock's `_forward_core` for GDN layer 1**, on one rank of
  four, on a step three other ranks survived — and the sampler stack from the first hit was the detection point,
  as vLLM's own traceback warns.
- **Why the guard stayed silent about it — a bug in the guard, now fixed:** `_fallback_check` still carried its own
  hardcoded `.layers.0.` test after the call site learned to ask `_dbg_here(self)`, so under `DEBUG_ALL` every layer
  paid for the syncs while only layer 0 ever had its indices read. The helper now checks whichever layer it is
  handed and the caller alone decides who pays; `tests/test_conv1d_mixed_step.py` says so, with a source check that
  no second layer filter comes back. Third soak (720 s, same shape, all 36 layers checked): no fault, **0 `BAD`** —
  so the next hit gets its index printed by the layer that died. Rate across the three runs: 431 s, 536 s, >720 s.
- **The restart mechanism worked on the box, not just in tests**: `restarts.json` holds `at: [06:36:37, 06:55:57]`
  with `sig: "illegal memory access"`, and the watcher logged `RESTARTING: illegal memory access; restart 2 of 3 in
  60 min` — the 06:55 fault was answered 16 s later by a fresh launch through `setup.py`. **It is switched back off
  on this box (07:40): the watcher runs record-only, `launch.json` now says `restart_on_crash: false`,
  `restart_max: 0`** — because restarting a faulted four-card serve is availability, not a fix, and this box's job
  right now is to produce the evidence that fixes it. Note that the *detection* half of the wedge work is not
  optional in either mode: with the old predicate, a crash that leaves its ranks alive is never recorded at all
  (`died_at: null` for 26 minutes today), which is the same supervision hole 2026-11-14 was.
  Two caveats from the same records: the wedge path never fired in the field (`cleared_ranks: null` both times — the
  sessions had already gone), and the signature gate reads a 256 KiB log tail, so an operator's `STOP=1` taken
  shortly after a fault is answered with a relaunch.
- **`_bounds_problems` learned the `torch.cat` lesson**: a cat reads a *range*, and the 05:11 grid `[13312, **3**, 1]`
  has three in the second dimension, which is how many tensors `torch.cat((query, key, value), dim=-1)` passes
  (`qwen_gdn_linear_attn.py:1026,1116`). It now also checks `non_spec_cu[-1] + spec_cu[-1] <= num_actual_tokens`
  and `num_actual_tokens <= rows` (the rows of the buffer actually handed to stock, which `_fallback_check` now
  receives as `qkvz.shape[0]`). Arm C of `tests/test_conv1d_mixed_step.py` fires both on purpose-built shapes;
  arm E holds them clean on the 05:11 step as dumped (316 + 69 = the 385 rows the dump reports).
- **What a hit leaves behind, measured**: the fault killed one rank and left `VLLM::Worker_TP1/2/3` holding
  32,371,838,976 / 32,371,949,568 / 32,296,308,736 B — ranks ignore SIGTERM — while the tmux pane stayed open
  (`dead=0`) for 26 minutes. With `WATCH_RESTART=1` armed, the record **never got a death**: `watch_dead()` needed
  the session gone or no ranks, and it had neither, so `died_at: null` and no restart. Then, after `STOP=1` cleared
  the ranks, the *empty* session refused the next launch (`a tmux session named r9700-native-flashnext is already
  up`): a corpse pane kept the box down for 17 more minutes.
- **`setup.py` therefore learned three things** (10 new checks in `tests/test_setup.py` -- now 123 in that file): `watch_dead()` can now
  call a launch **crashed and wedged** (no `/health`, ranks present, a record that had already answered `/health`,
  `WATCH_WEDGE_TICKS=2` silent probes, and a known signature — a launch still loading is still not called dead);
  `RESTART_STOP=1` (on by default once restarts are armed, `=0` restores the old passivity) lets it clear those
  ranks with **the recipe's own `STOP=1`** rather than an ad-hoc `pkill`, gated by the pure predicate
  `stop_wedge_would()` (switch, armed restart, ranks really there, signature, recipe named — five, or nobody
  touches another launch's processes); and `corpse_session()` makes the launcher close a pane the record says is
  over instead of refusing for it, while refusing for one that has ranks, or that the record does not vouch for,
  or that might still be loading.
- **The signature gate proved itself on the box, unplanned**: at 06:42:46 the armed watcher logged
  `this launch is gone: … -- nothing restarted it (no known crash signature in the log tail)` for a deliberate
  `STOP=1`. A stop is not a crash.
- **`serve/native-flashnext.sh` now names both GDN knobs** (`${R9K_GDN_DEBUG:=0}`, `${R9K_GDN_DEBUG_ALL:=0}`) and
  exports them: tmux starts its session in the tmux *server's* environment, so a variable this file does not
  mention silently stops existing at the shell that typed it. The proof a knob crossed is `/proc/<vllm pid>/environ`
  and the plugin's own `r9700 gdn debug armed` boot line — both checked for the run above, both before it was
  believed.

## The crash diagnostic was paying 108 host syncs a step, and the watcher can now bring a launch back — under four gates

Two things had to be true before a device fault could be chased on this box instead of scheduled around: the
instrument had to stop moving the thing it measures, and a soak had to be survivable. Both are now true, and both
were checked before anyone ran them against a live launch.

- **`R9K_GDN_DEBUG=1` was layer-0 in one place only.** `_fallback_check` had the restriction; the rest of the debug
  block did not, so the fused path paid it on every GDN layer: 3 `torch.cuda.synchronize()` calls per layer per
  step on each of the two paths. This model has **36 GDN layers** (config.json `layer_types`: 36
  `linear_attention`, 12 `full_attention`), so **108 synchronizations per step** — which drains the launch queue
  and re-times the prefill/decode overlap that a mixed step is being chased for. Both call sites now ask
  `_dbg_here(self)`: layer 0, or every layer if `R9K_GDN_DEBUG_ALL=1` asks. Nothing is lost because the block table,
  the token counts and the index tensors are per **step** — the same argument `_trace` and `_fallback_check` make.
  A fault in a later layer still faults and the driver still names its kernel.
- **New checks (arm D of `tests/test_conv1d_mixed_step.py`)**: no bare `dbg = DEBUG` left in `gdn.py`, all 5 syncs
  inside `gdn_core` sit under an `if dbg:`, and `_dbg_here` is exercised (layer 0 yes / layer 7 no / both with
  `DEBUG_ALL` / neither with `DEBUG` off). The file's other arms still pass, including the GPU replay of the 11-14
  step at the largest legal conv-state line (`PASS (0 failing)`).
- **The watcher may now re-run a launch, and four gates have to agree first** (`restart_ok()`, pure, so it is
  testable without killing a box): `WATCH_RESTART=1` said out loud (default off, and the answer is recorded on
  `launch.json` so "would it have come back?" is answerable afterwards); a **known crash signature in the log**
  (`CRASH_SIGS` is this box's own words with the timestamp each was copied from — `STOP=1`, a killed session and a
  reboot match none of them); **no VLLM ranks left**, because the 11-14 fault left its ranks alive for 11 more
  minutes and restarting into that is two launches fighting for four cards (so that death would have been recovered
  at ~21:10, not 20:59 — a stated limitation, not a hidden one); and the **breaker plus the link**: at most
  `RESTART_MAX=3` per `RESTART_WINDOW_S=3600`, and no restart while any AMD display device sits below its rated
  link (`gpu_links()` compares `current_link_speed/_width` with `max_*`, free to read without root or `/dev/kfd`).
  The link gate is about the **rating**, not the AER counters: this box carries dozens of correctables a minute at
  a full 32.0 GT/s ×16 during a weight load, so a counter moving is not the signal.
- **It re-runs the recorded launch through `setup.py` itself** (`--yes --launch … --webui … --config …` plus the
  `rest` flags and the `--no-tmux` choice, both now recorded), not through a bespoke restart path — so the restart
  re-does the `/health` wait, the context check, the gateway bring-up, the recipe check and the watcher arming like
  any other launch. The death outlives the relaunch in `.r9700-state/restarts.json`, since the new launch rewrites
  `launch.json`.
- **Dry-run against real inputs, not assumed**: the live launch's own log tail carries no signature → no restart;
  the tail of the launch that really died at 05:11 (`setup-044236.log`) yields
  `(True, 'EngineDeadError; restart 1 of 3 in 60 min')`; the four cards read 32.0 GT/s ×16 against the same rating.
  Armed here since 2026-11-15 05:58.
- **And the reproduction plan was wrong, so it is restated** (`notes/bug-causal-conv1d-oob.md` §8.3): it used to
  say "drive the pool to 0.998, then arrive with 500–700-token prompts". The 11-15 fault took the same fault shape
  at `kv_cache_usage=0.591`, `running=25`, `waiting=0`, so the pool is not a condition — the shared ingredient is a
  step mixing new prefills with spec-decode rows, on the same card, with the same read-fault signature
  (`PERMISSION_FAULTS 0x3`, `RW 0x0`) and **different named kernels** (`_causal_conv1d_fwd_kernel` vs
  `at::native::CatArrayBatchedCopy_contig`), which is why the guard bounds the *arguments* rather than fixing one
  kernel. The soak now runs two arms, low and high pool pressure.
- **Arm E of `tests/test_conv1d_mixed_step.py` bounds and replays the 05:11 step itself**, read out of the engine's
  own `SchedulerOutput` dump (not from memory): 23 spec rows of 3 tokens with drafts still `-1, -1`, plus two new
  prefills of 160 and 156 tokens landing on GDN pages the step zeroed (`new_block_ids_to_zero=[246, 464]`, which the
  dump's sixth block group independently agrees with). The arithmetic is **in range**, and `conv update → conv →
  torch.cat` at the step's own q/k/v widths (512/512/1536) replays clean on a real card with syncs between stages.
  Two deaths, two named kernels, two step shapes, all in range: that is what leaves an index that is in range and no
  longer names live memory — and it is why the next step is a live soak, not another synthetic shape.

## The front door holds on the KV pool, because that is the budget the slow windows ran into

"Decode got slower over the week" looked like an engine that ages. It is not: the 6.8-day launch's solo decode
(`Running==1`, `Waiting==0`) held 107-130 tok/s across twelve half-days -- the last half-day was the fastest --
and its MTP acceptance length held 2.38-2.59 per day. Matched on the engine's own batch size, the 6.8-day engine
and a freshly started one agree: at `run=8` 65 against 73 tok/s/req, at `run=10` 54 against 60, at `run=1` 163
against 164. What changed was the footprint: the slow windows (11-12 09:00-22:00, 11-14 17:00-21:00) sat at
**kv 84-100% with a waiting queue** (24.6%/18.1% of samples queued, 423 preemptions over 68 requests in the last
3.3 h, TTFT p99 376 s and max 1 960 s), while the launch that felt fine ran the SAME `--max-num-seqs 32` and
never exceeded 86%.

The engine's own 10 s stats fit, on 28 clean pure-decode windows (R^2 0.887, and forward-checked against 103
windows of a different launch: 77 measured / 79 predicted, 102 / 99):

    step_ms ~= 13.6 + 1.79 x N(sequence) + 14.9 ns x Sum(resident tokens)

which is two budgets with different exchange rates, and `--max-num-seqs` holds the wrong one. In step time a
sequence costs 1.8 ms and one 80k-token row is only 1.6x a 1.5k row -- which is why total throughput *climbs*
with N (144 -> ~1000 tok/s). In the 902,153-token pool a row costs its tokens 1:1: one 80k row is 8.9% of it,
the footprint of **53 short rows**, 50x per row. So `run=25` means nothing on its own: 05:11 today was 25
sequences / 280,572 resident tokens / kv 59%, and 11-14 20:59 was 31 sequences / 596,090 tokens / kv 99.8%
with 13 waiting.

- **`serve/gateway.py` now holds a new `/v1/chat/completions` or `/v1/completions` while the engine's own
  `vllm:kv_cache_usage_perc >= 0.85`, or while `vllm:num_requests_waiting >= 1`**, re-opening below 0.78 -- one
  8 192-token prefill moves this pool ~0.9%, so one threshold would chatter. It holds by opening no upstream
  connection: the gate stays a byte pipe, no body is read, the measured 0.8 ms/req hop is untouched.
- **Holding, not refusing**: `GATE_HOLD_S=25` then pass anyway (counted `expired`), because trading a 30-minute
  TTFT for a hung connection improves nothing; `GATE_HOLD_S=0` answers a 503 carrying the gate's own state and
  the engine never sees the request.
- **It reads what the engine measured, never an estimate of the body it has not parsed** (a body-parsing proxy
  costs 2-3 ms/req, `bench/webui_ab.py`). `GATE_POOL_TOKENS` is display-only; the decision is the fraction.
  `num_requests_waiting{` keeps its brace so it cannot match `..._waiting_by_reason`.
- **Fail-open by construction**: no gauges in `/metrics` (a rename), or a gauge older than `GATE_STALE_S` (an
  engine that stopped answering it), opens the gate and says so. A front door that stops serving because its
  telemetry broke is worse than no gate.
- `GET /api/gate` answers closed/why, the gauges, counters, config and a **180-poll history strip** (one entry per
  poll, drawn open when its gauges were unusable rather than as a gap), so "that request was late" is answerable
  afterwards.
- **The Monitor has a gate row** (`monitor.html` + `paintGate()`): the state word (Open / Held / Off), the strip on
  a fixed 0-1 axis, the reason, the pool in tokens (`775,852 of 902,153 tok`) and the hold counters. The reason
  line is the gateway's first clause and its **title** is the gateway's full string, token count included -- the
  arithmetic lives in one place, and the 24-character budget of the tightest 4-up card is what moves the long form
  into the title. `refused` joins the counters line only when it is not zero. The section hides itself when
  `/api/gate` is not answered, so the page stays honest on the engine's own port.
- **Rendered, not eyeballed**: `node tests/render-monitor.mjs` (which runs `monitor.js` unmodified in a stub DOM)
  prints the row against the live gateway, prints the HELD branch from `tools/monitor-fixture.py`'s gate payload,
  and reports `hidden=true` with empty slots when the fixture has no `gate`. Two of its own checks were wrong
  before this: one fetched `/api/gate` separately instead of cloning what the page was fed (the `LAST_STATUS`
  lesson, re-learned), and one counted the sparkline element's children -- 1 for every spark, because the paths
  live inside the svg.
- **14 new checks** (`tests/test_gateway.py` §8) drive the fake engine's `/metrics`: shut at the threshold and
  served when it falls; hysteresis 0.95/0.82/0.70; `Waiting` shutting it on its own; `/health /metrics
  /v1/models /api/gate` and both sidecar routes answering immediately while it is shut; a shut gate keeping its
  own polling alive; the ceiling passing the request with the engine's answer; the 503 never reaching the
  engine; both fail-open paths; `GATE_DISABLE=1` a real switch. The gateway's own banner now reaches the log
  (`flush=True`: redirected, python block-buffers stdout, so the line naming the live thresholds was invisible
  while stderr filled the file).
- **Proved on the box, not just on fakes**: a throwaway gateway on :18080 with the gate forced shut
  (`GATE_KV_HIGH=0 GATE_WAIT=0`, `GATE_HOLD_S=4`) delivered the completion after **4.098 s** with counters
  `held=1 expired=1`, against **0.084 s** on the ungated :8080.
- It is not the crash, and it is not sold as such: both device faults happened on a step mixing new prefills
  with spec rows (handed to stock's `_forward_core` while prefix caching is on), and the 05:11 one took the
  fault at **kv 59% with nothing waiting** -- the gate would not have closed for either. That one is
  `notes/bug-causal-conv1d-oob.md`; this one is `notes/admission-gate.md`.

## Connect your tools: three columns, and the config fields line up in rows

Three boxes side by side could not answer the question the card exists for. "What differs between the chat model and
the other two?" is a question about one field at a time -- same host, same depth of base URL, different name -- and
reading three boxes top-to-bottom to answer it is the reading the card should not require. The card is now a grid:
a gutter column naming the field, one column per family, and one row per field -- model name, base URL, LiteLLM
provider, LiteLLM `api_base`, `model_info.mode`, which process answers. A row reads as one sentence:
"LiteLLM api_base: same, same, root". Cells carry `data-f` (row) and `data-ep` (column) so `test_webui.py` can count
that every field row carries all three families; a family this port does not answer is dropped **by column** (the CSS
drops the track and every cell carrying the column class), because hiding one cell of a row leaves a hole exactly
where the comparison happens.

Measured by the render harness on this box: `model` = Qwen3.8 / qwen3-embed / qwen3-rerank, `base_url` = the same
`…:8080/v1` three times, `litellm api_base` = `…/v1`, `…/v1`, `…:8080`.

- **The Base URL row was caught disagreeing with itself**: the chat cell carried the root while the other two
  carried `/v1`. A row whose cells differ for no reason teaches the reader that rows mean nothing, so all three now
  show the `/v1` form, and the root lives one row down (LiteLLM's rerank `api_base`) where the difference is the point.
- **The page contradicted its own curl blocks about `/v1`.** The caption and the note said curl wants the path
  *without* `/v1`, while every block on the card spells `/v1/chat/completions`. Both now say what is true: the SDK
  and LiteLLM want the base ending in `/v1`, the blocks spell each full path once, and pasting a base in front of a
  path that already carries it gives `/v1/v1/chat/completions` — measured, a 404 with `"detail": "Not Found"`, the
  same faceless answer as every other routing slip on this box.

- **The LiteLLM matrix is on the page now**, because that is where today's two failures came from: a rerank model
  declared `openai/` (litellm's rerank API has no openai provider and says "Unsupported provider: openai"), and an
  `api_base` that carried the route, which produced `POST /v1/rerank/rerank` answered by a 404 naming no path. The
  `api_base` row is the one row the columns must NOT agree on: the reranker's stops at the root, since litellm
  appends `/rerank` itself. Verified against this gateway with litellm 1.109.1: `/health` 3/3 healthy, and chat /
  embeddings / rerank calls through the proxy all answered (rerank scored 0.9905 vs 0.0003). Without
  `model_info.mode` the calls still work but the proxy health-checks the deployment with a chat completion, and the
  engine answers that the model does not exist -- now a row on the page instead of an hour of guessing.
- **Two harness lies found while checking this.** Both DOM stubs implemented `classList.toggle(name, force)`
  without the `force` argument, so `toggle("no-embed", false)` turned the class ON: the page was reported as hiding
  columns it was showing, four invented BADs. And the Monitor's "is it printing this poll under a 15m label" check
  fired on an idle box where 0.0088 tok/s (178 samples, 8 tokens in 904 s) and a 0.0 live poll are the same number at
  the card's one decimal; the check now requires the difference to be printable, which is the same lesson the
  tolerance fix learned one clause earlier.
- `test_webui.py`'s API-key check was pinning an exact source string (`api_key: ${s.key_needed ? ... }`) and failed
  the moment that string moved into a named constant; it pins the intent now -- the block names an env var or says
  none, and never interpolates a key.

## Connect your tools: one section per model family, and Copy buttons that admit when they are dead

The card named one model (`Qwen3.8`) and showed one curl, on a port that answers three families: `/v1/chat/completions`
from vLLM, `/v1/embeddings` and `/v1/rerank` from llama.cpp serves on the CPU, each with its own name. A reader
wiring up embeddings had to guess, and the guess (the name on screen) 404s listing names they had never seen.

- **Three sections** — Chat / Embeddings / Rerank — each with the endpoint path in its header and its own base_url +
  model name, one Copy per value. Names come from the running serve (`--alias`, carried into the watcher's
  `state.json` by the gateway's `/api/sidecars`), not from the page. Sections and their curl blocks hide when the
  route is not answered from the port the page was loaded on (the engine's own loopback port answers only chat).
- **Per-family paste blocks**: `Agent config`, `Chat — curl`, `Embeddings — curl`, `Rerank — curl`, tiled two-up in
  the now full-width card. The chat name is checked NOT to appear in a sidecar block, and vice versa.
- **Copy styling is one shared rule** (`.st-btn--copy` in web.css): 26px, quiet, parked in the corner of the value or
  block it belongs to; the page supplies only the position. Answering happens inside the button's own box, so the
  string a reader just copied does not jump. `test_webui.py` fails if a Copy button forgets the class — an
  inconsistent button is otherwise only visible when someone puts two side by side.
- **A dead Copy button can no longer pose as a live one.** The handler wrote `dataset.copy` (empty string) to the
  clipboard and printed "Copied", which is exactly how one survived while its JS wiring pointed at a renamed id. It
  now prints "Nothing yet" with a dashed border. `render-about.mjs` memoises `querySelector` so the payloads are
  readable, and asserts every Copy button on screen carries a payload (12/12 here).
- **`s.sidecars` is normalised to a list.** Feeding the fixture's `{sidecars: [...], at: ...}` wrapper to the page
  made `sc.map` throw, and a throw inside `render()` blanks every card below it with no error on screen — the
  failure mode notes/webui.md already records. The object shape (GATEWAY_STATE keys entries by route) is accepted too.
- The `Also on this port` list row is gone: the sections carry those facts in the shape a config file is built from.
  What stays in the facts list is the part a section cannot show — that those routes belong to other processes.

## About page: the grid was paying for a card that paid for nothing

The 2-column grid makes **DOM order the layout** — a row is as tall as its tallest card — and the order had
paired the tallest cards with the shortest. Counted against this box's live payload (rows × ~34 px, the same
arithmetic `docs/monitor-cards.py` uses): Configuration ~2,500 px (46 + 31 + 8 label rows, all three lists open
by default) next to This machine ~500; the recipe list ~1,300 (41 keys) next to Model and engine ~210; Connect
~1,380 (three code blocks open, two of them alternates) next to This page ~250. **~4,000 px of blank column**
and a ~5,000 px tall page to scroll for six cards.

- **Reference lists closed by default**, each summary naming what is behind it: engine labels (46), process
  environment (31), env file (8), and now the recipe keys (41, `launch-n` counts them). Two of the three paste
  blocks (the LiteLLM pair) went behind a summary too — curl answers the copy most people need.
- **The pairing is stated in CSS** (`.about .c-*{order:N}`) with the measured heights in the comment, so the
  layout is a claim that can be re-checked rather than a side effect of markup order: Connect ~820 with This
  machine ~500, Model ~210 with Configuration ~300, recipe ~120 with This page ~250 — page ~1,900 px, waste
  ~600 instead of ~4,000.
- **`tests/test_webui.py` fails if a card is unplaced**: every `c-*` class in the markup must appear in the
  order rule, and the rule must not name a card the markup dropped. An unplaced card lands wherever the DOM puts
  it, which is exactly how the waste got there.
- **Connect and This machine span both columns** (`grid-column:1/-1`), because both were being squeezed by the
   half-width column rather than by the row pairing: the four GPU cards under `auto-fit minmax(190px,1fr)` came
   out 3+1 at half width (a second row with one card in it) and one row of four across the page; the paste blocks
   get the line length they were written for, and the two headline cells sit side by side. A spanning card starts
   a row, so what remains pairs two-up — Model ~210 with Configuration ~300, recipe ~120 with This page ~250:
   waste ~600 → ~200. Full width is not a licence for a 150ch paragraph, so prose in a spanning card keeps the
   88ch measure the half-width cards already had.
- A row that repeated the headline cell (`OpenAI / LiteLLM base_url` under a base_url printed four times larger,
  with its own Copy) is gone: a list that repeats the headline teaches the reader that lists are where the truth
  lives.

## "The Monitor keeps dropping": the front door was closing the connection under the browser

Reported from the LAN: `http://192.168.1.120:8080/monitor` intermittently drops, and opening `/api/status`
directly shows every request **canceled**. "Canceled" is the browser giving up, so the question was what the
browser was waiting on. Probe: Chrome's exact headers, one keep-alive connection per thread, the three endpoints
the page polls, 12 polls each at 2 s, against the LAN address — **6 of 12 `/api/sidecars` polls timed out**
(>4.5 s), while `/api/status` (205 KB) and `/api/requests` answered in 11 ms. Three stacked causes:

1. **`/api/sidecars` returned from `handle()`, ending the keep-alive connection.** Chrome sends its next poll down
   the same socket and gets an EOF or a BrokenPipe — reported as canceled, retried on a new connection, which is
   why it looked intermittent rather than broken. Every endpoint had been answering in well under 200 ms the
   whole time: the page was failing on the **connection**, not on the numbers. Fixed: the inline endpoints honour
   keep-alive like the proxied ones. The probe goes to 36/36, twice.
2. **`embed-watch.serve_args()` forked `pgrep -f` once per `/state.json` request.** On a 192-thread box with a
   few hundred vLLM processes that scan is expensive; with the gateway fanning out to two watchers every 2 s and
   the page retrying what it aborted, it became a fork storm and answers took past 4.5 s. Memoised for 20 s —
   the value only changes when the serve is restarted. `/state.json` under three concurrent polls:
   **0.20 s → 0.083 s**.
3. **The gateway re-fetched watcher state on every request**, a front door amplifying its own polling: every
   extra tab and every aborted retry bought two more watcher fetches, which is the multiplier that fed (2).
   Cached 1.5 s behind a single flight, `asyncio.shield` so one client aborting cannot cancel the fetch the other
   waiters are blocked on. `/api/sidecars`: 1245 ms → 203 ms → **0-150 ms** at steady state.

Also fixed, because the log showed it: a browser abort (the page aborts a poll at 4 s, by design) escaped
`handle()` as *Unhandled exception in client_connected_cb* — a traceback per abort and the upstream socket left
to the GC. Six simulated aborts now produce no log line and no fd drift (13 fds held).

Two checks in `tests/test_gateway.py` (16 now) that both fail on the old code: a keep-alive connection must
survive the gateway's own `/api/sidecars` (four polls, one socket), and five concurrent polls must cost **one**
round of watcher fetches.

## One port on the box: a gateway on :8080, the engine and both CPU serves behind it on loopback

Asked to put everything on 8080 and share one Monitor page. `serve/gateway.py` (stdlib asyncio, no framework) reads
the **request line and nothing else**, opens the upstream, and pipes bytes both ways:
`/v1/embeddings` -> embedder, `/v1/rerank|/rerank|/reranking` -> reranker, `/monitor|/about|/web/|/api/|/favicon.svg`
-> the engine's page plugin, everything else -> the engine. `GET /api/sidecars` it answers itself, from each
`embed-watch` page's `state.json`, which is what puts the CPU serves on the Monitor.

- **The hop is invisible, and that is the whole argument for the byte pipe.** 50 sequential `/v1/models`:
  0.62 s direct, 0.66 s through the gateway (**+0.8 ms a request**). Engine median ITL, same bench down each path
  (c1/c4/c16): **13.0/18.6/27.4 ms** direct against **12.8/18.3/27.4 ms** through the gateway. FastAPI was asked
  about and refused on this number: `serve/webui.py`'s proxy parses and rebuilds bodies and costs **2-3 ms** a
  request, which on a 76-token reply is 5%. A framework buys routing errors at 3x the price.
- **`read_headers()` ate `HTTP/1.1 100 Continue`** -- it looped until the bytes it had collected ended in
  `\r\n\r\n`, so the interim response's blank line looked like the end of the upstream's headers and the real
  status line was swallowed: a 96 KB chat body hung with no error anywhere. It now stops at the first blank
  line and forwards 1xx. Pinned by `tests/test_gateway.py`, which is 14 checks of framing rather than features:
  body integrity (60 KB by digest), `Expect:` (40 KB, sent in two writes with a pause), SSE forwarded as it is
  written, keep-alive, HEAD, and the **+2 ms ceiling** above -- if someone replaces this file with a framework,
  that last check fails instead of quietly shipping the latency.
- **Prefix routing has a mirror-image bug.** The first version claimed any path *starting with* `/v1/embeddings`,
  so `/v1/embeddings-x` got llama.cpp's 404: a wrong-server 404 on a path the gateway should never have taken.
  API paths now match exactly; only `/web/` and `/api/` are prefixes.
- **`native.env` is shared, and `PORT` means the engine.** After the engine moved to 8180 there, `STOP=1 bash
  serve/embed.sh` printed "nothing running on 8180" -- `embed.sh` sourced the file and took the engine's port as
  its own. The shared file's `PORT` is now ignored by that launcher (inline `PORT`, else `EMBED_PORT`/
  `RERANK_PORT`, else the task default).
- **`setup.py` waited on the wrong port** for the same reason: it asked `os.environ` for `PORT` (8080) while the
  tmux'd launcher obeyed the file (8180), so it watched a port nothing listened on. `launcher_var()` now reads a
  variable the way the launcher reads it (env, then the file it sources, then its own default), and
  `env_file_var()` asks the narrower "does this box run a front door at all" -- deliberately **not** the same
  question, because `gateway.sh` defaults `GATEWAY_PORT=8080` and would otherwise fight an engine that owns it.
  A launch whose local file sets `GATEWAY_PORT` now brings the gateway up after `/health`; the launcher cannot,
  it ends in `exec vllm serve`.
- **One page, two new cards** (`Embed · CPU`, `Rerank · CPU`): rate, `-t`/`-c`, busy slots and deferred, and
  `rss 1.55 · host 85.3` -- this serve's RSS and the host's **Committed_AS**, because the reason the sidecars are
  on the engine's page is the 11-01 red line: the GGUFs map clean, every serve's KV pool is anon. The section
  hides when `/api/sidecars` is not there (the page is also served on the engine's own port). Slots are declared
  in the markup, so `tests/render-monitor.mjs` measures them: all six land inside the 24-character tight case,
  and `tools/monitor-fixture.py` now carries a `sidecars` payload so a card that stopped rendering fails a test.
- **The cutover left two watchers on one launch, and the record named the wrong one.** The launch flow armed one
  carrying `PORT=8080` (read before the launcher-port fix, when 8080 still was the engine) and I armed one by hand
  with the right 8180; both polled the same `launch.json`, and `arm_watch` had no opinion about duplicates. So a
  watcher whose death-stamp was armed against a port nothing was listening on was the one the record trusted.
  A watcher now **claims the record** at start (`watcher=<own pid>`, `watcher_at=now`) and the record is the
  arbiter: whoever claimed last writes, a superseded one exits saying so, and the claim *time* decides so a stale
  holder cannot silence a live one. Proved on the box, not just in `tests/test_setup.py`: the superseded watcher
  logged `this watcher is superseded: the record names pid 406251 ... Nothing written.` within one 10 s tick.
- **The About page now leads with what people came to copy.** `Base URL` and `Model name` sit at the top of the
  Connect card at display size, each with its own Copy, and under them one block that pastes into a client
  without editing:

  ```
  # OpenAI-compatible. The SDK and LiteLLM want the /v1; curl does not.
  OPENAI_BASE_URL=http://<box>:8080/v1
  OPENAI_API_KEY=none
  OPENAI_MODEL=Qwen3.8
  # this port also routes: /v1/embeddings (model qwen3-embed)  ·  /v1/rerank (model qwen3-rerank)
  ```

  Those two strings used to be rows one and two of an eight-row definition list -- coming to copy one meant
  reading a reference. The sidecar names in the last line are new too: `serve/embed.sh` now passes `--alias` by
  default (`qwen3-embed` / `qwen3-rerank`, overridable per task with `EMBED_SERVED_NAME` / `RERANK_SERVED_NAME`),
  because without it llama.cpp advertises the **checkpoint path** as the model name and that is what a page
  copying you would offer; `embed-watch.py` carries `--alias` through in its `serve` block and the About page
  prints it beside each route. Copy wiring is now one line per target, checked against the markup in
  `test_webui.py`: the loop that used to do it built the selector from a template literal, so a dead Copy button
  -- which shows nothing on screen and does nothing on click -- was unchecked.
- **About now says which port is which.** Through the front door the page reported `Listening on
  127.0.0.1:8180` while the base_url it prints (from `location.origin`, already correct) said `:8080` -- two
  true lines that read as a contradiction. It adds `Reached through <origin>` when the browser's port is not the
  process's, and `Also on this port: /v1/embeddings · /v1/rerank` when a gateway is answering, so the About page
  stops implying the box serves only one model. `render-about.mjs` checks both rows **both ways** (a serve on its
  own port must not claim a front door), and `SIDECAR_STATE` entries are now named by the route they serve
  (`/v1/embeddings=http://...`), because the alternative was a second copy of the routing table in the page.
- **`GET /api/sidecars` parked the event loop.** It called `urllib` straight from the async handler, so a Monitor
  tab polling every 2 s blocked the whole port for the duration -- and the two watcher fetches ran serially:
  0.42 s for the pair, **1.2 s** per call under three concurrent polls. Found on the post-cutover restart, by
  asking the dumb question "what happens to a chat stream while the page polls?": streamed chunks arrived in
  bursts, **median gap 0.0 ms**, while the engine decoded at its normal 13 ms -- the hop was not slow, the page's
  own poll was holding the pipe shut. Fetched concurrently and off the loop (`asyncio.to_thread` + `gather`):
  **203 ms**, and chat holds **13.2 ms** under the same storm. `tests/test_gateway.py` now fails if another
  request takes over 0.2 s while three 0.45 s watcher fetches are in flight.
- **The render harness was comparing the page against the wrong sample.** It fetched its own `/api/status` and
  demanded the card match within 2%, while the page had rendered a different fetch from seconds earlier. On a
  restarted, otherwise quiet box a 15-minute average moves more than that between those two instants
  (1.955 against 2.02 tok/s), so the check went red intermittently -- 3 of 9 runs -- with the page correct every
  time. It now compares against the payload the page actually drew (the fetch stub already clones every
  `/api/status` the page makes), and the tolerance is never finer than the resolution the page is allowed to
  print: a card showing `2` for 1.9554 tok/s is correct rendering at one decimal, not a wrong number. A real
  disagreement still fails -- the floor is half a unit in the last printed decimal, not a free pass.
- **The cutover was done in the order the 2026-11-01 wedge requires**: stop, watch `Committed_AS` fall 86.1 ->
  7.4 GiB and all four cards' VRAM to 0, then relaunch -- never relaunch while the previous server's pages are
  still mapped. Final layout: `0.0.0.0:8080` gateway, `127.0.0.1:8180` engine, `:8090/:8092` the two llama.cpp
  serves, `:8091/:8093` their watchers. Loopback is also the answer to the sidecars having no API key: nothing
  but 8080 is reachable from the LAN any more.

## a Qwen3-Reranker-0.6B beside the embedder and the launch: three serves, and the engine still does not notice

Asked whether a reranker could run at the same time — it can, on the same launcher. `TASK=rerank` swaps
`--embedding --pooling last` for `--rerank`; that flag is not cosmetic (llama.cpp's `--rerank` sets
`embedding=true` **and** `pooling=rank`), and the footer of the first version told people to reach it through
`LLAMA_EXTRA`, which would have started an embedder with rank pooling. Model: `ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF`
(public, ungated, 639,153,184 B, pulled here 2026-11-15); Qwen3-Reranker is causal and llama.cpp scores it on the
last token, and the GGUF carries the rerank chat template, so `/v1/rerank` takes plain `{query, documents}`.
The reranker gets **its own core range** (defaults: embed 16-31 / :8090, rerank 32-47 / :8092) — two serves on one
range share threads and neither gets the throughput its card reports.

- **All three busy at once** (engine `:8080`, embedder, reranker): engine median ITL 13.0/15.0/18.4/21.2 ms alone
  against **12.9/15.0/18.5/20.7** with both sidecars saturated (c1/c2/c4/c8); embedder 1,112 → 1,104 tok/s;
  reranker **1,014 tok/s = 3.4 query-document pairs/s** at 300 tok/pair. `top` charges them 12.6 + 13.5 of 190
  cpus; PSI memory 0, swap unchanged.
- **The third serve's price is `Committed_AS`, and CTX is the knob:** 81.2 GiB (neither sidecar) → 83.8 (embedder,
  `-c 8192`) → **86.1 GiB** (+ reranker, `-c 4096`) against 93.8 GiB of RAM — headroom **12.6 → 10.0 → 7.8 GiB**.
  A rerank pair is query + one document, so 4096 is already generous; copying the embedder's 8192 buys nothing.
- **Query-path cost:** 10 documents of ~100 tokens = **1.03 s**, of ~250 tokens = **2.9 s**. Ordering on ten real
  one-line documents about this box: `0.9994 / 0.9852` for the two on-topic ones, `0.0022` and below for the other
  eight. (On the throughput test's word-salad everything scores ~0 — correct, and a reminder that a toy set shows
  the pipeline works, not that the reranker is good.)
- `embed-watch.py`'s RSS read matched any `llama-server`, so with two serves each page reported the **sum**
  (2.74 GiB); it now matches the port it observes (1.60 / 1.14). One watcher per serve:
  `EMBED_PORT=8092 WATCH_PORT=8093 bash serve/embed-watch.sh`.
- Numbers in the entry below were re-checked in **GiB** (the 11-01 note's own unit) rather than the GB I had
  written: the embedder takes **+2.64 GiB** of `Committed_AS`, not "2.77 GB of 85.15 → 87.92 of 93.8 GiB", which
  mixed a kB-readout with a GiB total. Headroom after it is 10.0 GiB, not 5.9.

## the embedding sidecar run next to the standing launch: it costs the engine nothing, and four things in it had to be fixed first

The 11-12 change shipped untested on purpose; it has now run on the box — same `serve/native-flashnext.sh`
process (`:8080`, TP4, 262k) that has been up since 11-14, never restarted, with `:8090` brought up beside it and
torn down again. Everything below is `notes/embed-sidecar-box-test.md`; the fixes are in this commit.

- **Four first-run failures, all real.** `llama_build`'s `cmake -B <build>` had no `-S`, so `run()`'s cwd (the
  repo) became the source tree and configure died on `CMakeLists.txt`; the default `HF_REPO`
  `unsloth/Qwen3-Embedding-0.6B-GGUF` answers **401 — gated**, so the download step could never have worked
  without a token (now `Qwen/Qwen3-Embedding-0.6B-GGUF`, public, q8_0 639,150,592 B, pulled here 2026-11-15);
  `embed.sh`'s fetch pip-installed `huggingface_hub[cli]` into whatever `pip3` is and then reached for
  `~/.local/bin/hf`, which is not where this box's `hf` lives (a launcher must not install into someone else's
  environment — it now uses an `hf` already on PATH); and a **second `bash serve/embed.sh` reported success**:
  llama-server died in the bind while the health loop saw the first serve answering 200, printing
  `embedding up: pid <gone>` with rc 0. It refuses now, `STOP` waits for the serve to be gone, and the loop
  checks our own pid before it believes `/health`.
- **`embed-watch.py`'s `COUNTERS` were guesses and every card read `-`.** The names this build publishes are
  `llamacpp:prompt_tokens_total`, `llamacpp:prompt_seconds_total`, `llamacpp:prompt_tokens_seconds`,
  `llamacpp:requests_processing`, `llamacpp:requests_deferred`, … — and **there is no request counter**, so
  req/s and ms/request were not derivable even with right names. The card now shows prompt tokens/s (its own
  delta cross-checked against the serve's gauge — 694 tok/s, 1,436 ms/1k tokens, the two agree), busy slots and
  the deferred rate, and the live `-t/-c/-b` read off the running process rather than the launcher's recipe line
  (which said `THREADS 8` while the serve ran `-t 15`).
- **The mmap rule holds; the RSS expectation did not.** `smaps`: the GGUF mapping reads 618,368 kB resident,
  **all `Private_Clean`, 0 dirty, 0 anon, `Locked 0`** — reclaimable page cache, exactly the 11-01 lesson. But
  the KV pool and scratch are anon: 977,404 kB at `-c 8192` (4 slots), and the serve takes **+2.64 GiB of
  `Committed_AS`** (81.2 → 83.8 against the box's 93.8 GiB of RAM, returned in full by `STOP=1`). RSS reads
  ~1.6 GiB, not ~0. The
  monitor card now carries `Committed_AS` — the number 11-01 is actually about — and this box's commit headroom
  is **10.0 GiB where it was 12.6** (7.8 with a second serve on it — see the section above).
- **Interference with the running launch: none measurable.** `bench/itl.py` median ITL, same engine process, sidecar
  idle vs saturated: 13.0/12.9 (c1), 15.0/15.0 (c2), 18.4/18.3 (c4), 21.2/21.1 (c8), 27.3/27.3 (c16). A fixed
  16×150-token chat load: **705.5 → 703.7 tok/s** (−0.3 %). The sidecar kept 2,046 tok/s through the same chat
  load. PSI memory 0, swap unchanged. 190 online cpus, the engine wants ~5-7, the sidecar takes a 15-core range.
- **What it is worth, and the knob that matters.** A saturated 0.6B q8_0 indexing run: 689 tok/s at `-t 8` (the
  shipped default), **1,112 at `-t 15`**, 2,052 at `-t 31` over cores 16-63 — and **748 at `-t 16`**: cpu 17 is
  offline, so `CORES=16-31` is 15 cores, and llama.cpp's workers spin, so one thread too many costs a third.
  `THREADS` therefore now defaults to the **online** cpu count inside `CORES`, and a hand-set value above it is
  called out. Single query embedding 40-70 ms idle (1.2-4.5 s behind a saturated run); batching documents into one
  request buys nothing (748 vs 752) — the serve is compute-bound at its thread count, and past 4 slots
  (`--parallel 4`) so is concurrency.
- Still open, unchanged by this: whether **0.6B is good enough** (the sanity numbers are cosine 0.766 on-topic vs
  0.219 off-topic, not a golden set), the 4B and `--rerank` variants, and llama.cpp's metric names across an
  upstream update (the note pins the commit they were read from, 5c008e0). No root on this box, so `cmake` came
  from `pip install cmake ninja` into the repo's own `.venv` — `llama_build`'s "sudo apt install cmake" is
  unreachable here, and its help text now says so.

## a launch that dies after `/health` is now seen: a detached watcher writes `died_at`/`reason` (it does not restart)

The 262k production launch died on 2026-11-14 at 21:10 and nobody on the box said so for **1 h 48 m**
(`notes/bug-causal-conv1d-oob.md`). Two reasons, both fixed here:

- **`launch.json` lied by omission.** `launch()` writes the record, waits for `/health`, reports, and exits, so
  `died_at`/`reason` were only ever written for a launch that died *before* it first answered. A launch that
  came up and died five days later kept a record saying `up_at`, and `launch_status()`'s "recorded dead
  HH:MM:SS" clause had nothing to print — the next run could only say "not running: no VLLM process left". The
  field was documented (`notes/launch-methodology.md` §5: "when the watcher saw it die") with no watcher behind
  it.
- **the thing meant to outlive the launch did not.** This box runs `WEBUI=same`, which puts the Monitor/About
  pages *inside* the serve: the page went down with the engine at 21:04:09.

Now: `setup.py --watch` is a detached process `launch()` arms once `/health` answers (pid on the record as
`watcher`/`watcher_at`); it polls (`tmux has-session`, then `/health` + the process count) and on death writes
`died_at`/`reason` and appends one line to the launch's own log, so `tail` shows the death next to the engine's
last lines. **It records and does not restart** — §4's 2026-11-08 rule stands: a four-card serve restarting into
a degrading link (this box has one: card4's chain, 678 correctables) turns one fault into a loop.
`tests/test_setup.py` grows eleven checks for it (88 total, all pass, no GPU): it must not stamp a record naming
another session, must not re-stamp a death already recorded (which is also what makes two watchers safe), and
must never call a still-loading launch dead just because `/health` has not answered yet. `launch()` also says
out loud, when it arms the watcher, that a `WEBUI=same` launch has no page that survives its own death.

The fault itself is a new one and is not ours: `HSA_STATUS_ERROR_MEMORY_FAULT` in vLLM's Triton
`_causal_conv1d_fwd_kernel` (read, page-aligned, `PERMISSION_FAULTS: 0x3`, one page), on a step with a 610-token
prefill arriving into 30 long spec-decoding requests at `kv_cache_usage=0.998` — above `R9K_GDN_PREFILL_MAX=256`
and mixed with decodes, so the stock conv, not `r9k_gdn_conv`. The card's chain was clean (0 correctables), the
crash window holds no AER/CPER/MCE/reset/OOM lines, and the router cap held for five days without a router-kernel
fault. Reproduction attempts and the discriminator are in the note.

`tests/test_conv1d_mixed_step.py` (new, 27 checks: 11 pure geometry -- no GPU, no vLLM -- 12 for the bounds
guard below, 4 replayed on one GPU) is that step as a check. It
reproduces the device's dispatch from the shape — `ceil(610/8) = 77` programs x 128 threads = the recorded 9856,
`cdiv(2560,256) = 10`, one non-spec row of 610 tokens — finds every index in range for that shape and for every
other step shape this launcher can emit, and replays the step through stock's kernel on a real card: clean, and
it writes the conv state at exactly the prefill row's line. Two attribution facts came out of reading the
seam: the plugin was **not** in this step (`_prefill_ok` false at 610 > 256, and one-page GDN state is not
applied for Qwen4Exp — `gdn.py:325` logs "stock mamba pages" at boot — so `gdn.py:613` hands it to stock
`_forward_core`), and the kernel's three-level block indirection is **off** for this call site
(`IS_APC_ENABLED` needs `block_idx_last_scheduled_token`, which the Qwen GDN call passes nowhere), leaving the
single 1-D `cache_indices[idx_seq]` = column 0 of the mamba group's block table as the surviving suspect.

## the embedding sidecar: Qwen3-Embedding-0.6B on the EPYC, mmap-only, with its own page on :8091

The RAG path needed vectors and the cards have no room for a second process: the standing launch sits at
**30.3-30.5 of 31.86 GiB a card, ~1.35 GiB spare** (README "VRAM per card", util 0.96), and the smallest
vLLM embedding serve does not fit in a spare that thin. The EPYC takes it: ~11 of 192 cores are busy with
the engine (`notes/native-4xr9700.md`), the rest are free.

- **The shape: llama.cpp + q8_0 GGUF + mmap, and nothing else.** `serve/embed.sh` starts
  `llama-server --embedding --pooling last --metrics` on **:8090** (OpenAI-compatible `/v1/embeddings`; the
  query side carries the Qwen3 instruct, the document side plain text), `taskset -c 16-31 -t 8` off the
  engine's cores, DRY/STOP/FORE like the other launchers, and it fetches the GGUF on first run. The mmap
  rule is the load-bearing one: GGUF pages are page cache -- reclaimable, never swap, never anon -- while
  an extra 4 GiB of anon commit is the recipe of the 2026-11-01 SVM wedge (`notes/load-oom-svm-wedge.md`,
  Committed_AS 122.6 against 93.8 GiB, kswapd blocked on the amdgpu notifier). So: never `--mlock`, never
  `--no-mmap`, and 0.6B here; the 4B q8_0 stays mmap-safe but 6x slower, for a golden set to decide.
- **`setup.py` knows about it**: step `e` checks the build, the GGUF and `:8090/health` and says who needs
  what; `--embedding` is the only path that clones and compiles llama.cpp in `$HOME` (an update reports,
  never builds -- update.sh's contract); `--launch embed.sh` starts it without the GPU launch machinery,
  because its whole contract is /health on 8090.
- **`serve/embed-watch.py` / `.sh`: its own Monitor on :8091**, because webui.py is vLLM-shaped -- its
  parser speaks vLLM's Prometheus and its body is the amdgpu sysfs. Four cards: the serve's health, the
  /metrics deltas (req/s, tokens/s, ms/req as counter deltas; the metric names are matched defensively, a
  renamed one reads as `-`), the **11-01 red-line card** (PSI, MemAvailable, swap, and the sidecar's own
  RSS -- which should read ~0 as long as the GGUF stays in the page cache), and the embed.sh recipe read
  from its own `${VAR:=default}` lines the way `launcher_env()` does.
- Untested on the box and named as such: llama.cpp's real metric names against the `COUNTERS` table, the
  Genoa q8_0 throughput, and whether 0.6B is enough -- that last one is a golden-set question, and BM25 +
  a 0.6B reranker (`--rerank`, same launcher) beat a bigger embedder for it.

**The stock fallback path is bounded now.** `R9K_GDN_DEBUG=1` runs `gdn.py:_fallback_check` before stock's
kernels on the path stock takes (`_prefill_ok` false): every conv-state line index in
`non_spec_state_indices_tensor` / `spec_state_indices_tensor` against `conv_state.size(0)`, and the non-spec
token span against `num_actual_tokens` — the two walks that kernel can make, the first of which is the surviving
suspect. Our own paths already asserted this (`_debug_check`: `idx max >= state blocks`); the path this fault ran
had no check at all. It costs host syncs, so it stays behind the existing `DEBUG` gate (default off: one `if`
per layer) and runs on **layer 0 only** — the block table and the token counts are per-step, so layer 0 sees what
all 48 layers of that step will. Writing it pinned a detail worth having in the code rather than in memory: the
conv kernel skips a slot whose index equals `NULL_BLOCK_ID = 0`, so it cannot tell padding from a real block 0 —
harmless, because the block pool reserves block 0 as its null block (`kv_cache_utils.py:1606`).

## images: default on for both launch paths, and only the last submitted turn's pictures are processed (cap 4, newest wins)

Two things asked for and both now true, with the numbers in `notes/multimodal-input.md`:

- **Supporting images is the default configuration on both paths.** The native launcher has defaulted `MM=1`,
  `MM_IMAGE=4`, `MM_MAX_PIX=4,194,304` since 2026-11-05; the **container path was still text-only** --
  `serve/serve.sh` passed `--language-model-only` unless `LMONLY=` was cleared by hand. It now takes the same
  defaults and the same measured size cap, and `LMONLY` is gone rather than kept as a dead alias.
- **The history-image bug.** A chat client replays the transcript every turn, so turn N arrives with N-1 old
  pictures; stock vLLM re-encodes all of them, and because `--limit-mm-per-prompt` counts images **per prompt**,
  the replay by itself hits the cap. Measured on this box before any patch: a three-turn request carrying three
  pictures answered 200 with **297** prompt tokens (paying for three images to ask about one), and a
  one-turn-five-pictures request answered **400 "At most 4 image(s) may be provided in one prompt"** -- the
  endpoint stops answering a conversation once it holds four pictures, even though exactly one is new.
  `r9700_vllm/compat/mm_last_turn.py` wraps `OpenAIServingChat.render_chat_request` and keeps only the last
  submitted turn's images (that turn's newest `N`, `N` read from the engine's own `limit_per_prompt`, so there is
  no second cap to drift), replacing a picture-only message with one short text line so the transcript still
  renders. After: **297 → 153** prompt tokens (144 = the two replayed images, 72 each) and **400 → 200** at 346
  tokens. The serve logs it the first time: `r9700 mm last-turn: dropped 2 image(s) replayed from history, kept 1`.
- The knob is baked where a knob belongs: `: ${R9K_MM_LAST_TURN:=1}; export` in `serve/native-flashnext.sh` (so
  `tools/recipe-check.py` holds the live engine to it) and forwarded into the container. `R9K_MM_LAST_TURN=0`
  restores stock behavior; the trade is that an earlier screenshot is no longer visible without resending it.
- `bench/mmturns.py` is the probe (the two requests and their prompt-token counts), and
  `tests/test_mm_last_turn.py` tests the pure filter on the host python -- six checks, no GPU, no vLLM.
  `gate.py` lists `mm_last_turn` as tested on `0.32.0` only: the container pin has never run that target, and an
  unlisted pin warns instead of being assumed.

## `setup.sh` keeps its launch choices in a file: answer the questions once, and the next run starts without asking

The bring-up script asked the same four questions every single run (which recipe, the pages or not, container or
native, tmux or not) even though on a given box those answers stopped changing the day the box was built. Beyond the
ceremony that has a real cost: what launches then depends on whatever the calling shell carried, so an
`export MAXLEN=` left over from an experiment three days earlier silently changes what a launch *means* -- the same
failure mode `~/.config/r9700-stack/native.env` exists to stop, and `notes/launch-methodology.md` §12 a section to.
The choices are now stored under `~/.config/r9700-stack/launches/`, beside `native.env` and for the same reason:
they are facts about this box and this operator, not about the repository.

- **One file, no questions.** `./setup.sh` applies the one it finds, prints what it is applying, and starts without
  the "GPUs go busy for ~75 s?" prompt -- the file *is* that prompt answered, once. The configuration is resolved
  before step 1, not at step 8, because a native box and a container box get checked for different things.
- **Several files, ask.** `./setup.sh` lists them with the knobs that distinguish them (`262k serve/native-flashnext.sh
  webui=same native`) and asks which. With no keyboard attached it **refuses** (exit 2) and names `--config NAME`,
  rather than guessing which of two configurations the box should boot into.
- **`--config` re-asks; a differing answer becomes a new file**, and the prompt defaults are the shape already
  resolved, so reconfiguring is changing one answer instead of answering everything again. `--config NAME` applies a
  named file. `--save-config NAME` records what the flags say (the scripted path; `--config`'s questions cannot be
  answered from cron). `--list-configs` prints the store and stops, without walking the box.
- **A flag typed this run beats the file for that run, and does not rewrite it.** That is deliberate: an afternoon of
  hand-typed `--webui off --docker` experiments must not quietly become what the box starts tomorrow. The file's
  environment likewise outranks a stale shell export, and says so out loud (`MAXLEN=32768 came in with this shell;
  the configuration pins MAXLEN=262144 and wins`).
- **What a configuration *is* is six keys** -- recipe, docker, webui, tmux, env, rest -- and the fingerprint ignores
  the name, the note and the timestamps, so annotating or renaming a file cannot fork a configuration. Every launch
  records the configuration it came from in `.r9700-state/launch.json`, and a death notice now re-launches it by name
  (`./setup.sh --config 262k`) instead of printing a half-remembered `WEBUI=... bash serve/...`.
- **First launch of a shape nobody wrote down is saved**, named after what makes it different
  (`native-flashnext-262144`), because the store is meant to be read.
- This box's file: `~/.config/r9700-stack/launches/262k.json` -- `serve/native-flashnext.sh`, `webui=same`, native,
  tmux, `env: {}`. The env is empty on purpose: `serve/native-flashnext.sh` already defaults to the standing recipe
  at TP4 (`NSEQ=32`, `NBT=8192`, `MAXLEN=262144`), so the knobs that differ from that belong in the launcher where
  `tools/recipe-check.py` can hold the running engine to them, exactly as `native.env`'s own header argues.
- `tests/test_setup.py` gained three checks, no more: one file applied without asking (and outranking the shell's
  `MAXLEN`), typed flags beating the file without rewriting it, and several files with no keyboard refusing. The
  suite passes (0 failing) -- and one run that had failed once on "check writes no state" turned out to be the state
  file legitimately recording today's venv change, not a check-only run writing: a bare `--launch none --check`
  diffs nothing.

## a revert to the pre-merge tree was started, abandoned by choice, and the box is back on the merged tree brought up by `setup.sh` -- which had no validation on `--launch`

Asked to roll back to the pre-merge configuration and bring the box up through `setup.sh`, the rollback was done
(`git branch day/post-v043-merge-20261108` + tag `snapshot/post-merge-day-20261108` at `faa0fca` first, then
`git reset --hard backup/pre-v043-merge-20261108` -- `origin/master` never moved), and the question asked back was the
one that mattered: *can the service come up after the merge?* It can, and it had done so many times today --
`serve/native-flashnext.sh` on the merged tree with this box's 0.32 venv came up at 12:37, 12:43 (arm A2, full
protocol), 15:01 and twice at 0.96 this afternoon; the two refusals were the missing `orjson` and the utilization
coin flip, both already fixed in the merged tree, and neither is a property of the merge. Reverting instead would
have dropped those two fixes with everything else, so the rollback was undone (`git reset --hard origin/master`)
and the box was started the supported way.

- **`setup.sh --launch <name>` had no validation.** `--launch native-flashnext` (the form the printed recipe list
  invites, since it shows `serve/native-flashnext.sh`) got as far as printing the command it was about to run and
  then died in `pathlib.read_text` with `FileNotFoundError: .../serve/native-flashnext` -- `pick` becomes a path
  downstream, and the name check exists only in the interactive branch. `setup.py` now resolves the short form to
  `+.sh` when that is a real recipe and fails with the name of a good one otherwise.
- **`git reset --hard` rewrites mtimes, and the kernel-freshness check reads them.** After the reset, `setup.sh
  --check` warned `libr9k.so is older than kernels/r9k_dsv4_glue.hip` even though the `.so` on disk (`md5 e17026dd`)
  is the one built at 11:12 from exactly those sources -- the checkout moved the source mtime to "now". `touch`ed
  both copies after checking the md5, and the check went quiet. Worth remembering before paying a 3-minute hipcc
  rebuild for a checkout artifact.
- **Bringing the box up with `setup.sh` instead of `bench/relaunch.sh`** (`MAXLEN=262144 NBT=8192 LOG=...
  ./setup.sh --no-docker --webui same --launch native-flashnext.sh --yes`): tmux session
  `r9700-native-flashnext`, up in 305 s, context check passes at 262,144 with **KV 917,110 tokens / 3.50x**, load
  74.8 s, `gpu_memory_utilization 0.96`, four ranks x `installed on 48 gates (M <= 4, split 2)` plus the draft's
  `1 gates`, `R9K_ROUTER_MAX_M=4` in the live process env, fp8 KV, health 200, monitor/about served inside the API
  server. It also prints its own pre-flight (a launch still holding the GPUs, and the `RLIMIT_MEMLOCK` ceiling that
  is the reason the offload path needs a container) and the stale-`launch.json` notice naming the log of the launch
  it last started.
- **Cache directories tidied after the pin attempts.** The canonical `~/vllm-native-cache` / `~/vllm-native-triton`
  -- what a `setup.sh` launch uses, because `setup.py` does not set them -- had accumulated the 0.33 artifacts from
  the attempted pin move while the 0.32 artifacts sat in `*-032-bak`. They were swapped back (the 0.33 leftovers kept
  as `*-033left-20261108`), health re-checked at 200 afterwards. vLLM keys its compile caches by version/config, so a
  mixed dir costs space and a cold miss, not correctness -- but it is why that launch took 305 s.

## the 0.33 pin move was made on this box, and rolled back the same afternoon: the reason was the utilization check, and the KV gain evaporated under it

`cp -a ~/venv-r9700 ~/venv-r9700-032-saved` (the 0.32 per-commit index is dead upstream, so the copy is the revert
path; `pip freeze` to `~/logs/pipfreeze-032-20261108.txt`), then `pip install --no-deps --force-reinstall
vllm==0.33.0+rocm72` from the live `rocm72` index at `4ba787ec9`. Import check clean, plugins intact -- and the launch
was refused twice. Full account: [notes/vllm-0.33.md](notes/vllm-0.33.md), "The pin move, attempted and rolled back".

- **`orjson` is a hard dep of 0.33 and `--no-deps` does not pull it.** The first 0.33 launch loaded every weight and
  only then died with `ModuleNotFoundError: No module named 'orjson'` from the API server, after the launcher's window
  had expired. `serve/native-flashnext.sh` now asks the venv before starting anything: version-aware (`vllm >= 0.33`
  and no `orjson` -> `FATAL` with the one-line fix), proven DRY against the saved 0.32 venv, which correctly stays
  quiet because orjson is optional at 0.32.
- **The standing recipe's `--gpu-memory-utilization` goes 0.97 -> 0.96, and it is not a version effect.** vLLM
  compares `free at startup` against util x total, and its own contexts are already up when it checks: the reading
  today was 30.87 / 30.89 / 30.94 / 30.98 / 31.00 / 31.03 / 31.06 / 31.09 / 31.13 / 31.18 / 31.19 / 31.22 GiB on
  cards of 31.86 -- a 0.35 GiB spread that **contains** 0.97 x 31.86 = 30.90. Two launches were refused ten MiB at a
  time; eight others started at the same 0.97; the low readings include a 0.32 launch, and all of them followed a
  `procs=0`, host-memory-clean gate with idle VRAM at 0.06 GiB a card. 0.96 = 30.59 GiB sits under the worst reading
  seen, at a cost of 4-5 % of the KV pool at this recipe (0.97 -> 940-963k tokens, 0.96 -> 892-915k).
- **`bench/gate.sh` now reads VRAM too** (`VRAMhi=` on every line, PASS requires every card under 512 MiB) --
  and its comment records that this is a floor, not a guarantee, because the startup check above happens after
  vLLM's own contexts exist. `bench/relaunch.sh`'s load window goes 400 s -> 1200 s: a first launch on a cold
  `VLLM_CACHE_ROOT`/`TRITON_CACHE_DIR` spends minutes compiling, and the old window turned a working launch into a
  "did not finish" false alarm.
- **The KV gain in the entry below is not established.** At matched settings the pool reads: 0.32 @0.97
  963,486 / 940,726 / 940,726, 0.33 @0.97 990,130 / 974,659 / 974,659; 0.32 @0.96 914,748 / 891,919, 0.33 @0.96
  888,770. Within-row spread is the size of the between-row difference and the sign flips with utilization, so
  **the capacity case for the pin is inside launch-to-launch noise** -- which matters because capacity was the only
  case: speed and quality were ties. Settling it needs three launches per side at matched utilization.
- **State: rolled back, serving 0.32 at 0.96** -- `~/venv-r9700` restored to `0.32.0+rocm723`, KV 891,919 / 3.40x,
  cap 4 install lines proved, fp8 KV, health 200 (`relaunch-262k-032final.log`). Kept beside it:
  `~/venv-r9700-033-saved` (the production-shaped 0.33 with orjson), `~/venv-r9700-033`, the `+rocm100`
  `~/venv-r9700-033r`, and the 0.32 AOT caches at `~/vllm-native-cache-032-bak` / `~/vllm-native-triton-032-bak`
  (currently passed by hand through `VLLM_CACHE_ROOT`/`TRITON_CACHE_DIR` -- that belongs in the recipe file, not in
  someone's memory).

## the native 0.32-vs-0.33 comparison came back: a tie at speed, a capacity gain that did not survive a second launch, and two things the arms caught on the way

Arms ran as `bench/pin033.sh STEPS=full` (gate, launch, probe32 x3/x2/x3, `itl 1 2 4`, the 60k/120k/180k ladder,
`quality 100 8`, `sanity_stress` 33/48/64 then long-prefill-first, 1500 s soak at 16 clients with VRAM sampled every
15 s), **A2** on `~/venv-r9700` (0.32.0) and **B** on `~/venv-r9700-033` (0.33.0+rocm72), 12:43-14:16, with
`PREFIX_CACHE=0`, `R9K_ARN_CALIBRATE=0`, the same client python, and now `R9K_ROUTER_MAX_M=4` on both sides. Full
paired tables: [notes/vllm-0.33.md](notes/vllm-0.33.md).

- **Speed: a tie.** probe32 @32x300 1,544 mean (A2) vs 1,527 (B), @32x1200 1,774 vs 1,789, @16x300 1,091 vs 1,094;
  ITL 13.0/15.1/18.4 vs 12.8/15.0/18.5 ms; prefill 8,570/7,919/7,344 vs 8,612/7,940/7,371 tok/s. Every protocol is
  inside the launch spread, including the ~100 tok/s dip in each arm's *first* 32x300 sample.
- **Quality: identical to the question.** GSM8K 100 @ conc 8: 97.0 % (97/100) on both, and needles 3/3 at 3.8k/15k/30k
  on both. Strict sanity at NSEQ+1/1.5x/2x and long-prefill-first: 0 bad of 1,980 / 2,880 / 3,840 and 0 of 330 on
  both. Soak: 0 errors, 0 context-length rejections, VRAM flat (30.37 -> 30.39 and 30.55 -> 30.57 GiB a card).
- **What appears to move is capacity -- and that reading did not survive** (see the entry above this one): on this
  pair the same pool memory buys 963,486 -> 990,130 tokens and the 262,144-token ceiling goes 3.68x -> 3.78x, but the
  pool moves ~2.5 % between launches at *fixed* settings, and at matched utilization the two versions come out within
  noise of each other. The soak leans toward 0.33 (846 vs 711 requests admitted, 143.9 vs 120.9 output tok/s, median
  latency 28.7 vs 33.9 s) but the soak's prompt mix is random per arm, so that row is directional too.
- **The version gate now points the other way.** The 0.32 arm logs **12** "untested on vLLM" lines (`mtp_allowlist`,
  `glm5next_rdna4` -- their TESTED lists moved to `0.33.0` with the upstream pin); the 0.33 arm logs **0**. Checking
  why a clean log is not proof, `qsa_kvfp8` *did* install on 0.33 (`QSA main KV cache as fp8_e4m3` on both arms), but
  it never warned on **any** version because **the patch never called `gate.check()` at all** -- that call is added,
  and its TESTED list now carries `0.32.0` and `0.33.0` on the strength of arm B. `moe_h2d_batch` stays at `0.32.0`:
  it is not in this recipe at all, and with the knob on it installs on 0.33 and the gate now says so.
- **The C4 expert-placement batcher costs 2x at serving, not +7 s at load.** With `R9K_MOE_BATCH_H2D=1` on either
  version (arms Ah2d/Bh2d) `probe32` halves -- @32x300 750-795 against 1,461-1,606, @16x300 553 against 1,050-1,115,
  ITL at 1 in flight 16.1 against 13.0 ms -- with spread under 2 %, while the coalescing stays exactly as broken as
  the load note recorded (98,496 slices staged into 98,496 copies). The recorded reason for the default (a load
  penalty) understated it by an order of magnitude; mechanism left open (pinned buffer per rank, or the destination
  pages of 98,496 single-slice copies mapped worse for the MoE GEMMs).
- **Arm C (0.33.0 +rocm100) is unmeasured, not slow** -- the box spoiled it, and the control proves it. Its probes
  collapsed at 32 streams (138/1,038/1,165, then 722/625, then 583/499 across warm repeats) while 16 in flight was
  *exactly* arm B's number (1,058-1,103). `pcieport 0000:04:00.0 ... [6] BadTLP` at 14:39:10, 14:48:13, 14:57:52 --
  every ~9.3 min -- with `TOTAL_ERR_COR` 369 on that port against 0-1 on the other seven, links still Gen5 x16 with no
  retrain and no MCE. Relaunching the *known-good* 0.33 +rocm72 venv inside the same window (arm Bw) reproduces it
  precisely: @32x300 1,209/1,559/878, @16x300 normal, ITL p90 30.3 ms at conc 2. Rules taken from it: `probe32`
  numbers compare only when the BadTLP *cadence* matches (30 events today, three of them inside arm B's window, so
  A2-vs-B still stands and everything after 14:39 does not), and the signature of link jitter rather than a slower
  kernel is 16 normal / 32 collapsing with p90 far above median.
- **Arm tooling fixes from the same run**: `bench/pin033.sh` records the router cap per arm (all four `installed on 48
  gates (M <= 4, split 2)` lines plus `/proc/<pid>/environ`), and its soak cleanup used a bare `wait`, which also
  waits for the `setsid`'d server job -- arm A2 hung there for 20 min with the soak already over, so it now waits on
  the sampler's pid.

## the device names a kernel: `r9k_router_gemm_kernel<8, 2, true>` dies 20 s into GSM8K at conc 8, and `R9K_ROUTER_MAX_M=0` is the measured mitigation

Two launches of the standing 262k recipe died inside `bench/quality.py 100 8` (11:34:59 and 11:49:25), both on
Worker_TP0, both with the same dispatch (`grid=[32768,1,1] workgroup=[256,1,1]`), and `rocdevice.cpp` printing
`kernel: void (anonymous namespace)::r9k_router_gemm_kernel<8, 2, true>` with a page-aligned faulting address
(0x7d94e403f000). 256 threads is this kernel's `NT`; 32768 workitems / 256 = 128 blocks = `E / (WAVES/SPLIT)` ->
**E=512, K=2560, SPLIT=2, MT=8**, the Flash-Next MoE gate through `kernels/r9k_router.hip` (`d1a5a9a`, 2026-09-28).
Full account: [notes/bug-router-gemm-oob.md](notes/bug-router-gemm-oob.md).

- **The trigger shape explains what the runs showed.** `MT=8` means the launch had `M <= 8`. The target pass runs
  `requests x (1+MTP)` rows, so conc 32 is 96 rows and conc 8 is 24 -- both above `R9K_ROUTER_MAX_M=8`, both on the
  `torch.mm` fallback. The pass that runs one row **per request** is the drafter, so at conc 8 the draft step is
  exactly M=8, inside our kernel. That is why `probe32` (32 and 16 in flight) and the 60k/120k/180k ladder ran clean
  in both crashed arms while the death landed inside GSM8K, 20 s in, at `Running: 8 reqs`.
- **Mitigation measured, not assumed.** `R9K_ROUTER_MAX_M=0` (arm A1: PC=0, `R9K_ARN_CALIBRATE=0`, v0.4.3 tree,
  rebuilt `libr9k.so`): probe32 1,561.5 / 1,556.5 / 1,571.0 @32x300, 1,786.3 / 1,792.4 @32x1200, 1,089.2 / 1,104.5 /
  1,090.5 @16x300 -- inside the A0 spread, 2 % *better* at 32x300 -- for **+0.3 ms of single-stream ITL** (12.9 ->
  13.2 ms). Then the whole protocol passes: **GSM8K 97/100** (33,834 prompt tokens in 42 s), needles 3/3, strict
  sanity **0 bad of 1,980 / 2,880 / 3,840** plus **0 of 330** with long prefills first. A0 (kernel on) never got
  there.
- **What the kernel body rules out**: every index is in range as a function of its own arguments (`live`,
  `lane < M`, `mr = m < M ? m : M-1`, `c < (K/SPLIT)/8`, and `_fits` requiring `K % (8*split) == 0` with strides
  `% 8 == 0`). A page-aligned fault with in-range indices says the arguments no longer describe live memory. Leading
  hypothesis: the gate pointer is baked into a captured HIP graph (the op is registered with a fake impl so it
  survives `torch.compile`) and the buffer behind it was freed or replaced -- a failure mode this repo already
  documents for a sibling path (`hc.py: down_silu`, "the bf16 weight may be freed"). The note lists four experiments
  that would settle it, cheapest first: `EAGER=1` with the router on against the same GSM8K phase.
- **This is the second pair, not the first.** [notes/launch-methodology.md](notes/launch-methodology.md) section 12
  records two `hipErrorIllegalAddress` deaths on **2026-11-04** with the same signature, naming the same
  `r9k_router_gemm_kernel<8, 2, true>`, on a decode step of **6 rows** (2 streams x 3) at up to 203,257 computed
  tokens. The experiment then was this same cap at 4: **9 h 37 m of live traffic, zero illegal-access lines, zero
  EngineDeadError**, reverted afterwards on purpose, with the rule written down: *if the fault comes back in
  `r9k_router_gemm_kernel<8, 2, true>`, the discriminator did not discriminate, and the next move is serialization,
  not another cap.* Today's pair is that come-back. Deep context is not the common factor -- what the two pairs
  share is `M` in 5..8 (6 target rows at conc 2 then, 8 draft rows at conc 8 now); today's crash is at short context.
- **Baked into the recipe** (the user's call, "固化"): `serve/native-flashnext.sh` now sets `: ${R9K_ROUTER_MAX_M:=4}`
  and exports it, which puts the cap in the launcher's env snapshot and therefore in the recipe file that
  `tools/recipe-check.py` compares by value -- so a live serve at the cap and this tree agree, and an operator shell
  at `R9K_ROUTER_MAX_M=8` reads as a test config instead of silently changing which kernel runs. The library default
  in `r9700_vllm/router.py` moved 8 -> 4 as well, so the container path inherits the choice rather than only the
  native launcher. Cap 4 rather than 0 because 4 has 9 h 37 m of clean traffic behind it, keeps our kernel on the
  1-2 stream steps where its ~0.3 ms lives, and excludes the faulting `MT=8` instantiation just as completely.

- **Verified on the launch that carries it** (`bench/relaunch.sh 262k-cap4`, 12:37): four ranks x
  `r9k router GEMM installed on 48 gates (M <= 4, split 2)` plus four x `installed on 1 gates` (the draft model),
  `/proc/<pid>/environ` has `R9K_ROUTER_MAX_M=4`, and `ENVRECIPE=1` from the launcher answers 4 -- the cap is in the
  recipe, not in an operator's shell. Then `bench/quality.py 100 8`, the phase that killed both cap-8 arms: **97.0 %
  (97/100)**, 33,209 prompt tokens in 40 s, needles 3/3, engine still up, 0 fault lines in the log. Its cost measured
  three ways at `bench/itl.py 1 2 4`: **13.0 / 15.1 / 18.4 ms** at cap 4 vs 12.9 / 14.7 / 18.5 at cap 8 and 13.2 /
  15.0 / 18.5 at cap 0 -- cap 4 recovers the conc-1 step (3 rows stay on ours) and matches cap 0 from conc 2 up, as
  the row arithmetic predicts (2 streams x 3 = 6 > 4).
- **The cap-0 arm's soak completed after all** (the runner itself died on a corrupted line because I rewrote
  `bench/pin033.sh` while it was executing -- bash reads a script by offset, so editing a running runner reads
  garbage from the middle of a rewritten line; the arm's data is intact): 16 clients, 1504 s, **753 ok, 0 errors, 0
  context-length rejections**, prompts 273..33,689 tokens (median 16,406), 8,231 prompt tok/s, 128.2 output tok/s,
  median latency 31.8 s.

- **Ruled out for both crashes**: no reboot (uptime 3 d 8 h), no OOM-killer, no MCA/MCACOD today (the sick-L2
  workaround intact), no platform reset, no AER storm at the crash minutes. The `amdgpu_amdkfd_restore_userptr_worker
  hogging CPU` line at 11:35:03 is the SVM/mm-notifier family's signature and is where the first pass of this hunt
  went looking; the device report ends that detour.
- **Tooling that came out of it** (`bench/pin033.sh`, one arm per command): `alive()` between phases, because the
  first arm went on writing sanity/soak rows against a refused connection after the engine died; `PC=` pinned, since
  the recorded bands are `PREFIX_CACHE=0` while the launcher's default is now 1 and the first arm inherited that; and
  the soak VRAM sampler touched its own loop-condition file *after* starting the sampler, so arm A1's series came
  back empty -- fixed.
- **Effect on the 0.32-vs-0.33 comparison**: paused. Arm A0 (0.32, `PC=0`) is a clean baseline up to the quality gate
  (load 85.6 s, KV 978,957 tokens / 3.73x, probe32 and the ladder within 1-4 % of the 2026-11-02 bands, ITL 12.9 /
  14.7 / 18.5 ms); arm A1 is the first full protocol pass since the merge. The 0.33 arms stay unmeasured until the
  router question closes, and both sides must carry the same `R9K_ROUTER_MAX_M`.

## the standing launch died with the terminal that held it, and `bench/relaunch.sh` now takes `MAXLEN`

Found while pushing the v0.4.3 merge: the `vllm serve` process was there at 10:44 and gone by 11:02, with **four
orphaned `VLLM::Worker_TP*`** left behind (started 2026-11-06 07:56, ppid 1, 23.8 GiB VRAM a card, 55.8 GiB of RSS,
cards idling at 17-19 W and 3%). Nothing was being served -- no listener on 8080, `/health` refused -- and the last
request in the journal is 2026-11-06 07:44.

- **What it was not:** no reboot (uptime 3 d 8 h), no OOM-killer and no machine check in the journal for that window
  (the offline-core workaround for the sick L2 is intact: cpu17/113 still offline, `r9700-offline-core.service`
  enabled; today's 247 kernel "Hardware Error" lines are all PCIe BadTLP-class CPER noise).
- **What it looks like:** the launch lives in a tmux session (`setup.py` step 8 still names it:
  `tmux attach -t r9700-native-flashnext`), `tmux ls` now reports **no server**, and `last` records two tmux
  pseudo-sessions opened and closed at **10:56:09 and 10:58:28** -- inside the window between "alive" and "gone". The
  API server goes with its terminal; the ranks do not (documented since 2026-11-01: SIGTERM does not stop them, which
  is why the launcher refuses to come up over leftovers). No log survived it: that launch was writing to a terminal,
  not a file, so nothing in `~/logs` was touched in four hours.
- **The artifact was rebuilt before anything came back up**, because the merge made the tree newer than its own
  kernel: `libr9k.so` was dated 2026-11-05 while `kernels/r9k_dsv4_glue.hip` had changed under it. Built with
  `OUT=` into `/tmp` so the in-tree `.so` was never half-written (`mv` swap, old kept as
  `kernels/libr9k.so.pre-merge-20261108` and `r9700_vllm/kernels/libr9k.so.pre-merge-20261108`, matching the
  existing `.pre-v041`/`.pre-f8` habit): 166 s, `built -rwxrwxr-x … 15115064`, export gate green on all **126**
  names, and the two artifacts differ by md5 from the 11-05 ones (`e17026dd` vs `0cec7454`). Not tracked by git,
  so no commit to go with it.
- **Back up through the sanctioned path:** `MAXLEN=262144 NBT=8192 WEBUI=same bash bench/relaunch.sh 262k`. The gate
  passed on the first try (procs 0, MemAvailable 86.7 GiB, SwapFree 8.0 GiB), load 116.9 s, `/health` 200, and the
  launch is now a `setsid` session leader of its own (pid 83888, ppid 1, no tty) -- so it no longer depends on a
  terminal or a tmux staying up, and its log is `~/logs/relaunch-262k.log`.
- `bench/relaunch.sh` hardcoded `MAXLEN=32768`, which would have brought this box back at **1/8 of its context**
  while still answering `/health` -- the exact trap `setup.py`'s context-vs-checkpoint check exists for. It now
  takes `MAXLEN=` (default unchanged at 32768, so its own 32k fingerprints stay comparable), and its header names
  this box's standing recipe.
- **Pool number, and which regime it belongs to:** the relaunch reads **945,450 KV tokens / 3.61× at 262,144**,
  not the 540,202 / 2.06× the tables in [notes/context-262k.md](notes/context-262k.md) carry. Checked rather than
  absorbed: 540,202 is the **bf16** main-KV figure ([kv-fp8-qsa.md](kv-fp8-qsa.md) pairs it with 1,009,899 / 3.85×
  under fp8 e4m3), and this launch is fp8 with MM on, sitting with the 935,216 / 943,875 of the two MM test logs and
  the 989,534 of an MM-off one. The note now says so next to its own table.

## upstream v0.4.3 merged: the pin moves to the vLLM 0.33.0 ROCm 10 release image, and this box owes its paired 0.33 gate

`git fetch upstream && git merge upstream/master`: **17 upstream commits** since v0.4.2, four conflicts, and this is
the first merge where the fork and upstream reached the same conclusion independently -- this fork's
`fix/build-sh-single-nm-pass` branch is now **superseded** by upstream's `8f8af94`, the same `nm | grep -q`
SIGPIPE-under-`pipefail` flake found from the other end.

- **What upstream brings.** `comm/calibrate.py`: the TP4 one-shot / two-shot / RCCL cutoffs are **graph-timed at
  launch** on every rank (the fixed ones are PLX-switch numbers and lose 2-9x on a root-port box, `notes/root-ports.md`);
  `ar4` now only takes messages above `ar4_min` so a calibrated, smaller exact range never sends decode-sized messages
  to the compressed path; the image `BASE` is `vllm/vllm-openai-rocm:v0.33.0-rocm100` (vLLM 0.33.0, same torch 2.13 /
  triton 3.8 / aiter 0.1.26 / SDK build / HIP / RCCL as the nightly it replaces); the GLM 32k recipe gains `KVMEM=2.65`
  (0.33's profile run would otherwise cost it 203k -> 155k KV tokens); `serve/ds41-exl3.sh` waits for readiness while
  the container lives; the dsv4 glue rotation rounds once, bit-equal to exllamav3. Tag `v0.4.3`.
- **The decision that splits.** Upstream's `notes/vllm-0.33.md` gates all four configurations on VM100 and moves the
  pin; this fork's `notes/vllm-0.33.md` of 2026-11-02 gated 0.33 on the native box, found it **level**, and did not
  move. Both notes are kept whole, under one file, with the two halves labelled and the 2026-11-02 "not adopted" marked
  superseded: it was a judgement about this box's second serving line, not about the platform, and upstream's half
  answers the two things this box could not produce (BetterBench, and the eight-card DeepSeek validation).
- **The comparison is owed, not run.** The box was serving when the merge landed, so the native 0.32-vs-0.33 pair has
  not been taken again: gate order, the three arms (production venv, `~/venv-r9700-033`, and a new `+rocm100`-flavour
  venv -- the build SDK that matches what this box loads, both wheels verified live at `4ba787ec9`), and the reason to
  run the first launch of each arm with `R9K_ARN_CALIBRATE=0` are in "On this box: the comparison to run" at the end of
  [notes/vllm-0.33.md](notes/vllm-0.33.md). Until it passes, `qsa_kvfp8` and `moe_h2d_batch` stay at 0.32/`e4a5b5537`
  in `compat/gate.py`, so a 0.33 launch here **warns on purpose** -- that warning is the marker, not something to
  silence by editing the list.
- **One artifact is now older than the source it sits in.** The merge changes `kernels/r9k_dsv4_glue.hip` while
  `libr9k.so` in the tree is dated 2026-11-05, so `tests/test_dsv4_glue.py` (upstream tightened it to bit-equality at
  every M against exllamav3's rotation) fails until the kernels are rebuilt, and the next launch would load the old
  kernel. Rebuilding is a 4-12 minute hipcc compile, so it is queued with the 0.33 comparison rather than run against
  a serving box; step 0 of that list, command included.
- **Conflicts, and how each went.** `kernels/build.sh`: upstream's mechanics (`SYMS=$(nm -D | awk …)` + `grep -qx`),
  this fork's symbol list -- 126 names, the extra one being `r9k_qsa_attn_f8`; `bash -n` clean. `README.md`: upstream's
  v0.4.3 release line, this fork's fp8-e4m3 KV sentence kept under it. `notes/vllm-0.33.md`: add/add, composed as
  above. `r9700_vllm/compat/gate.py`: upstream's `0.33.0` on `glm5next_rdna4`, this fork's two extra patches kept.
  `CHANGELOG.md` auto-merged; `0.4.3` sits below the fork's own log.

## one test had promoted a hand-started sidecar to a service: `:8099` stops being required

`tests/test_webui.py` asserted `0.0.0.0:8099` in `ss -ltn`. That socket was a standalone Monitor someone had
started by hand in an earlier session, so the suite decided how the box launches and failed when the process was
stopped. This box's standing Monitor is the plugin **inside** the serve (`WEBUI=same`, the engine's own port);
`serve/webui.sh` is opt-in.

- The live-box check now proves the two things that do not depend on a remembered hand start: the **engine's**
  port is bound the way the machine-local file says (`0.0.0.0:8080` from `HOST=0.0.0.0`), and any
  `serve/webui.py --port N` that is running is bound the same way. Running none is the configuration.
- Unchanged above it: the two `DRY=1` previews, which check what `webui.sh` would start with the file honoured and
  with it absent (repo default: loopback).

[notes/webui.md](notes/webui.md) — "The sidecar on `:8099` was not a service, and one test had made it one".

## the PCIe panel becomes one word on the card: Gen5, and the alarm goes with the panel

Measured on this box through ordinary weight loads: **11.3–45.7 correctable AER counters a minute**, with every
port on every chain holding its full 32.0 GT/s ×16. The Monitor's PCIe panel coloured a chain whenever those
counters moved, so the colour was on during healthy work — and the state actually worth colouring, a link that
negotiated below what the ports above the card are rated for, looked identical to it. A rate threshold was the
first attempt at this (2026-11-03) and it did not hold: it still fires on weather.

- **The panel is gone** (`serve/web/monitor.html`, `monitor.js`): no chain rows, no box-wide AER spark, no note
  line. `pcieDetailLines`/`paintPcieDetail` stay — the full account is a pinned, copyable block under the Cards.
- **Each card prints its generation**: `Gen5 ×16`; `pci_gen()` maps 2.5→Gen1 … 32.0→Gen5, derives unnamed rates by
  doubling, and treats 0 as "no reading" rather than Gen1. `link_facts()` builds the per-card facts and the poll
  attaches them as `g.link`, joined by **chain** rather than bus id (the firmware names the slot at the card's
  switch upstream port, not at the endpoint).
- **Errors are printed only under `short`** — negotiated below the rating, in speed or in width (an x8 link on an
  x16 slot was the case a GT/s reading hid entirely). A short link names the rating it fell short of, colours
  muted when parked (D3hot between launches) and red only while the card works, and its badge becomes a button
  that opens the account. `slot_map` gained `gen`/`max_gen`/`short`/`parked` so the chassis line agrees.
- **The evidence trail is untouched**: the counters are still read every poll and still ride `/api/status`
  (`pcie`, `pcie_history`, `pcie_events`), the journal, `tools/journal-pcie.py` and `tools/aer-watch.py`. The page
  that used to print them quietly stopped printing the ones nobody acts on.
- **Tests**: the PCIe grid arithmetic (seven tracks sized from live strings) went with the panel; in its place,
  `pci_gen`'s mapping, `link_facts` on the parked / x8 / Gen1 fixtures, and a render-harness check that a card at
  its rating renders a word and **no button**, and never a `corr` count.

[notes/webui.md](notes/webui.md) — "The PCIe panel becomes one word on the card (2026-11-05)".

## the Monitor binds the loopback it advertises, and the key is compared in constant time

Audit of the commits since v0.4.1 (2026-11-04), findings implemented:

- **`--bind` / `R9K_WEB_BIND` / `WEBUI_BIND` (serve/webui.py, serve/webui.sh)**: the sidecar listened on
  every interface (`ThreadingHTTPServer(("", port))`) while every URL it prints says 127.0.0.1. The default
  is now the loopback the pages promise; `--bind 0.0.0.0` stays for the operator who means to answer on the
  network, because `/api/*` carries the engine's config, the request records and the kernel-log summary.
- **`hmac.compare_digest`** in both guards -- the sidecar's `want_key` and the in-serve plugin's `gated`:
  a plain `==` returns at the first differing byte, which across attempts is a per-byte oracle on the key.
- **common.js escapes what it interpolates** into the card head (slot, driver name, bus, the unread and
  rocm-smi lists), the way monitor.js and the file's own stated rule already required.
- **qsa `kv_descale` caches weakly** (`WeakKeyDictionary` keyed on the layer, not on `id(layer)`): a
  recycled id could have read the previous layer's descale, and the dict never let a freed layer go.
- **Tests**: the live sidecar's socket address, both guards' comparison, and the escaped card head are
  pinned in tests/test_webui.py.

## the prefill rate counts tokens the engine actually read (a rule borrowed from Strata)

- **Numerator: `prompt_tokens_total - prefix_cache_hits_total`**, everywhere the prefill speed is computed -- span
  (`prefill_tok_s`), poll (`prompt_read_tok_s`), the engine-state line (`N prompt tok/s read`), and the per-span counts
  (`prompt_read_tokens`). vLLM credits cached prefix tokens to `prompt_tokens_total`, so with the prefix cache on a rate
  over credited tokens overstates read throughput by the hit rate. `PREFIX_CACHE=0` on this recipe, so live numbers did
  not move today; `prefill_tok_s_credited` keeps the two visible side by side for the day that changes.
- **The card says when the cache is serving**: the prefill note line gains `· N% cache` when hits are non-zero
  (22 characters, inside the 24-character tightest slot), and the engine-state line gains `N% served from cache`.
  Printed nothing when the cache is off, because a permanent `0% cache` spends a budgeted character to say nothing.
- **No invented zeros**, the way Strata's cards put it: a span with no decode seconds shows a dash, and the poll lines
  already say `poll · no decode step` / `poll · nothing credited`.
- **Why Strata is worth reading** (full note in notes/webui.md): its primitives are per-request seconds from the engine's
  DONE line, its idle card shows the token-weighted run average instead of the last request, its live rate is a 2 s
  sliding window summed across parallel slots, it falls back to the run average *while prefilling* rather than showing a
  diluted live number, and its prefill numerator is `prompt_tokens - reused`. A test pins the weighting argument: "a
  plain mean of the two ... would let the short one count as much as the long one".
- **Tests**: the ring fixture now carries a 10% cache hit rate (read 6,300/s against 7,000 credited) and the checks pin
  `prefill_tok_s` to the read figure, `prefill_tok_s_credited` to the credited one, and the poll-level subtraction.

## the decode rate's denominator stops counting prompt chewing

Follow-up to the counts change: the summed decode card still read 15-20 tok/s, and the question was what its time basis
was -- and whether seconds spent chewing prefill belong in it. They don't.

- **Headline is now generated tokens per second of DECODE time**: the divisor is `inter_token_latency_seconds_sum`,
  measured against `request_decode_time_seconds_sum` on this launch (430,954 observations / 24,236.14 s against 1,812 /
  24,216.27 s -- 0.08% apart). The step family wins because it grows every decode step; the request family only moves
  at request end, so a span of pure decode can have no denominator at all. Neither family -> `None`, not a rate of 0.
- **The summed-over-wall figure stays on the same card** (`wall 24.4`) with the share of the span that was decode time
  (`14.7% dec`): the ratio of the two rates IS that share (24.4/166 = 0.147), so the pair reads as a ratio, not a
  contradiction. `poll 190 · 6.9 req/m`, or `poll · no decode step`.
- **Field names carry their denominator**: `decode_tok_s`, `decode_time_s`, `decode_time_req_s` (the request-family
  version, kept for reconciliation), `decode_time_pct`; `generation_tok_s` stays the wall figure. The
  `Decode · summed, wall` waveform stays on the wall basis -- a decode-time waveform has no denominator in an
  all-prefill window and a line of gaps would read as an idle box.
- **What the bases answer**: decode when it decodes = 166 tok/s now, 68.8 over a 661 s window, 41.8 across the launch,
  158 tok/s median per request in that window. Per wall second = 24.4 now, 23.7 across the launch. The gap is traffic
  mix: that window was 4,234,830 prompt tokens against 13,139 generated, 83% prefill seconds, 29% decode-phase seconds.
- **Tests**: the ring fixture is now self-consistent (20 steps/s at 30 ms with 40 tok/s = 2 tokens a step), step-family
  preference and request-family fallback are both pinned, flat counters give None, and the harness requires the `wall N`
  figure and the share suffix to be present.

## the Monitor's decode row shows counts, not per-stream averages

Asked why the Monitor's aggregate decode reads below one stream, and the page was part of the problem: the biggest
number in the decode row was `aggregate / running`, whose divisor counts requests stuck in chunked prefill as
running, and whose position next to "all streams" made a denominator question look like the engine slowing down.

- **Headline row now sums, never averages per stream**: `Decode · total this launch` prints
  `generation_tokens_total` (1.00M tok) against `prompt_tokens_total` over the same span (129.6M in), with the counts
  credited inside each span underneath (`100s +2,374`) and `poll +N tok` / `poll · none credited`.
- **The waveform beside it plots tokens per iteration record** (2.6-2.8 live), the quantity the step census is about,
  instead of a per-stream rate.
- **Why the summed number is lower than one stream, in the card's own title**: 47.6% of wall seconds hold no request
  (x0.476), records are 5.4x slower when prefill shares them (x0.191), 1.62 streams decode per record (x1.615) --
  0.147 of a lone stream's 162 tok/s = 23.8.
- **New payload fields**: `since.generation_tokens_total|prompt_tokens_total|iterations`, per-span
  `generation_tokens|prompt_tokens|records|gen_per_step|drafts_per_step`, and `gen_per_step` on both ring kinds.
  `stream_tok_s` stays in the payload for the request rows; it just no longer gets a headline.
- **A record is not a step** (one record per chunked prefill, however many chunks): the waveforms say "per record",
  and notes/context-262k.md carries the ~5% error bar this puts on the record count.
- **Slot budget honoured**: three counts (29 characters) do not fit the 24-character tightest slot, so two spans show
  and the title carries three -- a cut, not a wrap.

## why real traffic decodes slower at three streams than the bench does at thirty-two, measured a step at a time

- **A step census from the engine's own counter** (`vllm:iteration_tokens_total` is one record per step, and its sum
  is exactly the tokens handled): 229,625 steps summing to 110,983,408 tokens = `prompt_tokens_total` +
  `generation_tokens_total` to the last token. So **99.2% of the tokens this box processed were prompt tokens** — one
  generated token costing 123 prompt tokens.
- **Two unit prices that close the books**: prompt work is 13,439 chunks of 8,192 (**5.9% of steps**), and
  reconciling them with the journal's interval unions (4.97 h with something in flight out of 10.62 h) gives
  **~1.0 s for a step carrying a chunk and 20.6 ms for one that does not** — 13,439 s + 4,453 s = 17,892 s = the
  union exactly, so **75% of busy seconds are prefill steps**, and one chunk is worth **49 decode steps**. The same
  pair predicts two numbers it was not fitted to: a lone stream's 162 tok/s (2.53 tokens per 15.6 ms) and the bench
  wave's 57.6 at 32 rows (2.55 per **34 ms**).
- **The gap is injection, not fan-out**: the bench wave pays 4.7 chunk steps once as a ramp, then 471 all-advance
  steps per stream, while real traffic injects 6–7 chunk steps per arrival into requests that only have ~127 steps
  of their own. The measured bands fall out of the arithmetic — 41.0 tok/s at three-to-four is 2.53 tokens per 62 ms,
  which is ~4% one-second steps; 23.9 at five-to-six is ~9%. Going 1 → 32 *decode* rows only costs 15.6 → 34 ms
  (2.2x), against 4-7x from prefill injection.
- **Ruled out with counters**: preemption (`num_preemptions_total` 0, 1,600 rows at `preemptions: 0`), the KV pool
  (15-30% means, capacity/deferred waits 0), fp8 (1,792 against 1,823 aggregate; 1.55 against 1.60 accepted per
  draft), acceptance length (2.53 against 2.55), context depth (162 at 20-80k against 186.7 at 32k, ~13%).
- **A trap worth recording**: fitting these prices from 5-second buckets fails, because `prompt_tokens_total` credits
  at request END — the fit produced f = 0 buckets at 165 ms a step. The same quantity is 36% over a 150 s window and
  5.9% over the launch; only launch-level counters plus interval unions reconcile.

## the README now carries the speed this box runs at, not only the speed it is benched at

- **Ten hours of real traffic on the fp8 launch** (1,568 completed requests, 29% of the wall clock busy, prompts p50
  52,083 / p95 163,513 / max 198,073) in a rewritten *real work* subsection: own decode by max concurrency during
  its own decode window — **162 tok/s alone (n=585), 114.5 at two, 41.0 at three-four, 23.9 at five-six, 115.4 the
  median of all 1,525** — per-second concurrency histogram (47.5% of busy seconds alone, p90 4, max 8), aggregates
  under all four denominators (23.7 span / 80.8 busy / 42.1 token-weighted / 115.4 median), prefill by prompt size
  (8,158 / **8,937** / 7,970 / **7,542** tok/s medians) and TTFT (p50 **6.50 s**, p95 **24.52 s**, max 56.1 s; the
  198,073-token prompt served here answered its first token at 27.0 s).
- **Cross-checked against the engine's own counters**, because a journal nobody reconciles is a story: 106,686,448
  `prompt_tokens_total` against 106,214,313 journaled, 877,747 `generation_tokens_total` against 874,128 — under
  0.5% apart — and `prompt_tokens / request_prefill_time_seconds_sum` = **7,949 tok/s while prefilling**, within 1%
  of the journal's buckets. Drafter over the launch: 376,433 drafts of 2, 501,271 accepted — **1.33 per draft,
  2.33 tokens a step, 66.6%**.
- **The Monitor's 1 min / 15 min / 1 h spans, printed with their artefact visible**: the 1 min prefill reading of
  4,214 tok/s is kept and labelled as what it is (`prompt_tokens_total` credits when a request ends), rather than
  dropped because it looks wrong next to 7,713.
- The first table a reader sees changes with it: `158 alone / 61 as it finishes` (the bf16 launch) becomes
  **`162 alone / 115 as it finishes`** (the launch that runs today). The old window stays, labelled as a different
  window rather than a comparison — the two differ in traffic mix (p50 52,083 against 74,381, p90 concurrency 4
  against 6), and the mix is the dominant term. The controlled fp8 numbers remain the paired arms.
- `docs/summary-page.py` gained the fourth fact row (**115 tok/s**, median over 1,525 real requests), so the
  generated release page carries an in-use number beside the benchmark ones; canvas 1000x1310, PNG 2000x2620, and
  the README caption follows the new size. Method and caveats: `notes/context-262k.md`.

## upstream v0.4.1 merged: the DeepSeek step, and what its gates cannot run on this box

- **v0.4.1** (25 commits over v0.4.0, tag + the `v041`/`v042` branch pointers): one-kernel eight-rank all-gather
  and all-reduce that never cross a root complex, the DeepSeek decode glue (FFN front, markov head, compressor /
  indexer attention input), an EXL3 decode GEMV for 1-48 rows, the fused MoE combine inside the collective. The
  48-token expert tier that came with it was **held back** upstream: in the server it left the DSpark drafter
  accepting nothing (MAL 1.01), which is the same failure shape as this fork's fp8 acceptance penalty.
- **Conflicts: the same two as the v0.4.0 merge** - `kernels/build.sh` and `README.md`. `CHANGELOG.md`,
  `CREDITS.md` and `r9700_vllm/__init__.py` auto-merged; the plugin is now **0.4.1**, which the Monitor's header
  will show when the serve next restarts. Upstream touched no QSA, fp8-KV or webui file.
- **build.sh resolution**: upstream's source list (it gains `r9k_exl3_gemv.hip`, `r9k_dsv4_glue.hip`) and symbol
  list, our single-`nm`-pass check, and `r9k_qsa_attn_f8` put back into the list - upstream's predates it. The
  first attempt at that resolution **destroyed the file**: rebuilding the tail from the first line containing
  `hidden_hostcall_buffer` found the header comment rather than the guard, cutting everything between. Recovered
  with `git checkout -m --`; what caught it was the build (`D: command not found`) plus counting what should be
  there - 23 sources, 115 symbols - because a 22-line truncated script still passes `bash -n`.
- **README**: upstream rewrote it into a shorter outline. Composed rather than chosen - its tagline, badges,
  *What it does*, *Features*, speed table (DeepSeek now 87-97 prose / 202 code single stream), *How it fits
  together*, *Quick start*, *Build on it*, *Documentation*, *Development*, *Feedback* and *License*; this fork's
  lockup opening, generated release page, four-card table, the three native-box speed subsections, the Monitor
  section and the one-command deployment blocks. The lockup stays the title because `tests/test_readme.py` pins it
  and `docs/lockup.py` draws it; upstream's `# r9700-stack` heading became the tagline's container instead.
  Upstream's NOTE ("every number here was measured on one machine: eight R9700s at 210 W") is false for this
  README, whose first table is a 4-card uncapped box, so it now names both machines and says they do not compare.
- **The release page is regenerated for v0.4.1** (`docs/summary-page.py`): DeepSeek's bar moves 158 -> **202** on
  code with "(v0.4.0: 158 code, 73 prose)" beside it, the model card says what v0.4.1's kernels are, and the footer
  now records the held-back 48-token tier. Canvas 1000 x 1302, PNG 2000 x 2604. `tests/test_readme.py` measures
  **every** tag's hand-drawn page now, not one named file: 9.8 px (v0.3.7), 13.7 px (v0.3.8), 9.0 px (v0.4.0 and
  v0.4.1) in github's column - all under the 14 px floor this page holds - and the caption has to name the newest.
- **Gates run here on the merged tree** (rebuilt `libr9k.so`, 13,052,128 bytes, 115 exports including
  `r9k_qsa_attn_f8`, no `hidden_hostcall_buffer`): `tests/test_qsa_fp8.py` PASS (fp8 rel 1.7e-3 to 3.9e-3, as
  tight as bf16), `tests/test_qsa_r9k.py` PASS, `tests/test_integration.py` ALL OK against this box's stock vLLM
  0.32.0+rocm723, `test_webui.py` (349 checks) / `test_webui_plugin.py` / `test_readme.py` / `test_setup.py` PASS,
  `node tests/render-monitor.mjs` clean. The library was replaced by rename + copy with `.pre-v041` backups; the
  live serve was not restarted and still answers as plugin 0.4.0 at 953a3901.
- **What this box cannot gate**, stated rather than skipped silently: `tests/test_ar8.py` needs
  `torchrun --nproc-per-node=8` (four cards here, all held by the live serve, ~1.4 GiB free each).
  `tests/test_exl3_gemv.py` and the other EXL3 tests import `exllamav3_ext` at module level, and exllamav3 exists
  only in upstream's image, not in this venv. `tests/test_dsv4_glue.py` runs: **95 ok, 10 fail**, and every failure
  is a bit-exactness gate against the *installed* vLLM - ids identical, router weights within 3e-8 (M<=12) and
  6e-8 (M>=24), one attention-input check off by 3 ulp on 2 of 192 values. Upstream verified those bit-exactly
  against its 0.32.1rc1 nightly; this box runs 0.32.0+rocm723, and 3e-8 is another op's rounding rather than a
  broken kernel. Not chased, because this box does not serve DeepSeek - but it means the v0.4.1 DeepSeek path is
  **unvalidated on this pin**, and serving DeepSeek here needs the image, not this tree alone.

## fp8 e4m3 main KV is this box's default, upstream v0.4.0 is merged, and the release page is generated again

- **Main KV in e4m3 for Qwen4Exp QSA** (`R9K_QSA_KVF8` + `compat/qsa_kvfp8.py` + a KV-element-typed `r9k_qsa.hip`):
  the writer already stored fp8, so this is three guards and a read path. Twelve full-attention layers quantized, the
  QSA side/indexer caches left bf16 so top-k selection does not move. Measured in paired arms on this box: KV pool
  540,202 → **1,009,899-1,021,931 tokens**, 262,144-token concurrency **2.06x → 3.85-3.90x**, attention block
  448 → 880; GSM8K no-think 800 @8 95.6 → **96.0 %**, HumanEval 164 96.95 → **98.17 %** (McNemar b=2, c=0, p=0.50),
  needle intact cold and warm to 250,078 tokens, prefill flat to ±0.5 % out to 77,733 tokens. Aggregate decode is
  1.5-4 % lower and the counter says why: accepted tokens per draft 1.604/1.620 → 1.549, i.e. 2.61 → 2.55 tokens a
  step, while the kernel alone measures 7-11 % faster (`tests/test_qsa_fp8.py`). `serve/native-flashnext.sh`
  defaults it, refuses the `R9K_QSA_KVF8=0` + fp8 `KVDTYPE` combination that stock QSA would raise on, and prints the
  bf16 rollback. `notes/kv-fp8-qsa.md` is the whole account, including what was not measured.
- **A build.sh landmine**: the export check's `nm -D "$OUT" | grep -q` under `set -o pipefail` fails a **clean**
  build at random (`grep -q` closes the pipe, nm dies of SIGPIPE 141, the pipeline reads as MISSING EXPORT) -- two
  builds killed in a row on different symbols, the same loop passing seconds later on the same file. Now one `nm`
  pass into a temp.
- **upstream/master (v0.4.0) merged**: 187 commits, DeepSeek-V4.1-Flash EXL3, the ar8 8-rank collective, dsv41
  kernels. Two conflicts (`kernels/build.sh`, `README.md`); nothing of the QSA work was touched upstream. Gates on
  the merged launch: `probe32` in band, needle 8/8 to 250,078, accepted per draft 1.548 against 1.549 pre-merge.
- **The README's release figure is generated again** (`docs/summary-page.py` → `docs/r9700-stack-page.svg`, version
  in the script rather than the filename): four model cards on a 2x2 grid, a fourth decode bar for DeepSeek at its
  "-500 MHz" gate, and the native box's fp8 numbers. The tag's own hand-drawn `docs/r9700-stack-v0.4.0.svg` stays in
  the tree and out of the README, measured reason: 11.0 px type on a 1200-unit canvas renders 9.0 px in github's
  ~980 px column, against this page's 14 px floor on 1000. `tests/test_readme.py` now derives the number check from
  the figure instead of a hardcoded list: every numeric text on the page has to appear in the README.

## After the slot cleaning, the slot-8 path runs ~45x worse per unit of traffic

Normalising by the prompt tokens the serve actually moved (5.29M over 100 requests / 26 min): slot 8 = 18.5
correctables per 1M prompt tokens, slot 6 = 0.6, slots 1/3 = 0 -- against 0.41 per 1M measured before the
cleaning on the same board. Same shape (BadTLP at the card's upstream port, Timeout at the root port, link still
Gen5 x16, nothing uncorrectable), growing continuously rather than in a load burst. Recorded with the trap that
nearly produced the wrong number: `aer_dev_correctable` carries a `TOTAL_ERR_COR` line, so summing the file with
`awk` double-counts it.

## A watcher's rate has to be computed inside one boot, and a watcher has to be watched

`tools/brief.py` rated a chain against the previous *call* while AER counters reset at enumeration, so across a
boot boundary it printed the difference of two unrelated counters -- negative when the new boot came up quieter
(the morning's first sample after a power cycle said 0.71/min for a chain actually running 3.08). The state file
now carries the boot id and a previous sample from another boot is dropped: no rate rather than a false one, with
a new `tests/test_brief.py` for that, the chain-wide sum, the weakest-link rule and an empty chain. Separately:
the 5-minute loop was hosted in a tmux pane and died with it (the journal had recorded
`tmux-spawn-*.scope: Failed to add PIDs to scope's control group: Permission denied`), leaving an hour of
silence that nobody noticed until a manual check. It runs under `setsid nohup` now, and a missing line in
`series.log` is the alarm.

Also logged: today's two box-down events were **clean poweroffs** (0 machine-check records), one of them leaving
the cards' power connectors unplugged -- which produced no PCIe error at all, only `AssertionError: DP adjusted
local rank 2 is out of bounds for 2 devices`, and a fourth load-window measurement (slot 8 +12/3.9 min, slot 6
+0 for the third window running).

## A chain's error account is now a pinned block of text you can select and copy

The demotion had moved the numbers into a `title`, which serves seeing and not using: a tooltip cannot be
selected, cannot be copied, and is gone when the pointer leaves -- and this is text that ends up pasted into a
report. The count cell is a button in every state that has numbers; clicking pins a `pre-wrap` block of real
text below the grid (chain, rated link, where the slot is registered, totals, counter names, window delta,
rate over its span, how long the calm has run, the last event, and how much of it the page itself watched).
The panel sits outside `#pcie` and the click is delegated to `#pcie`, because the rows are replaced every
second. A repaint writes only lines whose text changed -- the render harness now proves it by marking the
pinned lines, ticking again with nothing changed and requiring 0 writes (measured 0 across 10 lines).
`Esc`/`Close` unpin; `Copy` puts the same aligned text on the clipboard.

## The sparse-state icon was a missing-glyph box, not an i-in-a-circle

It was typed as U+24D8, but the page's body font ships a Latin subset and no fallback on the box has that code
point, so the browser drew its missing-glyph placeholder -- which reads as a large question mark, the opposite of
the message. The icon is now drawn: an ASCII `i` in a CSS circle (`.p-info`), no font support required.
`tests/test_webui.py` enumerates every code point the pages emit (both `\uXXXX` escapes and literal characters,
across js/css/html) and allows only Latin-1 plus the punctuation these pages have rendered for weeks, because a
font gap is otherwise silent on screen.

## The PCIe row's column widths got re-derived, because the content they were sized for changed

`cnt` went from 15em to 9.5em (a quiet chain renders a glyph or a dash, and the per-row "since boot" left the
cell -- the column header already says it, and it cost 11 glyphs in a track sized for 19), and `win` went from
8.4em to 14.5em (it now carries `+0 . 0.00/min . quiet 7 min`). The strings are what `node
tests/render-monitor.mjs` actually printed against the live serve; `tests/test_webui.py` now parses the tracks
out of the CSS, computes glyphs x 0.6 x font-size from the sizes that file itself assigns, and fails if any track
is narrower than its longest live string or if the seven minimums plus the gaps exceed the 1360px breakpoint
(now 1318px). Also fixed: the render harness had no `AbortController` in its stub DOM, so the moment `api()`
gained a deadline every fetch threw inside the vm and the harness printed **0 rows** instead of failing loudly.

## A clean PCIe chain is a dash, not the sentence "no errors since boot"

Four words spent on a fact nobody needed reminded of, next to chains that do have numbers. It is now a bare
`--`, with the meaning in the tooltip ("no AER counter on this chain has moved since boot"). Slots 1 and 3 have
been that dash all day.

## The PCIe row's third level: at most one counter a minute collapses to an info glyph

... and the criterion changed on the way there. The first pass dimmed a chain after 300 s with no counter move, with 300 s anchored on the weight-load windows
(11.3-45.7 counters/min). Measured over the 24.6 min this sidecar has been up, the box carries 47 requests at a
mean prompt of 104,160 tokens (max 169,294) -- 1.91 requests/min -- and that chain produced 2 AER events 17.9
min apart: 0.081/min. So the time gate re-lit the row for 5 of those 17.9 minutes (28% of the time, and close to
100% at the ~1-event-per-3-min cadence measured with 4-5 concurrent streams): colouring a chain for five minutes
after an event that arrives once a dozen minutes is the same failure as colouring a number that never moves,
approached from the other side. `aer_deltas` now
also emits `rate_per_min` (events averaged over the trailing 300 s, with `window_s` alongside), and the row
becomes an `i`-in-a-circle glyph when the rate is at or below 1/min: measured 0.081/min under traffic (and
~0.2/min with 4-5 concurrent streams) vs 11.3/min during a weight load. Digits and colour survive for movement in this poll (a one-poll flash), for a
rate above 1/min, and always for uncorrectable counters; the full numbers, the last event's bdf/kind/time, the
rate and its span, and `quiet_s` go into the glyph's title. Unknown rate counts as loud.

`tests/test_webui.py` pins the precedence ("the rate, not the time since the last event, decides") and says why
in the failure detail, so the 300 s gate cannot come back as a regression. Needs a serve restart to take effect
here -- `webui` runs inside the serve, and this box was in the middle of a 100k-token benchmark when it landed.

## A PCIe chain that stopped erroring stops wearing the colour of one that is

The row tone was "any correctable since boot -> warn", so a single load window painted a chain amber for the
rest of the boot. On this box, at the moment it was asked: the c6 chain had sat at **exactly 42 correctables for
42 minutes** at 32.0 GT/s x16 since a load window ended at 09:00:03. `aer_deltas` now emits `quiet_s` per chain
(seconds since this watcher saw a counter move; seeded at the first sighting, and a kernel zeroing counts as
activity), and the tone keys off activity -- delta this window, reset, or `quiet_s < 300`. Past that the row is
neutral, the count is muted, and the window cell says `+0 . quiet 42 min`. The number stays: de-emphasis, not
concealment. `danger` (uncorrectable, or a link below maximum while the card works) is unchanged. 300 s is
anchored on the observed non-zero windows (11.5-45.7 correctables per minute during a weight-load DMA window) --
measured the same day, a second identical load on the same chain produced 0.00/min, so the threshold says "the
load-window rates we have seen are minutes, not hours", not "a load always moves the counters". See the incident
note: the load-window rate is not reproducible run to run. Unknown clock counts as loud -- the dimming can turn itself off but
cannot invent calm. Needs a serve restart to take effect (`webui` runs inside the serve here).

## The Monitor page can no longer go silently stale

Asked as "why have the Monitor's numbers stopped moving?" -- and the serve side answered first: `/api/status`
was advancing, samples 1 s apart, and the last PCIe event was 42 minutes old, so frozen counters meant an idle
box. But three client-side ways to look identical to that were real, and are gone:

- `api()` had **no timeout**, and the poll loop was `await refresh(); setTimeout(poll, 1000)`: one request that
  never returns (stalled socket, swallowed proxy request) left the tab rendering its last payload forever.
  Every call now carries a 4 s deadline via `AbortController` and reports `path did not answer within 4 s`.
- The reschedule moved into a **`finally`** on both pages, so no tick can be the last one.
- A **background tab is throttled** (about one tick a minute after five minutes hidden; sometimes frozen), which
  is the usual cause in practice. A page with no answer for 5 s now rewrites its own age line --
  `snapshot is 41 s old -- this tab is not getting answers (error)` -- and `visibilitychange` refetches the
  moment it is visible again. A deliberately paused page stays quiet.

`tests/test_webui.py` asserts the loop shape and the deadline (and it already ran `node --check` over every
`serve/web/*.js`, which caught nothing here because the files were valid -- the bug was structural, not syntax).

## Untracked from here on: this box's operational files, kept out of the repository

The health checks stay in git (`tools/journal-pcie.py`, `tools/mca-hazard.py`, `tools/brief.py`,
`tools/reseat-check.py`, `tools/gpu-identity.py`, `tools/lspci-links.py`, `tools/boot-gaps.py`,
`tests/test_journal_mca.py`). What does not stay is anything that names this chassis's faulty parts:
`host/offline-core.cpus`, `host/r9700-offline-core.sh`, `host/r9700-offline-core.service`,
`host/r9700-mca-archive.service`, `host/local-ops.md`, and `notes/incident-*/protocol-local.md` (the reboot
protocol, the card/board move procedure, the vendor correspondence drafts). They are on disk, untracked and
gitignored; the entries below still name those paths because that is what happened at the time.

The split has a failure mode, and it is checked: the units live outside git, the scripts they run live inside
it, so a moved script leaves a unit that is enabled, runs "successfully" and does nothing -- and the symptom is
the sick core being back in service after the next reset. `setup.py` now lists every installed
`r9700-*.service`'s `ExecStart` paths and says which are missing (`unit_exec_paths()`, `ops_units()`).
`unit_exec_paths` had a bug the test caught immediately: the regex required whitespace after `ExecStart=`, and
systemd's syntax has none, so it found nothing on the real machine.


All notable changes to r9700-stack. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
the project uses [semantic versioning](https://semver.org/). Every number below was measured on 4× (or 2×)
Radeon AI PRO R9700 -- at a 225 W cap through v0.2.3, at 210 W with a -42 mV voltage offset from v0.2.4 on;
[PROGRESS.md](PROGRESS.md) has the method behind each one.

## [Unreleased]

### Fixed

- The Monitor's note lines no longer re-wrap when a number changes width, which moved the cards and (with
  `grid-auto-flow: dense` on the rate row) could change their order. Every number-bearing note line is now a
  slot: one line high whatever the engine reports, ellipsized, with the full sentence in its `title`. Headline
  digit widths were already pinned by the theme's mono stack; `knum()` now pins the width of every number that
  changes inside a sentence (`999.9`, `16.2k`, `1.01M`).

### Added
- **The ~30-minute NVFP4 -> MXFP4 requant at load is paid once, not every cold start**
  (`r9700_vllm/quant/convertcache.py`, `quant/nvfp4.py`, `quant/modelopt.py`, `quant/ct.py`,
  `serve/native-flashnext.sh`, `tests/test_convertcache.py`). Super VL 120B carries 40,960 expert matrices
  and every cold launch dequantized and E2M1-re-searched every one of them -- the first cut's own words were
  "no offline repack, no extra disk", and the bill was 30 minutes a start. The converted tensors now land in
  `$VLLM_CACHE_ROOT/r9700-convert`, keyed by a checkpoint fingerprint (`config.json` + `hf_quant_config.json`
  in full + every safetensors name and size -- vLLM's own cache level of trust, so an in-place shard edit at
  unchanged names and sizes is invisible: delete the directory after doing that), the layer, the tensor shapes,
  and the TP/EP rank -- under moe-TP two ranks hold DIFFERENT bytes of the same layer behind the SAME shape,
  and with no rank in the key the last rank to boot would have poisoned every other rank's entry (the dense
  linears shard along a dim the shapes already show; the MoE experts do not, which is exactly the case a
  shapes-only key misses). `R9K_CONVERT_CACHE=0` turns it off, a path relocates it; every fault -- corrupt
  file, disk full, no fingerprint because the model is an HF id -- degrades to converting and logs once,
  because a plugin must never break a load.
- **`setup.py` step 5 asks only for the models the SELECTED launch uses** (`setup.py`,
  `tests/test_setup.py`). The checkpoint check walked every `serve/*.sh`, so a box launching 27b was told --
  at warn level, with a `serve/deploy.sh` suggestion -- to fetch the 120B and the DS41 checkpoints that launch
  never loads. `launch_model_names` resolves what ONE script actually names: its `/models/<name>` mentions
  plus what its `MODEL=`/`DRAFT=`/`DRAFTER=` lines resolve to, environment first, the order the shell ranks
  them in. Anything else is one short note instead of a warning, and present-but-unused checkpoints skip the
  `du` and the total. With no recipe selected (a plain check, `--launch none`) the step stays exactly what it
  was: every model any recipe wants.
- **A launch is no longer called "up" just because it answers `/health` -- its context is compared to the
  checkpoint** (`setup.py`, `tests/test_setup.py`). After health, `setup.py` reads the context the launch is
  actually running at (`/api/status` `meta.maxlen`, falling back to the command line in the launch log) and
  compares it to the checkpoint's `max_position_embeddings`, printing the KV pool it measured and, on a
  mismatch, the exact relaunch line. `/api/status`'s `config` block is **not** a source: it carries no
  `max_model_len` field at all. What this would have caught: the launch below, healthy in 150 s at 1/8 of the
  model's context.
- **`journal-pcie.py` now names the thing that kills the box, and the box has a name for it too**
  (`tools/journal-pcie.py`, `host/offline-core.cpus`, `host/r9700-offline-core.sh`,
  `host/r9700-offline-core.service`, `tests/test_journal_mca.py`,
  [notes/incident-2026-11-03](notes/incident-2026-11-03/README.md)). The tool already read the per-boot kernel
  journal; it did not print the fields that turned out to matter, so 20 deaths had been walked past. It now
  decodes the machine check per boot -- MCA bank, `MCA_STATUS` flags (`UC`, `PCC`, `AddrV`), architectural
  **MCACOD/MSCOD** with the cache-class level, `SYND`/`IPID`, CPER severity and `fru_text`, the `BERT` record
  count -- and reduces the reporting **cpu number to a physical core** via sysfs topology, with a snapshot
  (`.r9700-state/cpu-topology.json`) and `host/offline-core.cpus` as fallbacks, because sysfs drops an offlined
  cpu's topology and the evidence would otherwise vanish exactly when someone acts on it. What it found on this
  box: **20 of 33 boots open with the same fatal machine check** -- bank 5, MCACOD 0x0108 (cache, level 2 = the
  L2), UC=1, PCC=1, `SYND 0x4d000000`, `IPID 0x0000500b024029a00` -- reported by cpu17 or cpu113, which are the
  two SMT siblings of **one core** (core_id 65, package 0, shared 1 MiB L2). Load-independent (a boot lived 5 s;
  boots with zero PCIe AER activity died; a boot with 1783 AER events died the same way), invisible to the BMC
  (GHES/BERT path, firmware keeps **one** record), and separate from the riser-chain correctables that this
  repo's PCIe notes are about. The surgical workaround is now scripted and, crucially, **re-applied at boot**
  (a reset puts every core back, and this box resets by itself): `host/r9700-offline-core.sh` refuses a pair
  that is not one core's SMT siblings, `host/offline-core.cpus` holds the pairing and the reason, the unit
  installs it before anything heavy starts, and `setup.py` step 1 warns if the sick core is back in service.
  `--json FILE` appends one record per boot, because the firmware's single BERT slot is not an archive.
- **Monitor and About pages for a running launch** (`serve/webui.py`, `serve/web/`, `serve/webui.sh`;
  [notes/webui.md](notes/webui.md)). A stdlib-only host sidecar next to the container: `observe` mode
  (default) reads `/health`, `/v1/models`, `/metrics` and the amdgpu sysfs and changes nothing in the
  inference path; `--proxy` additionally relays the API, which is the only way to get per-request
  records out of stock vLLM at all -- it has no per-request API, only cumulative counters. The Monitor
  carries the KV pool (from `cache_config_info` labels), per-window tok/s, TTFT/queue/prefill/decode
  means, speculation acceptance, prefix-cache hits and per-card busy%/VRAM/sclk; the About page carries
  the configuration, the machine, the base URL and the recipe `serve/serve.sh` wrote for it (`WEBUI=1`).
  Cards whose sysfs attributes answer EBUSY name what they refused instead of reporting 0%, and `SMI=1`
  fills the gaps from rocm-smi joined by PCI bus id (opt-in: it opens `/dev/kfd`). 106 checks in
  `tests/test_webui.py`: metrics collapsing (buckets skipped, gauges max-ed not summed, no data before
  the first window), the request ring, the sysfs and rocm-smi readers, an end-to-end relay against a
  fake vLLM (SSE passed through, a 500 recorded as an error, `observe` relaying while recording nothing,
  path traversal refused), and a stream that must reach the client **while the upstream is still
  generating** -- which caught a real bug: the pump used `res.read(8192)`, and on a body with no
  Content-Length that blocks until n bytes or EOF, so a slow stream would have arrived all at once and
  every first-token number on the page would have been a lie (+70 ms on a 272 ms request). It reads
  `read1()` now. `bench/webui_ab.py` A/Bs direct / relay / record: about **1 ms per request** for the
  hop against a loopback stand-in, and recording costs nothing beyond that. Measured on the live native
  launch (4 cards, MTP=2, warmed, `--n 8`): the hop is **2-3 ms and flat in prompt length** — +2.54 ms
  (+5.3%) on a 76-token request, +1.96 ms (+0.8%) at 2,099, +2.43 ms (+0.5%) at 4,399 — and **recording
  costs 0.2-1 ms on top of relaying**, so the Monitor in proxy mode does not move a request's cost.
  [notes/webui.md](notes/webui.md) has the full table and the arm-order caveat.
- **`setup.sh` / `setup.py` / `update.sh`**: bring a box up, or re-check one that already runs it. One pass over
  what this repo actually needs, with the file each requirement came from named on the line: the cards as the guest
  sees them **and the size BAR0 was really placed at** (the starved card on a PLX switch reports `current size:
  32GB` in its ReBAR capability while `Region 0` is absent -- host/README.md's failure mode, so it is checked here
  rather than assumed), `/dev/kfd` and the render nodes, which cards hang off the same bridge (TP wants that pair,
  host-RAM experts want the split: 114/132/2464 against 81/54/1379), the kernel cmdline (`amdgpu.ppfeaturemask`,
  with `amdgpu.mes_log_enable=1`'s absence recorded as the reason two incident notes exist), `RLIMIT_MEMLOCK` (this
  box answers 11.7 GiB -- where that number in PROGRESS.md comes from), docker **or the native path** (whose ROCm
  vLLM wheels need the locally unpacked OpenMPI: import-tested with the same `LD_LIBRARY_PATH`
  `serve/native-flashnext.sh` sets), the pinned nightly from `docker/Dockerfile` against a recorded marker so a pin
  change offers a rebuild, the second checkout `serve.sh` mounts (the running plugin comes from there, not from this
  folder), every `/models/...` the serve scripts name with who needs it and where `serve/deploy.sh` fetches it from,
  and the tests that need no GPU. `--check` runs nothing that changes anything; `--launch flashnext` starts one and
  waits for `/health`. `update.sh` pulls with the guard Strata's has (it refuses while tracked files are edited and
  prints what `git status` says) and touches no weights, no launch caches, no running launch.
  **Then it was used on a real box, and five things it did were wrong** (2026-11-03: a `--launch` started from a
  non-interactive setup died mid-load -- log stops at exactly 12288 bytes inside `multiproc_executor`, no error line,
  no shutdown record in the request journal, four cards back to 0.056 GiB -- and `setup.py` sat next to it for the
  full 7 minutes and then printed one line saying "not answering /health" without showing the log or saying the
  process was gone). The method itself -- the `exec` chain, the `SIGTERM` fact, why tmux and not a new session, what
  the state files hold, what a launch is refused for -- is now [notes/launch-methodology.md](notes/launch-methodology.md),
  a file another entry here has been citing since 2026-11-02 and which had never been written:
  - **docker is now asked for, with a default of no.** `ask()` defaults to Yes under `--yes`, which made a multi-GB
    image pull the default deployment on a box whose own numbers came from the native path. `ask_no()` exists, is
    answered by `--docker` / `--no-docker` or by typing `y`, and every later step follows the answer: image not
    inspected or built, the build checkout not cloned, container recipes labelled in the launch list, `--launch 27b`
    on a native run refused with the `--docker --launch 27b` that would take it, and a checkpoint only container
    recipes want demoted from `warn` to `note` (two warnings a run can never act on is how you train someone to
    skip the report).
  - **A dead launch is noticed by the process, not by the timeout.** `wait_up()` polls `/health` *and* the launch:
    a child that exits (`Popen`) or a tmux session that closed is reported in seconds with the exit reason, the
    last 14 lines of the log with `\r` folded -- vLLM's progress bars rewrite a line with carriage returns, so a
    raw `tail` of a dead engine is one 12 KB line -- and the `STOP=1 bash serve/<name>` that actually clears ranks
    which ignore `SIGTERM`.
  - **A native launch starts inside tmux** (`--no-tmux` for the bare detached start): the serve has to outlive the
    ssh session that started it by four minutes of loading, there is a pane to attach to while it loads, and
    afterwards the session is the liveness probe (`tmux has-session`) the health loop polls alongside `/health`.
    The environment is handed over with `tmux new-session -e`, built from the `${NAME:-...}` uses in the launch
    script itself, because tmux starts its session in the *tmux server's* environment -- `VENV=`, `GPUS=`, `TP=`,
    `OFFLOAD_GB=` and every `R9K_*` would otherwise have vanished at the boundary, silently.
  - **The attribution above was wrong, and correcting it matters more than the fix.** `journalctl --list-boots`
    ends the boot that ran that launch (`6a51a2dc`) with kernel lines at **05:45:19** -- 36 s after the launch, inside
    the weight load -- and the boot that follows opens by **replaying a machine-check record timed 05:47:12**
    (`mce: [Hardware Error]: … SOCKET 0 APIC 82`). That boot died too at 05:57:43, and the one now running opened at
    06:00:23 replaying an MCE timed **06:00:06**: three resets in 18 minutes, one landing exactly on the moment the
    launch stopped writing. Nothing here ever showed a `start_new_session` child dying with its caller's tree, and
    the earlier text said it had. What the death *is* evidence about is the box: `tools/journal-pcie.py`
    (live vs **replayed** records) is the instrument for a crash, because the deaths are CPU-side machine checks
    through HEST/GHES, not link errors -- the boot in which that launch stopped had **one** AER event, so "0
    uncorrectable on the link" says nothing about them. What the AER counters *do* track, measured the same morning:
    on boot `5ec7e479` **all 53 AER event lines fall in 06:02-06:05**, the window in which the serve read 120.3 GB of
    weights out of host RAM and pushed them across slot 6's riser (`c4:00.0` counting BadTLP as the link's receiver,
    root port `c0:03.1` counting the Timeout as its transmitter), against an idle rate of **+1 event in 5.7 min**.
    Totals are per boot and zeroed at enumeration on a box that reboots by itself, so `tools/reseat-check.py
    --save/--diff` reports the in-boot rate; and `journal-pcie.py`'s argument parsing, which raised a traceback on
    `--boots 4`, is now argparse with a usage line.
  - **State, so the next run reports drift instead of existence.** `.r9700-state/native.json` keeps the venv's
    vllm/torch/hip and the `libr9k.so` hash; `.r9700-state/launch.json` keeps the recipe, port, log and session of
    the launch last started, and gets `died_at` when it stops. Step 8 now answers "did my launch die, and which log
    do I read" on the next run. `libr9k.so` is checked as freshness rather than presence: the hash and size, whether
    the copy `kernels/build.sh` wrote and the copy the launcher loads through `R9K_LIB` agree (README's own build
    line ends in a `cp`), and whether the loaded one is older than the newest `.hip`/header it is built from.
  - **Pre-flight in the launcher's own shape**: `pgrep -cf 'VLLM[::]'` before starting (the ranks hold 27-31 GiB a
    card after a stopped launch, so the second launch dies two minutes in -- refuse in one line instead), and
    `OFFLOAD_GB` against `RLIMIT_MEMLOCK` (34 GB/rank against this box's 11.7 GiB cap cannot pin, and that is what
    PROGRESS.md's per-process figure is). Also fixed: `WEBUI=same` printed the Monitor at `PORT+1`; its pages are on
    the serve's own port. `tests/test_setup.py` (55 checks, no GPU, no card, no port) covers the path decision, the
    recipe/weights classification, the offload refusal, log tails, staleness, the record, `wait_up`'s fast failure
    and the tmux environment; `--yes` now runs it and `tests/test_webui.py` in step 6.
- **`setup.py` on a native box: the path it takes, and what it notices when a launch dies.** The container
  path is now a question with a default of **no** (`--docker` takes it, `--no-docker` declines without the
  prompt, and `--yes` deliberately does not answer it -- `ask_no` exists because `ask` defaults to Yes under
  `--yes`, which is right for building an image somebody asked for and wrong for choosing a deployment nobody
  asked for). Every later step follows that answer: the image is not inspected or built, the second checkout is
  not cloned, container recipes are labelled in the launch list instead of offered (asking for one on a native
  run is refused with the exact `--docker --launch <name>` that would take it), and a checkpoint only they want
  drops from `warn` to `note` -- `deploy.sh` fetches the 27B pair but nothing on this box can run them, so two
  warnings in every report described a hole that did not exist. `libr9k.so` is reported as freshness, not
  existence: its hash, whether `kernels/build.sh`'s output and the copy the launcher loads through `R9K_LIB`
  agree (step 1a's build line ends in a `cp`, and a build that skipped it is a build that never reached the
  serve), and whether it is older than the newest `.hip` in build.sh's `SRCS`.
  A launch is now **watched, not waited on**: `start_tmux` runs the native launch in a `tmux` session with the
  launcher's own `${VAR}` environment passed through `-e` (tmux starts its session in the tmux server's
  environment, so `VENV=`, `GPUS=`, `TP=` and every `R9K_*` would otherwise vanish at that boundary);
  `wait_up` checks the process on every `/health` pass; and a launch that died reports why, the log's last
  lines (`tail_log` folds the `\r` the weight bars rewrite into lines) and the `STOP=1` that clears the ranks.
  Measured against the launch lost on 2026-11-03, killed at 12,288 bytes mid `multiproc_executor` with no error
  line and the cards back to 0.056 GiB: the old loop sat next to it for the full 7 minutes and printed one
  sentence, and nothing said the box was idle. Pre-flight now mirrors the launcher's own refusals (GPUs still
  held by a stopped launch; `OFFLOAD_GB` over this box's 11.7 GiB `RLIMIT_MEMLOCK`, which is where that
  PROGRESS.md number comes from), and the page address printed for `WEBUI=same` was `PORT+1`, which is not
  where those pages are. Each run records what it measured under `.r9700-state/` (venv versions, the
  `libr9k.so` hash, and the launch's recipe/log/session), so the next run reports drift and answers "did my
  launch die, and which log do I read"; `--check` still writes nothing. 55 checks in `tests/test_setup.py`,
  and both host tests now run in step 6.
- **`WEBUI=1` on the native path too** (`serve/native-flashnext.sh`), and the recipe file it writes moved out of
  `serve/serve.sh` into `serve/webmeta.sh` so both launchers write the same JSON the About page reads. The sidecar
  starts **before** the engine: it has to answer `/health` for a serve that takes four minutes to load 120 GB, and
  it shows the cards while it does. `setup.py --launch native-flashnext.sh` now starts one (in a `tmux` session
  since 2026-11-03, logging to `~/logs/setup-<time>.log` — the native launcher `exec`s vLLM in the foreground, and
  `notes/launch-methodology.md` records that vLLM's ranks can ignore `SIGTERM` in the model-load phase, so a
  child of a TTY-interrupted setup is how you get two launches on four cards; a new session was not enough either,
  see the setup entry above).
- **The Monitor and About pages can now run on the serve's OWN port** (`WEBUI=same`, `serve/plugin`,
  `./setup.sh --webui same`; [notes/webui.md](notes/webui.md)). One package, two entry points: a
  `vllm.endpoint_plugins` plugin for the routes (`/`, `/monitor`, `/about`, `/web/*`, `/api/*` — vLLM's
  `attach_endpoint_plugins` puts a plugin's `GET /` ahead of the server's own root, by design) and a
  `vllm.stat_logger_plugins` plugin for the records. That second one is the point: vLLM's per-request stats
  (`FinishedRequestStats`, vllm/v1/metrics/stats.py:288-306) carry **queued / prefill / inference / decode
  seconds, mean time per output token and cached tokens per request**, which is a split the sidecar cannot
  get from outside at all — it can only average histograms over a window. Live: `queue 0.000 s · prefill
  0.040 s · decode 0.650 s · 66 → 120 tokens · 184.5 tok/s per accepted token`. `/metrics` stops being a
  socket round-trip too (the poller renders the process's own Prometheus registry: **~11 ms per 2 s poll**
  for 65 KB, on a thread, with every route handler a plain `def` so FastAPI runs it off the event loop).
  What merged mode cannot have is stated on the page rather than papered over: no request bodies (the engine
  reports tokens and timings, never text), no in-flight rows (a stat logger sees a request when it finishes),
  and no page that outlives the launch — which is why the 8081 sidecar stays, and on a box with watchdog and
  PSU incidents is the one to leave running. 32 checks in `tests/test_webui_plugin.py`.
- **About now hands out pasteable client config**: curl, a **LiteLLM proxy config** (`model_list` /
  `litellm_params` with `model: openai/<served name>`, `api_base: <origin>/v1`, `api_key: none` or an env var
  name — never the key itself), and a direct `litellm.completion` that reads both `message.content` and
  `message.reasoning_content`. Each block has a Copy button, and the base URL in them is the address the
  browser reached the serve on, so it pastes correctly on the machine you are sitting at. Verified end to end
  with litellm 1.106.6 installed into `/tmp` (nothing added to either venv): the rendered snippet answered,
  and the YAML block loaded through `litellm.Router` answered too (`model used -> Qwen3.8`). See
  [notes/webui.md](notes/webui.md).
- **262,144 tokens of context runs on this box, and it is not the KV pool that limits it**
  (`bench/needle_long.py`; [notes/context-262k.md](notes/context-262k.md)). The checkpoint's own
  `max_position_embeddings` is 262,144 (`rope_type: default`, theta 1e7 -- no extrapolation to argue about), and
  raising MAXLEN from 32,768 **does not shrink the KV pool** (the memory-profiling run is bounded by
  `--max-num-batched-tokens`, not by MAXLEN): 497,588 → **540,202 tokens**, with vLLM's own line
  `Maximum concurrency for 262,144 tokens per request: 2.06x`. A needle ladder at 30,070 / 67,063 / 150,057 /
  **250,078** tokens retrieves at every tier (36.5 s cold TTFT and 6,847 tok/s prefill at 250k, 0.70 s for the
  same context with prefix caching on, 141 tok/s decoding 400 tokens inside it); GSM8K 10/10, `quality.py`
  needle 3/3 and the 32×300 throughput wave (1,186-1,257 tok/s) are unchanged, per-card VRAM 30.5 of 31.86 GiB.
  The limit is elsewhere: **8 concurrent 30k prompts leave the pool 11.7% full** while their TTFTs space out by
  exactly one prefill each (3.3 s steps, 26.2 s total), 32 short requests run 32-at-once at 20.7%, and three
  concurrent 250k requests queue to 36.9 / 73.7 / 109.2 s without OOM. Two metric-reading traps named: a third
  250k request is queueing, not failure; `waiting_by_reason{reason="capacity"}` is the *ordinary waiting queue*
  (`num_waiting_reqs`, `v1/metrics/loggers.py:1155-1159`) and read 7 there with the pool at 11.7%, while
  `kv_cache_usage_perc` read 32.3% during 4 × 150k when the hybrid groups were the short resource.
  `--long-prefill-token-threshold 2048 --long-prefill-token-threshold-adaptive` measured as a fairness knob, not
  a speed one: six 30k requests behind a 250k one go 40.3-55.8 s → **7.8-27.7 s** at the same wall clock
  (55.9 vs 56.8 s), but three 250k prefills in parallel drive the pool to **99.1%** and the load **22% slower**
  (109.2 → 133.6 s) -- so the recipe keeps it off, and 4096 (= NBT/2, matching the 2.06× memory can hold) is
  the value to use if mixed lengths arrive together. GLM-5.3-Flash's 262k indexer death
  ([notes/release-v0.3.7.md](notes/release-v0.3.7.md)) does not repeat on this checkpoint because QSA scoring here is
  `r9700_qsa_score`, which never materialises stock's fp32 `[rows, capacity]` logits -- 8.6 GiB a card at
  NBT=8192 against 1.35 GiB of headroom -- and `R9K_QSA_SCORE=stock` would put that allocation back.

- **A prefill speed of its own on every request row.** Inside the serve the record now carries that request's
  own `prompt - cached` tokens over its own `prefill_time` (the whole prompt when the engine cached nothing), and
  through a relay it carries prompt tokens over first-token latency with that basis printed, because a relay's
  number includes engine queue. Live: a 60,061-token needle prints 8,908 tok/s against a 6.74 s prefill. The
  numerator drops to computed tokens whenever cached tokens were reported, so a prefix-cache hit cannot report a
  speed the engine never computed.
- **The "prompt tok/s" line now says when it moves.** vLLM credits `prompt_tokens_total` at request end: a
  180,066-token prefill read 0 tok/s for its whole duration and then 89,580 in a single 2 s poll. The card reads
  "prompt tok/s (credited at request end)"; the live signal during a prefill is the KV pool bar, which climbed
  5.1 to 32.1% in 3.0% steps (16,206 tokens a sample) while that request ran.
- **README's Deploying section leads with `./setup.sh` and says there are two paths.** Step 0 is the setup/update
  pair (`--check`, `--yes --launch native-flashnext.sh --webui same`, `./update.sh`), 1a is the native path with the
  commands the checks themselves name (venv, the pinned ROCm wheels, `pip install -e .`, `pip install -e
  serve/plugin`, `kernels/build.sh` with the host hipcc and the copied `libr9k.so`, the locally unpacked OpenMPI),
  1b is the image. Host memory, honestly: measured on the native box with the 262k launch up, four
  `VLLM::Worker_TP*` at 12.5 GiB RSS and `Mlocked` 0, because four cards keep the experts in VRAM, so the ~120 GB of
  host RAM and the 38.7 GiB PLE pinning the two-card offload configuration wants are simply not asked for;
  `MemAvailable` 37.2 of 93.8 GiB. What the container layer itself costs stays unmeasured, since this box has no
  docker binary. `setup.sh`'s header no longer claims docker is required.
- **README layout: a contents line, split Speed headings, and the Monitor page in it.** `## Speed` no longer carries
  a parenthetical the width of a line: it says once that the first three tables are the release configuration
  (210 W cap, -42 mV, 32k) and the last is a different, uncapped box at 262,144 tokens, under two `###` headings.
  A new `## Watching it: the Monitor and About pages` section carries the screenshot
  (`docs/r9700-stack-monitor.png`, as wide as the page column, click for the frame), the two shapes of the pages and what
  each can honestly say, the relay's measured 2-3 ms, and the refusal to draw a prefill progress bar. The Serve
  block now marks which recipes run in the image and which line is the native one, and the check step is a list of
  what each bench proves rather than a paragraph of names.
- **The README's 262k table now carries the standing recipe, re-measured.** New rows, all from the launch that runs
  today: prompt processing 8,672-8,742 / 8,062-8,064 / 7,416-7,436 tok/s and TTFT 6.87-6.93 / 14.89 / 24.22-24.28 s
  at 60,061 / 120,066 / 180,070 tokens (needle found at each, no prefix cache in any of it), the same 60k prefill as
  the engine itself measures it (8,908-8,917 tok/s over its own 6.74 s, from `FinishedRequestStats`),
  `bench/probe32.sh` bands -- 32 x 300: 1,568.3 / 1,573.7 / 1,587.5, 32 x 1,200: 1,799.5 / 1,832.7, 16 x 300:
  1,133.1 / 1,135.8 / 1,142.7 -- card power at busy==100 (median 299 W, 132 samples), and the gate (GSM8K 99/100
  with 33,909 prompt tokens in 40 s, needle 3/3). Each row names which launch it came from.
- **README laid out the way Strata's is, with the four-card best numbers where they cannot be missed.** A centred
  lockup, one-line value proposition, centred nav with the two links that matter bolded, and five badges (release
  tag, release notes, Apache-2.0, stock vLLM 0.32, stock ROCm 10, two-to-eight R9700s). Then a `## Four cards, the
  numbers worth knowing` table: **225 tok/s decoding one stream** (best sample 228, 14.3-14.4 ms a step),
  **1,823 tok/s aggregate at 32 streams** (best sample 1,836.3, 1,200-token waves), **9,633 tok/s reading a prompt**
  (7,789 tokens), **262,144 tokens of context** with the needle found at 250,078 -- each row naming the machine and
  protocol it came from, because the numbers do not come from the same machine. A one-line `./setup.sh --yes
  --launch native-flashnext.sh --webui same` quickstart under the badges. The two-card and 27B tables collapse into
  a `<details>`, and the Monitor screenshot is a centred figure with a `<sub>` caption.
- **The README's title is a drawn lockup now, and the release page moved to the section that describes it**
  (`docs/lockup.py` → `docs/r9700-stack-lockup-{dark,light}.svg`). `# r9700-stack` was a markdown heading sitting
  above a 16:9 summary image whose own header says the same words; the heading is gone and the title is the picture,
  the way Strata opens: four bars for the stack and the four cards, the word **outlined** from the Outfit subset the
  Monitor already ships (weight 650 -- the README title is the same face as the pages, and paths rather than a font
  the reader has to download), dark and light variants switched on `prefers-color-scheme`, `alt="r9700-stack"` so the
  page still has a name for readers who do not get the picture. The summary image went down to
  `## What v0.3.8 gives you`, where its numbers belong, captioned with the script that draws it. `docs/lockup.py`
  asserts the wordmark and the mark stay inside the canvas before it writes, and `tests/test_readme.py` holds the
  arrangement: the README opens on the lockup, both files parse and stay inside their canvas, dark and light are one
  drawing in two inks, the wordmark is outlined rather than `<text>` (which inside an `<img>` renders in whatever
  font that viewer happens to have), and the release image is used exactly once, under the heading that carries it.
  And `tests/test_lockup.py` draws it and looks at the pixels: the word has to render as eleven separate letters,
  the mark as four separate bands, nothing clipped at a canvas edge, the wordmark title-sized rather than shrunk,
  mark and word on one middle line with air between them, and the two schemes one silhouette. It takes whichever
  renderer the box has -- `rsvg-convert` (the distro's `librsvg2-bin`) or `cairosvg` -- and both paths pass on the
  same files; with neither installed it skips, saying so. The docstring carries the apt line, the pip line, the
  no-root way to get cairo (unpack the distro's `.deb` beside the venv and set `LD_LIBRARY_PATH`; nothing is
  written to `/usr`), and the three `rsvg-convert` commands for looking at the README's figures at github.com's
  column width instead of measuring them.
- **The release page in the README now says what its numbers are, and links to a picture you can read.** Drawn to
  the rendered figure at github.com's ~980 px column, its smallest type lands at 9.8 px and the fine print does not
  read -- said plainly by a vision-capable model looking at the render (a `qwen3.8-flash-next-iq3_s` behind a
  LiteLLM proxy on the LAN: the same checkpoint family this repo runs natively, reached over its OpenAI-compatible
  endpoint with an `image_url` block), which is also how the title lockup and the card figure were checked: the
  lockup transcribes as `r9700-stack` with four bars and nothing cut off, and the card figure transcribes card for
  card exactly as the committed poll has it, including `6 waiting · 6 for scheduling capacity · 0 deferred` and
  `14,999 tokens per iteration record (prompt whole, decode per step)`. The caption now
  states that the figure's numbers are the v0.3.8 snapshot at the 210 W gate -- which is why its Flash-Next row
  reads 210 tok/s where the table above it reads 225, the newer measurement -- and the figure links to
  `docs/r9700-stack-v0.3.8.png`, the same drawing at 2400 x 1220 (2.0x the figure's canvas, so the click buys
  something). Three more checks in `tests/test_readme.py` hold the link, the resolution and the caption.
- **The title's mark is four bars in one colour, and a wrapped card line no longer ends on a connector**
  (`docs/lockup.py`, `docs/monitor-cards.py`). These are the two things looking at the renders caught and measuring
  had not: the top bar of the title's stack was in the muted step, which reads as a stray element rather than the
  fourth card -- and the release page's own mark has always been four bars in one colour, so the repo's two lockups
  were not the same drawing. And the Generation card wrapped as "(prompt whole, decode per step) ·" over
  "last 2 s": a line ending on a connector reads as a broken sentence, so `wrap()` moves the connector down with
  the clause it joins. Two more checks come with it (36 in `tests/test_readme.py`): no line a card draws runs past
  that card's own bottom edge -- a panel sized from its content can still be a line too short -- and no drawn line
  ends on a connector. What the renders also showed, and what was left alone: the Monitor's dark cards are bordered
  in `--st-line: #2a3036`, which is faint at the column's width, but the figure matches `serve/web/tokens.css` and
  strengthening it there would make the figure the odd one out on the page it pictures.
- **The README's two figures are looked at, not only measured** (`docs/summary-page.py`, `docs/lockup.py`,
  `docs/monitor-cards.py`). Rendering them at the ~980 px github.com puts a README in found four things the
  geometry checks had passed: the title's stack had a muted top bar while the release page's stack was one colour
  (the mark is four bars in one accent now); a wrapped Monitor card line ended on a connector, reading as a broken
  sentence (`docs/monitor-cards.py` moves a trailing `\u00b7` down with its clause, so the line breaks as
  `(prompt whole, decode per step)` / `\u00b7 last 2 s`); and the release page was unreadable and out of date.
- **The release page is generated now** (`docs/summary-page.py` \u2192 `docs/r9700-stack-v0.3.8.svg`, and the `.png`
  at 2000 \u00d7 1816). The hand-built one it replaces sat on a 1200 px canvas, so its smallest type rendered at
  **9.8 px** in the README column \u2014 unreadable without clicking \u2014 and its numbers were a release behind the
  README's own tables: it said Flash-Next **210** and 27B **216** under a single "210 W cap per card" banner that
  also covered uncapped numbers (913-933 at 16 streams, prefill 6,771-6,830), where the table says **225**. The new
  one is drawn from data on a **1000 px canvas against the ~980 px column** with a **14 px floor** (13.7 px as
  rendered), every box sized from the strings that have to fit in it, and every string measured first: what does not
  fit prints `OVERFLOW` on stderr and the test fails on it, which is how five real overflows got caught while it was
  being written. The numbers are current and each row names its gate: decode **225 / 222 / 100** tok/s labelled
  "210 W gate", and the aggregate / prefill / context column labelled once, "the native box, uncapped" \u2014
  **1,823 tok/s** at 32 in flight in 1,200-token waves, **9,633 tok/s** reading a 7,789-token prompt, **540,202**
  tokens of KV pool at MAXLEN 262,144 with a needle found at **250,078**. `docs/summary-image.py` stays as the
  provenance of the older v0.3.3 PNG. `tests/test_readme.py` is 36 \u2192 42 checks: the page re-draws text for text
  from its script, the canvas and the type floor hold, every number on the page is a number the README carries, each
  decode row names its gate, and the PNG is at least twice the canvas in both directions so the click is worth taking.
- **A Speed table for the four cards uncapped at 32k.** The prefill and aggregate headline numbers had lived only
  in [notes/native-4xr9700.md](notes/native-4xr9700.md); they are in the README now with their sample lists: single
  stream 186.7 tok/s, `bench.py` at 4 / 8 / 16 streams 372 / 841 / 1,164, `probe32.sh` at 32 in flight 1,598 (300-token
  waves) and 1,823 (1,200-token waves), 1,198 at 16 with 200-token waves, prompt processing 7,702 / 9,633 / 8,963
  tok/s at 1,951 / 7,789 / 31,166 tokens, KV 554,982. The table also says out loud what the two boxes disagree on:
  uncapped single-stream decode reads 186.7 here against 225 at the 210 W release gate, and that is recorded, not
  reconciled -- the 210 W figure has never been re-measured on this box.

### Changed
- **The Monitor leads with the rates people ask for, and they are now live numbers**
  (`serve/webui.py`, `serve/plugin/r9700_webui/`, `serve/web/monitor.{html,js}`, `serve/web/web.css`;
  [notes/webui.md](notes/webui.md)). Row 0 is four display-size cards -- decode for one stream, decode across
  streams, prefill, engine step + first token -- each with a sparkline, and the page prints its own age
  (`1.0 s poll · snapshot 0.4 s ago`). Polling went 2 s -> 1 s on both beats (engine counters and browser
  refetch). What each card may show was decided by measurement, not by what a counter is named:
  `generation_tokens_total` and the KV gauge move per engine step (a 900-token stream moved the token counter
  ~120 tokens per 0.5 s; the gauge went 0.0360 -> 0.1007 across a 51,859-token prefill), while
  `prompt_tokens_total`, `iteration_tokens_total_*`, `request_time_per_output_token_seconds` and every latency
  histogram are credited when the request **ends** (that prefill held the prompt counter flat at 129 for 10 s,
  then one jump to 51,988). So the single-stream card is `generation_tok_s / running` (measured live at
  101.7 -> 143.1 -> 154.8 -> 162.9 tok/s as a request ramped), and the prefill card's number is the KV gauge's
  growth in tokens a second -- an estimate, 5,787 against a true 5,459 on that prompt -- with the exact counter
  rate appearing beside it when the request lands.
  Chasing the freshness turned up a number that had been wrong since the Monitor shipped: it treated
  1/engine-step as a stream's token rate. In one window on one stream: step 12.84 ms, 6.27 ms per accepted token,
  and 155 tokens a second off the counter -- so 1/step (77.9) understated a stream by the tokens a step produces
  (2.05) and 1/per-token (159.5) was the right figure. The old claim rested on a cumulative pair implying 4.9
  tokens a step on a launch whose ceiling is 1 + 2 = 3; `tokens_per_step` is now in the payload and on the card,
  so the two families reconcile by eye. 153 checks in `tests/test_webui.py` (106 at the Monitor's release),
  covering each family's liveness, the `running` guard against dividing by zero, the KV-growth estimate's
  arithmetic, and the rates row preceding the per-request cards.
  Then reordered, because two kinds of number were interleaved: row 0 is values only (one stream, all streams,
  prefill, engine step + first token), row 1 is **every waveform in one row** over the same span, each captioned
  `last · peak · avg · n/90 pts over 90 s` -- the ring counts points, so the span is `90 x poll_s`, and a rate
  caption averages only the windows that carried a rate (a flat window mid-prefill is a zero, not a measurement:
  counting those made a 200 tok/s stream average 31.5) while the KV pool series opts out, an idle pool at 0%
  being the value. Per-request cards follow, speed and wall-clock before the model name; the aggregate waveform
  had been drawn twice (large, and small inside the Generation card) and is drawn once. Each series decides what
  counts as a sample: rate series skip flat windows, the KV-growth series keeps only windows where the pool grew
  (its average read `-1,004 tok/s` before that, and its peak `19,217 tok/s` right after a 62-token prompt -- a
  pool reclaimed and re-allocated between two polls, which is why the exact counter figure stays beside the
  estimate), and the KV pool series keeps every sample because an idle pool at 0% is the value.
  **The KV pool's progress bar became a waveform.** The bar said what the number above it already said (how full
  right now); the shape says how fast the pool filled, whether it stopped, and how fast it drains -- which is what
  the long-context questions are about. The colour keeps the bar's warning (warn past 85%, danger past 95%), and
  it stays on its own card because its axis is its own: `spark()` now takes `baseLo`/`baseHi` from the caller,
  the pool draws on 0-100 (measured: a pool at 0.1-0.3% renders at y=33.9 of 36 -- a sliver, where autoscaled it
  filled the box), the rate waveforms on 0..peak, and the KV-growth estimate stays autoscaled because it goes
  negative when finished requests free blocks. A null in a series is now drawn as a gap (line breaks, area fill
  dropped) rather than a value at the baseline, which for the prefill estimate would have invented a flat prefill
  over the ~30 windows where it has no value at all. The fourth trends slot, freed by the pool's move, is streams
  running -- the shape the NSEQ=32 knee lives in.
  **The GPU cards got waveforms too** (`gpus_history`: a second 90-point ring from `gpu_poll`, one slot per card,
  aligned by PCI bus id / card name so a card dropping out of sysfs cannot plot its neighbour's numbers).
  Each card draws busy on 0..100 and VRAM on 0..that card's own total, captioned `busy peak 100 · avg 95% ·
  65/65 pts over 65 s`, replacing the busy bar. Two readings the wiring forced out: **busy % on this box is
  context-alive, not load** -- `gpu_busy_percent` reads ~99 the entire time a launch holds the card (measured avg
  95-99% over rings in which nothing was asked of the serve), and the panel line now says so, because a flat
  line at 99 otherwise reads as "fully loaded" and a fall to 0 as "healthy idle" when it means "the launch let
  go"; and **VRAM on 0..total is the leak question without a script** -- the soak runs logged per-card VRAM to a
  side file to prove `min == max`, and this is that evidence always on, where the expected shape is one step at
  boot and then a line. `tools/cardwave-check.js` runs the card renderer under node against a live `/api/status`
  with a stub DOM (two waveforms, no bar, caption text) -- the browser is still the real test, but the failure it
  catches is a card silently drawing nothing.

- **Power, temperature and the SM clock joined the per-card waves** — five labelled rows per card (`busy`,
  `VRAM`, `sclk`, `W`, `°C`), stacked rather than overlaid, because watts, degrees and megahertz share no axis and
  three autoscaled series in one box is the exact shape of lie a sparkline tells. Fixed ceilings: busy 0..100, VRAM
  0..the card's own size, sclk 0..observed peak (this kernel exposes no max-frequency file), power 0..`max(cap,
  observed)`, temperature 0..110 °C so 65 and 95 are comparable across cards and refreshes. Live caption: `temp
  peak 68 · avg 66 °C · power peak 494 · avg 283 W · sclk peak 3,331 · avg 2,735 MHz · busy avg 94% · 90 pts over
  91 s`. Two facts came out of wiring it. **The sensors were being read from the wrong path**: the hwmon directory
  here is `device/hwmon/hwmonN`, the reader globbed `device/hwmon*` (the older layout), so temperature, power and
  clock drew as `—` for weeks on a box whose files read fine all along — both layouts are globbed now and the
  fixture keeps one card of each so it cannot regress. And **`power1_cap` is not the limit on this uncapped box**:
  the cap reads 300 W while the cards draw 232–494 W, so the axis takes the larger of cap and observed, the cap
  stays in the text line as contrast, and only temperature gets a warning colour (passing the cap is the
- **A waveform now shows its axis zero, and an empty series says why in its own terms.** A rate series with no
  samples (no streams running, so a per-stream rate has no denominator and the payload carries null rather than 0)
  drew an empty box under a line reading `no series yet` — the reader left guessing between "nothing is running",
  "the counter is dead" and "the page is broken". The axis's zero is now drawn: faint, dashed, under the data, so
  no-samples still shows where nothing-happening is, and a series genuinely at zero shows a line lying on the axis
  — the finding, not a rendering failure. For the autoscaled KV-growth series the line goes where zero is, because
  crossing it (the pool draining rather than growing) is the event there; a fully autoscaled series with no samples
  still draws an empty box, because without samples there is no axis to state. Each waveform states its own empty
  case (`no stream running, so a per-stream rate has no denominator`, `nothing was being generated`, `the KV pool
  did not grow`, `0 streams running`) plus the span and, when known, the axis (`· 90 s back · axis 0..152 tok/s`).
  Found by fixing a trap on the way: a `hi: "peak"` axis over an empty series is `Math.max()` of nothing, i.e.
  `-Infinity`; bounds are clamped and non-finite axes draw nothing rather than a box of NaN.
  `tools/spark-check.js` runs the primitive over the shapes that matter — nothing running, everything zero, a gap
  in the middle, a series crossing zero, one sample — and prints the paths, because summoning those states in a
  browser on demand is the part that never worked.

- **A PCIe panel, built from what can actually be read here.** The traffic counters are not collectable on these
  RDNA4 cards: `amd-smi metric --pcie` answers `N/A` for `BANDWIDTH`, `CURRENT_BANDWIDTH_SENT`/`_RECEIVED`,
  `MAX_PACKET_SIZE`, `REPLAY_COUNT` and the NAK counters on all four GPUs, `--profiling` isn't a valid flag in the
  `amd-smi` shipped here, there is no `amdgpu` PMU under `/sys/bus/event_source/devices/`, and the kernel exposes
  no byte counter. What IS free — ordinary user, no root, no `/dev/kfd` — is negotiated link state and the kernel's
  AER counters, so `read_pcie` walks the sysfs topology (a device's resolved path sits under its upstream bridge,
  giving endpoint → downstream port → upstream port → root port without parsing `lspci`) and the Monitor draws one
  card per chain: **GT/s** and **lanes** against each link's own maximum, and **correctable** and
  **non-fatal+fatal** as per-poll deltas, because the raw counters are since-boot and the slope of a rising line
  hides when the event happened while a spike has a time that can be lined up against a stall. A counter that went
  down is the kernel zeroing it, so that window is a gap plus a flag rather than a bar of −24. First reading on
  this box: card2's chain 28 → 31 correctable in seven quiet minutes (upstream port `c4:00.0`, BadTLP 24 → 27 —
  the same port named as a reset site in the incident note), card4's chain 5, card1 and card3 clean, nothing
  non-fatal or fatal anywhere, and every link still at its maximum 32.0 GT/s x16. Two parse-level traps fixed on
  the way: an AER row parsed by the value string's length, so every count of 10 or more was silently dropped —
  including the one number that mattered, 24 BadTLP; and `NonFatalErr` living *inside* `aer_dev_correctable`, which
  is a correctable-status bit and not a non-fatal error. 194 checks, and `tools/restart-sidecar.sh` so restarting
  the sidecar stops killing the shell that asks for it (`pkill -f` matches the calling command's own line).

- **The request list now outlives the process that held it.** The list lived in the serve's memory, and this box
  dies without writing a shutdown record — 15 boots on 2026-11-02, several mid-request — so after every reset the
  Monitor came back claiming nothing had ever run, and "what was it doing when it died" had to be rebuilt from side
  logs. Finished requests are appended to a JSONL journal and replayed at startup: one line per request holding
  `ROW_KEYS` only (no bodies — the engine never had text and the question is about timing and tokens), a `boot` id
  per process so a list spanning a reset reads as two launches rather than one odd afternoon, and a torn tail line
  dropped rather than rendered, because a half-row that draws as a request is worse than no row. Cost measured, not
  assumed: **1.98 ms per journalled request** with `fsync` (0.018 ms without it — the version a hard reset eats),
  ~380 B a row, replay 3.4 ms over a 2000-line file, file rotated at 8 MiB to the last `--keep` rows. `--journal`
  for the sidecar, `R9700_WEBUI_JOURNAL` for the plugin, and the launch sets `~/logs/requests-<port>.jsonl` by
  default with the pages on — one file per port, because two monitors sharing a journal replay each other's rows
  (the test suite hit precisely that, showing counts about a launch from an hour earlier). The page names it:
  `request journal … · 3 rows carried over from earlier launches · this launch 1793622173-12882`, "Requests
  retained" qualified `N carried over` / `this launch only`, and a journal that cannot be opened degrades to memory
  and says so rather than taking the serve with it. 209 checks; `test_webui_plugin.py` still passes; the plugin
  picks the journal up only at import, so the in-serve pages get it on the next serve start.

- **A live bug in the merged Monitor, found by going live to ship it**: `serve/plugin` built the Hub cfg without the
  new `pci` key, `gpu_poll` read `cfg["pci"]`, and the `KeyError` killed the poll thread inside the loop. The
  in-serve page kept its very first card frame (`gpus_history` stuck at one sample) and had no PCIe panel at all
  while looking perfectly healthy; the dead thread sat in the serve log. Fixed with `cfg.get`; the plugin now names
  every reader key the Hub can start (`gpus`, `pci`, `journal`, `smi`); and the plugin suite asserts the **card ring
  keeps filling** rather than freezing on one frame (37 checks) — a stale panel raises nothing, so only a liveness
  assertion catches the class. Also: `× N tokens a step` disappeared whenever no request had finished in the window
  (it needs the per-accepted-token histogram, which vLLM observes only at request end) — it now falls back to the
  since-launch ratio and labels it, live mid-request reading `step 13.0 ms × 2.39 tokens a step (since launch)` at
  157 tok/s on one stream. Restart evidence for the incident note: AER counters are boot-scoped and survive a serve
  restart, so the two restarts gave a clean observation — `c4:00.0` BadTLP 27 → 30 with a first `BadDLLP`,
  `04:00.0` 3 → 6, `c0:03.1` Timeout 2 → 3, card2's chain 31 → 36 and card4's 5 → 8, with `TOTAL_ERR_NONFATAL` and
  `FATAL` still 0 and every link still at 32.0 GT/s x16.

- **The PCIe panel stopped being waveforms — measured, not tasted** (217 checks). Four waves per chain (GT/s, lanes,
  correctable delta, uncorrectable delta) turned out to encode two signals that are **static-or-eventual**, the worst
  thing a curve can be: over 90 one-second samples the link had exactly one state (`32.0 GT/s ×16`, never degraded),
  **0 of 90** idle samples had a nonzero AER delta, and an eight-stream × 400-token burst produced **0** events —
  yet the same counters had moved ~12 times that morning, all around serve restarts. A chain is now **one row**:
  card, device chain, negotiated link (`(max ×16)` stated only when it fell short), totals since boot, the non-zero
  counter names, and `+0 this window`; one box-wide **events-per-second** spark stays, zero-anchored so flat reads
  as *zero* and not as *no data*; and the note lists the **last events with wall-clock times**, which is the whole
  reason to watch (`12:55:12 c4:00.0 BadTLP +3` lines up with a stall). `aer_deltas` now keeps the named-counter
  baseline, so counters that were already non-zero when the page started are history rather than events we
  witnessed; a page talking to an older serve build says so instead of claiming nothing happened. Also fixed a
  naming trap in the row itself: the kernel's `NonFatalErr` lives in `aer_dev_correctable` (spec: Advisory
  Non-Fatal Error — recovered), so counters are grouped and labelled `corr` rather than trusting a name that reads
  like an uncorrectable fault. Serving traffic does not move these counters; launches do — recorded in the incident
  note, where the takeaway is that a mid-decode event is now the out-of-pattern thing to look for.

- **The README now carries real-traffic numbers next to the benchmark ones, because benchmarks alone mislead**
  (README "Four cards, the numbers worth knowing" and Speed → "The same launch with real work on it, not a
  benchmark"). The top block gained a fifth row — **158 tok/s with the box to yourself, 61 tok/s as a request
  actually finishes** — labelled as not a benchmark, and the Speed intro now says what was measured how: fixed prompt
  lengths, equal `max_tokens` waves and no arrivals while measuring is the right way to compare builds and the wrong
  way to answer "what will my request get". The new subsection carries the concurrency ladder (157.7 / 119.1 / 22.8 /
  15.6 / 17.3 tok/s against 32.7% / 18.6% / 31.8% / 12.4% / 4.6% of active seconds), the context-independence finding
  (161.9 → 140.3 tok/s from under 20k to above 160k), the prefill cross-check (median 7,911 tok/s from the same rows,
  inside the bench band, so the bench's prefill numbers hold while its decode ones do not), all four aggregate
  denominators, the MTP-2-versus-MTP-3 reconciliation that keeps 158 from reading as a regression, and the snapshot
  note that the count grows while the statistics do not (1,400 rows: prompt p50 74,381; 1,417 rows: 74,066).


- **Checked the "did the forced power cycle write those records?" question at register level, and corrected two of
  my own claims** ([notes/incident-2026-11-03/README.md](notes/incident-2026-11-03/README.md)). All 18 records pulled
  per boot: constant `MISC`/`PPIN`/`SYND`, bank 5, `fatal/ProcessorError`, core 65 — but a **different `ADDR` every
  time**, the failing **SMT thread alternating** (IPID `...29a00` on CPU 17 vs `...29b00` on CPU 113) and two
  MCi_STATUS variants, which is what 18 distinct faults look like and not what one stale bank re-logged after a warm
  reset looks like. Also corrected: the record `TIME` 17–18 s before boot does **not** tie a record to its own death
  (POST-time either way) — the register content is the discriminator. And: "the AER counters don't move at idle" was
  wrong — this boot carries **42 APEI GHES `corrected` / `PcieError` records**, including two with no request in
  flight, and the Monitor's 1 Hz differ caught the 04:06:08 one. Why the BMC shows nothing: the SEL is full
  (`0 bytes free`), and this BIOS reports PCIe errors to GHES/WHEA whether or not it mirrors them into SEL — hence
  the operator command list, including `sel elist | grep -iE "chassis|power|reset"`, which lines the forced
  operations up against the 18 death times without any interpretation from me.

- **The AER signature says the riser board, not the cards — and clearing counters now would only destroy it.**
  Per-node counts: bad packets sit on the **switch upstream ports** of the two riser chains (`c4:00.0` BadTLP 77;
  `04:00.0` BadTLP 50 + BadDLLP 2) while the **root ports count replays** (`c0:03.1` Timeout 62, `00:03.1` 7) —
  the same link seen from both ends. The two cards on the other root-port pair (slots 1, 3) read **zero**, and the
  operator confirms slots 6 and 8 share one extension board. Measured rate, one boot, 19.7 min idle: slot 8
  +0.15/min, slot 6 +0/min (quiet since 03:23, still at 16.0 GT/s), slots 1/3 zero. `reseat-check.py` now saves the
  named per-node split and prints growth as **correctables per minute**, because totals are per boot and cannot
  cross a reseat (also fixed: an inner `nb` shadowed the card map, so the diff died on the second card).

- **Also: no duplicate identity column, and the two PCIe conditions separated further.** With an older in-serve
  build (no `slot` in its payload) the row printed `card3 card3` — headline and driver column both the driver
  name; the driver cell is now blank in that case rather than repeating itself. Meanwhile the Monitor's event list
  caught card4's chain (**slot 8**) adding `BadTLP` at 04:51:38, :49 and :52 with no request in flight — its
  correctables went 56 → 59 → 63 this boot, while slot 6's 144 sit quiet. So the reseat targets the downgraded
  uplink in slot 6, and it will not address a chain that trains at full width and speed and still racks up
  correctables.

- **PCIe columns: seven named grid areas, sized from measured string widths, plus a header row.** The `slot`
  label had made each row emit seven children into a six-track grid — CSS grid stays silent and wraps the extra
  child onto a new line, so `+0 this window` dropped under the row and everything looked mis-sized. The row is now
  `"slot drv chain link cnt who win"`, only `chain` and `who` flex (a counter list may wrap, a BDF path or a link
  speed may not), the fixed tracks are sized from the longest strings this box actually produces
  (`chain` 244px → 16em, `link` 226px → 14.5em, `cnt` 234px → 15em, `win` 109px → 8.4em), single-line layout is
  claimed only above ~1360px, and two-line/three-line forms below that keep all seven areas. A header row on the
  same grid labels the columns. `tests/render-monitor.mjs` now fails if any row fails to fill all 7 areas —
  the structural check is the point, since **there is no browser on this box** to photograph the result.

- **Cards and PCIe rows are now listed in physical-slot order, and numbered `#1..#N` by it**
  ([notes/webui.md](notes/webui.md)). The headline of each card is its firmware slot (`slot 6`) with the driver
  name underneath (`card2 · #3 in slot order · PCI c6:00.0`), the chain rows lead with the slot too, and a new
  mapping line prints both numbering systems in one row: `#1 slot 1 card3 GPU 03:00.0 32.0 GT/s ×16 · #3 slot 6
  card2 GPU c6:00.0 16.0 GT/s ×16 of 32, 144 corr …`. Three rules hold it together: `cardN` is kept as the join
  key for the history ring (renaming it would mis-plot every waveform), slot sorting is **numeric** (this box's
  table is `1, 1-1, 2, 3, 3-1, 4, 6, 8, 10` — string order puts slot 10 second), and the order is computed once
  on the server so the API, Cards, PCIe and About cannot mean different things by "#3". Found while doing it: a
  test that asserted `gpus[0]["busy_pct"] == 87` was quietly depending on enumeration order, and `max_speed` was
  built from `_num()`, which answers "is this a number" — the field the page prints as a speed held `True`.

- **The Monitor now names where each card physically is, and what to do when the serve is gone**
- **The core-65 hammer finished clean: 45 min, 1.32 trillion integer iterations, no new kernel record.**
  `tools/core-hammer.c` ran its full 2,700 s pinned to CPU 17/113 (physical core 65) and exited normally at
  04:45:50; `journalctl -k -b 0 --since 04:00` contains no fatal record and no machine check. Stated narrowly:
  CPU-only integer load on the suspected core does not reproduce the death in that window. It does not clear the
  core either — every real death happened under GPU work (long-context prefill, four cards at their power cap,
  PCIe traffic), and the cards idled at a few percent throughout. The next discriminator has to carry the
  platform load: the same hammer while the serve is taking real long-prefill traffic.

  ([notes/webui.md](notes/webui.md), [notes/incident-2026-11-03/README.md](notes/incident-2026-11-03/README.md)).
  `card2` is a driver-assigned name for this boot; `/sys/bus/pci/slots/` gives the chassis fact, and the join has
  to run against the chain because the firmware names the slot at the card's **switch upstream port**, not at the
  GPU endpoint: card3 slot 1, card1 slot 3, **card2 = `0000:c6:00.0` = slot 6** (the chain with the 16.0 GT/s
  uplink and 144 correctable events — the one worth reseating), card4 slot 8. Card rows print
  `card2 · PCI c6:00.0 · slot 6`, chain rows carry a `slot 6` chip, and `tools/reseat-check.py` snapshots the
  whole identity table (`--save` before pulling, `--diff` after booting) reporting missing/new cards, slot
  changes and per-node link changes, with its two caveats attached: AER counters are per boot, and negotiated
  speed is all sysfs gives an ordinary user — the BIOS's target speed needs root. Also new: when the serve stops
  answering, the page prints the error **plus the command that brings this launch back** (assembled from the
  launch's own meta file), and `--journal-attach` lets the standalone Monitor read the merged journal read-only —
  which is how 100 rows of the dead launch, including the 242,882-token request, stayed on screen through the
  04:36 window when `:8080` refused connections for minutes while its pid lived on. Two traps found on the way,
  both caught by the render harness: `launch_hint` ran before the meta file was read, and the new `const where`
  sat below its use in `gpuCard` — a TDZ `ReferenceError` swallowed by the page's `try/catch` that blanked the
  Cards panel.

- **The operator's IPMI run: PSU2 answered, the SEL lost its 3,639 records, and my microcode claim corrected**
  ([notes/incident-2026-11-03/README.md](notes/incident-2026-11-03/README.md)). `sel info` shows
  `Last Add Time 02:50:11` — 9 s before the last death's BERT `TIME 02:50:20`, so the BMC **was** writing at the
  death — but `sel elist` could not enumerate entry 0 on a 100%-full log, so the `sel save` before `clear` captured
  nothing and the records are gone: a full SEL is not just "no room", it can be "unreadable", and `100% used` with
  `Overflow: false` is the state to catch early. `PSU2 Power In 16 W` settles the standby-vs-dead question — AC is
  alive there, it is simply carrying nothing. And I was wrong that the box is three microcode revisions behind: its
  installed `microcode_amd_fam19h.bin` is the same file as upstream's and contains `0x0a101253`, while the loader
  runs `0x0a101158` on all 192 threads without complaint — AMD gates patches by CPUID/patch-level and the BIOS applies
  its own, so the lever is the vendor BIOS/AGESA, not the package. Also sharper locality: core 65's CCD is CPUs
  `16-23,112-119`, and 18/18 records name only threads 17/113 — never a CCD sibling — which fits one bad core better
  than one bad rail.

- **`tools/core-hammer.c`: a test that can settle the CPU-vs-platform question in one sitting**
  ([notes/incident-2026-11-03/README.md](notes/incident-2026-11-03/README.md)). Pins the whole process to a sibling
  pair (default `17,113` = physical core 65, verified by `taskset -pc` and `ps -L`) and drives eight independent
  integer chains — no FP, no allocation, no syscalls in the loop — because the SMCA bank in all 18 records is `EX`,
  and each bank names its own block, so FP or memory pressure would blur which unit is being asked. Heartbeat
  flushed and **fsynced** once a second, since the run's success condition is the box resetting underneath it: the
  last fsynced line is then the record of how long it ran and how far the arithmetic got (~490 M iterations/s across
  the pair). Written up with the three possible outcomes, including the one that redirects the investigation: a
  machine check naming a *different* core moves the suspicion back to the platform.

- **The deaths have a record after all, and it names one CPU core** (`serve/webui.py`, `serve/web/`,
  `tools/journal-pcie.py`; [notes/incident-2026-11-03/README.md](notes/incident-2026-11-03/README.md)). The firmware
  writes one record per crash into ACPI **BERT** and the kernel replays it at the next boot — `journalctl -k` needs
  no root, and I had been asking the operator for IPMI reads while this was sitting in a log I could open. 18 of 18
  boots in the journal (2026-11-01 20:36 → 2026-11-03 02:50) carry one, each `TIME` 17–18 s before its boot, each
  reading `fru_text: ProcessorError`, `severity: fatal`, `Machine Check Bank 5` with the uncorrectable bit set, and
  an IPID that the kernel's own SMCA table resolves to **`execution_unit`**. The CPU is always **17 or 113**, and
  sysfs says those are the SMT siblings of **one physical core (core_id 65)** on an EPYC 9654 — so 18 deaths, one
  core. The Monitor now says this out loud instead of coming back green: `last_death` / `deaths` in the payload and a
  red line naming the block, the core, the time and how many such records survive (`execution unit ×12 · core 65
  ×12 · fatal ×12` for the last 12 boots). Supporting lookups, each one a place a naive version goes wrong:
  `smca_bank()` (IPID → block name, kernel's masks), `core_of()` (logical CPU → physical core and SMT siblings), and
  a per-boot scan instead of `-b all`, which measures 55 s against this box's 517 MB journal. Also recorded: the box
  runs microcode `0x0a101158` while linux-firmware's `microcode_amd_fam19h.bin` carries `0x0a101253` for this family,
  and the PCIe AER/Gen4 thread is demoted to a chronic side condition — real, still worth fixing, not what killed the
  box 18 times.

- **Serve restarted at 03:21 to pick up the panel fix; the restart turned into a clean AER experiment** (244 checks;
  [notes/incident-2026-11-03/README.md](notes/incident-2026-11-03/README.md)). A serve restart neither re-trains PCIe
  links nor zeroes the counters, so before/after is a pure launch delta: card4's chain **17 → 28**, card2's
  **144 → 144**, card1/card3 **0 → 0**, and the c6 uplink still at 16.0 GT/s. Two corrections follow — **every event
  ever counted here is on the two chains whose root port is `xxx:03.1`** (`00:03.1`, `c0:03.1`), while the
  `00:01.1`/`c0:01.1` chains have never counted one, which localizes the suspect hardware rather than describing a
  mood; and the 144 on card2's chain belongs to the **02:50 cold boot and its link training**, not to model loading,
  since this launch added zero there. My own downtime: relaunching with `STOP=1` stopped and **exited** (that flag is
  stop-only), so the box had no serve from 03:10 to 03:21 while I waited for health — the script now says the stop
  was the whole command. And a real bug the restart exposed: `busyNow` was declared below the note that uses it, a
  temporal-dead-zone `ReferenceError` caught by the page's own `try/catch`, which showed up as the PCIe and request
  sections silently not rendering while string tests passed. Declaration order is now asserted, and
  `tests/render-monitor.mjs` prints the page's notice bar and exits non-zero on a page-reported error or zero rows.
- **The first loaded PCIe test on this box: one request, sampled at 10 Hz around it** (`tools/probe-load-link.py`;
  [notes/incident-2026-11-03/README.md](notes/incident-2026-11-03/README.md)). Sent at 03:33:54 with `running 0 /
  waiting 0` confirmed first: **`c4:00.0` and `c0:03.1` stayed at 16.0 GT/s ×16 in 21/21 samples** while the other 14
  nodes on all four chains held 32.0, AER moved **+0**, and card1's busy went 3 → 43% so the cards genuinely stepped.
  So no renegotiation attempt, and the two shorted nodes do not follow the other chains' idle behaviour. Equally
  explicit about the limit: 59 prompt tokens is a few kilobytes across the bus — the traffic that moved those counters
  on 11-02 was long-prompt prefill — so this rules out neither a marginal hop nor a driver choice. The launch now
  carries exactly one synthetic row (`chatcmpl-8fba340fe00c9784`), named so nobody averages it in.

- **60 s of link sampling says card2's Gen4 uplink is not power management** ([notes/incident-2026-11-03/README.md](notes/incident-2026-11-03/README.md)).
  With the serve up and nothing served, `c4:00.0 ↔ c0:03.1` held **16.0 GT/s ×16 for 30 samples with one distinct
  value**, while its own endpoint, the switch downstream port, and card4's structurally identical upstream port all
  held 32.0 — a power-management sag takes links down together, as the parked case demonstrably does (all four chains
  at 2.5 GT/s). So the panel stopped explaining it: the muted `idle, max ×16` label stays, and the box note now states
  the test instead of a verdict — still short while the cards work means a link fault.
- **Relaunched, and the PCIe panel now distinguishes a sagging link from a broken one** (243 checks;
  [notes/incident-2026-11-03/README.md](notes/incident-2026-11-03/README.md)). The serve came back at ~03:09 and the
  journal did its job: the Monitor reopened holding **100 rows from the dead launch**, newest first — the 242,882-token
  request, `shared ×2.1` — with `preemptions_total` and `shared_decode` live on the new build. What the counters said
  ten minutes in, with no user traffic yet: card2's chain **144 correctable** (`BadTLP 77`, Timeout 65 — 80 at the
  switch upstream port `c4:00.0`, 62 at the root port `c0:03.1`), card4's 17, card1 and card3 **zero** — and
  **card2's switch uplink has renegotiated to 16.0 GT/s ×16** at `c4:00.0` and `c0:03.1` while its endpoint and
  downstream port still read 32.0. First sighting of that out-of-pattern condition on this box. Recorded without a
  causal claim, alongside the two shape facts: AER counters are **per-boot** (the kernel zeroes them at enumeration, so
  11-02's 39/12/0/0 is history, not a baseline), and the accrual happened during the launch, not during idle — 45 s
  later at 3% busy the totals had not moved. The panel fix: `degraded` used to colour a chain red whatever the box was
  doing, and both of this machine's idle states trip it — no context open means **D3hot and 2.5 GT/s on every chain**,
  serve-up-but-idle means **Gen4 at 3% busy** — so the page now says which it is (`parked`, `idle`, or below-maximum
  **while work is running**, the only one that turns to danger), with the alarm tied to `running > 0` or a card
  ≥25% busy.

- **Another death at 02:50 UTC on 11-03, under two minutes after the largest prompt this box has ever completed**
  ([notes/incident-2026-11-03/README.md](notes/incident-2026-11-03/README.md)). Boot at 02:50 ending a 15.7 h
  uptime; serve not restarted since. The journal carried the last minute: five completed requests with prompts of
  60k–**242,882** tokens (previous record 240,067), four in flight at once, last fsynced write 02:48:2x. Same shape
  as 11-02's corrected PCIe story — long-context traffic, then a death with no kernel message — and stated as that
  coincidence and no more, because what would decide it is unreadable from here: no BMC access, so no SEL for this
  boot, no fresh AER counters, and the two-2600 W-supplies-on-one-PDU-with-one-outputting-0-W question still open.
  Worth noting what did work: the 1,435 rows survived, and they are what the new row layout was verified against —
  rendered offline while the box was down.

- **Request rows reordered to lead with prefill and decode speed, with the clutter dropped** (`serve/web/monitor.js`,
  `monitor.css`, `monitor.html`, `serve/webui.py`; [notes/webui.md](notes/webui.md) "What a request row leads with").
  The row used to open with what the monitor knew about itself — a 29-character id, a wall-clock, `engine record` —
  while the two speeds sat at the end of a comma run behind "no endpoint in its stats". Now: the request's own
  **prefill and decode tok/s at 21 px**, then `242,882 → 257 tok`, then the supporting line (first token, prefill,
  decode, total, id). Dropped: the endpoint apology (the endpoint line exists only when a row has an endpoint),
  `engine record` / `stream` / `JSON`, and the state tag on an ordinary row — 1,429 of 1,429 engine rows here read
  `completed`; the marks that stay are `preempted ×N` and `hit max_tokens`. Added: **`shared ×N`**, the mean number
  of requests in flight across that row's own decode span, because the journal says 158 tok/s alone against 119 at
  two and 23 at three — a decode rate with no concurrency beside it is a speed and a guess welded together. Three
  rules tested: mean across the span (midpoint sampling gave 361 "alone" requests at 137 tok/s), the window anchored
  at END minus `decode_s` (the two paths do not share a clock origin), and computed at read time so it is never
  journalled. Same fix caught a lie the page had been telling: an engine row's `wallclock_s` is `inference_time` and
  excludes the queue, while its `first_token_s` includes it — a real row printed `first token 21.84 s · wall 10.78 s`
  — so the row now reads `first token 21.84 s (12.32 s of it queue) … all in 23.10 s (queue included)`, the wall card
  and the detail fact sum the same way, the note says which sum it is, and the old wrong sentence is asserted absent.
  New tooling: `tools/monitor-fixture.py` plus fixture mode in `tests/render-monitor.mjs`, because the rows leave the
  live serve's memory in a minute and the journal keeps them — and it runs with the box down, which is when they
  matter most. Suite at 240 checks.

- **What one stream really decodes at, answered off the journal instead of a window** (1,400 completed real requests,
  13.8 h, 301 minutes with traffic; [notes/context-262k.md](notes/context-262k.md), "Per-stream decode"). A stream with
  the box to itself: **157.7 tok/s** median (n=274, never shared across its whole decode window). A request as a user
  experiences it: **60.8 tok/s** median (mean 75.7, p10 8.7, p90 163.0). The ladder between them: 157.7 alone → 119.1 at
  two in flight → **22.8 at 3–4** → 15.6 at 5–6, with 32.7% of active seconds spent alone and 31.8% at 3–4. Two findings
  inside that: single-stream decode is nearly **context-independent** on this model (161.9 under 20k → 140.3 above 160k,
  −13%, because decode here streams MoE weights and attention's KV read is not the dominant cost), and the cliff is
  **2→3 streams, a 5× drop** — with NBT=8192 and 50–170k prompts a third long prompt turns engine steps into ~1 s
  prefill chunks that credit each stream once per step, so it is a chunking/scheduling cost no decode kernel touches.
  Also recorded: the definition trap that made the first answer wrong (bucketing concurrency at the decode window's
  midpoint called 361 requests "alone" and reported 137 tok/s; requiring never-shared gives 157.7, and every sane variant
  agrees at 155.7–156.1), the denominator question (16.6 tok/s aggregate over the wall-clock, 45.4 over active minutes
  only, 24.8 token-weighted, 60.8 median — quote the median for "what will my request feel like"), prefill read from the
  same rows via `timings.prefill_s` (median 7,911 tok/s, 7,238 above 160k), and the cross-check that 157 is not a
  regression: this launch runs MTP=2 at acceptance 2.0–2.4 against the release gate's MTP-3 at ~3.1 tokens a step — if
  single-stream decode is ever wanted back, the knob is drafter depth, not the attention path.

- **"Isn't one PSU supposed to be the standby?" -- fair, and it is settled by one number we no longer have on file**
  ([notes/incident-2026-11-02/bmc-sensors-watchdog-psu.txt](notes/incident-2026-11-02/bmc-sensors-watchdog-psu.txt)
  §5e, with §5c's "this settles it" softened accordingly). Two 2600 W supplies prove the hardware is N+1-capable, not
  what policy is configured: hot standby and "cold redundancy" both leave the spare's output at 0 W on purpose. The
  discriminator is **`PSU2 In Voltage`**: ~240 V with 0 W out is a normal standby (then the questions become which
  policy and whether the BMC/BIOS redundancy setting is the intended one); **0 V is not a standby** — a standby
  always has AC at its input even with its output off. The `0.000 A / 0 V` readings cited earlier were taken live in
  that session but never stored in the capture, and this account cannot open `/dev/ipmi0`, so that is the one
  reading to re-take. Weak corroboration the other way: 3,639 SEL entries contain no `Redundancy Lost`-style record
  — but the SEL is full and rolling, and plenty of firmware never logs that, so it is a hint, not a verdict. Unchanged
  under either answer: both supplies share one PDU, so however healthy the standby, it loses input at the same instant
  as the active unit.

- **Both cords are on one PDU, which reopens the "not a mains event" conclusion** (operator; recorded in
  [notes/incident-2026-11-02/bmc-sensors-watchdog-psu.txt](notes/incident-2026-11-02/bmc-sensors-watchdog-psu.txt)
  §5d). Two supplies on one PDU, one of which outputs 0 W, is no redundancy at any level. It also weakens
  `sel-decode.txt`'s inference that the SEL's silence (no AC-lost, no power-off, no `Pre-Init` in 3639 records)
  clears a power cause: that silence rules out a **total** input loss -- the BMC stayed up, and the platform's own
  verdict is a reset while powered -- but SEL power records come from polling PSU registers on a seconds cadence,
  and those registers are poor instruments here (`AC Lost` reports presence, not AC). A tens-of-ms excursion taking
  four GPUs' PCIe links with it leaves no IPMI record. Load arithmetic to ask about, not assume: ~6-7 A at 240 V
  steady, ~+8 A for tens of ms on a synchronized four-card prefill step, more again at cold-start inrush. The
  questions that would settle the feed branch live outside the box: which PDU and is it metered/switched (its
  per-outlet history across the 05:2x / 08:xx / 11:0x boot clusters would be this incident's first external
  record), what else shares it, is there a UPS -- and moving one supply to a second circuit, which is the fix and
  the experiment in one, tracked by `.pcie_events` before and after.

- **Two 2600 W supplies, so PSU2 delivering 0 W is a fault and not a parked bay** (operator-confirmed; recorded in
  [notes/incident-2026-11-02/bmc-sensors-watchdog-psu.txt](notes/incident-2026-11-02/bmc-sensors-watchdog-psu.txt)
  §5c). A dual-2600 W chassis is N+1: each unit carries the box alone, which is exactly the 52-62% case measured in
  §5b — so the box has run without redundancy through all fifteen resets of the day. The sensor trap worth naming:
  `PSU2 AC Lost ... ok / Presence detected` reads like a clear bill of health, but that sensor's *reading* is
  presence, not the AC feed, so it cannot separate "cord unseated / circuit dead" from "PSU2 dead" — and the SEL is
  silent about PSU2 entirely (it is full of TR2/TR3 flapping). Action order for the operator: look at the back of
  the box (two cords? separate circuits? two cords on one PDU is not redundancy either), `fru print` for the ratings
  and a `sdr elist` under load (a healthy pair should split ~700/700 W at this box's ~1.4 kW), then swap bays if the
  cords are good — follows the unit → RMA, follows the bay → backplane/feed. Fixing it is also the only cheap
  discriminator for the incident's "electric" branch: if the correctable `BadTLP` events at `c4:00.0`/`04:00.0` thin
  out with the load and transient step halved, that branch gains; if not, it weakens.

- **The supply is 2600 W, which removes the electrical argument for a cap** (operator-supplied rating, recorded in
  [notes/incident-2026-11-02/bmc-sensors-watchdog-psu.txt](notes/incident-2026-11-02/bmc-sensors-watchdog-psu.txt)
  §5b). Redone with measured load: 1,176 W of GPU (4 × 294 W averaged) plus ~100-400 W of platform is **~52-62% of
  one unit at steady state**, ~85-90% on a worst-case synchronized idle→prefill step (~+2 kW), and the chassis' own
  budget — 4 × 300 W PPT = 1,200 W of GPU — is written to sit on a single 2600 W supply. So the "no cap"
  recommendation now rests on thermal and throughput grounds only, and what survives from the PSU finding is
  narrower: **no redundancy** (PSU2 present, standby, 0 W out), the open physical question of whether a second cord
  is seated and on which circuit, and the note that BMC PSU registers are status rather than metering (6.4 A at
  240 V against a reported 208 W output is inconsistent).

- **Is it safe, and would a power cap buy anything?** Measured before recommending, and the answer is no (see
  [notes/observe-2026-11-02.md](notes/observe-2026-11-02.md), "is this safe"). 90 s at 1 Hz against the published
  envelopes: every card averages **293-294 W into a 300 W PPT** — `power1_cap` sits at its vendor default (range
  210-330) and this guest installs no cap service, so the wall is already there; "uncapped" in older notes meant
  the *average* is pinned at the cap while short transients exceed it. Junction 89.0 / 102.3 / 99.3 / 98.4 avg
  (worst peak 105) against crit 110 / emergency 115; mem 83.9 / 85.2 / 81.6 / **94.4** (worst peak 96) against crit
  108 / emergency 113 — no sample in any window today crossed either. The deciding measurement: **card2 runs
  2,798 MHz at junction ≥103 and 3,134 MHz below 100** — the DPM already trades ~11% of clock for temperature, so a
  lower wall deepens a tax already being paid instead of preventing one, and this repo's own 210 W gate numbers
  price a deep cap at **−25 to −33% of prefill** (5.2-7.2k against 7.7-9.6k tok/s) — today's exact bottleneck.
  Recommended first, both root-only writes: raise `fan1_target` (fans run at 4.0-4.6k of `fan1_max` 5000, and
  card4 runs 4435 while holding the hottest memory on the box) on card4 and card2 and re-read — if card4's mem
  falls, airflow; if it does not, the memory-side interface; and if card2's clocks recover, that is free
  throughput. Keep a cap (270 W, not 210) for a real trigger: mem over ~103 sustained, junction ≥106-108 across the
  pack, or peak draw correlating with the PCIe story.

- **card4 was never the hot card: `temp1` was the wrong sensor** (227 checks). Started as "why does one card sit
  10 °C hotter" and the answer is that the panel read `temp1_input`, which on these cards is `edge`, and there are
  three sensors. 180 s at 1 Hz under real traffic, four cards at **291-293 W each** — cards 1-4: edge 68.0 / 67.8 /
  66.2 / **77.3** °C, junction **89.7** / **102.4** / 99.4 / 99.1, mem 84.8 / 86.0 / 82.7 / **95.7**. So card4's die
  matches card3's while its **GDDR7 runs 10-13 °C above the pack**, card2's die is the genuinely hot one (102.4 avg,
  106 peak against `crit` 110), and card1 is best on both at the **lowest fan duty** (180/255 vs 192/193) — the fan
  map follows junction, so a card with a healthy die does not spin up for its memory. Same SKU/revision/VBIOS
  (`1efe:0058`, rev `c0`, `113-EXT127429-001`), same mclk, same power: not identity, not workload, not a calibration
  offset (idle has them all in the pack). Surviving candidates: local airflow over that card's memory side vs its
  memory-side thermal interface, and a software discriminator that cannot settle it alone — the log names the five
  measurements that would (idle series, cool-down slopes, BMC inlet/slot/fan sensors, physical slot inspection, a
  one-card memory-bandwidth load). Monitor now reads temperatures **by label**, puts junction on the headline with
  its own `crit` as the axis (colour only in the last few degrees — these cards normally sit 90-106 °C at crit
  gives mem a wave on its own published `temp3_crit` (108 C, emergency 113 -- corrected mid-investigation: memory does publish limits, and grading it by the die's 110 is wrong in both directions), keeps edge in text,
  rides fan rpm/duty
  along, and labels the headline from whatever the running build actually reports (`junction`/`edge`/`temp`) so a
  new page cannot name a sensor an older serve never read. Also fixes a live bug in the sampler that wrote this:
  a late-bound closure made all four cards read one card's hwmon, which is why the first table looked like four
  identical cards. New note: [notes/observe-2026-11-02.md](notes/observe-2026-11-02.md), the day's observation
  log — traffic shape, the preemptions, the AER correlation, and this.

- **Real traffic went through the box, and it corrected two things written an hour earlier** (218 checks).
  `tools/watch-live.py` (new) samples a live serve — gauges, live rates, per-card sensors, PCIe chains, request
  rows — and **never sends a request**, because measuring someone else's concurrency by adding your own ruins the
  number; the suite compiles it and asserts it builds no request. Under 4-5 concurrent real streams (prompt p50
  **53,855** tokens, p95 149,913; generated p50 403): first token p50 **8.5 s**, p95 **25.1 s**, max 35.6; each
  request's own decode 11 / 33 / 116 tok/s (p10/p50/p90); engine step interval p50 **951 ms** = one 8192-token
  prefill chunk; aggregate prefill from the engine's own rows **7,638 tok/s** (inside the 6.8-9.1k synthetic band);
  running p50 4 of `NSEQ=32`, waiting max 2, **preemptions 0**, KV 48-74% — so, again, the queue is a prefill
  queue, and real mixed lengths hold 4-5 in flight where synthetic ≥30k loads peaked at 2. Two corrections:
  (1) "serving traffic does not move the AER counters" — it does, if the traffic is long-context: **6 correctable
  BadTLP in 34 minutes**, all at the same two switch upstream ports, 5 of them while a 72k-144k prompt was
  prefilling, each matched to the requests in flight by journal-row overlap (`started_at … +wallclock`); a burst
  of short requests still moves nothing. What counts as out of pattern is now an uncorrectable, a renegotiated
  link, a zeroed counter, or an event with nothing in flight. (2) the live per-second rates on the Monitor alias
  against the step cadence under this load (per-stream p50 1.8 tok/s while the same requests average 33 end to
  end, because vLLM credits tokens per ~1 s step) — the per-second sparkline is an activity trace, not a rate to
  quote. Also recorded: card4 sits at **76-78 °C** against 64-68 °C for the other three at similar draw, and the
  serving power band is 111-491 W a card, not the 288-334 the steady-state concurrency table implies. Notes: a
  "Real traffic through it" section in `notes/context-262k.md`, a corrected AER section in the incident note, and a
  per-card temperature bullet in `notes/native-4xr9700.md`.

- **Kept watching, and the load crossed a line: the first preemptions this box has ever counted** (221 checks).
  Over 300 one-second samples: running p50 6 (max 8), waiting up to 4, KV pool p50 80.3% with **13 samples over
  95% and 2 over 99%, max 100.0%** — and `vllm:num_preemptions_total` went 0 → 1 → 2. The journal shows who paid:
  the two longest prompts in it (157,542 and 159,950 tokens, 14:24:39 and 14:29:27), each with `preemptions: 1`,
  first token **20.9 s / 30.2 s**, their own decode down to **14.8 / 3.4 tok/s** (the second generated 129 tokens
  in 60.8 s). That is the pool arithmetic, not bad luck: **540,202 pool tokens ÷ 160k = 3.4 contexts**, while
  `running` sat at 6 with prompt p50 78k. So the capacity statement for long-context work is *pool ÷ prompt*, not
  `NSEQ=32`. Reading the whole session in 10-minute buckets (385 journalled rows — the Monitor keeps 100):
  aggregate generation stays at **39-64 tok/s** while first token p50 goes 5.6 → 11.5 → **26.1 s** (p95 48.9 s) and
  per-request decode p50 goes 163 → 18.3 → **12.2 tok/s** — the prefill-bound regime stated out loud: past the
  pipe's ceiling, concurrency is paid for in latency, not bought with throughput. The Monitor now shows
  **`N preempted since launch`** beside the window count (`live.preemptions_total`; a real 0 stays a 0, an older
  build that omits the counter stays a dash), because the window count alone would have shown `0` for the whole
  afternoon. Cards steady, not drifting: 100% busy, 2.5-3.4 GHz, 110-534 W, and card4 holding **77-78 °C against
  66-69 °C** across 120 samples — an offset, not a trend. Two more AER events landed (14:30:39, 14:32:11, both
  `04:00.0`), **9 in ~55 minutes** of real load, both on the hot card's chain; still no uncorrectable, no
  renegotiated link, and the box is still up from 11:07.

  browser on demand is the part that never worked.

  configuration here; 95 °C is a fault anywhere). The `read_gpus` docstring also carried a claim this day
  disproved — that a compute context is what makes the attributes answer; they refused with nothing running and
  answered with the launch holding all four.
- **The native install recipe now says what is actually fetchable** (`README.md`, `notes/native-4xr9700.md`,
  `setup.py`), and the upstream sweep that found it is written up in [notes/vllm-0.33.md](notes/vllm-0.33.md).
  Checking "is there a new vLLM, should we follow" turned up a broken step in our own quickstart: the ROCm wheel
  index is per-commit and old pins expire upstream, so `wheels.vllm.ai/rocm/5df63a72…/rocm723/` -- the build this
  box fetched -- 404s as of 2026-11-02, and vLLM 0.33 renames the flavor `rocm723` -> `rocm72`. `setup.py
  --check`'s hint was worse: it pointed at `download.pytorch.org/whl/rocm6.4`, a torch line that would not load
  libr9k at all.
  On upstream itself: **vLLM 0.33.0** (tag `4ba787ec9`, 2026-11-01) is 107 commits past the image pin `e4a5b5537`
  and needs **no plugin change** -- the audit covers all 63 `from vllm…` modules and 91 symbols in `r9700_vllm`,
  `tests/test_integration.py` is ALL OK (34 checks) in a parallel `~/venv-r9700-033` running `vllm==0.33.0+rocm72`
  over the same torch `2.13.0+git733fca1`, triton `3.8.0+git669b31ac` and the same `libr9k.so`, plus
  `test_ple_int6` and `test_cache_shapes` ALL OK -- while **`main` cannot be followed yet**: `#64110` renames
  `models/qwen4_exp/amd/indexer_qsa` and `models/qwen4_exp/common/qsa_cache`, which two of our imports read.
  Not adopted: 0.33.0 carries one change that touches our numbers (`#60084`, 32-bit buffer addressing on the
  `TRITON_ATTN` fp8 KV views). The gate ran that same day and came back **level**: probe32 at three protocols
  (-0.4%), the 60k/120k/180k retrieval ladder (-1.3/-0.9/-0.6% prefill, needles found), GSM8K 98/100 + needle 3/3,
  `sanity_stress` 0 bad of 9,390 at conc 33/48/64 and with 24k prefills first, a 1,505 s 16-client soak with 882
  requests, 0 errors and VRAM flat to 0.01 GiB -- all against the same box and recipe measured hours earlier, and
  with `set_triton_ptr_range` worth nothing measurable on our path. The launch that served it died in a platform
  reset at 09:39:21 mid-request with zero tracebacks in 8,584 log lines.
  The call, same day: **not following.** No measurable gain, nothing in the release touches what we run, and the
  RDNA4 items that do carry numbers (`#62799`, `#57861`) are still open PRs while the rest are main-only fixes we
  do not need; BetterBench never ran because the box reset four more times that morning. `~/venv-r9700-033` and its
  caches stay in place as a ready-made re-measurement (command in the note), where `amd-aiter` would move
  `0.1.24.post1` -> `0.1.26` and `orjson` is a new hard dep. Staying has one consequence worth naming: no 0.32-era
  wheel index is live any more, so **`~/venv-r9700` is the artifact of record** -- keep it, don't plan to rebuild
  it. The one item with a two-digit R9700 win in it, `#62799`, was measured rather than argued about
  (`tuning/skinny_probe.py`): on our per-rank decode shapes the graph-replay floor is 4.88 us and a 128x128 matmul
  12.12 us, hipBLASLt does the 2.62 MB router GEMM in 15.0 us, and the HC GEMMs are already off hipBLASLt in decode
  -- the whole recoverable envelope is ~2.2% of a step at best. Declined; see the note's "Measured, so we do not
  chase it" section, which also records that `R9K_ROUTER_MAX_M` above 8 is a loss and that the served router's bf16
  cast costs ~1.0% a step.
- **The Requests card says why the queue is waiting** (`serve/webui.py`, `serve/web/monitor.js`,
  `serve/web/monitor.html`). vLLM 0.32 publishes `vllm:num_requests_waiting_by_reason`, and the line is now
  `N waiting · M for scheduling capacity · K deferred`. Its HELP text says "'capacity' = waiting for scheduling
  capacity; 'deferred' = deferred by transient constraints (LoRA budget, KV transfer, blocked status)"; what the
  code assigns (`v1/metrics/loggers.py:1150-1159`, `v1/core/sched/scheduler.py:2947-2948`) is
  `capacity = num_waiting_reqs` and `deferred = num_skipped_waiting_reqs` -- so "capacity" is a name for the queue,
  not a claim about KV blocks. Which is the whole point on this model: eight ~30,000-token prompts on the standing
  262k launch held `running 2 / waiting 6 / capacity 6 / deferred 0` with the pool 8.8-10.2% full, six requests
  waiting for a slot in the schedule while the pool sat nearly empty. A build that publishes no reason labels
  reports the split absent, not zero (two checks in `tests/test_webui.py`).
- **Speculation carries a number with a ceiling the eye can check**: `accepted_per_draft` =
  `spec_decode_num_accepted_tokens_total / spec_decode_num_drafts_total`, which cannot exceed 2.0 at MTP=2
  (`v1/spec_decode/metrics.py`: `observe_draft` adds one draft and at most `num_spec_tokens` accepted a step).
  Measured 1.50 and 2.00 in poll windows on the 262k launch, 0.90 over the whole run.
- **The five headline cards are drawn, not screenshotted** (`docs/monitor-cards.py` →
  `docs/r9700-stack-monitor-cards.svg`, + `tests/render-monitor.mjs`). A README image lands inside github.com's
  ~980 px column, so the 1688 x 1953 Monitor screenshot renders at 0.58 scale and its text is unreadable; cropping
  it into a wide strip makes each panel smaller, not larger, because the column is the limit for the whole strip.
  The figure is drawn to the column instead (1000 px, five cards in two rows), every line measured against its own
  font size and wrapped, with any line that still cannot fit reported as a warning instead of leaving the canvas.
  `tests/render-monitor.mjs` runs the page's own `monitor.js` unmodified in a stub DOM against a live serve and
  prints what the cards actually render -- the JS and its payloads, not CSS, fonts or layout.
- **`bench/capture-cards.py`: the sampler that produces that figure.** It fires N concurrent long prompts, polls
  `/api/status` once a second, keeps the whole payload of the poll with the longest waiting queue, and hands that
  file to the drawer -- so the figure is one measured poll rather than a hand-picked second, and the poll is
  committed beside the figure (`docs/r9700-stack-monitor-cards.json`) so the picture can be re-drawn with no serve
  in the loop. Prompt length is calibrated by measurement: one cheap request decides the word count, because this
  filler costs 24.3 prompt_tokens a repeat and a word count landed 3x off (46,165 repeats came back as 93,544
  tokens). It replaces the ad-hoc `/tmp` script that a reboot deleted mid-run.

### Fixed
- **The native launcher's `MAXLEN` default was 32,768 on a box whose ledger p99 prompt is 245,792 tokens**
  (`serve/native-flashnext.sh`, `README.md`, [notes/native-4xr9700.md](notes/native-4xr9700.md)). README's own
  "what this box runs today" line has always spelled `MAXLEN=262144`; the launcher defaulted to 32,768; nothing
  compared them, and the failure is silent -- every logged launch on this box came up at 32,768, including the
  one `setup.py --launch` started with only `WEBUI=` given. The ledger says the cap was refusing four requests
  in five (1,483 rows, max prompt 262,059 tokens, p99 245,792, 1,195 at or above 32,000). The default is now
  262,144, the value the checkpoint declares (`text_config.max_position_embeddings`), and it costs nothing in
  KV: measured 540,202 pool tokens and `Maximum concurrency for 262,144 tokens per request: 2.06x` against
  497,588 at 32,768, because sizing is bounded by `NBT`, not `MAXLEN`. Verified live: 140,401-token prompt →
  200 in 18.5 s; ~300k-token prompt → 400 in 0.8 s naming the 262,144 limit.
- **`journal-pcie.py` had never counted the busiest AER source on this box.** Its BDF patterns matched `\d{2}`
  for the bus number, so every port whose bus is spelled with a hex letter -- `0000:c4:00.0`, the switch
  upstream port carrying slot 6, the one with 55 BadTLP in sysfs -- matched nothing, and the tool reported a
  fraction of the events while the sysfs counters said otherwise (boot `5ec7e479`: 105 lines reported for what
  the corrected pattern counts as 187 records, `c4:00.0` BadTLP 49 + BadDLLP 1 and `c0:03.1` Timeout 26 among
  them). It also raised a `ValueError` traceback on `--boots 4`, the spelling its own header suggests; argparse
  now, with `4` / `--boots 4` / a usage line. Both pinned by `tests/test_journal_mca.py` against a captured
  real record block (a regex that quietly stops matching on a crash record answers "no machine check" about a
  crash that happened, which is the worst possible way for this tool to be wrong).
- **"tokens per engine step" was not a step size, on either card.** `vllm:iteration_tokens_total`'s own HELP text
  says "Histogram of number of tokens per engine_step", and `loggers.py:1273` observes
  `prompt_token_stats.computed + num_generation_tokens` -- but measured against a single request on 0.32.0, a
  4,893-token prompt produced 2 records (4,893 and 4) and a 29,969-token prompt produced 3 (29,969, 4, 1): a
  chunked prefill is credited in **one** record holding the whole prompt, while decode steps record individually.
  So the ratio tracks prompt size and sits above `--max-num-batched-tokens 8192` (29,969 in one record; window
  means of 9,621-14,999 seen here), and the page now calls it what it is -- "tokens per iteration record (prompt
  whole, decode per step)" with the measurement in the tooltip. The number also moved off the Speculation card,
  where "8,019.73 tokens per engine step" sat under a heading about MTP and read as "MTP accepts 8,020 tokens a
  step".
- **The README's card figure and its caption could drift apart, and did.** `tests/test_readme.py` re-draws the
  committed poll and compares it string for string, fails on the drawer's own overflow warnings, and requires every
  number in the alt text and every card number in the caption to be a number the drawn figure contains.
- **The README's 262k throughput row compared two different protocols.** It said "32 concurrent 300-token streams:
  1,186-1,257 tok/s", a wall-clock figure from the issuing process, and readers would compare it against the 32k
  recipe's `bench/probe32.sh` band of 1,574-1,598 and conclude the full context cost 25%. `probe32.sh` run on the
  262k launch gives 1,568.3 / 1,573.7 / 1,587.5 at the same protocol, so the real cost is nothing measurable; the
  wall-clock row is still there, labelled as wall clock from one process, and `notes/context-262k.md` says why the
  two differ. Same note fixes the launch provenance of the retrieval-ladder rows (measured with `NSEQ=4
  PREFIX_CACHE=1`, while the table implied the standing `NSEQ=32 PREFIX_CACHE=0` recipe).
- **`bench/needle_long.py` called a repeat run a prefix-cache hit.** The warm line ended in "(prefix cache)"
  whatever happened; this launch runs `--no-enable-prefix-caching` and the second prefill costs the same
  (60,061 tokens: 6.74 s cold, 6.73 s warm, 8,639 against 8,759 tok/s). The line now says which it was: a
  reuse line quoting both TTFTs when the second run really is cheaper (with prefix caching on, the same script
  measured 0.28-0.70 s warm against 4.25-36.52 s cold), or `warm: no reuse, prefill repeated
  (9,023 -> 9,492 tok/s)` when it is not.
- **The Monitor's per-request numbers were not per request.** The request list and the top cards read the row
  payload, and `usage`/`timings` were left out of it, so the "Last decode speed ... One stream" card fell back
  to the engine-wide `1/inter_token_latency` and still described itself as one stream: on the live merged page
  it read 27.4 tok/s (`1000 / 36.4 ms` of engine step) beside a request whose own decode was 87.8 tok/s, while
  a third figure, 871.7 tok/s, was `generation_tokens_total` summed over every stream in the window. A
  request's own prefill was not on the page at all except as a 2 s mean, so the 250,029-token needle rows and
  the 22-token rows were indistinguishable until opened. Both row builders now list from one `ROW_KEYS`
  (`serve/webui.py`), rows print `22 -> 296 tok · prefill 0.12 s · queue ... · preempted ...`, the wall-clock
  card splits that one request into queue/prefill/decode, and the speed card prints a dash plus the reason
  instead of borrowing a number from a different measurement.
- **The base URL the About page handed out was the wrong string in two ways.** It printed the sidecar's
  internal `--upstream` — `http://127.0.0.1:8080`, which on the box that runs the serve is right and pasted
  into a laptop is your own laptop (this box is reached over the network) — and it had no `/v1`, which is what
  LiteLLM and the OpenAI SDK need while curl does not. Both bases are generated from `location.origin` now, the
  address that actually answered the page, with the internal one kept under “Upstream this page dials” where it
  belongs.
- **A pasted LiteLLM snippet returned `content = None`.** Measured with litellm 1.106.6 against this serve at
  `max_tokens=64`: `reasoning_tokens = 64` — the whole budget went into the chain of thought, because these
  launches pass `--reasoning-parser qwen3` and reasoning counts against `max_tokens`. The snippet asks for 128
  and reads `message.reasoning_content` as well; the parser name comes from the recipe file, and a test asserts
  the launchers' `--reasoning-parser` line and their meta line name the same `${REASONING:-qwen3}`, so the page
  cannot describe a serve that is not running.
- **`VLLM_PLUGINS` is a strict allowlist, and setting it by hand killed the launch.** An endpoint plugin
  loads only when named, so the merged monitor has to set it — but for every other group vLLM loads
  *everything discoverable* when the variable is unset and only the named ones when it is set. Writing
  `VLLM_PLUGINS=r9700_webui` therefore silently disabled **this repo's own `r9700` plugin**, the one that
  teaches compressed-tensors the MXFP4-pack-quantized scheme, and the engine died four minutes into the load
  with `NotImplementedError: No compressed-tensors compatible scheme was found for
  layer_name='language_model.model.layers.0.linear_attn.in_proj_qkvz'`. The value is now built from
  discovery (`serve/webui-plugins.py`) and a test asserts `r9700` survives it.
- **Merged mode came up with no cards and no "merged" flag.** `cfg["gpus"]` defaulted to `None` (the sidecar's
  default is `/sys/class/drm`), and `payload["merged"] = bool(self.eng)` was False for an empty
  `EngineRecords` because it defines `__len__` — so the first seconds of a launch described itself as an
  observing sidecar. Both found by reading the live `/api/status`, both asserted now.
- **A request that never queued read as a dash.** `q or None` in the engine record conflated "no queue wait"
  (a real 0.000 s) with "not reported"; the engine's own number is kept as-is.
- **A token family was being scaled like a seconds family.** Cumulative means are a histogram's `_sum/_count`,
  and for time families that ratio is seconds so it gets ×1000 to print ms. Applied to `request_prompt_tokens`
  it made the Monitor report a **mean prompt of 2,028,442 tokens** on the first real launch (it is 2,028, and
  the engine's context is 32,768). The scaling is now only on time families; a test asserts a token mean of
  500 stays 500. This one only a live engine could catch — the fake in the tests was written from the
  container image's `/metrics`.
- **The native vLLM 0.32.0+rocm723 publishes different metric names than the pinned image, and reading only
  the old ones showed nothing at all**: `kv_cache_usage_perc` (not `gpu_cache_usage_perc`),
  `inter_token_latency_seconds` alongside `request_time_per_output_token_seconds`, no `num_requests_swapped`
  (now `swapped: null` rather than a false 0 — vLLM retired it), `_created` stamps (skipped: not samples).
- **`inter_token_latency_seconds` and `request_time_per_output_token_seconds` are not the same quantity, and
  the gap is MTP.** One is observed per engine **step** — what a client feels as one delta — the other per
  **request** as that request's mean per *accepted* token, so accepted drafts divide it. Live: **15.62 ms a step
  against 3.19 ms per accepted token** at MTP=2, 59.7% acceptance. A stream's tok/s is 1/step (64 tok/s), never
  1/per-token (313 tok/s); the old code preferred the per-token family, which would have overstated every
  stream's speed fivefold. Both are on the page now, labelled, with a test that keeps them apart.
- **KV capacity on a hybrid model is not `blocks x block_size`.** The live launch labels
  `num_gpu_blocks=1230, block_size=448` — 551,040 — while its own `kv_cache_size_tokens` says **497,588**: a
  hybrid pool's attention part is `blocks x block_size` and its mamba state is per request, so the product is on
  no axis tokens are counted on (11% too high). The label is preferred when present, the product used when not
  (on the older build it is exact: 456 x 1088 = 496,128).
- **A window mean is undefined while a long request is in flight**, because vLLM observes a latency histogram
  when a request *finishes*: polling every 2 s, TTFT/queue/prefill/decode read as no-data for the whole
  duration of a 600-token generation. The payload now carries `since` — the same ratios over the engine's whole
  run — and the page marks those numbers "(since launch)" instead of showing a dash it cannot justify.

## [0.4.3] - 2026-11-08

Release notes with the validation record: [notes/release-v0.4.3.md](notes/release-v0.4.3.md); the evaluation: [notes/vllm-0.33.md](notes/vllm-0.33.md).

### Added
- **Startup calibration of the TP4 collective cutoffs** (`comm/calibrate.py`): one-shot / two-shot / RCCL all-reduce
  and r9k / RCCL all-gather, graph-timed on every rank at launch, slowest rank decides. The fixed cutoffs were PLX-switch
  numbers; on a box with every card on its own CPU root port they put 8-16-stream decode on a two-shot path 4-9x slower
  than RCCL (notes/root-ports.md). `R9K_ARN_CALIBRATE=0` keeps the fixed cutoffs; explicit `R9K_ARN_1S_KB` /
  `R9K_ARN_MAX_KB` / `R9K_AG` / `R9K_AG_MAX_KB` are respected.
- notes/root-ports.md: bring-up and measurements of a switchless 4x R9700 box (passthrough, P2P kernel config, collectives,
  step ledger against the PLX box, prefix caching for agent workloads).

### Changed
- The compressed all-reduce (`ar4`) only takes messages above the exact path's original ceiling (`ar4_min`, 512 KiB), so
  a calibrated, smaller exact range sends the sizes in between to RCCL instead of compressing decode-sized messages.

- **The pin moves to the official vLLM 0.33.0 ROCm 10 release image** (`vllm/vllm-openai-rocm:v0.33.0-rocm100`, `docker/Dockerfile`):
  the same torch 2.13 / triton 3.8 / aiter 0.1.26 / SDK build / HIP runtime / RCCL as the 2026-10-25 nightly it replaces, exllamav3
  v1.6.6 unchanged, no serving fix needed. Gate on the tagged tree: Flash-Next TP4 BetterBench 185.3, 27B TP2 197.7, GLM TP8 97.5 tok/s (KV cache 284,829 tokens with `KVMEM=2.65`), DeepSeek-V4.1-Flash prose 109 / code 221 tok/s single stream, 229 / 421 at four, 313 / 529 at eight, GSM8K 97.5 %; every soak 0 errors.
- GLM-5.3-Flash 32k recipe: `KVMEM=2.65` (0.33's profile run would otherwise shrink the KV cache from 203k to 155k tokens).

### Fixed
- `kernels/build.sh` export check (an `nm | grep -q` SIGPIPE race under `pipefail`); the DeepSeek glue rotation pre-pass rounds once
  (bit-equal to exllamav3); `serve/ds41-exl3.sh` waits for READY while the container lives (`READY_WAIT`); `compat/gate.py` tested
  lists gain `0.33.0`; `tests/test_exl3_linear.py`'s negative control names its first error.

## [0.4.2] - 2026-11-04

Release notes with the validation record: [notes/release-v0.4.2.md](notes/release-v0.4.2.md).

### Added
- **DeepSeek-V4.1-Flash at eight streams** (`NSEQ=8`): the r9k expert tier takes 48-token steps (`kernels/r9k_moe_exl3.hip`,
  `moe/exl3_decode.py`; 24 rows 532 -> 391 us a layer, 48 rows 2,333 -> 700, the drafter at 40 rows 1,016 -> 343), validated with
  strict sanity at 9 and 16 streams and a 10-minute 8-client soak. The default stays NSEQ 4.
- **A drafter self-test after every DeepSeek launch** (`bench/ds41/drafter_selftest.py`, `SELFTEST=1`): acceptance length from
  `/metrics`, exit 1 below 1.3 prose / 3.0 code. It guards a graph-pool-layout latent bug that leaves the DSpark drafter accepting
  nothing in particular memory layouts (notes/exl3-drafter-heisenbug.md; v0.4.1 blamed the 48-token tier for it, wrongly).
- **An expert placement map** (`moe/exl3_placement.py`, `R9K_EXL3_EP_MAP`, on by default in the launcher): a load-time re-assignment
  of which rank holds which expert, from recorded routing, so the post-MoE all-reduce waits less on the slowest rank
  (-0.6 ms a step at one stream, -1.0 at four).
- Opt-in: a "hub" eight-rank all-reduce for 160 KiB - 1.5 MiB messages (`R9K_AR8_HUB=1`; 240 KiB 77 -> 67 us, bit-identical).

### Changed
- The fused MoE combine runs under expert parallel (v0.4.1's `tp_size == 8` guard skipped it on every runner) and the drafter's
  markov head serves the adaptive-verification path with a one-launch confidence tail (300 -> 7.8 us): ledger step 19.11 -> 18.07 ms
  at one stream. `KVMEM` default 2.0 GiB a rank at 32k (387,069 KV tokens; was 1.7 = 329,008) and 1.0 at 128k (392,289; was 0.8),
  after the load-time dequant path moved to 4,096-row pieces. The EXL3 decode GEMV traced and trimmed (fused wqa / wkv 18.9 -> 15.1 us at one row, wo_a 12.1 -> 10.1; `R9K_EXL3_GEMV_SHARED_KS`); the NB2=4 crash on main_proj fixed (static LDS not budgeted) and NB2=4 the default there (404 -> 299 us at 48 rows). DeepSeek-V4.1-Flash on eight cards: prose **103.5 tok/s** single stream (v0.4.1 87-97), code **214.5** (202); 199-221 / 422 aggregate at four streams (179-212 / 368), 317 / 555 at eight; the cards draw 1.5-1.6 kW while decoding.
- `bench/ds41/spectune.py` takes more streams than prompts; `notes/exl3-ledger.md` carries the v0.4.1 ledger; `notes/lsa-study.md`
  (latent sparse attention: parked).

## [0.4.1] - 2026-11-03

Release notes with the ledger and the validation record: [notes/release-v0.4.1.md](notes/release-v0.4.1.md).

### Changed
- **DeepSeek-V4.1-Flash: the serving step measured (notes/exl3-ledger.md) and cut down.** The eight-rank all-gather that cost 4.1 ms
  of a 25.4 ms single-stream step (the flat kernel: every rank storing into seven peers across the root complexes) is replaced by a
  one-kernel all-gather that never crosses a root complex (16-129 us; `R9K_AG8_OS_KB`, `R9K_AG8_FLAT_KB`); a one-kernel eight-rank
  all-reduce for messages up to 64 KiB (14.6-34 us vs 21-46; `R9K_AR8_ONESHOT`) with the MoE combine fused into it
  (`moe/exl3_combine.py`); the decode glue in one launch each (`kernels/r9k_dsv4_glue.hip`: the FFN front 40 -> 21 us a layer, the
  DSpark markov head 720 -> 245 us, the attention input of the indexer layers 29 -> 13 us); our own EXL3 decode GEMV for 1-48 rows
  (`kernels/r9k_exl3_gemv.hip`: attention linears 26 -> 19 us at one row, 120 -> 44 at 24 rows where every matrix was dequantized
  each step) with `wo_a` back on EXL3 (`R9K_DSV41_WOA`); the split-path all-reduce at 240-480 KiB 5-13 % faster. DeepSeek-V4.1-Flash on eight cards: prose **82-91 tok/s** single stream (v0.4.0 73), code **185-187** (152); four streams prose 186-230 aggregate (167), code **360-375** (297); GSM8K 98 / 100, divergence unchanged.
- GLM-5.3-Flash TP8 takes the new small collectives (same bits; re-gated).

### Held back
- A 48-token expert-tier kernel (eight-stream steps) that broke the DSpark drafter in the server; NSEQ above 4 stays unsupported.

## [0.4.0] - 2026-11-03

Release notes with the validation record: [notes/release-v0.4.0.md](notes/release-v0.4.0.md).

### Added
- **DeepSeek-V4.1-Flash on eight cards from a published EXL3 pack** (`quant/exl3.py`, `quant/exl3_moe.py`,
  `models/deepseek_v41_exl3.py`, `models/deepseek_v41_rdna4.py`, `kernels/r9k_moe_exl3.hip`, `kernels/r9k_mhc.hip`,
  `attn/dsv4_decode.py`, `serve/ds41-exl3.sh`; notes/exl3-plan.md). The 552B MoE (384 routed experts, Engram n-gram tables,
  DSpark drafter, 1M-position RoPE) at 2.9 bits a weight (LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw, 196 GiB) resident
  on 8x 32 GB: tensor parallel 8 with expert parallel (48 whole experts a rank a layer), Engram tables in pinned host memory
  through vLLM's offload, the EXL3 trellis format served through exllamav3's gfx1201 extension (MIT, built into the image)
  for the linears and our own batched expert decode kernel (bit-exact trellis decode, two launches a layer), the 6-bit head
  and the shared experts dequantized to bf16 at load. Single stream **70-75 tok/s** (prose) / **158 tok/s** (code) with the
  checkpoint's DSpark drafter (k = 5, adaptive verification), **187 / 336 tok/s** aggregate at four streams, prefill 3.4k
  tok/s, GSM8K 97-98 %, needles retrieved at 8k-28k on the 32k recipe and at 64k-126.7k on the 128k recipe. Two DGX Sparks on TensorFold serve the same pack at
  80.7 / 118 single-stream and 154 / 166 at four streams.
- **RDNA4 fixes to stock's DeepSeek-V4/V4.1 path** (`models/deepseek_v41_rdna4.py`): the sparse-attention indexer's
  architecture gate opened (its op is Triton/torch); the prefill indexer logits through aiter's Triton kernel instead of a
  [heads, M, N] torch fallback that ran out of memory; decode attention through stock's split-K kernels with RDNA4 tuning
  (180 -> 19 us a layer) -- which also fixes a stock bug: on every ROCm GPU outside gfx942/gfx950 the decode fallback reports
  fused-inverse-RoPE'd rows it never un-rotates, so decode attention output reached the output projection still rotated
  (coherent text that doubles words and loops); hyper-connection seams in one HIP launch (25.7 -> 8.0 us at one token).
- **Eight-rank all-reduce for 32 KB - 2 MB messages** (`comm/r9k_ar8.py`, `comm/r9k_ar.py`, `kernels/r9k_ar.hip`): pair
  reduce-scatter, quartet exchange through pinned host pools, pair all-gather, fused into one kernel: 8-token steps 123 -> 47 us,
  240 KB 83 us (RCCL 124), 1 MB 230 (240); 2 MB and up stay on RCCL. Multi-token verify steps and 4+ streams no longer fall
  onto RCCL at 1-2 ms a call.
- `bench/ds41/`: divergence.py (greedy decode vs fresh prefill of every prefix -- the test that found the stock decode bug),
  needle.py, tprobe.py (usage-based, spec-decode safe), longdecode.py, ask*.py, gsm8k_ds41.py, spectune.py.

### Changed
- `docker/Dockerfile` builds exllamav3 v1.6.6's extension for gfx1201 into the image.
- EXL3 linears: static per-layer buffers, one multi-matrix GEMV for stacked projections, 8-row GEMV chunks to 16 rows then
  dequantize + 1024-row hipBLAS chunks (the autotuned trellis GEMM is slower than both on gfx1201).

### Fixed
- An oversize call on the flat N-rank collective without its 4-rank object fell over; it now goes to RCCL.

## [0.3.8] - 2026-10-31

Release notes with the validation record: [notes/release-v0.3.8.md](notes/release-v0.3.8.md).

### Changed
- **Eight-rank all-reduce: the cross-switch stage exchanges through pinned host memory** (`comm/r9k_ar.py` `host=True`,
  `comm/r9k_ar8.py`). The four even ranks pushed peer writes across four root complexes, where the stores stall past ~100 KB in
  flight: 72 us for the 32 KB message a four-row MTP-3 verify step carries. The same kernels over pools mapped from `/dev/shm` and
  pinned with `hipHostRegister` take 47 us (64 KB: 61 against RCCL's 107). Messages of 12-96 KB take the host stage whole, 1-row
  messages keep the peer path, 128 KB and up stay on RCCL; the switch-local pair stage keeps its one-shot to 64 KB and the logits
  all-gather goes through the host stage too. GLM-5.3-Flash TP8 single stream 86.5 -> 100 tok/s (step 32 -> 28.5 ms), BetterBench
  91.4 -> 103.3, GSM8K equal (95.98, paired p = 1.0), soak and sanity clean (notes/glm53.md). Default on; `R9K_AR8_CROSS_HOST=0`
  restores the peer-write stage. TP2 / TP4 paths are unchanged (world-size-8 code).

### Fixed
- Every size rule of the eight-rank object now reads group-wide state agreed at startup: an even rank taking a message on ar8
  while its odd partner ran RCCL deadlocked the first forward.

## [0.3.7] - 2026-10-26

Release notes with the validation record: [notes/release-v0.3.7.md](notes/release-v0.3.7.md).

### Changed
- **The image pin moves to the 2026-10-25 vLLM ROCm 10 nightly** (`nightly-rocm100-e4a5b553`, vLLM 0.32.1rc1.dev466,
  torch 2.13.0+rocm10.0.0, the same ROCm 10.0 SDK): the 0.32 line. Five plugin-side fixes below made it serve all
  three configurations at the v0.3.6 numbers ([notes/vllm-0.32.md](notes/vllm-0.32.md)).
- **Known on this nightly:** GLM-5.3-Flash's 262k launch runs out of VRAM in stock's prefill indexer above ~75k tokens
  of prompt (about 1.5 GiB a card less headroom than the pin; 216k retrieval was fine on v0.3.5's pin). The 32k
  production recipe is unaffected. Details and the recipes tried: [notes/release-v0.3.7.md](notes/release-v0.3.7.md).

### Fixed
- **GLM-5.3-Flash on the vLLM 0.32-era nightly (e4a5b553) died at the first prefill**: upstream gave sparse MLA
  layers a dense-MHA prefill path and the ROCm selector hands it the CK flash-attention backend, whose wheel has no
  gfx1201 kernels (`HIP Function Failed ... device kernel image is invalid`). `R9700Platform` now answers the MLA
  prefill backend question with "none" on gfx1201 (`R9K_MLA_PREFILL=stock` defers to stock), so the sparse layer
  keeps the top-k MQA prefill path it always used here; `tests/test_integration.py` checks both halves.

- **Qwen3.8-27B on the 0.32-era nightly: GPU page fault on the first request.** Stock's Triton attention impl now
  advertises fp8 *query* input on gfx12 (`supports_quant_query_input`, formerly CUDA-only), so with the 27B's fp8 KV
  cache the attention layer quantized q before `forward` and our paged prefill kernel read the half-size fp8 buffer
  as bf16. `R9kTriton3DImpl` pins the flag to False and falls back to stock for any non-16-bit query or output.
  Found by bisection: stock `TRITON_ATTN` served 0 bad of 440; GDN and the drafter were cleared first.
- **27B on the 0.32-era nightly: every DFlash draft rejected under HIP graphs (1.0 tokens a step, 43 tok/s).** Those
  nightlies let the speculator skip the per-step metadata build for attention backends that update draft metadata in
  place inside the graph. Our backend declares kernel block 16 for the paged kernels, so vLLM remaps the hybrid model's
  1808-token KV blocks into a kernel block table at build time, and nothing refreshed it under graph replay: the drafter
  attended to stale blocks. `R9kTriton3DMetadataBuilder` now declines the in-place update (metadata rebuilt every step,
  as before that feature): 217 tok/s mean, 4.46 tokens a step, 0 bad of 440 -- the pinned numbers. Bisected with
  compiled runs: stock attention (both layouts) healthy, ours healthy without graphs, ours + graphs broken, ours +
  graphs + rebuild healthy ([notes/vllm-0.32.md](notes/vllm-0.32.md)).
- **Our Triton-attention builder no longer reports `max_query_len = 1` for small verify batches on nightlies whose
  `unified_attention` runs multi-query batches on its split-KV path itself (`MAX_3D_QUERY_LEN`)**: the new kernel sizes
  its query grid from that value. The paged prefill path is unchanged.
- **Flash-Next on the 0.32-era nightly: two loader-time breaks.** The int6 PLE loader imported stock's
  `compute_ple_shard_overlap`, which moved into `PLEVocabParallelEmbedding._compute_shard_overlap`; the three-line
  overlap arithmetic now lives in `ple/int6.py`. The hyper-connection mix hook read `GatedResidual.lora_rank`, which
  the nightly renamed to `hc_lowrank`; `hc.py` reads either (or the down projection's width).
- **Flash-Next TP4 at `UTIL=0.98` no longer starts on torch 2.13**: the runtime's per-process baseline on an idle
  card grew to ~0.7 GiB, so 31.22 GiB of 31.86 is not free at startup. Use 0.97 on that nightly.

### Changed
- **The PLE short-conv prefill path is retired** (`ple/short_conv.py`, off unless `R9K_PLE_CONV=r9k`). The October
  nightlies replaced `Qwen4ExpPLELayer._short_conv_dilated_prefill_batched` with a fused Triton kernel
  (`ops/ple.py: ple_conv`): bit-identical to ours and 8x faster on gfx1201 (496 vs 4,120 us per 4,096-token chunk,
  80 vs 420-530 MiB peak). Our hook had silently had nothing to bind to since the fe4df3df pin, and
  `tests/test_ple_conv.py` crashed with an `AttributeError`; the test now compares the two implementations and times
  them. Found while testing the vLLM 0.32-era nightly ([notes/vllm-0.32.md](notes/vllm-0.32.md)).
- `overlay/emulated-switch/patch-hostcall.sh` reports compressed offload bundles (CCOB), which its byte patch cannot
  reach, and lists the remaining hostcall kernels by family: on the 0.32-era nightly `_rocm_C` ships compressed and
  its 782 hostcall kernels are all gfx9-only (`paged_attention_ll4mi`, `wvSplitK`), so the unpatched copy serves.

## [0.3.6] - 2026-10-25

Release notes with the validation record: [notes/release-v0.3.6.md](notes/release-v0.3.6.md).

### Fixed
- **Flash-Next checkpoint revision 6fe3e746 (2026-10-01) loads and drafts again** -- Altay Sansal (@tasansal),
  [#1](https://github.com/bkvargyas/r9700-stack/pull/1). The revision's MTP attention KV scales crashed the loader
  and its bf16 MTP MLP defeated the MXFP4 conversion (shared expert dropped, 0% draft acceptance). The scales are
  dropped like the main model's; the bf16 MLP is quantized to MXFP4 at load, with the MSE-searched block exponents
  (`quant/nvfp4.py`). Older fp8 MTP checkpoints are unaffected; Flash-Next TP4 on the September revision re-measured
  within noise of v0.3.5.

## [0.3.5] - 2026-10-22

Release notes with the validation record: [notes/release-v0.3.5.md](notes/release-v0.3.5.md).

### Fixed
- **GLM-5.3-Flash long-context retrieval.** The indexer's K cache is written in pages of 64 pooled entries in 16x16
  tiles; stock vLLM reads it back correctly only on gfx942/gfx950 and falls through to a linear-page kernel
  elsewhere, so the decode-time scores were scrambled (top-512 overlap with the reference 70% at 760 pools, 3% at
  32k) and needle lookups failed from ~12k tokens on. `r9700_vllm/attn/indexer_logits.py` reads the tiled layout
  (matches the torch reference to 0.1 at every size up to 65k pools, 92-100 us a call against the stock kernel's
  153-158); `_install_paged_logits` swaps it in where stock would fall through (`R9K_INDEXER_LOGITS=stock` restores).
  Needles found at 12.7k / 23.7k / 34.7k and, on a 262k launch, at 67k / 150k / 216k; decode at depth 92-110 tok/s.

### Added
- `tests/test_indexer_logits_r9k.py`: the cache written by the real kpool writer, stock's reader and ours against the
  reference at 760 to 65k pools, one row and MTP verify rows.

## [0.3.4] - 2026-10-22

Release notes with the validation record: [notes/release-v0.3.4.md](notes/release-v0.3.4.md).

### Added
- **GLM-5.3-Flash on eight R9700s** from the same plugin on the same nightly: 79.6 tok/s single stream with three
  MTP drafts, 158 tok/s aggregate at four streams, GSM8K 97/100, 262k-token launches (`notes/glm53.md`). The pieces,
  all scoped to the glm5next module path and world size 8: the indexer AITER gate, the sparse-MLA kernel over an fp8
  or bf16 pool (`kernels/r9k_sparse_mla.hip`), the skinny fp32 indexer matmul, post-load per-row fp8 for the KDA
  projections (`R9K_FP8_LINEARS`), the in-graph draft metadata refresh (all draft steps in one graph), and the
  hierarchical 8-rank all-reduce / all-gather (`comm/r9k_ar8.py`: 8 KB cross-stage slices, RCCL above 40 KB).
- NVFP4 MoE experts served natively (`R9K_NVFP4_MOE=native`, exact checkpoint bits); the default stays the MXFP4
  conversion (same speed and accuracy measured, 1.1 GB a card of KV).
- `serve/serve.sh`: `SERVED_NAME`, `KVDTYPE=fp8`, `SPEC_EXTRA` on the MTP branch; `bench/sanity_stress.py THINK=1`.

### Unchanged
- 27B TP2 and Flash-Next TP4 re-validated on this tree (probe, BetterBench, soaks, strict sanity, comm tests,
  single-GPU gates): within noise of v0.3.3.

## [0.3.3] - 2026-10-13

Release notes with the validation record: [notes/release-v0.3.3.md](notes/release-v0.3.3.md).

### Changed
- **The image pin moves to the 2026-10-12 vLLM ROCm 10 nightly** (`nightly-rocm100-fe4df3df`, vLLM
  0.31.1rc1.dev296, torch 2.12+rocm10.0; `docker/Dockerfile`), from the September one. Same kernels; the plugin's
  October compatibility fixes carry it. Flash-Next TP4 decode step 15.0 -> 14.3 ms, single-stream 219 -> 225 tok/s,
  BetterBench combined 176.8 -> 188.0 and 1 / 2 / 4 / 8 streams 172 / 261 / 403 / 514 -> 175 / 277 / 410 / 530,
  prefill and KV cache unchanged (`notes/decode-step.md` round 4). The emulated-switch overlay
  needs its patched pair regenerated for this image (`overlay/emulated-switch/patch-hostcall.sh`). The routing and
  fold patches (`R9K_MOE_ROUTE`, `R9K_MOE_FOLD`, off since v0.3.0) do not start on this vLLM and are not re-ported.

### Added
- The fused MoE decode path (`R9K_MOE_FUSE=1`, `kernels/r9k_moe_mxfp4a8.hip` FUSE 1 / 2): silu(gate) * up in the
  gate_up GEMM's epilogue, the per-row fp8 quant inside the down GEMM's A-load, bit-identical outputs
  (`tests/test_moe_fused.py`). Off: it measures the same step time as the three-launch path.

## [0.3.2] - 2026-10-10

Release notes with the validation record: [notes/release-v0.3.2.md](notes/release-v0.3.2.md).

### Changed (`notes/decode-step.md` round 3; gate: GSM8K 95.75 vs 95.83 paired p = 1.00, HumanEval 162/164)
- The fp8 hyper-connection kernels take any row count (token tiles of 16, `R9K_HC_F8_MT` tiles per block);
  `R9K_HC_FP8_DECODE_MAXM` sets the widest row count on them (now 255 by default, was 16). `R9K_HC_FREE_BF16=1`
  (with `R9K_HC_FP8_DOWN=1`, both now default) drops the bf16 up / down weights after quantisation: **KV cache
  452k -> 516k tokens at TP4 (+14%), 167k -> 221k at TP2 (+33%)**, 8 streams +5.6% and 16 streams +3.4% at TP4,
  8k prefill -0.8% (the tiled fp8 down GEMM's activation quant), single-stream unchanged; the fp8 decode path is
  on at TP2 as well now (the freed pair outweighs its down copy). `R9K_HC_FREE_BF16=0` restores v0.3.1.

## [0.3.1] - 2026-10-10

Release notes with the validation record: [notes/release-v0.3.1.md](notes/release-v0.3.1.md).

### Performance (decode step, Flash-Next TP4; `notes/decode-step.md`)
- **fp8 hyper-connection decode GEMMs** (`kernels/r9k_hc_f8.hip`, `R9K_HC_FP8_DECODE=1`): the down+hc_silu and
  up+gated-mean kernels at decode widths (M <= 16) read the fp8 fragment-order copies the prefill mix path already
  holds (half the bytes of the bf16 kernels; the hc weights were the step's largest stream at 1.29 GB), bf16 WMMA
  on the activations (W8A16, products exact), per-row scale once. 16.42 -> 15.33 ms/step.
- **Fused activation quant in the dense fp8 block GEMM** (`r9k_gemm_fp8_block_qa`, `R9K_FP8_QA=1`, M <= 16): the
  per-token-group-128 quant runs inside the GEMM's A-load, operands bit-identical to the two-launch path; 96
  launches fewer a step. 16.42 -> 16.06; with the fp8 hc decode **15.01 ms/step (-8.6%, single-stream decode
  199 -> 217 tok/s**, 8/16 concurrent and prefill unchanged). Both are the four-card defaults; at TP2 the fp8 hc
  decode stays off (its down copy costs 0.43 GiB of KV a card there, 27k tokens, for +10% single-stream only). Measured and rejected: a 32 KB one-shot all-reduce cap (+0.35 ms), split-K across blocks for
  the hc down kernel (`R9K_HC_FP8_DECODE_KB`, slower). Tests: `tests/test_hc_f8.py`, `tests/test_fp8_qa.py`.


### Fixed
- **Runs on the 2026-10-09 vLLM ROCm 10 nightly** (`8cbd5d03`, 0.31.1rc1, 360 commits past the September pin)
  with the same kernels (`notes/vllm-upgrade-2026-10.md`): the int6 PLE table on vLLM's new PLE embedding
  classes (`allocate_embedding_weight`), the attention backend's block-size query signature, and a workaround
  for an upstream bug that quantizes the DFlash2 drafter's grouped-conv projections despite the checkpoint's
  exclusions (acceptance 4.3 -> 1.0 tokens a step; `models/dflash.py alias_draft_exclusions`). Probes on the
  new nightly: 27B 216 tok/s (4.48 tok/step), Flash-Next TP4 209 tok/s, prefill unchanged, sanity clean. The
  v0.31.0 *release* image is ROCm 7.2.3 and is not a target. `bench/humaneval.py` takes `EVAL_BASE`.

## [0.3.0] - 2026-10-08

**Flash-Next on four cards: 70% more KV cache, 4% more prefill, same decode, on new measured defaults.** Validated on
every configuration on this code (`notes/release-v0.3.0.md`).

### Changed
- **Flash-Next TP4 defaults** (`serve/flashnext.sh`, 2026-10-07): the fp8 hyper-connection up GEMM with the
  gate mix fused (`R9K_HC_FP8=r9k`, below), memory utilization 0.98 and cudagraphs only for prefill chunks up to
  256 tokens. KV cache 279,564 -> 442-475k tokens (+59-70%), 8k prefill 6,769 -> 6,852-7,069 tok/s, decode step
  and concurrency unchanged (16.4 ms, 199 tok/s, 888-905 tok/s at 16). vLLM's profiling run was counting
  torch.compile transients as activation (3.83 GiB against a measured 0.6 GiB model peak, `compat/memsnap.py`),
  and the graphs for 384-2048-token chunks cost 1.4 GiB a card for no measured throughput. Soaked: 25 minutes,
  684 requests, 0 errors, 31.8 of 32.6 GB at the peak; strict sanity 0 bad of 3,940 at concurrency 17 / 32 and
  on long prompts. `KVMEM=7.0` pins the budget at 475k tokens (0.95 GiB free at the peak) when the
  launch-to-launch estimate matters; `UTIL=0.94 CGSIZES=1,...,2048 R9K_HC_FP8=stock` restores the old defaults.

### Added
- fp8 prefill GEMMs on the LDS-tiled WMMA kernel (`r9k_moe_4bit_prefill` nv=3, `kernels/fp8.py`): e4m3 weights
  in the fragment order, one scale a column, 163-182 TFLOPS at 4096 rows (1.3-1.9x hipBLASLt bf16); the dense
  fp8 linear modes take it from 64 rows. The fused hyper-connection up GEMM + sigmoid-gated mean
  (`r9k_fp8_prefill_mix`, weight rows interleaved 16 columns x 4 streams): 268-298 us against the 665-674 us
  bf16 pair at 4096 rows, exact against the stock formula on the same gate; the hc weights are quantized after
  load (`hc.quantize_fp8`). An exact block-scaled variant (`r9k_fp8_prefill_block`, `R9K_FP8_BLOCK_PREFILL=r9k`)
  is correct but 15-25% slower than vLLM's Triton block GEMM on the served shapes: opt-in.
- Prefill all-reduce pipelining by row parts (`comm/pipe.py`, `R9K_AR_PIPE=r9k`, default stock): the layer tail
  (hc combine + mix, MoE, both all-reduces) in 2048-row parts with the attention parts' all-reduces on a comm
  stream (a second ar4 / 2-rank instance; `R9K_AR_PIPE_BLOCKS`, `R9K_AR_PIPE_SDMA`). Correct and gated, but the
  all-reduce kernels time-share the CUs with the GEMMs on this topology: 8k prefill -5.5% (fused pushes) / -6%
  (DMA pushes). Shelved in the tree; `notes/prefill-fp8-pipe.md`.
- `R9K_MEMSNAP=1` (`compat/memsnap.py`, with `EAGER=1`): per-layer / per-part peak memory of the profiling run
  and an allocator snapshot.
- Decode-step fusions on Flash-Next TP4 (`notes/decode-nodes.md`): one-launch MoE routing (`r9k_moe_route`:
  softmax top-k + align tables, replacing four stock launches a layer), the top-k sum with the shared expert's
  output folded in and the modular kernel's output alias on ROCm (`r9k_moe_sum`, `moe/fold.py`), and a one-shot
  P2P all-gather for decode-sized gathers at TP > 2 (`r9k_ag_oneshot_nrank`, 7.8 us vs RCCL 57 at [4, 640]).
  The all-gather alone: step 16.70 -> 16.40 ms, decode 196 -> 200 tok/s; everything on 16.25 ms. GSM8K and
  HumanEval unchanged (paired p = 1.00). Only the all-gather is on by default (`R9K_AG=0` reverts, `R9K_AG_MAX_KB`
  128); the routing and the fold are off (`R9K_MOE_ROUTE=r9k`, `R9K_MOE_FOLD=r9k`, `R9K_FUSED_SUM`): 0.15 ms a
  step was not worth their surface on the production path.
- `notes/mes-timeouts.md`: the RDNA4 `MES(1) failed to respond to msg=INVALIDATE_TLBS` timeouts under KVM
  passthrough, the host crash they caused once, the experiment matrix (three firmware versions, power, page-table
  mode, RAS: no effect) and the workaround now on both of our boxes, `amdgpu.mes_log_enable=1 amdgpu.gpu_recovery=0`
  (0 timeouts in 60 launches vs ~1 per launch, 36 of them under a sanity-plus-soak cycle). Reported to AMD on drm/amd #5759.
- `notes/radiance-test-run.md`: radiance 1.0.4 (its own C++/HIP engine, not vLLM) on two R9700 through our release
  checklist. 27B FP8: correct and stable, equal or better quality, 549k-token KV, 38 s start, decode 112 vs our 200
  tok/s. Flash-Next: 2-6% wrong or off-format answers in batches of 9-16 and prefill collapsing under concurrent long
  prompts; quality at concurrency 1 equal to ours. Re-tested on 1.0.8 (2026-10-05): no change on two cards.

## [0.2.5] - 2026-10-04

The v0.2.4 code with its validation record, and two housekeeping fixes. No behaviour change.

### Fixed
- The plugin announced itself as 0.2.3 in the startup log of the v0.2.4 tag; the version string is now right.

### Added
- The full release checklist for v0.2.4, run the day it was tagged and all green, is in
  `notes/release-v0.2.4.md` (GSM8K full set and HumanEval on all three configurations, the paired thinking-mode
  GSM8K against the September baselines and the reference stack, full BetterBench, mixed soaks, strict sanity under
  overload: 0 bad of 8,340) and summarized in PROGRESS.md 2026-10-03.
- `R9K_GDN_TRACE=1` (diagnosis, off by default) now also covers the draft-less decode path.
- `notes/bug-mes-invalidate-tlbs.md`: the write-up of the gfx1201 MES `INVALIDATE_TLBS` timeouts and the reset that
  took a card off the bus, as a comment for drm/amd issue 5759, with the result that the 2026-09-11 MES firmware
  (0x93) does not reduce them.

## [0.2.4] - 2026-10-03

One state page per request for the GDN layers under speculative decoding: 64% more KV cache for the 27B on two
cards, 18% for Flash-Next on two cards, 9% on four, and four concurrent 27B requests fit on one card where stock
pages admit two. Tagged on the unit gates and strict sanity under overload on every configuration (0 bad of
5,680), by decision; **the full checklist ran the same day, all green**: GSM8K full set and HumanEval on all three
configurations, the paired thinking-mode GSM8K against the September baselines and the reference stack (no
detectable difference), a full BetterBench on all three (decode level or better than the 225 W references,
concurrency up, prefill 0-11% lower), 25-minute mixed soaks with flat VRAM, and 0 bad of 8,340 under overload
(`notes/release-v0.2.4.md`). The test box also moved to 210 W and a -42 mV voltage offset on every card this day;
the probe numbers in this entry are at that setting, the earlier entries at 225 W.

### Added
- **One GDN state page per request under speculative decoding** (`R9K_GDN_STATE=onepage`, the default when
  prefix caching is off; `stock` restores vLLM's pages). vLLM keeps 1 + spec-tokens mamba pages per request so it
  can verify candidates from any accepted position; the plugin's verify kernel instead replays the accepted rows of
  the previous step from a record carried in the page, so one page serves. 27B on two cards: KV cache 223,329 ->
  367,494 tokens (+64.5%), 8 running requests pin 11.5% of the pool instead of 59.4%, decode and 8-way concurrency
  unchanged or better (206 -> 211, 534 -> 586 tok/s), prefill -4%. 27B on one card: 35,576 -> 62,295. Flash-Next
  on two cards: +18%. Bit-identical to the slot design (unit test with multi-step simulation); strict sanity under
  overload 0 bad of 1,890 across the three configurations. Stage 1 requires `mamba_cache_mode` "none"
  (`PREFIX_CACHE=0`); with prefix caching on, stock pages are used. One defect found and fixed before release: with
  one page per request the KV group's block table has a single column, and the conv update's candidate width was
  taken from it on eagerly built steps (mixed prefill+decode batches), rolling the conv window as if one candidate
  per step; the width now comes from the record (PROGRESS.md 2026-10-03 has the trace that found it).
- `tests/test_gdn_onepage_r9k.py`; kernels `r9k_gdn_spec_verify` / `r9k_gdn_spec_commit`; model classes
  `R9kQwen3_5ForConditionalGeneration` / `R9kQwen3_5ForCausalLM`.

### Changed
- Test and production cards run at 210 W with a -42 mV GPU voltage offset (LACT, overdrive enabled in the guest).
  Against 225 W without the offset the 27B on two cards gains ~5% decode from the offset and loses 0.7% decode,
  1.4% at 8 concurrent and 2.2% on an 8k prefill from the lower cap; strict sanity under overload 0 bad of 2,040 at
  the new setting. The 225 W reference numbers in README.md are unchanged and labelled.

### Fixed
- Guest power-cap service: an inline comment in `/etc/r9700-powercap.conf` was read as the cap value and the service
  failed at boot, leaving every card at 225 W.

## [0.2.3] - 2026-10-02

Two things: a short prompt's first token in about half the time (the 27B now level with the reference stack), and
28% more KV cache for Flash-Next on two cards. **Tagged on a smoke test, by decision, not on the v0.2.2 checklist**:
unit gates, strict sanity under overload on all three configurations (0 bad of 3,850), the two long soaks for the
memory change; no quality eval, no full BetterBench. The outputs for short prompts are numerically closer to the
exact recurrence than before, which is a change, so an eval is owed with the next release.

### Changed
- **Time to first token on short prompts: about half.** A prefill step ran vLLM's chunked GDN core eagerly in every
  GDN layer -- six Triton kernels plus glue, ~30 launches and ~1.2 ms of Python per layer whatever the prompt
  length: 48 layers on the 27B, ~60 of the ~97 ms a short prompt waited. Steps with few prefill tokens now run the
  recurrence token by token in one launch per layer (`r9k_gdn_seq`, the arithmetic decode already uses) after the
  causal conv in one launch (`r9k_gdn_conv`, bit-identical to stock's). Client-side median, one request at a time:

  | prompt tokens | 45 | 83 | 159 | 236 | 320 | 404 | 656 |
  |---|--:|--:|--:|--:|--:|--:|--:|
  | 27B, two cards: v0.2.2 | 97 ms | 96 | 147 | ~147 | 148 | 148 | 172 |
  | 27B, two cards: now | **47** | **60** | **81** | **92** | **128** | 142 | 172 |
  | reference stack, same cards | 46 | 68 | 93 | | 125 | | 158 |
  | Flash-Next, four cards: v0.2.2 | 87 | 87 | 88 | 88 | 92 | 107 | 131 |
  | Flash-Next, four cards: now | **44** | **58** | **73** | 87 | 91 | 107 | 132 |

  The same step is what every running request waits through when a new one joins the batch. Token by token is
  slower on the GPU than the chunked form (~1.8 us per token and layer), so it only pays while the step is bound
  by launches rather than compute: `R9K_GDN_PREFILL_MAX` (prefill tokens per step) defaults to 256, where
  Flash-Next on four cards breaks even, and `serve/27b.sh` sets 400 (the 27B breaks even near 440). `=0` restores
  vLLM's core; `R9K_GDN_PREFILL_CONV=stock` keeps its conv. Decode, long-prompt prefill and memory are unchanged;
  an older `libr9k.so` without the two symbols simply keeps the chunked core.
- Output for prompts under the threshold is no longer bit-identical to v0.2.2: the token-by-token fp32 recurrence
  is ~300x closer to an fp64 reference than the chunked bf16 form it replaces (relative error 2e-5 against 5e-3),
  which changes low-order bits of the hidden state and so, now and then, a token.

- **Flash-Next on two cards (offloaded experts): `--gpu-memory-utilization` 0.94 -> 0.96, 28% more KV cache**
  (121k -> 156k tokens on a restarted launch, 95k -> 129k on the first). 0.2.2 rejected 0.96 because it died with
  69 MiB free; that allocation was the short-conv prefill batch fixed in the same release, and it had not been
  retested since. At 0.96 now: the soak that killed it (8 clients, 18k-30k-token prompts, 16 minutes) served 86
  with none failed, the mixed soak (16 clients, 200-30k tokens, 26 minutes) served 227 with none failed, VRAM
  flat at 30.4 of 32.6 GiB, sanity after long prefills 0 bad of 180. Those ran on a first launch; on a restarted
  one (the larger pool) the first 5.7 minutes of the mixed soak peaked at 31,350 of 32,624 MiB with no error, and
  the run was stopped there -- that case has not had a full-length soak. `UTIL=0.94` restores the old value; four
  cards and the 27B are unchanged.

### Added
- `tests/test_gdn_prefill_r9k.py`: the new core against an fp64 token-by-token reference (and stock's distance to
  the same reference), row-mapped runs bit-identical to compact ones, spec-decode sequences bit-identical to
  `r9k_gdn_decode_mtp`, the conv bit-identical to stock's output and state in every layout.
- `bench/ttft_breakdown.py`: time to first token by prompt length next to the server's own queue / prefill /
  iteration counters -- the measurement that showed one 90 ms engine step and nothing else.

### Checked
- Unit gates: the new test, `test_gdn_decode_r9k.py`, `test_gdn_merge.py`, `test_moe_mxfp4.py`, `test_cache_moe.py`,
  `test_gemm_fp8.py`, `test_ple_conv.py`.
- Strict sanity with more requests than `max_num_seqs` (so prefills keep joining running batches), after short and
  after long prefills: 0 bad answers of 3,850 across the 27B, Flash-Next on four cards and Flash-Next on two.
  (Run with the threshold at 512, which sends more steps down the new path than the shipped 256 / 400.)
- Concurrency probes on Flash-Next four cards, three per launch, with and without: 884-887 against 866-880 tok/s
  at 16 -- no change. The 27B has no like-for-like pair yet (527-534 tok/s at 8 with; one probe without).

## [0.2.2] - 2026-10-02

A fix release. Three bugs, all present since 0.1.0, all invisible to fixed-depth benchmarks and to evals at
concurrency 1; each was found by loading the server the way real traffic does. **Upgrade.**
On two cards (Flash-Next with offloaded experts, and the 27B): wrong output for some requests under concurrency, and
(Flash-Next) a memory leak that ends in out-of-memory. On any Flash-Next configuration, four cards first: out of
memory when one step holds prompts of very different lengths. Speed and (correct) outputs are unchanged.

### Fixed
- **Garbled answers on two cards when a request joins a batch in flight.** A race in our 2-rank P2P all-reduce
  (`kernels/r9k_ar.hip`): the half of its double buffer was chosen by a per-block counter while the number of blocks
  followed the message size, so after a small message the next larger one could overwrite the previous message's
  last rows before the other rank had summed them. The last sequence of the batch then decoded garbage (the right
  beginning, then one token repeated). With more requests than `max_num_seqs`: 34-41% of rounds had a bad answer on
  Flash-Next TP2 (5-8% of answers), 8 of 900 answers on the 27B; after the fix 0 of 10,440. Every call now advances
  every block counter (fixed launch grid), and the compressed path shares the exact path's counters. The 4-rank
  kernels had the same construction and are fixed the same way. `tests/test_ar_race.py` reproduces it with the old
  grid and passes with the new one. On 0.1.0-0.2.1, `R9K_R4D_AR=0` (RCCL all-reduce) avoids it.
- **Out of memory in the prefill of Flash-Next's short convolution when a step holds prompts of very different
  lengths.** The stock method (and our drop-in for it) packs all of a step's prefills into `[prefills, longest,
  4*hidden]` and holds about six such tensors: 3,000 + 15 x 70 tokens peak at 4.8 GiB. On four cards a mixed-length
  soak at 16 running sequences went from 29.4 to 32.2 GiB in 40 seconds and died. Now packed by length (groups of
  at most 1.25x the step's tokens), the same bits, 0.4-0.5 GiB. `tests/test_ple_conv.py`.
- **Memory leak in the expert cache: Flash-Next with offloaded experts ran out of VRAM under mixed-length prompts.**
  The fused LRU path kept one set of align buffers per batch shape per layer for good (28 MiB per rank at a
  4,096-token chunk), and under real traffic nearly every prefill step has a new shape. At the 0.2.1 defaults a
  15-minute soak of 18k-30k-token prompts from 8 clients took a card from 30.5 to 32.6 GiB and killed the engine
  (77 requests served, 369 failed); fixed, the same soak serves 111 with none failed and VRAM flat at 31.0 GiB,
  and a 31-minute soak from 16 clients (270 to 28.5k tokens) serves 291 with none failed. Now one buffer set per
  layer, reused by every step. `tests/test_cache_shapes.py`.
- The 0.2.1 notes give Flash-Next TP2-offload prefill as 2,208-3,839 tok/s, 5-14% above 0.2.0. Both are BetterBench
  figures on its shuffled-paragraph filler, and the gain exists only for such narrow prompts (the cache can now
  follow their experts). Real text prefills at about 2,300-2,600 tok/s on both versions. README and PROGRESS say so.

### Added
- `bench/sanity_stress.py`: the 8-way sanity check, strict (the answer and nothing else), in rounds, at any
  concurrency and optionally after long prefills. `bench/soak.py`: mixed-length long-context soak.
  `bench/prefill_kinds.py`: prefill by kind of prompt.
- Release checklist (notes/picking-up.md): stress at more requests than `max_num_seqs`, soak with mixed lengths,
  on every configuration, before a tag.
- A same-day baseline of the 27B against the reference stack on the same two cards (PROGRESS.md): decode 196.6 vs
  197.5 tok/s, prefill 81-87%, TTFT 116 vs 65 ms, concurrency 94-97%.

### Rejected, with numbers
- `UTIL=0.96` for TP2 with offload: ran at 69 MiB free and died when the queue drained (PROGRESS.md 2026-10-01).

### Validation
- On the release code, every configuration: 26 unit gates, the all-reduce suites, full BetterBench (speed unchanged:
  97.4 / 157.3 / 197.5 tok/s for Flash-Next TP2 + offload / Flash-Next TP4 / 27B TP2), strict stress over
  `max_num_seqs` (0 bad of 9,500), mixed-length soaks (1,077 requests served, none failed; VRAM peaks 30.9 / 30.2 /
  32.5 GiB of 32.6).

## [0.2.1] - 2026-09-30

Flash-Next on **two** cards with the experts in host RAM: new defaults, measured end to end, and the tools that
found them. Full BetterBench against the 0.2.0 defaults: single-stream decode 97.4 tok/s (93.8), TTFT 484 ms (555),
prefill 2,208 / 3,558 / 3,839 / 3,793 (2,099 / 3,163 / 3,434 / 3,329), concurrency 87 / 109 / 116 / 118 / 113
(84 / 104 / 108 / 111 / 95), time to first token at 8 concurrent 0.95 s (7.1 s). Four-card numbers and all
numerics are unchanged. And a correction: 0.2.0's decode fusions cost no accuracy.

### Changed
- `serve/flashnext.sh` defaults `NSEQ=8` (the launcher's default was 4; benchmarks passed 16). Each request holds
  18 KV blocks whatever its length, and at TP2 with offloaded experts the graphs and activations for 16 sequences
  took the room of the requests they were for: four to six ran, the rest queued. Pass `NSEQ=16` for TP4.
- `R9K_LRU_THRESH` defaults to `0.99` (was `0.5`). Eight different requests route to ~150 distinct experts a
  layer; over 0.5 x 270 slots the cache manager inserted nothing, on 72% of steps, and every step read 31 experts
  a layer from host (2 GB, 207 ms per forward pass). BetterBench conc-8 with all eight running: 77 -> 118 tok/s.
- `R9K_LRU_GATHER` defaults to `64,16` (was `8,16`): the expert insert copy is ~15% faster at 8+ inserts and equal
  below. Outputs cannot change.
- Quality evals for a change of default use the full 1,319-question test set, not the first 800.

### Added
- `R9K_EXPERT_CACHE_STATS=1`: opt-in counters in the expert cache (distinct routed experts, inserts, experts read
  through from host, steps over the insert threshold), logged every `R9K_EXPERT_CACHE_STATS_SEC` seconds per rank;
  `tests/test_cache_stats.py`. `bench/mix.py` (conc-8 by workload mix) and `tuning/lru_gather_bench.py` (host -> VRAM
  copy rate of the insert kernel).
- What bounds Flash-Next at TP2 with offloaded experts, measured (PROGRESS.md 2026-09-29): the PCIe link. A miss is
  1.245 MiB per rank and the copy runs at the link rate (11.4-13.5 GB/s on PCIe 3); one prompt type misses 4.5%
  of its routed experts per step, four types 14%, which is what the checkpoint's routing profile predicts for 270
  slots (13.3%). The cards draw 206 W with one request and 170 W with eight.
- The card-placement rule, measured: tensor parallel wants both cards on one PLX switch, offloaded experts want
  one card per switch (same-switch pair: 81 / 54 / 1,379 single / conc-8 / prefill-8k vs 114 / 132 / 2,464).
- Operational note in the launcher and README: the first launch of a configuration gets a smaller KV pool than
  every later one (94k against 121k tokens at `NSEQ=8`); restart once.

### Rejected, with numbers (PROGRESS.md)
- 240 expert slots (more KV; -28% on a mixed batch, -6% single stream), `NBT=2048` as a default (-24% prefill),
  re-splitting the slots across layers by routing mass (13.3% -> 12.8% misses). `UTIL=0.96` ran clean with 28% more
  KV but has not held a 32k context under load: not adopted.

### Fixed
- **The quality statement of 0.2.0 was wrong in the project's disfavour.** It said the round-3 decode fusions
  together sit about half a point below the round-2 numerics. On the full 1,319-question test set they do not: the
  default scores 97.04% against 96.82% (5 / 8 discordant, p = 0.58), each of the five fusions alone is equally
  indistinguishable (6 / 6, 0 / 2, 5 / 8, 5 / 7, 6 / 5), and the reference reproduces itself to 1,318 of 1,319
  outputs. The half point came from evaluating on the first 800 questions, where the round-2 numerics score 98.0%
  (95.0% on the other 519).
- PROGRESS.md reported a concurrency regression for Flash-Next TP2 with offloaded experts (conc-8 132 vs 206 on
  2026-09-20). There is none: the two figures came from different harnesses (eight copies of one prompt against
  four different prompts).

## [0.2.0] - 2026-09-29

Qwen3.8-Flash-Next on four R9700s (TP4) goes ahead of the fastest known alternative stack on every metric:
single-stream decode, time to first token, prompt processing at every depth, and aggregate throughput at every
concurrency level -- measured on a PCIe 3 host; PCIe 5 would be faster still. Full BetterBench, TP4, 225 W:
decode 159.2 tok/s vs 134.1 (+19%), step p50 16.8 vs 20.4 ms, TTFT 94 vs 145 ms, prefill 6,408 / 7,365 /
7,451 / 7,182 vs 5,279 / 5,711 / 5,977 / 6,106 tok/s at 2k / 8k / 16k / 32k, concurrency 151 / 231 / 350 / 478 /
635 vs 126 / 197 / 303 / 427 / 542 at 1 / 2 / 4 / 8 / 16. v0.1.0 had Flash-Next at ~85 tok/s on two cards.

### Added
- **Four-card support.** `GPUS` / `TP` / `PORT` / `NAME` launcher knobs, TP=4 MoE and dense configs, and the
  host work that makes four cards behind two PLX switches usable: 32 GB BARs for both cards on each switch
  (`host/`, DKMS `chainfix` 1.2), switch-local P2P on both PEX 8747s via a guest placement module (2× peer
  bandwidth, worth 9-10% of prefill).
- **N-rank P2P all-reduce** (one-shot and two-shot) for TP>2, and a **compressed hierarchical 4-rank
  all-reduce** for prefill-sized messages (on by default).
- **Sparse attention (QSA) for Qwen4Exp**: our own bitmap / attention / merge kernels, and a **WMMA indexer
  scorer** (`r9k_qsa_score`) that scores only the visible columns instead of all 8,192 (prefill +10-12%).
- **Decode fusions**, each replacing a run of tiny per-step launches with one kernel (every HIP-graph node costs
  ~1.5 µs of dispatch on this ROCm): a bf16 skinny **router GEMM** for the MoE gate; fused **Gemma norm + rope**
  for the sparse-attention indexer (1-D or MRoPE positions, any stride); the **hyper-connection** gate mix,
  combine-norm and decode input mix; the **shared expert in four launches** with its sigmoid gate folded into
  the down GEMM epilogue; and the **Gated DeltaNet speculative-decode core** (`r9k_gdn_decode_mtp`: gating,
  delta-rule recurrence over the draft tokens and the gated RMS norm in one launch per sequence and head,
  replacing ~11 graph nodes per layer).
- **Prefill kernels**: per-row output scales from LDS and LDS-staged 16 B row stores in both MoE prefill
  epilogues (TP=4 down GEMM 1,191 → 690 µs); tiles that accept K % BK for the TP=4 down GEMM; the PLE prefill
  short conv on a tiled kernel (26.5 → 4.1 ms per 4k chunk).
- **Hybrid block-fp8 dispatch** and MXFP4 LM heads for decode; TP=4 shapes in the tuning table.
- **Prefill chunks up to 2,048 tokens captured in HIP graphs** (`CGSIZES`), removing ~285 ms of CPU-bound
  eager forward from short prompts (TTFT 137 → 88 ms).
- `R9K_*=stock` knobs for every fusion, `R9K_GDN_DEBUG` / `R9K_GDN_FUSED` diagnosis knobs, `tools/`
  benchmark harnesses (`bench/tp4vs2.sh`, probes, paired eval).
- This changelog; `notes/independence.md` now lists every runtime hook beyond vLLM's extension points.

### Changed
- **Base image: vLLM 0.30 nightly (rocm100, torch 2.12).** The whole stack runs unchanged on it.
- **Prefix caching off by default for Flash-Next** (`PREFIX_CACHE=1` restores it): the short-prefill root cause.
- MTP-3 stays the default after measuring MTP-4 (+4.4% single-stream, -14% at 16 concurrent; `MTP=4` is a knob).
- Both routed MoE GEMMs default to the 64×128 BK=32 prefill tile at TP=2 and TP=4.
- Compressed all-reduce on by default; `ar4` at 128 blocks.

### Fixed
- The fused indexer rope silently fell back to stock in serving: positions arrive as a stride-3 column view of a
  `[T, 3]` buffer, which the kernel now accepts.
- The Gated DeltaNet core must be a piecewise-graph splitting op like the vLLM op it replaces; without that a
  prefill piece captured it with stale kernels and the first request faulted. Registered at plugin load.
- Flash-Next's output gate is `sigmoid`, not silu; the GDN core supports both and its fit check logs its reason.
- Custom-op signatures carry type annotations (schema inference refused the untyped tensors at engine start).
- A staged-store epilogue overwrote its own row tables at cfg 17 (memory fault); the tables now sit past the stage.

### Quality
- Every change to a shipped default is checked by an 800-question chain-of-thought paired eval at concurrency 1
  (paired McNemar), plus the 8-prompt sanity set. The v0.2.0 default scores 97.50% on that eval (no detectable
  difference from the previous default alone, p = 0.22); across runs the round-3 decode fusions together sit
  about half a point below the round-2 build's 97.9-98.0%. `R9K_ROUTER=stock R9K_QSA_GLUE=stock R9K_HC_MIX=stock`
  restores round-2 numerics at ~10% of decode. Details in PROGRESS.md.

## [0.1.0] - 2026-09-22

First release: tuned gfx1201 kernels and a vLLM plugin running Qwen3.8-27B-NVFP4 and Qwen3.8-Flash-Next on 2×
R9700 with stock vLLM and stock ROCm 10.

### Added
- MXFP4 × FP8 MoE GEMM in three shapes (decode with in-block split-K, LDS-tiled prefill with a 17-entry tile
  table, fragment-tiled-activation prefill).
- Paged attention for head_dim 256 (GQA 1-8, block 16, bf16 and fp8 KV).
- 2-rank P2P all-reduce with a compressed path (Walsh-Hadamard rotation + 4-bit groups) for prefill messages.
- Expert LRU cache streaming from pinned host memory, int6 PLE gather, dense fp8 GEMM for LM heads, load-time
  NVFP4 → MXFP4 conversion.
- Registration entirely through vLLM's extension points; Apache-2.0 with one carve-out (see `NOTICE`).

[Unreleased]: https://github.com/bkvargyas/r9700-stack/compare/v0.3.8...HEAD
[0.3.8]: https://github.com/bkvargyas/r9700-stack/compare/v0.3.7...v0.3.8
[0.3.7]: https://github.com/bkvargyas/r9700-stack/compare/v0.3.6...v0.3.7
[0.3.6]: https://github.com/bkvargyas/r9700-stack/compare/v0.3.5...v0.3.6
[0.3.5]: https://github.com/bkvargyas/r9700-stack/compare/v0.3.4...v0.3.5
[0.3.4]: https://github.com/bkvargyas/r9700-stack/compare/v0.3.3...v0.3.4
[0.2.2]: https://github.com/bkvargyas/r9700-stack/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/bkvargyas/r9700-stack/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/bkvargyas/r9700-stack/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/bkvargyas/r9700-stack/releases/tag/v0.1.0
