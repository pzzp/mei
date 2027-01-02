# `Mei-15M` 输入法专用神经语言模型：数学规范与两阶段训练设计方案

> **目标范围**：面向 `mei` 全拼与中英混输输入法的 `f = g + h` 字节同步解码器（见 [neural-lm-architecture.md](./neural-lm-architecture.md)），定义跨平台（桌面 PC、15W 轻薄本、骁龙 8 Gen 2 手机纯 CPU）统一的 **`Mei-15M`（14.43M 参数）** 纯单字符因果语言模型的词表契约、语料打包不变量、模型规格及两阶段统计自洽训练算法。

---

## 1. 下游解码契约与四条数学不变量

线上解码器在拼音字节偏移 $p$ 处，对由 $M$ 条词典/音节边 $e_{1..M}$（对应词条 $w_{1..M}$、音节读音 $s_{1..M}$）组成、解码展开为 $t$ 个学生单字符 token $W_{1..t} \in (\mathcal{V}_S)^t$（上文历史为 $C$，$H_i = [C, W_{<i}]$）的候选路径，精确打分项定义为：

$$g(W_{1..t}, e_{1..M}) = \sum_{i=1}^{t} \log P_\theta(W_i \mid H_i) + \sum_{m=1}^{M} \Big( \text{reading\_adj}(w_m, s_m) + \text{pinyin\_penalty}(e_m) + \text{tomb\_penalty}(e_m) + \text{switch\_penalty}(e_{m-1}, e_m) + \text{word\_penalty}(e_m) + \Delta_{\text{user}}(e_{m-1}, e_m) \Big)$$

其中 `word_penalty`（默认 `cfg.word_insertion_penalty + (-0.85)`）严格按**词图边数 $M$**（而非字符 token 步数 $t$）计价：相同词边数的跨字数路径（如 1 词边单字 `"先"` vs 1 词边双字 `"西安"`、1 词边 `"视力"` vs 1 词边 `"实力"`）精确对消、保持 $T=1.0$ 零字符步长偏置，同时阻断无词库支撑的双单字开放前缀硬拼（如 2 词边 `"因"+"性"`）篡位闭合多字词（1 词边 `"隐形"`）。到达输入末尾 $p = L$ 时，右侧启发项 $h \equiv 0$，候选排序完全由 $g$ 决定。

> **纯神经零 3-gram 解码落位契约（见 `crates/mei-core/src/decoder/neural_search.rs`）**：`LmBackend::Neural` 运行时 **100% 不读取 `StaticLm`（`zh_lm.meilm`，79 MB）**，`lm_score` 权重为 `1.0` 纯 `Mei-15M` 因果单字符对数似然：
> 1. **双单字跨边界错音词拦截**：在 `ZhDict::validate` 预提取全部双音节二字词哈希集 `two_char_hashes`，当路径连续拼接两个单字中文边 `(c1, s1) + (c2, s2)` 且 `c1 + c2` 在词库中仅存在于其他读音下（如 `yinxing → "银"[yin] + "行"[xing]` 拼出仅合法于 `yin hang` 的 `"银行"`）时，在 `reading_adj` 施加 `-8.0` 发音冲突惩罚，无需掺入任何 3-gram 词频混合；
> 2. **无上文首字平稳先验混合**：仅在 `context_text` 与 `prev_history` 均为空的 `tok_pos == 0` 处，对 `root_lp` 执行严格概率归一的凸混合 $P_0(v) = (1 - 0.20 M) P_{\text{BOS}}(v) + 0.20 P_{\text{dict\_1char}}(v)$（$\sum_{v \in \mathcal{V}_S} P_0(v) \equiv 1$），消除文档段首 `<BOS>` 对孤立虚词/口语词（如 `"de → 的"`、`"yaode → 要的"`）的位置抑制，而在一切非空上文及第 2 字起保持 100% 纯 `Mei-15M` 条件分布。

该下游契约要求训练出的模型 $P_\theta$ 严格满足以下四条不变量：

1. **跨步数全局概率校准（Zero Label Bias & $T = 1.0$ Calibration）**：
   同一拼音字节桶 `beams[p]` 内，消耗相同拼音字节但 token 步数 $t$ 不同的路径（如 `xian` 的 1 步 `"先"` vs 2 步 `"西安"`；`fangan` 的 `3+3` `"反感"` vs `4+2` `"方案"`；`tianjiayigeapi` 的 3 步 `"API"` vs 2 步 `"阿批"`；`"VSCode"` vs `"vscode"`）直接比较连加对数概率 $\sum_{i=1}^t \log P_\theta(W_i \mid H_i)$。因此：
   - 单步输出必须在全词表 $\mathcal{V}_S$ 上全局归一化；
   - 所有辅助损失在真实分布 $P^*$ 处的期望梯度必须恒为零（**严格恰当评分规则 / Fisher Consistency**），不得扭曲任意子集与补集之间的配分函数比例；
   - 知识蒸馏温度必须固定为 **$T = 1.0$**（$T > 1$ 会人为抬高单步熵，使多步路径连加时承受系统性负偏置）。
2. **因果前缀自由码（Prefix-Free Causal Filtration）**：
   所有非字节回退的正常词表项均为 **BMP 平面（$\le \text{U+FFFF}$）单字符**，多字符词项严格为 `0`。同一 `Text Prefix Trie` 节点只需 1 次前向即可通过 $O(1)$ 数组索引取出当前节点下全部同音候选字的条件对数概率。
3. **跨端冷主存响应边界（PC + 骁龙 8 Gen 2 手机纯 CPU）**：
   - 连续按键时（`128 ~ 224` 字历史 KV-Cache 已就绪），单次按键对前沿新增 $M_{\text{front}} \approx 4 \sim 8$ 个候选节点做 1 次小批量前向：台式机 `< 1.5 ms`、15W 轻薄本 `< 2.5 ms`、骁龙 8 Gen 2 大核脉冲 `< 3.0 ms`（中核省电频点 `< 6.5 ms`）；
   - 焦点切入已有文本时，向左读取 `64 ~ 96` 字（对齐分句边界）执行后台 Cold Prefill：骁龙 8 Gen 2 `< 15 ms`；
   - `Space` / 标点上屏写回客户端管道后，若 `Session::neural_context` 超过 **`192` 字符**水位（为分段选词 `locked_steps` 与多字节回退预留充足裕量，确保解码期 `prepare_context` 绝不触发 `224`-token 头部硬截断导致 KV-Cache 根节点失配），按分句边界裁剪保留 `112 ~ 156` 字（目标 `136` 字）并在后台执行干净 `<BOS>` Re-Prefill（同时若外部传入超 `224` tokens 文本，自动跳过起始处 `<0x80>..<0xBF>` UTF-8 续字节回退 token，守住完整字符边界契约）。
4. **首位置 `<BOS>` 锚定不变量（BOS-At-Zero Invariant）**：
   无论冷启动、TSF 焦点切入还是滑窗 Re-Prefill，线上推理序列在 `position_id = 0` 处**恒为 `<BOS>`（`token_id = 1`）**。训练与验证打包的每一个独立子文档段必须同样满足 `pos_id = 0 ↔ <BOS>`，严禁向模型喂入无前导 `<BOS>` 的半截文本切片。

---

## 2. 词表规范（`10,240` 纯单字符 BMP + 字节回退）

使用标准 `SentencePiece` 原生 `model_type = "char"` 构建，总大小固定为 **`V = 10,240`（$40 \times 256$）**：

| ID 区间 / 类别 | 数量 | 构成与契约约束 |
| :--- | :---: | :--- |
| 控制符 | `4` | `<unk>=0`, `<s>=1` (`<BOS>`), `</s>=2` (`<EOS>`), `<pad>=3` |
| 原始字节回退 | `256` | `<0x00>..<0xFF>`（`byte_fallback = True`），无损编码 `\n` (`<0x0A>`)、`\t` (`<0x09>`)、全部非 BMP 字符（如 Emoji `0xF0..0xF4` 及非 BMP 扩展区汉字）与词表外生僻 BMP 字符 |
| 保底汉字集 | `~8,688` | **BMP 内**（`ord(c) <= 0xFFFF`，覆盖 CJK 基本区、扩展 A 区及 `'〇'` `U+3007`）的 `8105.dict.yaml` 全部 `7,978` 个 BMP 规范字 $\cup$ `Qwen3` 词表内出现过的全部 BMP 汉字 |
| 保底可打印 ASCII | `95` | 全部 95 个可打印 ASCII（`0x20..0x7E`；其中空格 `0x20` 在 SentencePiece 词表内转义存储为单字符 piece `'▁'` `U+2581`） |
| 保底拼音/希腊/标点符号 | `~290` | 26 个汉语拼音带调/变音字母（`üÜ āáǎà...ǖǘǚǜ`）、48 个大小写希腊字母（`Α~Ω, α~ω`）、全套中文全角标点及高频数学/箭头符号（`±×÷≠≤≥≈∞√∑∂∇∈→←` 等） |
| 语料高频 BMP 单字符补齐 | 补足至 `10,240` | 由训练语料按字频补齐剩余 **BMP 单字符**（并附确定性 BMP 常用符号/汉字备选池保底，确保即使在小规模冒烟语料下输出词表亦严格等于 `10,240`） |

### 词表构建与代数不变量（构建后通过 `assert` 强制核验）
1. `sp.vocab_size() == 10_240`；构建时训练流仅喂入不含非 BMP 码位与不含控制字符的文本行，`required_chars` 中不含字面空格 `' '`（空格通过在输入文本中提供带空格行并开启 `allow_whitespace_only_pieces = True` 保证以 `'▁'` 入表），并将完整保底字符集重复写入训练流头部以防低频丢字。
2. 除 `4` 个控制符与 `256` 个 `<0x00>..<0xFF>` 字节项外，所有 `9,980` 个单字符词项（记为 $\mathcal{V}_S^{\text{char}}$）解码为 `str`（将 `'▁'` 还原为空格 `' '` `0x20` 后）必须满足 **`len(ch) == 1` 且 `ord(ch) <= 0xFFFF`**（多字符 piece 严格为 `0`，非 BMP 单 token 严格为 `0`），且不同 `sid` 对应的还原字符两两互异。
3. `8105.dict.yaml` 中全部 `7,978` 个 BMP 规范字与全部 `95` 个可打印 ASCII 字符的单 token 覆盖率严格为 **`100.00%`**。
4. **`U+2581` 归一化与三端（Python / `llama.cpp` / 纯 Rust）严格等价性**：
   因 SentencePiece `escape_whitespaces` 与 `llama.cpp` `llama_escape_whitespace` 均将 `' '`（`0x20`）映射为 `'▁'`（`U+2581`）而不二次转义输入中的字面量 `U+2581`，语料清洗时**统一将字面量 `U+2581` 归一化为空格 `' '`（`0x20`）**。在一切不含字面量 `U+2581` 的任意 UTF-8 文本上，Python `SentencePiece`、C++ `llama_tokenize` 与纯 Rust 静态直查表 `BMP_TO_ID: [u16; 65536]`（未命中或 `> 0xFFFF` 直接拆为该字符的 1~4 个 UTF-8 `<0xXX>` ID；若将 `BMP_TO_ID[0x2581]` 同样指向 `id('▁')`，则在全 `63,488` 个非代理项 BMP 码位及一切 UTF-8 文本上三端 **100% 逐 token 恒等**）。

---

## 3. 模型架构规范（`Mei-15M`）

采用标准 `Qwen3ForCausalLM` 结构（零自定义算子，100% 兼容 `llama.cpp` GGUF 与纯 Rust AVX2 / ARMv9 `i8mm` 内核）：

| 超参数 | 数值 | 设计依据 |
| :--- | :---: | :--- |
| `vocab_size` | `10,240` | $40 \times 256$，整除 `QK_K = 256` 量化超块 |
| `hidden_size` ($D$) | `256` | $1 \times 256$；球面随机最大内积串扰 $\sqrt{2\ln V / D} \approx 0.269$，严格大于单音节最大同音簇基数（$130$） |
| `num_hidden_layers` ($L$) | `12` | 宽深比 $D / L = 21.3$（覆盖 2 层单字构词 + 4 层短语句法/Induction Head + 6 层跨分句长语境） |
| `intermediate_size` ($FF$) | `1,024` | $4 \times 256 = 4D$（SwiGLU），整除 `256` 超块 |
| `num_attention_heads` ($H_Q$) | `4` | `head_dim = 64`（32 组 RoPE 波长通道），启用每头 `QK-Norm`（RMSNorm） |
| `num_key_value_heads` ($H_{KV}$) | `2` | GQA `4:2`；256 满窗 FP16 KV-Cache 仅 `1.50 MiB`，单 Trie 分支节点仅 `6.00 KiB` |
| `tie_word_embeddings` | `True` | 嵌入参数 `2.62M`（`18.2%`），12 层推理主干 **`11.80M`（`81.8%`）**，精确总参数 **`14,425,856`（`14.43M`）** |
| `rope_theta` / `max_pos` | `10000.0` / `512` | 训练块长 `seq_len = 256`，预留 `512` 安全上限 |
| 导出量化体积 | `Q8_0 = 14.6 MiB` / `Q4_K_M = 8.6 MiB` | `Q8_0` 零量化精度损失且免超块解包开销 |

---

## 4. 语料清洗、增广与单数组 `<BOS>` 块打包契约（`data_v3`）

### 4.1 清洗、领域配比与去空格增广
1. **无损字符清洗**：统一 `\r\n / \r → \n`，剔除除 `\n, \t` 外的 ASCII 控制字符，并将字面量 `U+2581`（`'▁'`）替换为空格 `' '`（保证 UTF-8 字节与学生 token 字节严格一一对应）。
2. **领域配比（去百科化，聚焦真实输入语境）**：
   - **真实人类问答与口语讨论（`Zhihu-KOL`）**：目标占比 **`~52% ~ 58%`**；
   - **日常对话与中英代码技术交流（`smoltalk-chinese`：`coding`, `everyday`, `advice-seeking`, `information-seeking`，剔除 `creative-writing` / `editing` 冗长合成腔）**：目标占比 **`~22% ~ 26%`**；
   - **高质量现代中文通用语料（`Fineweb-Edu-Chinese-V2.1` `4_5` + 限量 `3_4`）**：总占比严格限制在 **`<= 22%`**。
3. **中英零空格紧邻增广（对齐 `mei` 无自动空格上屏契约）**：
   对每篇文档以 **`p = 0.65`** 的概率剥离**汉字与 ASCII 字母/数字之间**的单个排版空格（正则：`(?<=[\u4e00-\u9fff\u3400-\u4dbf]) (?=[A-Za-z0-9])` 与 `(?<=[A-Za-z0-9]) (?=[\u4e00-\u9fff\u3400-\u4dbf])`），不触碰纯英文单词间空格或代码缩进。

### 4.2 字符级三态上下文分段与精确 `<EOS>` 契约
所有切段统一在**分词前的 Unicode 字符序列**上执行（绝不在分词后按 token 下标硬切，从根源杜绝劈开 4 字节非 BMP Emoji 的 `<0xF0..>` 序列）：

1. **长文档字符级自然切段（70%+ 权重）**：
   - 设单段最大正文字数上限 `max_chars = 236`（编码后加上 `<BOS>` 及可选 `<EOS>`；若编码后极少数含多字节回退段超出 `254` tokens，则按完整字符回退裁至 $\le 254$ tokens）。
   - 若完整文档编码后满足 `1 + len(ids) + 1 <= 256`，保留为完整终止段 `[<BOS>, *ids, <EOS>]`。
   - 若文档超出单块容量，在字符区间 `[120, max_chars]` 内向右搜索最近的分句边界字符（集合 `。？！?!\n，；,; `）：
     - 若区间内无任何边界字符，则在 `max_chars` 完整 Unicode 字符边界处切分；
     - 切分后对下一子段执行 `lstrip("\n")`（防止产生 `[<BOS>, <0x0A>, ...]` 段首空行污染），若剩余尾部不足 `32` 个字符且总长可均分，则将最后一次切点前移使末两段长度均衡（防止制造 `< 10` 字的残尾伪短句）；
     - **非末尾子段**：编码为 `[<BOS>, *ids]`（**绝不追加伪 `<EOS>`**，与线上滑窗 Re-Prefill `[<BOS>] + 分句...` 严格同分布）；
     - **末尾子段**：编码为 `[<BOS>, *ids, <EOS>]`（仅在真实文档结尾放置 `<EOS>`）。
2. **独立 `<BOS>` 短句与去尾标点样本（~15% ~ 20% `<BOS>` 起点）**：
   从真实人类提问标题、用户对话轮次及自然短句中提取 `4 ~ 36` 字单行短句：50% 保留原句尾标点编码为 `[<BOS>, *ids, <EOS>]`；50% 剥离句尾 `？?。！!` 并编码为未完结段 `[<BOS>, *ids]`（**不追加 `<EOS>`**，对齐用户正在输入句尾助词 `吗/呢/吧` 的在线前缀态）。

### 4.3 单数组 `uint16[256]` 块打包与在线派生掩码/标签不变量
离线仅存储单一二维定长块数组 **`x: uint16[N_blocks, 256]`**（`train_blocks.bin` 与 `val_blocks.bin`，拒绝冗余保存 `(x, y, y2)` 以消除体积膨胀与多源漂移）：
- 将打乱后的子段（每段必以 `BOS_ID = 1` 开头，段内不含 `BOS_ID` 或 `PAD_ID = 3`）贪心拼入长度 `L = 256` 的块中；块尾剩余不足装入下一子段的槽位填 `PAD_ID = 3`（保证每一块 `x[b, 0] == BOS_ID` 100% 成立）。
- 训练与验证时，由单一输入张量 `x`（形状 `[B, L]`）**唯一确定性在线派生** `doc_id`、`pos_ids`、4D 块对角布尔注意力掩码 `allow_mask`、一步目标 `y` 与二步目标 `y2`：
  1. `valid = (x != PAD_ID)`，`doc_id = torch.where(valid, (x == BOS_ID).cumsum(dim=1), 0)`（有效子段编号 `1, 2, ...`，尾部 `<PAD>` 编号恒为 `0`）；
  2. 每个子段起点 `x == BOS_ID` 处 `pos_ids` 精确重置为 `0`；
  3. 4D 掩码：`allow[b, 0, q, k] = ((doc_id[b, q] == doc_id[b, k]) & (doc_id[b, q] > 0) & (q >= k)) | (q == k)`（既严格阻断跨子段与 `<PAD>` 列注意力泄漏，又通过主对角线保底确保 `<PAD>` 查询行不会出现全 `-inf` Softmax `NaN`）；
  4. **一步标签 `y`（形状 `[B, L]`）**：对 $0 \le t \le L-2$，当 `doc_id[:, t] > 0` 且 `doc_id[:, t] == doc_id[:, t+1]` 时 `y[:, t] = x[:, t+1]`，否则 `y[:, t] = -100`；末位 `y[:, L-1] = -100`；
  5. **二步标签 `y2`（形状 `[B, L]`，供 `t+2` MTP 使用）**：对 $0 \le t \le L-3$，当 `doc_id[:, t] > 0` 且 `doc_id[:, t] == doc_id[:, t+2]` 时 `y2[:, t] = x[:, t+2]`，否则 `y2[:, t] = -100`；末两位 `y2[:, L-2:] = -100`（**严格屏蔽每个子段倒数第 2 位 `t = m - 2` 与最后 1 位 `t = m - 1`**，彻底杜绝 `t + 2` 跨越边界预测下一子段 `<BOS>` 或 `<PAD>`）。

---

## 5. 两阶段统计自洽训练算法

### 5.1 Stage 1：全局校准预训练 + 对称音节等价类损失（本机 `RTX 4060 Ti` 执行）

#### (1) 对称音节等价类交叉熵 $\mathcal{L}_{\text{Syl-CE}}$（严格恰当评分规则证明）
从 `8105.dict.yaml` 提取全部 `7,978` 个 BMP 规范汉字（`ord(c) <= 0xFFFF`）的主有效读音（读音权重 $\ge 0.05 \times \max\text{weight}$），按拼音音节 $\pi \in \{1, \dots, \Pi\}$（实测非平凡音节桶 $\Pi = 391$，最大桶 `yi` 含 $130$ 字，零截断）建立**固定音节词表子集** $G_\pi \subset \mathcal{V}_S$（$|G_\pi| \ge 2$）。

对任意有效预测位置 $t$（`y_t != -100`，模型全词表 logits 为 $z_t \in \mathbb{R}^{V}$），定义单步对称音节损失为：

$$\ell_{\text{Syl}}(z_t, y_t) = \sum_{\pi : y_t \in G_\pi} \left( -z_{t, y_t} + \log \sum_{u \in G_\pi} \exp(z_{t, u}) \right)$$

（当 $y_t$ 为标点、ASCII、`<EOS>` 或无同音字的孤立读音字时，空和自然为 $0$。）对微批次内全部 $N_{\text{valid}} = \sum_{b,t} \mathbf{1}[y_{b,t} \neq -100]$ 个有效预测位置取与全局交叉熵**完全相同的确定性分母 $N_{\text{valid}}$** 求均值：

$$\mathcal{L}_{\text{Syl-CE}} = \frac{1}{\max(1, N_{\text{valid}})} \sum_{b, t : y_{b,t} \neq -100} \ell_{\text{Syl}}(z_{b,t}, y_{b,t})$$

> **定理 1（Fisher 一致性与零配分偏移）**：设某前缀 $H_t$ 下真实条件分布为 $P^*(\cdot)$，模型分布为 $P_\theta(v) = \frac{e^{z_v}}{\sum_u e^{z_u}}$。则期望音节损失满足：
> $$\mathbb{E}_{W \sim P^*}[\ell_{\text{Syl}}(z, W)] = \sum_{\pi=1}^{\Pi} P^*(G_\pi) \sum_{w \in G_\pi} P^*(w \mid G_\pi) \big(-\log P_\theta(w \mid G_\pi)\big) = \text{const}(P^*) + \sum_{\pi=1}^{\Pi} P^*(G_\pi)\, D_{\mathrm{KL}}\!\Big(P^*(\cdot \mid G_\pi) \,\Big\|\, P_\theta(\cdot \mid G_\pi)\Big)$$
> 对任意词表分量 $z_v$（记重数 $k(v) = |\{\pi : v \in G_\pi\}| \in \{0, 1, 2, 3\}$）求导：
> $$\frac{\partial}{\partial z_v} \mathbb{E}_{W \sim P^*}[\ell_{\text{Syl}}(z, W)] = \sum_{\pi : v \in G_\pi} \left( -P^*(v) + P^*(G_\pi)\frac{P_\theta(v)}{P_\theta(G_\pi)} \right)$$
> 当 $P_\theta = P^*$ 时，每一项恒等于 $0$。故 $\mathcal{L}_{\text{CE}} + \beta \mathcal{L}_{\text{Syl-CE}}$ 的**唯一全局最小解严格为 $P_\theta = P^*$**，既不产生多音字权重偏置，也不改变汉字与英文/标点/`<EOS>` 之间的全局概率比；在驻点处其 Hessian 对角元按 $(1 + k(v)\beta) P^*(v)$ 缩放（单音汉字放大 $1+\beta$ 倍，少数双/三音高频字放大 $1+2\beta$ / $1+3\beta$ 倍）。

#### (2) Stage 1 总损失与训练超参
结合训练期专用的轻量 `t+2` 辅助头 $\mathcal{L}_{\text{MTP}}$（`RMSNorm(256) + Linear(256, 256, bias=False)` 复用共享 `lm_head.weight`，仅在 `y2 != -100` 位置计算标准交叉熵，导出 GGUF 时剥离）：

$$\mathcal{L}_{\text{S1}} = \mathcal{L}_{\text{CE}} + 0.20\,\mathcal{L}_{\text{Syl-CE}} + 0.10\,\mathcal{L}_{\text{MTP}(t+2)}$$

- **硬件与吞吐配置（本地 `RTX 4060 Ti 8GB`）**：BF16 混合精度 + PyTorch SDPA（传入 4D 块对角掩码走 `EFFICIENT_ATTENTION` 内核，`torch.compile` 预热后稳态实测吞吐 `~165k tok/s`，峰值显存 `~4.2 GB`）+ Fused `AdamW(β1=0.9, β2=0.95, eps=1e-8, wd=0.1)`；
- **学习率与训练量**：`seq_len = 256`，`global_batch = 65,536 tok/step`（`batch_size=64 × grad_accum=4`），Warmup `3%` → `max_lr = 1.8e-3` → Cosine 衰减至 `1.2e-4`；总训练量 **`1.2B ~ 1.5B` tokens**（约 $83\times \sim 104\times$ 模型参数量，本地单卡约 `2.0 ~ 2.5` 小时完成）。

---

### 5.2 Stage 2：4D 树形掩码单次前向越界覆盖精确蒸馏（后续阶段契约规范）

为确保 Stage 1 产出的词表与检查点无缝衔接 Stage 2 蒸馏（教师 `Qwen3-8B-Base`，温度 **$T = 1.0$**），在此严格定义 Stage 2 零下溢越界覆盖数学规范：

#### (1) 基础符号定义
- 设原始文档 UTF-8 字节串为 $x \in \Sigma^+$，其完整 UTF-8 码位边界偏移集合为 $\mathcal{B}_{\text{utf8}}(x) \subseteq \{0, 1, \dots, |x|\}$（含 $0$ 与 $|x|$）。
- $\tau_T : \Sigma^* \to \mathcal{V}_T^*$ 为教师不加特殊符号的规范 BPE 编码映射（$\tau_T(\varepsilon) = \varepsilon$）；$\beta_T : \mathcal{V}_T \to \Sigma^*$ 为每个教师 token 的原始 UTF-8 字节串（对 `tid != eos_T` 且 $|\beta_T(\text{tid})| = 0$ 的全部 `292` 个特殊/矩阵填充行，在教师 `softmax` 前严格置 $z_{T, \text{tid}} = -\infty$）。
- 对教师主干编码 $\tau_T(x) = (u_1, \dots, u_M)$，记第 $j$ 个主干 token 的字节区间为 $[c_j, d_j)$（$c_1 = 0, d_M = |x|$）。
- 对任意前缀节点 $\mathbf{n} \in \mathcal{V}_T^*$（满足 $|\beta_T(\mathbf{n})| < a_i$ 且 $\beta_T(\mathbf{n}) = x_{<|\beta_T(\mathbf{n})|}$），记剩余待跨越非空后缀字节串为 $r_{\mathbf{n}}(a_i) = x_{[|\beta_T(\mathbf{n})| : a_i)} \in \Sigma^+$，教师严格越界扩展 token 集为：
  $$\mathcal{E}(r_{\mathbf{n}}(a_i)) = \Big\{ u \in \mathcal{V}_T \setminus \{\text{eos}_T\} \;\Big|\; |\beta_T(u)| > |r_{\mathbf{n}}(a_i)|,\; r_{\mathbf{n}}(a_i) \prec \beta_T(u) \Big\}$$
  其越界残余后缀字节串为 $\eta(\mathbf{n}, u, a_i) = \beta_T(u)_{[|r_{\mathbf{n}}(a_i)| : )} \in \Sigma^+$。

#### (2) UTF-8 边界作用域、主干保底回退窗口与对数域防下溢树权重
- **作用域**：仅在属于完整 UTF-8 码位边界的学生预测步 $a_i \in \mathcal{B}_{\text{utf8}}(x)$ 上计算教师蒸馏损失（占 $>99.99\%$ 位置；对非 BMP Emoji 4 字节回退内部的第 $2\sim 4$ 续字节步 $a_i \notin \mathcal{B}_{\text{utf8}}(x)$，绝不调用 $\tau_T$，仅由硬标签 $\mathcal{L}_{\text{CE}}$ 监督）。
- **主干保底回退集合 $\mathcal{N}_i$**：
  - 当 $a_i = 0$（`<BOS>` 预测首字）时：$\mathcal{N}_0 = \emptyset$，精确落点节点 $\mathbf{n}_0^* = [\text{bos}_T]$；
  - 当 $a_i \in \mathcal{B}_{\text{utf8}}(x) \cap (0, |x|]$ 时：设覆盖字节 $a_i - 1$ 的唯一规范主干 token 起点为 $c_{j(a_i - 1)} < a_i$，取回退左界 $b_{\min}(a_i) = \min\big(\max(0, a_i - 12),\, c_{j(a_i - 1)}\big)$（强制保底包含长 $>12$ 字节英文/代码 BPE 主干起点），**仅保留越界集非空的存活前缀节点**定义：
    $$\mathcal{N}_i = \Big\{ [\text{bos}_T] \cdot \tau_T(x_{<b}) \;\Big|\; b \in \mathcal{B}_{\text{utf8}}(x),\; b_{\min}(a_i) \le b < a_i,\; \mathcal{E}(x_{[b : a_i)}) \neq \emptyset \Big\}, \qquad \mathbf{n}_i^* = [\text{bos}_T] \cdot \tau_T(x_{<a_i})$$
  由停止时唯一性，对任意 $\mathbf{n}_1 \neq \mathbf{n}_2 \in \mathcal{N}_i$ 及 $u_m \in \mathcal{E}(r_{\mathbf{n}_m}(a_i))$，因 $|\beta_T(\mathbf{n}_1 \cdot u_1)| > a_i > |\beta_T(\mathbf{n}_2)|$，所有越界柱集 $\mathrm{Cyl}(\mathbf{n}, u)$ 与精确落点柱集 $\mathrm{Cyl}(\mathbf{n}_i^*)$ 两两严格互斥。
- **前缀树构造与全对数证据凸组合（彻底根除 FP32 次正规数与 `0/0` 下溢）**：
  将文档所有活跃节点 $\bigcup_i (\mathcal{N}_i \cup \{\mathbf{n}_i^*\})$ 的**完整根到叶 token 路径**插入以 $[\text{bos}_T]$ 为根的前缀树 $\mathcal{T}$，通过 4D 树祖先掩码 `allow[q, k] = (k is ancestor of q)` 与树深度 `pos_ids[q] = depth(q)` 在 **1 次教师前向**中取得每个节点 $\mathbf{n} \in \mathcal{T}$ 的已屏蔽非法槽位 logits $z_T(\mathbf{n})$（`log_softmax` 记为 $\log P_T(\cdot \mid \mathbf{n})$），累加得到根到节点精确对数似然 $\ell(\mathbf{n}) = \sum_{e \in \text{root}\to\mathbf{n}} \log P_T(u_e \mid \text{parent}(e))$（$\ell([\text{bos}_T]) = 0$）。
  在每步 $i$，将节点路径对数似然与局部越界对数质量直接合并为**总对数证据** $\tilde{\ell}_i$：
  $$\tilde{\ell}_i(\mathbf{n}) = \ell(\mathbf{n}) + \operatorname{logsumexp}_{u \in \mathcal{E}(r_{\mathbf{n}}(a_i))} \log P_T(u \mid \mathbf{n}) \quad (\mathbf{n} \in \mathcal{N}_i), \qquad \tilde{\ell}_i(\mathbf{n}_i^*) = \ell(\mathbf{n}_i^*)$$
  令节点后验混合权重 $\alpha_i = \operatorname{softmax}_{\mathbf{m} \in \mathcal{N}_i \cup \{\mathbf{n}_i^*\}}\!\big(\tilde{\ell}_i(\mathbf{m})\big)$（平移后分母恒 $\ge e^0 = 1.0$），以及越界集内局部条件分布 $P_T\big(u \mid \mathbf{n}, \mathcal{E}(r_{\mathbf{n}}(a_i))\big) = \operatorname{softmax}_{u \in \mathcal{E}(r_{\mathbf{n}}(a_i))}\!\big(z_{T, u}(\mathbf{n})\big)$，则精确越界覆盖目标分布表示为严格凸组合：
  $$P_T^{\to S}(v \mid h_i) = \sum_{\mathbf{n} \in \mathcal{N}_i} \alpha_i(\mathbf{n}) \sum_{u \in \mathcal{E}(r_{\mathbf{n}}(a_i))} \Pi_\psi\big(v \mid \eta(\mathbf{n}, u, a_i)\big)\, P_T\big(u \mid \mathbf{n}, \mathcal{E}(r_{\mathbf{n}}(a_i))\big) \;+\; \alpha_i(\mathbf{n}_i^*) \sum_{u' \in \mathcal{V}_T} \Pi_\psi(v \mid u')\, P_T(u' \mid \mathbf{n}_i^*)$$

#### (3) 因果静态字节投影核 $\Pi_\psi(v \mid \eta)$（消除残缺 UTF-8 污染非法字节槽位）
对教师 `eos_T` 令 $\Pi_\psi(\text{eos}_S \mid \text{eos}_T) = 1$；对任意非空字节串 $\eta \in \Sigma^+$：
1. 若 $\eta$ 首部可解码出一个完整 UTF-8 字符 $c$：若 $c \in \mathcal{V}_S^{\text{char}}$ 则以概率 $1$ 投影至 $\mathrm{id}_S(c)$；否则（如非 BMP Emoji 或词表外生僻 BMP 字）以概率 $1$ 投影至首字节回退项 $\mathrm{id}_S(\texttt{<0x\{\eta[0]:02X\}>})$；
2. 若 $\eta$ 首部为**残缺未闭合 UTF-8 字节前缀**：
   - 若 $\eta[0] \ge \texttt{0xF0}$（4 字节非 BMP 前缀片）：以概率 $1$ 投影至 $\mathrm{id}_S(\texttt{<0x\{\eta[0]:02X\}>})$；
   - 若 $\eta[0] < \texttt{0xF0}$（如 `Qwen3` 拆开 `'〇'` 的 `b'\xe3\x80'`、拆开 `'ǖ'` 的 `b'\xc7'`，或带前导前缀 $r$ 的残缺词项 `b' \xe6\x9b'`）：设当前词项已匹配前缀字节串为 $r$（精确落点一步前瞻项取 $r = \varepsilon$，越界项取 $r = r_{\mathbf{n}}(a_i)$），定义静态未合并候选集 $\mathcal{U}_{\text{unmerged}}(r, \eta) = \{v \in \mathcal{V}_S^{\text{char}} : \eta \prec \beta_S(v) \text{ 且 } r \cdot \beta_S(v) \notin \beta_T(\mathcal{V}_T)\}$。若 $\mathcal{U}_{\text{unmerged}}(r, \eta) \neq \emptyset$，则按**加一（Laplace）平滑**静态语料字频比例 $\frac{\mathrm{count}(v) + 1}{\sum_{w \in \mathcal{U}_{\text{unmerged}}(r, \eta)} (\mathrm{count}(w) + 1)}$ 在该集合内分配权重（分母恒 $\ge 1$，零频保底字自动退化为均匀分布，严格和为 $1$，**严禁偷看未来真值 $y_i$，亦绝不向不可达的 `<0xC2..0xEF>` 倾倒概率**）；若为空集，则投影至 $\mathrm{id}_S(\texttt{<0x\{\eta[0]:02X\}>})$。

#### (4) Stage 2 损失函数（Rao-Blackwell 化音节软 KL）
将 Stage 1 的 $\ell_{\text{Syl}}$ 在 $W \sim P_T^{\to S}(\cdot \mid h_i)$ 下取解析期望，得到无自由变量、零除零风险的 Stage 2 总损失：

$$\mathcal{L}_{\text{S2}}(h_i) = D_{\mathrm{KL}}\!\Big(P_T^{\to S}(\cdot \mid h_i) \,\Big\|\, P_\theta(\cdot \mid h_i)\Big) + 0.20 \sum_{\substack{\pi = 1 \\ P_T^{\to S}(G_\pi \mid h_i) > 10^{-12}}}^{\Pi} P_T^{\to S}(G_\pi \mid h_i)\, D_{\mathrm{KL}}\!\Big(P_T^{\to S}(\cdot \mid h_i, G_\pi) \,\Big\|\, P_\theta(\cdot \mid h_i, G_\pi)\Big) + 0.05\,\mathcal{L}_{\text{CE}}$$

*(注：因 $P_\theta(W_i \mid H_i)$ 仅接收纯文本前缀而不接收拼音特征，当 Stage 2 已在 $T=1.0$ 下精确对齐单步条件分布时，概率链式法则已保证任意多步前缀柱集概率自动对齐；不再预设独立的原生 BPE 序列似然 Stage 3 训练阶段，从根源避免开放前缀右边界未边缘化坍塌，完整引擎开放拼音解码直接作为终态验收基准。)*

---

## 6. 第一阶段交付与验真门禁（Verification Gates）

在启动完整 Stage 1 长跑前与完成后，必须依次通过以下定量可观测门禁：

1. **词表不变量门禁**：`vocab_size == 10,240`，`multi_char_pieces == 0`，`non_bmp_single_pieces == 0`，`8105.dict.yaml` 全部 `7,978` 个 BMP 规范字与 `95` 可打印 ASCII 单 token 覆盖率 `100.0%`；GGUF 导出后 C++ `llama_tokenize`、Python `SentencePiece` 与 `BMP_TO_ID` 在清洗后全 BMP 码位、中英混输、代码符号、换行及 Emoji 探针上 **100% 逐 token 一致**。
2. **单数组块打包与掩码门禁**：
   - 抽检 `train_blocks.bin` / `val_blocks.bin`：`100%` 块首 `x[:, 0] == BOS_ID`；在线派生的 `y` 在子段末位为 `-100`，`y2` 在子段**倒数第 2 位与最后 1 位**均为 `-100`；非末尾长文切段处无伪 `<EOS>` 且无段首孤立 `\n`；
   - 4D 块对角掩码隔离测试：含双子文档 + 尾部 `<PAD>(3)` 的 `256` 块中，篡改第 1 篇子文档内容，第 2 篇子文档所有位置的 logits 最大绝对变化量严格为 **`0.0`**，且反向传播零 `NaN`。
3. **对称音节损失梯度驻点单测**：在全词表 $V = 10,240$（含多音字重叠桶与非汉字项）上随机生成 $P^*$ 并取 $z^* = \log P^*$，FP64 数值验证解析期望梯度无穷范数 $< 10^{-12}$。
4. **Stage 1 完成态评测门禁**：
   - 完整覆盖验证集 `val_blocks.bin` 上困惑度单调健康收敛、全程零 NaN；
   - 导出 `F16 / Q8_0 / Q4_K_M` GGUF，在统一 71 题 IME 基准（[eval_ime_bench.cpp](../experiments/mei-lm/eval_ime_bench.cpp)）与 `mei-cli` 语境探针上实测精度与 CPU-4T / GPU 延迟。
