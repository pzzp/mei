# Mei (`mei`) — 高性能纯全拼与中英混输输入法核心引擎

极简、高性能、纯 Rust 实现的全拼输入法核心引擎（Windows TSF 接入前已完成核心引擎、词库编译器、离线评测集与终端 TUI 模拟器）。

## 核心特性

- **零拷贝 `mmap` 架构**：静态中文词库（默认采用 Fcitx5 `libime` `dict_sc.txt` 原配底座，~8.5 MB）、英文词库（`en_dict.txt` 真实词频 + 科技/混输补集）与 2-gram 语言模型均编译为 8 字节对齐 + CRC32 校验的二进制镜像，`mmap` 秒开（~15 ms），无堆指针。
- **统一词图联合解码（Unified Lattice）**：
  - 414 标准全拼音节按 ASCII 字典序编码为 `SyllableId(u16)`，任意前缀/声母对应连续区间。
  - **Weighted Syllable DAG** 统一承载：精确全拼、尾缀补全、全简混拼、可配置声韵母模糊音（`z/zh`, `c/ch`, `s/sh`, `l/n`, `f/h`, `r/l`, `an/ang`, `en/eng`, `in/ing`, `ian/iang`, `uan/uang`）、高频手误容错（相邻字母换位如 `zhognguo`/`nihoa`/`shiuguo`、重键连击如 `zhonggguo`）及隔音符 `'`。
  - **前向 Beam Viterbi + 后向 A\*** 结合 **4.79M Backoff 2-gram 语言模型**（每状态预切片 L1 缓存查询），实现 **P50 ~0.18 ms / P99 ~0.75 ms** 的单次按键解码延迟。
- **原生中英混输**：英文词（含 `C++`、`UTF-8`、`win11`、`don't` 等）与中文词在同一词图里平权竞争，配合对称语种切换代价、大写字母意图触发与可选中英自动空格。
- **第三方词库热导入**：支持 Rime `.dict.yaml`（含无注音词库按字表自动注音）、搜狗细胞词库 `.scel`、通用 `.tsv`/`.txt`（兼容深蓝词库转换），自动做对数分位数归一化并作为独立只读层挂载，不污染主词库。
- **人性化动态记忆**：基于逻辑时钟（累计上屏次数）的指数半衰期衰减，同时记录 `UserUnigram` + `UserBigram`、支持分段选词自动造词、一键忘词/降权（墓碑机制），通过人类可读的 UTF-8 TSV WAL 增量持久化与自动压缩。

## Workspace 结构

- `crates/mei-core/` — 纯 Rust 核心引擎（零平台/UI 依赖）：音节表、二进制镜像格式、词典与 2-gram LM、DAG、词图解码器、动态用户记忆、会话状态机。
- `crates/mei-dictc/` — 词库与语言模型编译器：Fcitx5 `libime` / `.dict.yaml` / `.scel` / `.tsv` / ARPA 解析与二进制构建。
- `crates/mei-cli/` — 命令行工具：`build`（编译主库与 LM，支持 `--source libime|rime-ice`）、`import`（导入第三方词库）、`tui`（交互式终端输入法模拟器）、`eval`（离线评测与延迟基准）、`trace`（单句因果打分诊断）。
- `eval/cases.json` — 覆盖日常整句、多音字、简拼、模糊音、手误纠错、中英混输与纯中文防误切的 121 条离线评测用例。

## 快速上手

### 1. 编译真实词库与语言模型（若 `data/compiled/` 尚未生成）

```bash
cargo build --release --bin mei-cli
# 默认使用 Fcitx5 libime 原配词库（dict_sc.txt + lm_sc.arpa + en_dict.txt）
./target/release/mei-cli build
# 也可切换为雾凇拼音 rime-ice 主词库进行对比
./target/release/mei-cli build --source rime-ice
```

### 2. 启动 TUI 输入法模拟器体验打字手感

```bash
./target/release/mei-cli tui
# 可选：挂载第三方导入词库或默认开启常用模糊音
./target/release/mei-cli tui --fuzzy common --ext data/compiled/ext_tencent.meidict
```

**TUI 快捷键：**
- `Space` / `1-7`：选词上屏（支持分段选词与上下文传递）
- `Enter`：原样英文/ASCII 上屏（并自动学习未登录英文词）
- `←` / `→` / `↑` / `↓` / `Tab`：移动候选高亮
- `-` / `=` / `PgUp` / `PgDn`：翻页
- `Del` / `Ctrl+D`：遗忘/降权当前高亮词（墓碑机制）
- `F1` / `Shift+Tab`：中英直出切换
- `F2`：开关实时遥测与路径打分明细
- `F3`：切换模糊音（关闭 / 常用 / 全部）
- `F4`：开关手误容错
- `F5`：开关中英自动空格
- `Ctrl+L`：清空文本区 | `Ctrl+Q` / `Ctrl+C`：退出并压缩保存用户记忆

### 3. 导入第三方词库

```bash
# 支持搜狗 .scel、Rime .dict.yaml、深蓝转换 .tsv/.txt
./target/release/mei-cli import my_medical.scel -o data/compiled/ext_medical.meidict
./target/release/mei-cli tui --ext data/compiled/ext_medical.meidict
```

### 4. 运行离线评测与单句打分诊断

```bash
./target/release/mei-cli eval --verbose
./target/release/mei-cli trace yongrustxieyigeshurufa
```
