# MEI (`mei`) — 高性能纯全拼与中英混输输入法

极简、高性能、纯 Rust 实现的中文全拼与中英混输输入法（核心引擎 + 词库编译器 + 离线评测/TUI + Windows TSF 客户端/本地守护进程）。

## 核心特性

- **零拷贝 `mmap` 架构**：静态中文词库（默认采用 Fcitx5 `libime` `dict_sc.txt` 原配底座，~8.5 MB）、英文词库（`en_dict.txt` 真实词频 + 科技/混输补集）与 3-gram 语言模型均编译为 8 字节对齐 + CRC32 校验的二进制镜像，`mmap` 秒开（~15 ms），无堆指针。
- **统一词图联合解码（Unified Lattice）**：
  - 414 标准全拼音节按 ASCII 字典序编码为 `SyllableId(u16)`，任意前缀/声母对应连续区间。
  - **Weighted Syllable DAG** 统一承载：精确全拼、尾缀补全、全简混拼（含句中单字母声母简拼）、可配置声韵母模糊音（`z/zh`, `c/ch`, `s/sh`, `l/n`, `f/h`, `r/l`, `an/ang`, `en/eng`, `in/ing`, `ian/iang`, `uan/uang`）、高频手误容错（相邻字母换位如 `zhognguo`/`nihoa`/`shiuguo`、重键连击如 `zhonggguo`）及隔音符 `'`。
  - **双语言模型后端可配置按需热切换**：
    - **`ngram`（默认）**：4.79M 2-gram + 2.19M 3-gram Backoff 零拷贝语言模型（前向 Beam Viterbi + 后向 A\*），亚毫秒级单次按键延迟，默认启动不读取神经模型权重。
    - **`neural`（`Mei-15M` 纯神经语言模型，零 3-gram 依赖）**：零外部 C/C++ 依赖的纯 Rust `Qwen3` GGUF 引擎（`12L × 256D`、GQA `4:2` + `QK-Norm`、`V = 10,240` 纯单字符词表、`Q8_0 × Q8_0` AVX2+FMA/VNNI / NEON 推理 + Radix Prefix-Trie KV-Cache），采用完全脱离 `zh_lm.meilm` 的 **`f = g + suffix_h` 字节同步纯神经束搜索**（`Qwen3-8B-Base` 4D 树掩码越界覆盖蒸馏版 `Q8_0 = 14.6 MiB` / `Q4_K_M = 8.8 MiB` 在 71 题语境基准达 **`68/71 (95.8%)`**、`cases.json` 达 **`121/126 (96.0%)`**、`long_context.json` 较 3-gram 从 `41.7%` 跃升至 `80.0%~83.3%`），支持最高 256 字符跨逗号/跨句长上文语境消歧（直接以 `--lm neural` 启动时按需免读 79 MB `zh_lm.meilm`，首次切换时按需懒加载）。
- **原生中英混输**：英文词（含 `C++`、`UTF-8`、`win11`、`don't` 等）与中文词在同一词图里平权竞争，配合对称语种切换代价、大写字母意图触发与可选中英自动空格。
- **第三方词库热导入**：支持 Rime `.dict.yaml`（含无注音词库按字表自动注音）、搜狗细胞词库 `.scel`、通用 `.tsv`/`.txt`（兼容深蓝词库转换），自动做对数分位数归一化并作为独立只读层挂载，不污染主词库。
- **人性化动态记忆**：基于两级层级 Dirichlet Cache LM（严格概率归一化）与逻辑时钟半衰期衰减，同时记录 `UserUnigram` + `UserBigram`、支持 1 轮退格精确撤销防误学、分段选词自动造词、一键忘词/降权（墓碑机制），通过人类可读的 UTF-8 TSV WAL 增量持久化与自动压缩。

## Workspace 结构

- `crates/mei-core/` — 纯 Rust 核心引擎（零平台/UI 依赖）：音节表、二进制镜像格式、词典与 3-gram LM、DAG、词图解码器、归一化动态用户记忆、按窗口隔离的会话状态机。
- `crates/mei-dictc/` — 词库与语言模型编译器：Fcitx5 `libime` / `.dict.yaml` / `.scel` / `.tsv` / ARPA 解析与原子二进制构建。
- `crates/mei-cli/` — 命令行工具：`build`（编译主库与 LM，支持 `--source libime|rime-ice`）、`import`（导入第三方词库）、`tui`（交互式终端输入法模拟器）、`eval`（离线评测与延迟基准）、`trace`（单句因果打分诊断）。
- `crates/mei-ipc/` — 零依赖跨平台长度前缀二进制协议（用于 `mei-tsf.dll ↔ mei-server.exe` Named Pipe 通信）。
- `crates/mei-server/` — Windows 单用户本地守护进程（单实例独占 `UserMemory`、AppContainer 兼容 Named Pipe、Direct2D/DirectWrite 浮动候选栏 UI）。
- `crates/mei-tsf/` — 薄 Windows TSF COM DLL（`ITfTextInputProcessorEx`、`ITfKeyEventSink`、`ITfCompositionSink`、`ITfThreadMgrEventSink`、`ITfDisplayAttributeProvider`、`DllRegisterServer`）。
- `scripts/windows/` — Windows 管理员安装/注册脚本（`install.ps1` / `uninstall.ps1`）。
- `eval/cases.json` & `eval/long_context.json` — 126 条常规全拼/混输基准用例 + 60 条跨分句/远距离长上文（平均 83 字、最长 185 字跨多句语境）同音与整句对比评测集。
- `experiments/mei-lm/` — 输入法专用纯单字符超轻神经语言模型（`Mei-15M` v3，`14.43M` 参数，`V = 10,240`）预训练、蒸馏、GGUF 导出与 71 题语境消歧基准（详见 [`REPORT.md`](experiments/mei-lm/REPORT.md)）。
- `docs/mei-lm-v3-training-spec.md` & `docs/neural-lm-architecture.md` — `Mei-15M` v3 数学/训练规格与 `f = g + h` 字节同步神经解码架构方案。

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
# 默认 3-gram 模型（若存在 data/compiled/zh_neural.gguf，可在 TUI 内按 F5 实时热切换至 Mei-15M）
./target/release/mei-cli tui
# 直接以 Mei-15M 神经语言模型启动体验
./target/release/mei-cli tui --lm neural
# 可选：指定自定义 GGUF 路径、挂载第三方词库或开启常用模糊音
./target/release/mei-cli tui --lm neural --neural-model experiments/mei-lm/out/gguf/mei-15m-kd-q8_0.gguf --fuzzy common
```

**TUI 快捷键：**
- `Space` / `1-7`：选词上屏（支持分段选词与上下文传递）
- `Enter`：原样英文/ASCII 上屏（并自动学习未登录英文词）
- `←` / `→` / `Home` / `End`：移动预编辑拼音光标；`↑` / `↓` / `Tab`：移动候选高亮
- `,` / `.` / `PgUp` / `PgDn`：翻页
- `Ctrl+Del` / `Ctrl+D`：遗忘/降权当前高亮词（墓碑机制）
- `F1`：中英直出切换
- `F2`：开关实时遥测与路径打分明细
- `F3`：切换模糊音（关闭 / 常用 / 全部）
- `F4`：开关手误容错
- `F5`：实时热切换语言模型（`3-gram` 默认 ⇄ `Mei-15M` 神经模型）
- `Ctrl+L`：清空文本区 | `Ctrl+Q` / `Ctrl+C`：退出并压缩保存用户记忆

### 3. 导入第三方词库

```bash
# 支持搜狗 .scel、Rime .dict.yaml、深蓝转换 .tsv/.txt
./target/release/mei-cli import my_medical.scel -o data/compiled/ext_medical.meidict
./target/release/mei-cli tui --ext data/compiled/ext_medical.meidict
```

### 4. 运行离线评测与单句打分诊断

```bash
# 常规 126 题基准评测（默认 3-gram vs Mei-15M）
./target/release/mei-cli eval --lm ngram --verbose
./target/release/mei-cli eval --lm neural --verbose

# 长上文跨分句语境消歧专项评测（对比 3-gram 局部窗口 vs Mei-15M 256 字长上下文）
./target/release/mei-cli eval --cases eval/long_context.json --lm ngram --verbose
./target/release/mei-cli eval --cases eval/long_context.json --lm neural --verbose

# 单句因果打分与长上文语境诊断
./target/release/mei-cli trace --lm neural yongrustxieyigeshurufa
./target/release/mei-cli trace --lm neural --context "参加婚礼的时候，新娘穿的" fuzhuang
```

### 5. 编译与安装 Windows TSF 输入法（Windows 10/11 x64）

采用 **薄 COM DLL（`mei_tsf.dll`）+ 单用户本地服务（`mei-server.exe`，Named Pipe IPC + Direct2D 候选栏）** 架构，原生兼容 Win11 记事本、Edge、Windows Terminal 等 AppContainer 沙盒应用。

在 Windows PowerShell（MSVC 工具链）下编译并注册：

```powershell
# 1. 编译发布版 TSF DLL 与本地服务（需已准备好 data\compiled\*.mei*）
cargo build --release -p mei-tsf -p mei-server

# 2. 以管理员身份安装到 C:\Program Files\Mei 并通过 regsvr32 注册输入法
powershell -ExecutionPolicy Bypass -File .\scripts\windows\install.ps1
```

- 切换语言模型：右键点击任务栏「中/英」图标 → `语言模型` → 在 **`3-gram 统计模型 (默认)`** 与 **`Mei-15M 神经语言模型`** 之间实时切换（也可在 `%APPDATA%\Mei\config.toml` 中设置 `lm_backend = ngram` 或 `lm_backend = neural`；将 `zh_neural.gguf` 放入 `C:\ProgramData\Mei\compiled\` 或 `%APPDATA%\Mei\models\` 即可自动加载）。
- 切换中英：单击 `Shift`；切换全半角标点：`Ctrl+.`；忘词：`Ctrl+Delete`；翻页：`,`/`. `（或配置 `-`/`=`）及 `PgUp`/`PgDn`；退出组合：`Esc`；原样上屏：`Enter`。
- 扩展第三方词库：将 `mei-cli import` 生成的 `.meidict` 放入 `%APPDATA%\Mei\dicts\` 后重启 `mei-server.exe` 即可自动挂载。
- 卸载（保留 `%APPDATA%\Mei\user.wal` 用户记忆）：
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\scripts\windows\uninstall.ps1
  ```
