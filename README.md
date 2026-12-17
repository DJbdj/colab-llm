# colab-llm

在 Google Colab 的 GPU 上跑大模型，得到一个 **OpenAI 兼容的地址 + API key**，在任何聊天软件（Cherry Studio、Chatbox、Open WebUI、Magpie……）里直接用。
可以配一个**自己的固定域名**，每次开机地址和 key 都不变。

---

## 1. 选一个 notebook

| 我想要 | 用这个 | 模型名（填到客户端） |
| --- | --- | --- |
| **最快**（只能用 G4） | `11_serve_qwen4_basalt.ipynb` | `qwen4-35b` |
| **质量最好**（G4 / H100 都行） | `09_serve_qwen4_dflash2.ipynb` | `qwen4-35b` |
| 聊天 + **生图** | `07_serve_qwen4_h3image.ipynb` | `qwen4-35b`（生图见第 5 节） |
| 多人同时用 | `03_serve_flash_next.ipynb` | `qwen3.8-flash-next` |
| **高精度视频评估** | `14_serve_clef_27b.ipynb` | `Cloudflare/clef`（SystemOne API） |
| **视频结构化检测** | `13_serve_clef_flash.ipynb` | `clef-flash`（`/v1/systemone`） |
| 其他组合 | 见第 6 节「全部 notebook」 | |

都需要 **Colab Pro / Pro+**，运行时选 **G4**（96GB 显存）。

---

## 2. 第一次使用前（只做一次）

### 方式 A：不配域名（最简单，什么都不用准备）

直接跳到第 3 节。每次开机会得到一个**临时地址**（`xxx.trycloudflare.com`）和一个随机 key，notebook 会打印出来，每次都不一样，需要重新填到客户端。

### 方式 B：配自己的固定域名和 key —— 一条命令（Mac / Linux，推荐）

需要：一个**已经托管在 Cloudflare 的域名**（在 Cloudflare 添加网站，按提示把域名的 DNS 服务器改成 Cloudflare 的即可）。

打开「终端」，粘贴下面这一行回车，按提示输入想要的地址（如 `llm.example.com`）：

```bash
bash <(curl -fsSL https://raw.githubusercontent.com/crhywun/colab-llm/main/scripts/setup_tunnel.sh)
```

它会自动安装 Cloudflare 的工具、打开浏览器让你登录 Cloudflare（选中你的域名点 Authorize），然后建好隧道、生成 key，
最后打印三项内容——照着填进 Colab 的 Secrets（见下面方式 C 的第 3 步）就完成了。
这三项也会存一份在 `~/.colab-llm-secrets.txt`，以后忘了可以再看。

### 方式 C：配自己的固定域名和 key —— 全程网页操作（Windows 也能用）

同样需要一个托管在 Cloudflare 的域名。

**第 1 步：在 Cloudflare 建一条隧道**

1. 登录 [Cloudflare 控制台](https://dash.cloudflare.com) → 左侧 **Zero Trust**（第一次进会让你选免费套餐）。
2. 左侧 **网络（Networks）→ 隧道（Tunnels）→ 创建隧道（Create a tunnel）**。
3. 类型选 **Cloudflared**，名字随便起（如 `colab-llm`），保存。
4. 下一页「选择环境」会显示一段安装命令，**不用运行它**，只需要复制里面那串很长的、以 `eyJ` 开头的字符——这就是**隧道 token**，先记在记事本里。
5. 点下一步，添加**公共主机名**（新版界面叫 Published application routes）：
   - 子域：比如 `llm`
   - 域：选你的域名
   - 服务类型：**HTTP**
   - URL：**`localhost:8000`**
6. 保存。你的固定地址就是 `https://llm.你的域名`。

**第 2 步：想一个 API key**

随便一串足够长的字符就行（比如用密码管理器生成 32 位随机字符）。这就是以后客户端里填的 key，也是生图网页的登录密码。

**第 3 步：填到 Colab 的 Secrets 里**

1. 打开 [Colab](https://colab.research.google.com)，随便打开一个 notebook，点左侧的**钥匙图标（Secrets）**。
2. 点「添加新密钥」，添加下面三项（名字必须一模一样）：

   | 名称 | 值 |
   | --- | --- |
   | `CF_TUNNEL_TOKEN` | 第 1 步复制的 `eyJ...` 那串 |
   | `CF_HOSTNAME` | 你的地址，不带 `https://`，如 `llm.example.com` |
   | `LLM_API_KEY` | 第 2 步想好的 key |

3. Secrets 跟着你的 Google 账号走，所有 notebook 都能用。**每个 notebook 第一次运行时会弹窗问是否允许访问 Secrets，点「授予访问权限」**（或在钥匙面板里把对应项的「笔记本访问权限」打开）。

做完以后，每次开机地址和 key 都不变，客户端设置一次就行。

---

## 3. 每次使用（3 步）

1. **打开 notebook**：在 Colab 里「文件 → 上传笔记本」，选本仓库 `notebooks/` 里的文件（上传过一次以后，在「最近」里就能找到）。
2. **选显卡并全部运行**：菜单「代码执行程序 → 更改运行时类型」选 **G4** → 再点「代码执行程序 → **全部运行**」。
   - 中途会弹两次窗：允许访问 Google Drive、允许访问 Secrets，都点同意。
   - 第一次运行要下载模型、编译程序，大约 **15–20 分钟**；编译结果存在 Drive，下次快很多。
3. **复制地址**：运行到「隧道」那一步时会打印地址（显示 `✅ 固定地址 + 固定 key` 说明方式 B 配好了）。把它填到客户端（见第 4 节）。

注意：
- **最后一个格子（监控）会一直在运行，不要停它**，也不要关掉这个网页标签——它负责防止 Colab 因为「空闲」把机器收回。
- **用完记得关机**：先点最后一个格子左边的停止按钮，再点菜单「代码执行程序 → **断开连接并删除运行时**」。G4 开着每小时约 11 个计算单元。

---

## 4. 在聊天软件里使用

在客户端里新建一个「**OpenAI 兼容**」的服务商：

| 填什么 | 值 |
| --- | --- |
| API 地址（Base URL） | `https://你的地址/v1` |
| API Key | 你的 key（方式 A 用 notebook 打印的那个） |
| 模型名 | 第 1 节表里对应的模型名 |

建议开启「流式输出」。

---

## 5. 生图（06 / 07）

06、07 同时开了 MiniMax H3 Image 生图，和聊天用**同一个地址、同一个 key**：

- **网页上画图**：浏览器打开 `https://你的地址`，用户名填 `h3`，密码填你的 key，就是 ComfyUI 的界面。
- **程序调用**：ComfyUI 的接口（`/prompt`、`/history`、`/view`、`/upload/image`），请求头带 `Authorization: Bearer 你的key`。
- 16MP（如 3072×5472）一张约 15 秒，画图时聊天不受影响（06 实测）。

---

## 6. 全部 notebook

| Notebook | 内容 | 模型名 | 上下文 | 实测 |
| --- | --- | --- | --- | --- |
| `14_serve_clef_27b` | Hugging Face `Cloudflare/clef` 27B 视频窗口评估；带 Bearer key 保护的 SystemOne API 和问题配置网页 | `Cloudflare/clef` | 16K（可配置 8K） | 未实测 |
| `13_serve_clef_flash` | [Cloudflare Clef-Flash](https://huggingface.co/Cloudflare/clef-flash) 9B BF16，支持文本/图像/视频的结构化决策；隧道建立后递归评估 Drive 视频并保存 JSONL/CSV | `clef-flash`（SystemOne API） | 16K（可按显存调整） | 官方模型卡在 H200 上测试 |
| `12_serve_deepseek_v4_flash` | [DeepSeek V4.1 Flash 1214 无审查版](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF) GSQ-RCO GGUF，自动选择可用量化并支持多并发 | `deepseek-v4.1-flash` | 256K | 未实测 |
| `08_serve_qwen4` | [千问4 35B 无审查版](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF) Q8，能看图 | `qwen4-35b` | 1M | ✅ 175–235 tok/s；5 万 token 对话首字约 0.6 秒 |
| `09_serve_qwen4_dflash2` | [dealignai 千问4 无审查版](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF) Q8 + **DFlash2 加速**（不影响质量，写代码/数学更快），能看图 | `qwen4-35b` | 1M | 未实测 |
| `11_serve_qwen4_basalt` | **最快**：千问4 无审查版（[Shockem/kitaniai NVFP4](https://huggingface.co/Shockem/Qwen4-35B-A3B-Uncensored-NVFP4-Basalt)）+ [Basalt](https://github.com/jesdga95/basalt) 引擎 + DFlash2；4 位量化，中文质量略低于 Q8；**只能用 G4** | `qwen4-35b` | 1M | ✅ 短提示词：代码 670–717、数学 600–725、中文 270–280 tok/s；实际用 OpenCode（上下文 1–5 万）400–550，接近 1M 时 200–280；读长文 2.5–3.4 万 tok/s |
| `07_serve_qwen4_h3image` | 千问4 35B + H3 Image 生图 | `qwen4-35b` | 512K | 未实测 |
| `06_serve_27b_h3image` | 千问 3.8 27B + H3 Image 生图 | `qwen3.8-27b` | 128K | ✅ 对话 75 tok/s，16MP 出图 15 秒 |
| `05_serve_dual` | Flash-Next 和 27B 两个模型，按模型名自动切换（同一时间只加载一个） | 两个都能用 | 1M / 512K | ✅ 切换 6–9 秒 |
| `03_serve_flash_next` | [千问 3.8 Flash-Next 无审查版](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF)（180B MoE），4 人可同时用 | `qwen3.8-flash-next` | 1M | ✅ 约 105 tok/s |
| `02_serve` | [千问 3.8 27B 无审查版](https://huggingface.co/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF) Q8，能看图；也能用 A100 | `qwen3.8-27b` | 512K | ✅ 约 75 tok/s |
| `04_serve_glm_strata` | [GLM-5.3-Flash](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF) + 去审查插件，一次只处理一个请求，思考很长 | `glm-5.3-flash` | 512K | ✅ 约 45 tok/s，读长输入慢 |
| `01_download_to_drive` | 旧工具：把模型存到 Drive。现在的 notebook 都直接从 Hugging Face 下载，用不到了 | | | |

`05_bench_*.json`、`05_gpqa50_*.jsonl` 是测试记录（速度测试、GPQA 抽样 50 题）。

### Clef-Flash 视频检测（13）

`13_serve_clef_flash.ipynb` 使用 BF16 原精度权重（约 20 GB；长上下文和视频帧会额外占用显存），加载官方 `joint_schema_model.py`，并通过 Cloudflare 隧道提供带 Bearer key 保护的 `POST /v1/systemone` 端点。Clef-Flash 是结构化决策模型，不是自由文本聊天模型。

Notebook 先在 9178 端口启动带 API key 保护的配置网页，再建立隧道。打开网页可修改问题/权重；保存后立即写入 Drive，点击「保存并执行评估」才会启动 `video_curator.py`。Drive 中已有 `MyDrive/Clef-Flash-questions.yaml` 时优先读取，否则回退到仓库 `scripts/questions.yaml`。模型、扫描目录等独立保存在 `scripts/config.yaml`。运行流程拆分为 `scripts/web_response_poller.py`（轮询并领取网页请求）和 `scripts/curator_runner.py`（将该请求中的最新问题/权重配置快照后交给 `video_curator.py`）；网页控制界面保留，模型在 Colab 中只加载一次。每轮结果按日期写入 `MyDrive/Clef-Flash-results/run-日期时间`。固定隧道需在 Cloudflare Tunnel 中将 Secret `CF_WEB_HOSTNAME` 对应的 Public Hostname 路由到 `http://localhost:9178`。扫描目录可改 `scripts/config.yaml` 的 `scan.directories`；视频只按采样帧处理，不检查音轨。完整说明与依赖见 `scripts/README.md`、`scripts/requirements.txt`。

Notebook 会从仓库下载配置和 Python 源码；在 Colab 中上传 notebook 后，需能访问此 GitHub 仓库的 `main` 分支。

### Clef 27B 高精度视频评估（14）

`14_serve_clef_27b.ipynb` 使用 Hugging Face 的 `Cloudflare/clef` 权重，通过仓库自带的 `joint_schema_model` 加载并提供本地 `POST /v1/systemone` API。它按其他 notebook 的方式下载并缓存权重，不再安装或启动 Ollama。

此 notebook 与 9B 使用独立的问题/权重文件：`scripts/clef_27b/questions.yaml` 和 Drive 中的 `MyDrive/Clef-27B-questions.yaml`，不会读取或覆盖 9B 的 `scripts/questions.yaml` / `MyDrive/Clef-Flash-questions.yaml`。27B 的模型、扫描目录、窗口和图像参数单独放在 `scripts/clef_27b/config.yaml`。问题类型可直接自定义输入；`bool` 会映射为 Clef SystemOne 接受的 `noul` 布尔类型，运行支持 `bool`、`noul`、`choice` 和 `score`。视频按顺序切成完整时间窗（默认 30 秒，可设 60 秒或 0/5 秒重叠），每窗均匀选 4 帧并在候选帧中优先选择较亮、清晰的画面。最长边默认 1024、32px 对齐、JPEG 92；可调至 1280 或使用 PNG。

评估器每次只把一个视频顺序复制到 `/tmp/clef_work/`，从本地副本解码，所有窗口完成后立即清理副本。每个完成窗口以独立原子 JSON 文件落到 Drive 结果目录；Colab 断连后重启并再次提交相同问题/配置，会复用已完成窗口，只补跑未完成部分。窗口类别概率估计跨全片汇总后再计算评分。注意：这些概率不是 Clef-Flash 9B 的原始 logits；若需严格概率校准，应使用标注样本进一步校准，并保留低置信度项目供人工复核。SystemOne API URL 使用 `/v1/systemone`；API key 与问题编辑网页共用 notebook 加载的 `LLM_API_KEY`。

---

## 7. 常见问题

- **申请不到 G4（Service Unavailable）**：G4 经常排满，过几分钟再试；一直不行可以用 `02_serve`（A100 也能跑）。
- **客户端报 530 / 连不上**：机器没开或已被 Colab 收回，重新「全部运行」。
- **打开 notebook 报 "invalid authentication credentials"**：浏览器登录了多个 Google 账号，Colab 用错了账号。用无痕窗口只登录一个账号，或者用「文件 → 上传笔记本」。
- **长文档请求被断开**：notebook 已内置保活，一般不会断；客户端请开「流式输出」。
- **Colab 最长约 24 小时**，也可能提前被收回，重新运行即可（固定地址和 key 不变）。

---

## 8. 高级（可选）

- 不想用 Colab Secrets，也可以在 Google Drive 里建 `My Drive/models/secrets.json`，写入同样三项（JSON 格式）；两者都有时 Secrets 优先。
- 命令行聊天：`python3 chat.py`（读取同目录的 `.env`）。
- 可调参数在各 notebook 第 3 步开头：上下文长度 `CTX`、同时处理的请求数 `PARALLEL`、量化版本 `QUANT` 等，旁边都有注释。

---

## 注意和安全

- 这些是去除了拒答的社区模型，输出不经过安全过滤，请自行遵守法律和模型许可（H3 系列受 MiniMax H3 社区许可证约束）。
- 隧道 token 能控制你的域名指向哪里，key 能直接调用你的模型：**都不要发给别人、不要提交到 GitHub**（`.env`、`secrets.json` 已在 `.gitignore` 里）。
- token 泄露了：在 Cloudflare 隧道页面删除这条隧道，重新建一条，把新 token 填回 Colab Secrets。
