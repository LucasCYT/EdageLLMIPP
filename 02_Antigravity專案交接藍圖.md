# Antigravity 專案交接藍圖（v2.0）：無 TEE 環境下結合低成本智慧卡與可抽換遮罩框架之臨床邊緣 AI 智權保護架構

## 1. 專案目標、期刊定位與保密紅線（交接總覽）

- **專案定位**：建置可於 Google Colab（Google AI Pro：L4 / A100）一鍵重現、並立足於實體 DESFire EV3 硬體微基準數據之雙軌驗證框架，產出符合生醫資訊與資安 Q1 期刊標準之實驗數據與論文圖表。
- **目標投稿期刊定位（已定案）**：
  - **首選衝刺（Q1 Top）**：IEEE Journal of Biomedical and Health Informatics (IEEE JBHI, IF ~7.7, IEEE 雙欄格式：單欄圖寬 3.5 in / 跨欄 7.16 in)。敘事主軸對準臨床地端部署痛點：HIPAA / GDPR 禁上雲、醫院既有機台缺乏硬體 TEE、以及醫療 AI 軟體（SaMD）按次計費與不可否認稽核紀錄需求。
  - **強勢備選（Q1）**：Computers in Biology and Medicine (CBM) 或 Artificial Intelligence in Medicine (AIIM)。
- **暫定英文題目**：A TEE-less, Crypto-Agile Framework for Clinical Edge AI Intellectual Property Protection via Low-Cost Smart Cards: Validation on Medical Imaging and Large Language Models
- **威脅模型與誠實安全邊界（Security Boundary）**：
  - **防禦範圍（In Scope）**：靜態磁碟與容器映像檔竊取（At-Rest Theft）、未授權模型複製與跨機轉移（Unauthorized Cloning）、虛擬機快照回溯與離線計次重置（VM Rollback & Metering Bypass）、USB / NFC 封包側錄與重放（Eavesdropping & Replay）、竄改軟體強行載入未授權權重，以及取得未受保護主幹後之微調恢復攻擊（Fine-tuning Recovery Attack）。
  - **明確邊界（Out of Scope）**：具備主動核心／GPU 除錯器（如 `ptrace`、`LD_PRELOAD`、CUDA API Hook 或 GPU 記憶體即時傾印）之主動記憶體刮取（Active Memory-Scraping）root 攻擊者。此類威脅屬無 TEE 系統之理論下界（唯有 Intel TDX / NVIDIA H100 Confidential Computing 等高成本機密運算可防禦）；本框架透過短生命週期解封視窗與記憶體清零提高動態擷取門檻，提供「約 USD 2 智慧卡 vs. 約 USD 30,000 H100 CC」之臨床可負擔工程權衡。
- **臨床安全機制（Fail-Closed Safety Guarantee）**：
  - 明確區分兩道防線：**正常臨床執行路徑採 Fail-Closed 設計**，當卡片鬆脫、認證失敗或點數歸零時直接阻斷推論並回報安全錯誤碼，杜絕 Silent Failure 輸出錯誤診斷危及病患安全；**權重遮罩層**則作為防禦攻擊者逆向繞過軟體驗證、強行載入權重檔之第二道硬防線（迫使未授權輸出崩潰至隨機猜測水準）。
- **產學雙軌保密紅線（嚴格遵守）**：
  - **公開研究範圍（可進入論文與公開儲存庫）**：威脅模型與安全邊界、DESFire EV3 實卡認證扣點與交易憑證協議、可抽換遮罩抽象介面 `T(W, K)`、Sensitivity-Guided 1% 至 5% 跨層關鍵權重切分架構，以及採用學界公開無損基準遮罩法（Bitwise XOR Masking、Sign-Flip + Channel/Row Permutation）測得之效能與安全性數據。
  - **商用機密保留（嚴禁進入論文與公開儲存庫）**：實際商用部署之專屬數學遮罩變體、金鑰混淆邏輯、底層 Fused Kernel、二進位反除錯實作，以及公司既有產品卡片佈局、AID 與三層金鑰體系（如 `CubicCard` 內部實作）。所有商用模組一律隔離於 `private_adapters/` 並強制列入 `.gitignore`。

## 2. 已定案實驗架構與雙軌測試基準（Hybrid Testbed）

採「本機實體晶片微基準量測 ＋ Google Colab 追蹤驅動模擬器（Trace-Driven Simulator）」之混合架構，兼顧 Colab 算力便利性與真實硬體數據說服力：

### 2.1 硬體與模擬器整合層

- **本機實體壓測端（獨立純 Python 學術實作）**：
  - 以純 Python（`pyscard` + `cryptography`）從零撰寫乾淨獨立的學術版 `DESFireEV3Anchor`，完全不複製或耦合任何既有商業程式碼與 AID，僅借鏡實務經驗預先處理硬體邊界條件（EV2 FULL 模式固定補滿 16-byte `80 00...` padding、APDU 約 47-byte `0xAF` 分段、PC/SC reset 前主動重置卡片認證狀態、隔離 Value File Read 與 Debit 權限）。
  - 使用 PC/SC 讀卡機（如 ACR122U）與實體 NXP MIFARE DESFire EV3 晶片，於本機（若 macOS 驅動有相容限制則改於 Ubuntu 主機採樣）執行 1,000 次真實 EV2 AES-128 雙向認證、Key-gated Secret 讀取與不可逆 Value File 扣點（含 `CommitTransaction` 交易憑證）壓測，記錄真實延遲分佈（Mean、Std、P50、P95、P99）與 VM 快照回溯阻斷紀錄。
- **Colab 模擬器端**：於 Google Colab 執行深度學習實驗，透過 `TraceDrivenEV3Simulator` 精準注入本機實體實測之延遲分佈（Trace-Driven Latency Injection）。
- **GPU 資源分層策略（Google AI Pro，每月 200 CCUs）**：
  - **開發與單元驗證**：本機環境或免費版 T4（16GB）。
  - **日常實驗主力（NVIDIA L4, 24GB VRAM）**：高性價比，通吃 Track 1 全部實驗與 Track 2 7B–8B 模型之**完整 FP16 / BF16 推論**（權重約 15GB，無須被迫降級 4-bit 而讓反量化開銷干擾遮罩延遲純淨度），並同步提供 4-bit 對照組。
  - **重負載定案（NVIDIA A100, 40GB / 80GB）**：專用於 Baseline 2（全模型 FP16 遮罩，峰值 VRAM 約 28–32GB+）與最終論文出版數據收集。

### 2.2 雙軌測試模型與公開資料集（已定案）

- **軌道一：醫學影像識別決策模型（臨床高價值決策場景）**
  - **模型**：ResNet-50 與 Vision Transformer（ViT-Base）。
  - **多任務基準資料集（MedMNIST+ 224×224 高解析版本）**：
    - **PneumoniaMNIST（二元胸腔 X 光肺炎分類）**：驗證二元臨床決策任務在合法授權下誤差為 0%（Bit-exact），非法繞過時 AUROC 精準崩潰至約 0.50。
    - **PathMNIST（9 類大腸直腸癌組織病理切片分類）**：驗證多類別高維度影像任務之 Accuracy / Macro-AUROC 無損表現，以及非法存取下崩潰至隨機猜測水準（約 11%）。
  - **真實高解析度臨床資料集（IEEE JBHI 強化必選，三選一拍板）**：ISIC 皮膚病變分類、NIH ChestX-ray14 子集、或 Brain Tumor MRI（224×224 / 512×512），消除審稿人對 MedMNIST 過於簡化（toy dataset）之質疑。
- **軌道二：邊緣大語言模型（高記憶體頻寬壓力與擴展性場景）**
  - **模型**：開源 7B–8B 級距大模型（Qwen2.5-7B 或 Llama-3.1-8B）搭配公開醫療領域微調 LoRA 權重。
  - **資料集**：公開醫療問答（MedQA / PubMedQA 子集）或 MMLU 醫療子集，與軌道一構成一致的臨床無 TEE 落地故事線。

## 3. Antigravity 專案目錄結構規範（產學雙軌隔離）

- **`configs/`**：統一實驗設定檔（YAML / JSON），集中管理 GPU 精度（FP16 / BF16 / 4-bit）、模型名稱、資料集路徑、遮罩演算法、保護比例（0% / 1% / 3% / 5% / 100%）、層挑選策略（`head_only` / `sensitivity_cross_layer`）、Batch Size（1 / 10 / 50 / 100）與隨機種子。
- **`hardware_bench/`**：獨立純 Python 學術版 DESFire EV3 驅動、1,000 次實體壓測工具、VM 回溯驗證腳本與真實延遲 Trace 原始紀錄檔存放區。
- **`core_framework/`**：核心框架抽象層，包含硬體無關信任錨點介面（`HardwareAnchor`）、`TraceDrivenEV3Simulator`、雙模式防回溯 Token 狀態機（含 Fail-Closed 檢查）、敏感度跨層挑選器與 `PluggableMasking` 抽象介面。
- **`masking_baselines/`**：論文公開無損基準遮罩演算法（Bitwise XOR Stream Masking、Sign-Flip + Channel/Row Permutation），供審稿可重現性驗證。
- **`private_adapters/`（強制列入 `.gitignore`）**：預留給商用部署之專屬數學遮罩變體與混淆實作，嚴格禁止進入論文與公開版本控管。
- **`experiments/`**：自動化基準測試腳本、Fine-tuning Recovery Attack 測試腳本與 Google Colab 執行入口 Notebook（區分 `track1_medimg` 與 `track2_llm_lora`）。
- **`results/`**：實驗原始數據（統一格式 CSV）與自動化統計繪圖輸出目錄。
- **`paper_assets/`**：符合 IEEE JBHI 雙欄出版規範之系統架構圖、協議序列圖、硬體與文獻對比表及投稿素材。

## 4. 核心模組介面與資料格式契約（規格層級）

### 4.1 硬體信任層統一介面（Hardware-Agnostic Anchor Interface）

本機實體 DESFire EV3 驅動與 Colab Trace-Driven 模擬器實作完全相同之抽象介面，確保兩端零修改切換。協議嚴格對齊 **DESFire EV3 真實固化指令集能力（Zero Custom Firmware，零自寫 Applet 漏洞面）**，並於論文中延伸對比 **Java Card（JCOP 4 P71, EAL6+）** 與 **NXP EdgeLock SE050/SE051（I²C/USB 內嵌式安全元件）** 之硬體擴充權衡：

- **層一｜EV2 通道保護與金鑰託管（Key Custody）**：執行 `AuthenticateEV2First` 建立 AES-128 雙向認證與 FULL Secure Messaging 加密通道，防止 USB/NFC 側錄與重放；認證通過後讀取卡內獨立金鑰保護之 Data File Unlock Secret，於主機端結合授權封裝檔（Key Envelope）解封靜態遮罩金鑰 `K_mask`（可選配於 Session 結束時執行輕量 Ephemeral Re-masking 更新磁碟密文 `W'`）。
- **層二｜原子防回溯計次與硬體稽核憑證（Anti-Rollback Metering & Audit）**：對卡內不可逆 Value File 執行 `Debit(batch_size)` 與 `CommitTransaction`，直接取得晶片硬體單調遞增之 **Transaction MAC Counter（`TMC`）** 與不可偽造之 **Transaction MAC Value（`TMV`）**，作為臨床合規（HIPAA / SaMD）稽核日誌與防 VM 快照回溯鐵證。
- **統一抽象操作**：
  - `authenticate_ev2()`：完成 AES-128 EV2 雙向認證並建立加密會話。
  - `debit_and_fetch_secret(batch_size, nonce)` → 回傳 `(unlock_secret, tmc, tmv, remaining_balance)`。
  - `get_audit_state()` → 回傳 `(tmc, remaining_balance)`，供審計與防回溯驗證。

### 4.2 雙模式防回溯 Token 狀態機規格

- **Fail-Closed 臨床前置檢查**：推論請求進入前先驗證硬體授權與剩餘點數；若無卡、通訊中斷、金鑰錯誤或點數歸零，立即阻斷推論並拋出安全狀態碼，絕不向臨床端輸出未解罩之異常推論結果。
- **嚴格逐筆模式（Strict Per-Inference Mode, Batch = 1）**：適用於軌道一醫學影像診斷。每張影像推論觸發一次硬體 `Debit(1)` + `CommitTransaction` 取得 `TMC / TMV` 與解封金鑰，推論結束立即清零記憶體暫存金鑰，將單次曝險視窗壓縮至最低。
- **批次預扣模式（Batch Metering Mode, Batch = N）**：適用於軌道二高頻大模型推論。單次向硬體原子預扣 N 點並取得當批次 `TMC / TMV` 稽核根憑證與會話授權，主機本地維護剩餘可用次數並以單向雜湊鏈（Hash Chain）推進每輪稽核子憑證（Audit Sub-Token）；用完立即清零記憶體並強制重連硬體更新單調計數器。即使發生 VM 快照回溯，硬體端 Value File 餘額與 `TMC` 無法回退，從物理層阻斷無限重置。

### 4.3 實體硬體延遲 Trace 格式（JSON / CSV）

- **逐筆紀錄欄位**：`tx_id`、`op_type`（`auth_ev2` / `read_secret` / `debit_commit` / `full_cycle`）、`latency_ms`、`tmc_counter`、`remaining_balance`、`status`。
- **統計摘要輸出**：`mean`、`std`、`p50`、`p95`、`p99`，直接供 Colab 模擬器載入作為延遲注入分佈參數。

### 4.4 可抽換遮罩介面契約與敏感度跨層挑選（Pluggable Masking Contract）

- **敏感度跨層權重挑選（Sensitivity-Guided Cross-Layer Selection）**：
  - 避免僅保護最後分類頭（Head-only）而遭攻擊者透過少量資料微調快速復原。改採梯度範數／Fisher 資訊敏感度分析，橫跨淺層、中層與深層（關鍵 Conv、Attention QKV / FFN 投影通道與 LoRA Adapter）精準挑選占總參數量 1% 至 5% 之高敏感關鍵權重，確保非法存取下中間特徵表徵徹底失效。
- **公開無損基準遮罩演算法（Bit-Exact 0% 合法誤差）**：
  - **基準一｜Bitwise XOR Stream Masking**：對 FP16 / BF16 權重之底層 `uint16` 位元表示（或量化 `int8`）施加派生金鑰串流 XOR 運算，徹底避免浮點加法溢位與捨入誤差，保證合法解罩 **Bit-exact 0% 精度損耗**、未授權載入輸出徹底崩潰。
  - **基準二｜Sign-Flip + Channel/Row Permutation**：屬正交無損變換，與基準一共同驗證框架之演算法敏捷性（Crypto-Agility）與抗靜態統計分析權衡。
- **離線封裝與推論期動態攔截介面**：
  - **離線封裝**：輸入原始關鍵層權重與遮罩金鑰，依 `W' = T(W, K_mask)` 產出遮罩權重並持久化儲存。
  - **推論期動態攔截**：透過 PyTorch Module Hook 或 LoRA Adapter Wrapper 掛載於前向傳播，僅針對 1% 至 5% 關鍵層於記憶體內即時還原，前向傳播結束立即清零暫存緩衝區與會話金鑰。

### 4.5 實驗結果統一輸出格式（Benchmark CSV Schema）

所有實驗強制輸出一致欄位，便於繪圖腳本直接彙整：

- **識別與設定欄位**：`track`、`model`、`dataset`、`masking_algo`（`xor` / `perm_sign`）、`layer_selection`（`head_only` / `sensitivity_cross_layer`）、`baseline_mode`（`B0_Native` / `B1_DiskAES` / `B2_FullMask` / `Proposed`）、`protect_ratio`（`0` / `1` / `3` / `5` / `100`）、`batch_size`（`1` / `10` / `50` / `100`）、`auth_state`（`valid` / `no_card` / `wrong_key` / `zero_token` / `rollback_attempt`）。
- **量化效能與效用欄位**：`cold_start_s`、`latency_ms`（軌道一）、`ttft_ms` 與 `tpot_ms`（軌道二）、`throughput`、`vram_overhead_mb`、`utility_metric`（AUROC / Accuracy）、`recovery_ft_budget_pct`（微調恢復攻擊使用之標註資料比例，非恢復測試為空）。

## 5. 論文核心產出圖表清單（Target Figures & Tables）

所有圖表統一對齊 **IEEE JBHI 雙欄出版規範**（單欄 3.5 in / 雙欄 7.16 in，300+ DPI 或 PDF 向量圖）：

| 編號 | 圖表名稱 | 對應驗證目標與資料來源 |
| --- | --- | --- |
| Figure 1 | 系統總體架構與安全邊界圖 | 呈現硬體信任錨點、Fail-Closed 檢查層、可抽換遮罩介面、跨層切分、安全邊界與營業秘密隔離 |
| Figure 2 | 雙模式防回溯協議序列圖 | 呈現 EV2 認證、Key Custody、Strict / Batch 扣點、`TMC/TMV` 稽核憑證與 VM 快照回溯阻斷點 |
| Figure 3 | 硬體延遲分佈與 Batch Size 權衡圖 | 實體 EV3 1,000 次延遲直方圖，搭配 Batch Size 對吞吐量與單次曝險上限權衡曲線 |
| Figure 4 | 雙軌效能與準確率崩潰對比圖 | 軌道一醫學影像延遲與 AUROC 崩潰；軌道二 LLM 不同保護比例（L4 FP16 / A100）之 TTFT/TPOT 與 VRAM 對比 |
| Figure 5 | 微調恢復攻擊防禦曲線圖 | 對比 `head_only` 與 `sensitivity_cross_layer`（1% / 3% / 5%）在 1% / 5% / 10% 標註微調預算下之 AUROC 恢復曲線 |
| Table 1 | 威脅模型與臨床合規防禦矩陣 | 對比純軟體授權、磁碟加密、全模型遮罩、硬體 TEE 與本框架之攻防覆蓋度與 Fail-Closed / Audit 支援 |
| Table 2 | 雙軌模型完整量化數據總表 | 彙整 Baseline 0–2 與 Proposed（1% / 3% / 5%，XOR 與 Perm+Sign）重複實驗之均值與標準差 |
| Table 3 | 既有文獻與硬體信任根綜合對標表 | 對比 Slalom、ShadowNet、TransLinkGuard、Passport Layers，並橫向比較 DESFire EV3 (USD 2)、Java Card JCOP4 (USD 5)、EdgeLock SE050 (USD 6) 與 NVIDIA H100 CC (USD 30k+) |

## 6. Antigravity 分階段任務看板與驗收標準（Milestones）

| Milestone | 建議週次 | 核心任務範圍 | 驗收標準（Acceptance Criteria） |
| --- | --- | --- | --- |
| M1｜骨架與保密紅線 | Week 1 | 建立雙軌隔離目錄結構、統一設定檔範本、`.gitignore` 隔離規則與 `HardwareAnchor` / `PluggableMasking` 抽象契約。 | 確認 `private_adapters/` 完全不受 Git 追蹤；基礎依賴與 Colab（L4/A100）環境檢查通過。 |
| M2｜實體採樣與模擬器校準 | Week 1–2 | 以純 Python 獨立實作學術版 EV3 驅動，完成實體晶片 1,000 次 EV2 認證＋扣點（含 `TMC/TMV`）壓測與 VM 回溯實測，校準模擬器。 | 模擬器注入延遲分佈與實體實測誤差小於 5%；VM 快照回溯阻斷率達 100%；無商業程式碼汙染。 |
| M3｜狀態機、無損遮罩與跨層挑選 | Week 2–3 | 實作雙模式防回溯 Token 狀態機（含 Fail-Closed 與記憶體清零）、Bitwise XOR 與 Sign-Flip+Permutation 基準遮罩、及敏感度跨層挑選器。 | 單元測試完整覆蓋合法授權（Bit-exact 0% 誤差）、無卡 Fail-Closed、點數歸零、錯誤金鑰、重放與回溯情境。 |
| M4｜軌道一（醫學影像＋恢復攻擊） | Week 3–4 | 於 Colab L4 完成 PneumoniaMNIST、PathMNIST 與 1 組真實高解析度臨床資料集上 ResNet-50 / ViT-Base 全矩陣評測與微調恢復攻擊實驗。 | 產出統一 CSV；合法授權誤差為 0%，非法繞過 PneumoniaMNIST AUROC 崩潰至約 0.50；證明跨層挑選顯著抑制微調恢復。 |
| M5｜軌道二（7B–8B 醫療 LLM） | Week 4–5 | 於 Colab L4（FP16 Proposed ＋ 4-bit 對照）與 A100（Baseline 2 全模型 FP16 遮罩）完成醫療 LoRA 模型評測。 | 產出完整冷啟動、TTFT、TPOT、VRAM 與非法繞過輸出崩潰數據，明確量化 1%–5% 對比全模型遮罩之優勢。 |
| M6｜JBHI 論文圖表自動產出與對標 | Week 6 | 依原始 CSV 一鍵產出 Figure 3、Figure 4、Figure 5 與 Table 2，並定稿 Figure 1、Figure 2、Table 1 與 Table 3。 | 所有圖表符合 IEEE JBHI 雙欄出版解析度（300+ DPI / PDF 向量圖），圖表數值與原始 CSV 零落差。 |

## 7. 移轉至 Antigravity 開工前檢核清單（Pre-flight Checklist）

- **確認實體讀卡機與採樣主機**：確認手邊 PC/SC 讀卡機與空白 DESFire EV3 測試卡於本機 macOS（`pyscard`）是否正常連線，或改由 Ubuntu 主機執行 M2 之 1,000 次實體 Trace 採樣。
- **拍板軌道一真實臨床強化資料集**：於 ISIC 皮膚病變、NIH ChestX-ray14 子集、或 Brain Tumor MRI 中選定一組作為 IEEE JBHI 高解析度臨床驗證基準，並填入 `configs/`。
- **確認本版藍圖（v2.0）後正式啟動 M1**：核對上述安全邊界、EV3 兩層協議、無損遮罩基準與 JBHI 目標規格無誤後，立即建置專案骨架與核心介面契約。
