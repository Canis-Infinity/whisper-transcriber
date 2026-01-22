# Whisper 批次逐字稿工具（faster-whisper + Rich 或 tqdm）

把 `videos/` 裡的影片、音檔批次轉成 `out/` 的 **TXT**、**SRT**、**VTT**，並且：

* ✅ **總進度條（Batch）**
* ✅ 每支檔案有 **ASR 進度條（以秒推進）**
* ✅ **不再狂刷 INFO progress**（進度會在同一行更新）
* ✅ 有 **log**（開始、完成、寫檔、錯誤）
* ✅ **Rich（可選）**：彩色輸出 + spinner + bar，看起來像有「syntax highlight」的 CLI

支援 `--skip_mode all|any`：`out/` 裡已經有輸出就自動跳過。

---

## 目錄結構建議

```text
.
├─ transcribe.py
├─ videos/
│  ├─ your_video_1.mp4
│  └─ your_audio_1.m4a
└─ out/
   ├─ your_video_1.txt
   ├─ your_video_1.srt
   └─ your_video_1.vtt
```

> 支援副檔名：`mp4`、`m4a`、`mp3`、`wav`

---

## 1) 建立虛擬環境（venv）

```bash
python -m venv .venv
```

---

## 2) 啟動虛擬環境

### Windows（PowerShell 或 CMD）

```bash
.venv\Scripts\activate
```

### macOS 或 Linux

```bash
source .venv/bin/activate
```

> 看到命令列前面多了 `(.venv)` 就代表成功。

---

## 3) 安裝依賴

### 3.1 安裝 Python 套件（必裝）

```bash
pip install -U pip
pip install faster-whisper tqdm
```

### 3.2 安裝 Rich（可選，彩色美化輸出，類似 syntax highlight）

> 有裝 `rich` 就會自動啟用漂亮輸出，沒裝也能跑（會使用 tqdm）。

```bash
pip install rich
```

---

### 3.3 安裝 FFmpeg（含 ffprobe）

`transcribe.py` 會用 `ffprobe` 讀影片長度，才能顯示「以秒為單位」的 ASR 進度條。
沒有也能跑，但總秒數會顯示 unknown。

#### Windows（建議 Chocolatey）

> 需要用「系統管理員」開 PowerShell

```powershell
choco install ffmpeg -y
```

驗證：

```bash
ffmpeg -version
ffprobe -version
```

#### macOS（Homebrew）

```bash
brew install ffmpeg
```

#### Linux（Debian/Ubuntu）

```bash
sudo apt update
sudo apt install -y ffmpeg
```

---

## 4) 執行（批次掃描 videos、輸出到 out、已有就跳過）

### 基本指令

```bash
python transcribe.py --video_dir videos --outdir out --skip_mode all --model medium --device cpu --compute_type int8 --language zh
```

> 建議：CPU 跑通常用 `--device cpu --compute_type int8`（比較省記憶體，也穩）。

---

# 指令參數詳解

下面是這串指令每個參數的意思（以及什麼時候該改）：

```bash
python transcribe.py
  --video_dir videos
  --outdir out
  --skip_mode all
  --model medium
  --device cpu
  --compute_type int8
  --language zh
```

## `--video_dir videos`

* **批次模式**：掃描指定資料夾內的媒體檔（mp4、m4a、mp3、wav）
* 例：你的影片放在 `D:\meetings\videos`

  ```bash
  python transcribe.py --video_dir "D:\meetings\videos" --outdir out ...
  ```

## `--outdir out`

* 輸出資料夾
* 每個檔案會輸出 3 個檔：

  * `檔名.txt`：純文字逐字稿
  * `檔名.srt`：字幕檔（影片播放器常用）
  * `檔名.vtt`：Web 字幕格式

## `--skip_mode all`

* **跳過規則**：

  * `all`：**txt、srt、vtt 三個都存在**才跳過（最保守）
  * `any`：只要存在任一個就跳過（最快，適合避免重跑）
* 例：想更快就改：

  ```bash
  python transcribe.py --video_dir videos --outdir out --skip_mode any ...
  ```

## `--model medium`

Whisper 模型大小，越大通常越準但越慢：

* `tiny` 或 `base`：快，但準度較低
* `small`：折衷
* `medium`：常見平衡點（你目前選的）
* `large-v2` 或 `large-v3`：更準但更慢、更吃資源

例：想先快速出草稿：

```bash
python transcribe.py --video_dir videos --model small ...
```

## `--device cpu`

* `cpu`：不用顯卡，通用但較慢
* `cuda`：NVIDIA GPU（快很多，但要 CUDA 環境）

例：你有 NVIDIA + CUDA 裝好：

```bash
python transcribe.py --video_dir videos --device cuda --compute_type float16 ...
```

## `--compute_type int8`

計算精度、速度、記憶體折衷（很關鍵）：

* CPU 推薦：`int8`（快、省 RAM）
* GPU 常用：`float16`

CPU 跑就是你現在這樣：

```bash
--device cpu --compute_type int8
```

## `--language zh`

* 指定語言，有助於穩定與速度（少猜語言）
* 中文通常用 `zh`

## `--verbose`（可選）

* 顯示更多 debug 類訊息（例如 ffprobe 花多久、讀取失敗原因）

```bash
python transcribe.py --video_dir videos --outdir out --skip_mode all --model medium --device cpu --compute_type int8 --language zh --verbose
```

---

## 常用範例

### 只想轉單一檔案（不是批次）

```bash
python transcribe.py "videos/meeting.mp4" --outdir out --model medium --device cpu --compute_type int8 --language zh
```

### 批次 + 更快跳過（any）

```bash
python transcribe.py --video_dir videos --outdir out --skip_mode any --model medium --device cpu --compute_type int8 --language zh
```

### GPU 跑（快很多，但要 CUDA）

```bash
python transcribe.py --video_dir videos --outdir out --skip_mode all --model medium --device cuda --compute_type float16 --language zh
```

---

## Troubleshooting（常見）

### 1) 看起來像卡住

* **模型載入會慢**（第一次或大模型）
* **長影片 + CPU** 本來就慢
  但你會看到 Batch/ASR 進度條一直動（通常不是卡住）

### 2) 沒有總秒數（ASR 沒有 0/xxx 秒）

* 代表 `ffprobe` 讀不到影片長度（通常是 ffmpeg 沒裝或不在 PATH）
* 請確認：

```bash
ffprobe -version
```

### 3) 字幕內容怪怪的或太碎

可以調 `--beam_size`（預設 5）：

* CPU 通常 3 至 5 比較平衡

```bash
python transcribe.py --video_dir videos --beam_size 3 ...
```

---

## License

你愛怎麼用就怎麼用，出問題不要找我就好。
