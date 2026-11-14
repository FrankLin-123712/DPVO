# EuRoC 多序列起點（X9）與 EuRoC correctness golden（X10）：GPU 機器操作手冊

> 讀者：在**有 CUDA GPU 的機器**上工作的 Claude。
> FireSim 主機（cclin 的 thesis 機器）沒有 GPU，跑不了 Python DPVO。所以 GPU 上的部分交給你做，結果再傳回 FireSim 主機。
> FireSim 的部分（workload 參數化、跑 FireSim、整理論文數據）**不是你的工作**，不要動。

## 0. 規則

- 只在 `~/DPVO` 裡工作，用 `tools/gen_testdata/` 裡的腳本。不要改 tracker 參數、門檻與 seed；需要改的話先停下來問使用者，改了要寫進回報。
- 每項工作開一個獨立的 git worktree 和分支。可以 commit，**絕對不要 `git push`**。
- 產生的資料放在 `~/DPVO/testdata/` 與 `~/DPVO/out/euroc_x9_x10/`。不要把影像或 golden commit 進 git。
- 用 `dpvo` conda env（`$HOME/miniconda3/envs/dpvo/bin/python`，或在 `gen_testdata.sh` 用 `PYTHON_BIN` 指定）。它要能 `import dpvo`、`torch.cuda.is_available()` 為 True。
- X9（第 4 節）與 X10（第 5 節）互相獨立，先後都可以。

## 1. 背景（只需要知道這些）

FireSim 上跑的 E2E 是 C++ 的 `dpvo_runner`。它的輸入與參數如下，這次的 Python 都要對齊：
- 影像：EuRoC cam0 原始 PNG，752×480，**不做 undistortion**；calib 只用 `calib/euroc.txt` 前 4 個值（fx fy cx cy）。
- Tracker：dpvo_runner 的 `config/fast.yaml`，但 `PATCHES_PER_FRAME` 改成 16。也就是 REMOVAL_WINDOW 16、OPTIMIZATION_WINDOW 7、PATCH_LIFETIME 11、KEYFRAME_THRESH 15.0、KEYFRAME_INDEX 4、DAMPED_LINEAR 0.5、BA_ITERATIONS 2、RANDOM patch 選取、16 幀。Golden 用 FP32。
- 初始化：在初始化前，motion probe < 2.0 的幀會被丟掉（deferred）；保留 8 幀才初始化。

**使用者的要求：16 幀裡最多丟 1 幀**，也就是在 0-based 的第 7 或第 8 幀初始化，之後至少 7 幀穩態。
- 這和現有的 MH01 FireSim run 一致：它從第 1 幀開始，C++ 在第 1 幀丟了一幀、第 8 幀初始化。所以 MH_01_easy 固定從第 1 幀開始，只做檢查。
- Python 的檢查只是預先篩選：C++ 選 patch 的亂數和 Python 不同，FireSim 跑完後主機那邊還會再從 profile 確認。為了減少落差，Python 用 8 個 seed，每個 seed 都要通過。

兩項工作：
- **X9-2**：論文要跑 EuRoC 全部 11 條序列，每條取 16 幀，起點是「相機開始移動的那一幀」。要找出每條序列的起點，並確認從起點開始的 16 幀最多丟 1 幀並完成初始化。
- **X10**：用 EuRoC MH_01_easy 的前 16 幀（從第 1 幀開始）產生 correctness golden（poses、patch depths、points），之後在 FireSim 上與硬體結果比對。

## 2. 這個分支改了什麼（branch `euroc-x9-x10`）

| 檔案 | 修改 |
|---|---|
| `generate_dpvo_python_testdata.py` | 新增 `--skip-undistort`（對齊 E2E）與 `--max-deferred-frames N`（沒有初始化或丟幀超過 N 幀就 exit 3）。記錄每幀的 motion probe、丟掉的幀、初始化的幀，寫進 `metadata.json` 的 `tracker_trace` 並印出。`metadata.json` 另外新增 `undistortion_skipped_by_flag`、`source_frame_names`。 |
| `gen_testdata.sh` | 新增 `MODE=3`：EuRoC 752×480、16 幀、fast.yaml 參數、seed 7、`--max-deferred-frames 1`、`--dump-state`。環境變數 `EUROC_ROOT`、`EUROC_SEQ`（預設 MH_01_easy）、`FRAME_START`（預設 1）、`EUROC_UNDISTORT`（預設 0）、`EUROC_OUTPUT_NAME`。 |
| `select_euroc_start_frames.py`（新） | X9-2：用 ground truth 找出開始移動的時間，對應到 cam0 影像當候選起點。再用 Python DPVO 對每個 seed 檢查；不通過就把起點往後移一幀重試。 |

在 FireSim 主機上只驗證過不需要 GPU 的部分：語法、argparse、`MODE=3` 傳給 Python 的參數、`--gt-only` 模式。**Tracker 路徑還沒在 GPU 上跑過**，所以先做第 3 節的冒煙測試。

## 3. 準備與冒煙測試

```bash
cd ~/DPVO
git log --oneline -3                              # 確認已套用分支或 patch（見第 6 節）
ls dpvo.pth calib/euroc.txt datasets/euroc_groundtruth/   # 權重、calib、11 條 GT 都要在
ls datasets/EUROC/*/mav0/cam0/data | head        # 11 條序列的 cam0 影像
```

如果沒有 EuRoC 影像，用現有的下載腳本（會解壓成 `datasets/EUROC/<seq>/mav0/cam0/data`）：
```bash
python tools/statistic_dpvo/download_euroc.py --print-urls
python tools/statistic_dpvo/download_euroc.py --scenes MH_01_easy MH_02_easy ...   # 選需要的序列
```

冒煙測試（約 1 分鐘）：
```bash
PY=$HOME/miniconda3/envs/dpvo/bin/python
$PY -c "import torch, dpvo; print(torch.__version__, torch.cuda.is_available())"
$PY tools/gen_testdata/select_euroc_start_frames.py --sequences MH_01_easy --seeds 7 \
    --out-dir out/euroc_x9_x10/smoke
cat out/euroc_x9_x10/smoke/start_frames.tsv
```
- 這個測試確認 tracker 路徑能跑。預期 MH_01_easy 的 `status` 是 `fixed`，`min_probe` 有數值。
- 把 `start_frames.json` 裡 `per_seed` 的 `deferred_input_frames` 與 `motion_probe` 記進回報（C++ 在第 1 幀丟幀，看 Python 是否一樣）。
- 若出現 `FIXED_FAILS`（MH01 丟幀超過 1 幀或沒初始化），回報後先停下來。
- 若 tracker 程式出錯（例如 `slam.motion_probe` 或 `slam.is_initialized` 不存在），表示這台的 DPVO 版本不同。修 `generate_dpvo_python_testdata.py` 的 `run_tracker` 裡記錄 motion probe 的那段，commit，並寫進回報。

## 4. X9-2：選每條序列的起點

```bash
cd ~/DPVO
$PY tools/gen_testdata/select_euroc_start_frames.py \
    --euroc-root datasets/EUROC \
    --out-dir out/euroc_x9_x10/start_frames 2>&1 | tee out/euroc_x9_x10/x9_select.log
```
預設值（要改就寫進回報）：
- 開始移動：與第一筆 GT 相比，平移 > 0.05 m 或旋轉 > 3°；
- 每個 seed 最多丟 1 幀（`--max-deferred 1`）且要完成初始化；
- seeds 1–8，每個 seed 都要通過；
- 最多往後移 100 幀，每次 1 幀；
- MH_01_easy 固定第 1 幀（`--fixed-start MH_01_easy=1` 是預設），只檢查。

時間：每次 tracker 約數秒。如果候選起點一次就通過，11 條約 10–20 分鐘。

輸出（`out/euroc_x9_x10/start_frames/`）：
- `start_frames.tsv`：每條序列一行。FireSim 主機的 driver 會讀這個檔，`start` 欄就是 `FRAME_START`。
- `start_frames.md`：同一張表的 Markdown 版。
- `start_frames.json`：每個嘗試過的起點、每個 seed 每幀的 probe 值。

逐條檢查 `start_frames.tsv`：
- `status`：
  - `ok` 表示找到；`fixed` 是 MH01，必須通過；
  - `NOT_FOUND` 表示 100 幀內找不到；`FIXED_FAILS` 表示 MH01 的第 1 幀不通過。
  
  出現後兩者時回報，不要自行放寬條件。
- `shift`：起點比 GT 候選晚幾幀。超過 40 幀（2 秒）的要在回報中特別列出。
- `min_probe`：所有 seed 中最小的 motion probe。接近 2.0（例如 < 2.3）的要列出，FireSim 上比較可能丟幀。
- `gt_covers`：16 幀是否落在 GT 時間範圍內。False 的要列出。
- MH01 的 `gt_covers` 是 False：第 1 幀早於 GT 開始時間約 1.1 秒。這是已知的，不影響效能 run。
- 參考：MH01 用 GT 規則算出的候選起點是第 25 幀，但 MH01 固定用第 1 幀。

## 5. X10：產生 EuRoC MH01 的 correctness golden

```bash
cd ~/DPVO
PYTHON_BIN=$HOME/miniconda3/envs/dpvo/bin/python \
EUROC_ROOT=$HOME/DPVO/datasets/EUROC EUROC_SEQ=MH_01_easy FRAME_START=1 \
  bash tools/gen_testdata/gen_testdata.sh 3 2>&1 | tee out/euroc_x9_x10/x10_gen.log
```
輸出：`testdata/fp32/dpvo_python_euroc_mh01_first16_p16/`。

檢查（全部要符合）：
1. 指令 exit 0。最後一行是 `init_input_frame=7 或 8 deferred_input_frames=[] 或 [一個幀] ... undistort=skipped`。
   - exit 3 表示沒有初始化，或丟幀超過 1 幀。回報 `metadata.json` 的 `tracker_trace` 後停下來，**不要改參數**。
   - 丟了哪一幀要寫進回報（C++ 丟的是第 1 幀）。Validation 時 FireSim 會沿用 Python 的 patch 中心與初始深度，所以兩邊丟幀不同也要知道。
2. `metadata.json`：
   - `resize.output_width/height` = 752/480；
   - `undistortion_applied` = false，`undistortion_skipped_by_flag` = true；
   - `input_intrinsics` = `[458.654, 457.296, 367.215, 248.375]`；
   - `tracker_config` 的 PATCHES_PER_FRAME 16、KEYFRAME_THRESH 15.0、MIXED_PRECISION false；
   - `seed` 7；
   - `frame_start` = 1，`source_frame_names` 的第一個是 `1403636579763555584.png`。
3. `golden/manifest.txt` 有 `golden_poses`、`golden_points`、`golden_pose_count`、`golden_point_count`，以及 `--dump-state` 產生的 state 與 `update_trace_*`（含 `update_trace_post_ba_patch_depths`）。`golden_pose_count` 應為 16。
4. 重跑一次，比較兩次的 `golden/*.bin`（`sha256sum`），確認結果可重現。不一樣的話回報差異大小（GPU 非決定性），不要自行處理。

打包：
```bash
cd ~/DPVO/testdata/fp32
tar cf ~/DPVO/out/euroc_x9_x10/x10_golden.tar dpvo_python_euroc_mh01_first16_p16
sha256sum ~/DPVO/out/euroc_x9_x10/x10_golden.tar
```

（選做，使用者沒要求就不做：component parity `MODE=1` 改用 EuRoC 影像。）

## 6. 程式碼怎麼來、結果怎麼回去

- 程式碼：分支 `euroc-x9-x10` 在 FireSim 主機的 `~/DPVO`（base `fp16` d38132e）。使用者會用 push/pull 或 patch 傳給你。套用 patch 時用 `git am <patch>`。
- 你做的修改：commit 在你自己的 worktree 分支，**不要 push**。用 `git format-patch` 輸出 patch，放進 `out/euroc_x9_x10/`。
- EuRoC 影像不用傳：使用者會把完整的 dataset 放到 FireSim 主機上。
- 交給使用者傳回 FireSim 主機的檔案（都在 `~/DPVO/out/euroc_x9_x10/`）：
  1. `start_frames/start_frames.{tsv,md,json}`
  2. `x10_golden.tar` 與 sha256
  3. `x9_select.log`、`x10_gen.log`、冒煙測試的 `smoke/start_frames.json`
  4. （若有改程式碼）patch 檔

## 7. 回報格式（貼給使用者）

```
冒煙測試：MH01 第 1 幀在 Python 是否丟幀（seed 7）：是/否，probe 值：...

X9 起點（貼 start_frames.md 表格）
- 門檻：0.05 m / 3°；最多丟 1 幀；seeds 1–8；max-shift 100（若有改，說明原因）
- 要注意的序列：shift > 40：...；min_probe < 2.3：...；gt_covers=False（MH01 除外）：...；NOT_FOUND/FIXED_FAILS：...

X10 golden
- exit=0, init_input_frame=<7 或 8>, deferred=<...>, min_motion_probe=<值>
- metadata 檢查：全部符合 / 不符合項目：...
- 重現性：兩次 sha256 相同 / 不同（差異：...）
- tar sha256：...

環境：GPU 型號、torch/CUDA 版本、DPVO commit
程式碼修改：無 / 有（patch 檔名、改了什麼）
```
