# vision-work-units

一組**可移植的視覺量測單元**，附一套 RealSense + RF-DETR 的參考接線。

每個單元是一個獨立的 `.py` 檔，只依賴 numpy（或 numpy + cv2）。
取幀與物件偵測是**注入**進去的，所以換相機、換模型都不用改單元。
移植的方式是把單元連同它的測試複製到新專案——見〈把單元搬到別的專案〉。

| 單元 | 做什麼 | 相依 |
|---|---|---|
| `box_measure.py` | 從偵測框 + 點雲量出紙箱長寬高，比對箱型 | numpy |
| `fit_check.py` | 判斷指定位置放不放得下箱子 | numpy + cv2 |
| `pallet_stack.py` | 判斷棧板各位置堆了幾層、下一箱該放哪 | numpy |
| `barcode_read.py` | 拍條碼、讀出數值（task4，sample） | numpy + cv2 + pyzbar |
| `read_barcode_image.py` | task4 單檔版：只吃圖檔、參數寫死，可以直接給別人用 | numpy + cv2 + pyzbar |

> 來源：從一個貨物堆疊的視覺專案拆出來。原始碼的行號引用（`src/…`、`vision_engine.py:…`）
> 指的是那個專案，不在這個 repo 裡。

**只想在現場開程式、看結果 → 看 [USAGE.md](USAGE.md)（操作手冊）。** 這份 README 講的是演算法與移植。


---

## 安裝

用 [uv](https://docs.astral.sh/uv/) 在 repo 底下建一個 `.venv/`（不進版控）。在 repo 根目錄執行：

```bash
uv venv --python /usr/bin/python3.10 --system-site-packages .venv

# 只用單元、跑測試（numpy + cv2 + pytest）
uv pip install --python .venv/bin/python -r requirements.txt

# 或：再加上相機與模型（torch 2.9.1+cu128、rfdetr 1.12.1，裝完約 7 GB）
uv pip install --python .venv/bin/python -r requirements-hardware.txt \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
```

- 第二條後面兩個參數**不能省**。torch 的 GPU 版只放在 PyTorch 自己的下載站，少了 `--extra-index-url`
  會直接報錯找不到 `torch==2.9.1+cu128`。少了 `--index-strategy`，uv 會把 numpy 之類的套件也只從
  PyTorch 的下載站找，那邊版本不齊，可能裝不起來。
- numpy 鎖在 **1.26.4**（不用 2.x）：要部署的 IPC 可能只能用 numpy 2 以下，開發機跟著用同一版。
  opencv 因此停在 4.11（4.12 起要求 numpy 2）。
- 下載中途斷線（例如 `pypi.nvidia.com ... operation timed out`）就重跑同一條，已經下載的不會重抓。

裝完確認 GPU 有抓到、套件是從 `.venv` 來的：

```bash
env -u PYTHONPATH .venv/bin/python -c "import torch, numpy; print(torch.__version__, torch.cuda.is_available()); print(numpy.__version__, numpy.__file__)"
```

要看到 `2.9.1+cu128 True`，numpy 是 `1.26.4`、路徑在 `.venv/` 底下。

要改套件版本時，改 `requirements.in` 或 `requirements-hardware.in`（只寫直接用到的套件），再重產鎖定檔：

```bash
uv pip compile requirements.in -o requirements.txt --python /usr/bin/python3.10
uv pip compile requirements-hardware.in -o requirements-hardware.txt --python /usr/bin/python3.10 \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
```

只想用某一個量測單元的話，連 venv 都不用開——那是一個只依賴 numpy 的 `.py` 檔，
複製走即可，見〈把單元搬到別的專案〉。

模型權重（`model/*.pth`、`*.joblib`）不在版控裡，放進 `model/` 才能跑 `run_live.py` 的偵測與評分。

## 30 秒上手

下面與後文的 `$PY` 是「裝好套件的那個 Python」，也就是〈安裝〉建的 `.venv`：

```bash
PY="env -u PYTHONPATH .venv/bin/python"
```

`env -u PYTHONPATH` 是把 shell 自動帶進來的 ROS 路徑拿掉，避免拿到錯的套件版本。

```bash
# 跑測試（不需要相機、不需要模型，1.5 秒）
$PY -m pytest tests -q

# 接上相機，開即時預覽
$PY run_live.py --task 3 --preview --rot-k 0 --label L554001   # 紙箱尺寸（每次連抓 5 幀取中位數）
$PY run_live.py --task 2 --preview --position 1,1              # 擺放檢查
$PY run_live.py --task 1 --preview --station g4_1              # 堆疊判定
$PY run_live.py --task 4 --preview                             # 讀條碼

# 拿存好的資料離線重跑，不需要相機
$PY run_live.py --replay fixtures/ --rot-k 0
```

每個功能的完整操作（按鍵、怎麼看畫面、常見狀況）見 [USAGE.md](USAGE.md)。

沒裝 `pyrealsense2` 也能跑測試——碰到取幀端的那幾個會自動跳過，三個量測單元的測試不受影響。

---

## 檔案地圖

### ★ 三個可攜單元 — 複製單一檔案到別的專案就能用

| 檔案 | 對應 | 相依 | 做什麼 |
|---|---|---|---|
| `box_measure.py` | task3 | **numpy** | 從偵測框 + 點雲量出紙箱長寬高，比對箱型 |
| `fit_check.py` | task2 | **numpy + cv2** | 判斷指定位置放不放得下箱子 |
| `pallet_stack.py` | task1 | **numpy**（+joblib 評分才要） | 判斷棧板各位置堆了幾層、下一箱該放哪 |
| `barcode_read.py` | task4 | **numpy + cv2 + pyzbar** | 讀條碼內容（Code128 / EAN / QR…） |

這三個檔案**互不 import**，也不 import 專案內任何模組。各自有一個測試在乾淨子行程裡驗這件事：

```python
def test_沒有拉進硬體或專案相依():   # 出現 pyrealsense2 / config / log_manager 就紅燈
```

### 本專案的接線 — 換相機/換模型時改這些

| 檔案 | 職責 |
|---|---|
| `realsense_source.py` | 取幀：開 pipeline、算點雲、套座標系修正 |
| `rfdetr_detector.py` | 偵測：載模型、影像轉正、框轉回來 |
| `viz.py` | 畫圖：偵測框標註、高度圖、深度有效性圖 |
| `run_live.py` | 手動測試驅動：即時預覽、錄 fixture、離線重跑、匯出 PNG |
| `estimate_pitch.py` | 現場工具：框一塊地面，即時顯示相機 pitch 與離地高度（給 task1 的 `--tilt` / `--phy-height`） |
| `task1_place_view.py` | 現場工具：即時看 task1 的擺放判斷——四格、取樣角落、看不到的區域、下一箱位置 |

---

## 三個任務怎麼跑

### task3 — 紙箱尺寸量測

```bash
$PY run_live.py --task 3 --preview --rot-k 0 --label L554001
```

預覽視窗：`SPACE` 拍攝並量測 → `s` 存檔 / 其他鍵丟棄 → `d` 切換深度圖 → `ESC` 離開。

每按一次 `SPACE` 會**連抓 5 幀、各量一次，長寬高各取中位數**再判定箱型，終端機會列出每一幀的數字。
`--frames 1` 退回單幀。存下來的 fixture 只含最後一幀，所以 `--replay` 重跑的是單幀結果，
跟當下的判定可能不同。

⚠ **箱子離相機約 1.5 m 以內。** D455 在 1.5 m 實測 5 幀中位數 20/20 正確；
2 m 以上頂面在畫面裡太小太斜、遠端深度有一半無效，長寬會亂跳，單幀正確率掉到約 40%。
判斷標準：頂面框高度至少約 120 px（1280×720 畫面）。

⚠ **face 框不能碰到畫面邊緣。** 一碰到，箱子下緣被裁掉，高度會量成偏小值但數字看起來仍合理。
`measure_box` 會把這件事放進 `result.warnings`，標註圖會畫黃框。用 `result.trustworthy`
判斷「成功且無警告」。

實驗選項 `--depth-filter`：開 RealSense 的 spatial + temporal 深度濾波。實測讓 H 穩很多，
但對長寬幾乎沒幫助；它會影響三個 task 的點雲，task1/task2 還沒驗證過，所以預設關。

### task2 — 擺放位置檢查

```bash
$PY run_live.py --task 2 --preview --position 1,1 --cardboard L554001
```

`--position` 第二個數字決定左右站（`1` = 左，其他 = 右）。

預覽畫面：**黃框 = 基準框**（必須落在要量高度的平面上）、**紫框 = 搜尋範圍**，
左上顯示基準框內點數與即時 `base_h`。點數不足 50 時整個畫面加紅框。

每幀只畫這層疊圖（約 2 ms）；完整的 `check_fit` 在 1280×800 要 **0.5 秒以上**，
所以只有按 `SPACE` 才跑。

### task1 — 棧板堆疊判定

```bash
$PY run_live.py --task 1 --preview --station g4_1 --cardboard L554001
```

工作站：`g4_1` / `g4_2` / `g8_1` / `p_1`。模式依工作站自動決定：g 開頭是地面暫存區（ground，
依箱子大小切格，g8_1 = 8 格），p 開頭是棧板（pallet，2×2 四角）；要強制指定用 `--block-type`。
想看格子與取樣區畫在畫面上，用 `task1_place_view.py`（見 [USAGE.md](USAGE.md) 第 2 節）。

右側是高度圖，格內數字是層數，綠框是目前會擺放的位置。**堆疊判定不需要 AI 模型**
（只有優先度評分需要偵測框），所以每幀就能算（0.058 s / 17 fps），`SPACE` 才載模型跑完整流程。
想完全不碰模型就加 `--no-model`。

要用 SVR 優先度評分：`--score-model model/pallet_svr_model.joblib`。

### task4 — 讀條碼（sample）

```bash
$PY run_live.py --task 4 --preview          # RealSense：SPACE 辨識並存圖，s 只存圖
$PY run_live.py --task 4 -n 3               # 不開視窗，連讀 3 次
$PY barcode_read.py photo.jpg --show        # 讀照片，不需要相機
$PY barcode_read.py --webcam 0              # 用 USB webcam
```

**先把 `realsense_source.py` 的 `DEFAULT_COLOR_WIDTH/HEIGHT` 改成 `1920/1080`**（只有 D435 有），
預設的 720p 讀不到細條碼；測完改回來，否則 task1~3 也會用 1080p。

解碼器只用 **pyzbar**（Code128 / Code39 / EAN / UPC / QR 都認得），沒裝會直接報錯。
不用 OpenCV 內建的解碼器：實拍時它會把 Code128 誤讀成隨機的 UPC 數字。

**把條碼對準畫面中央的十字，等距離變綠色（20~25 cm）再按 SPACE。**
這是 D435 實測出來的範圍：更遠條碼太小、像素不夠；更近會失焦（D435 彩色是定焦鏡頭）。
按 SPACE 的同時會把原始畫面存到 `fixtures/barcode/`（檔名結尾 `_ok` / `_fail`），
讀不到的 case 可以拿來離線分析：`$PY barcode_read.py fixtures/barcode/*_fail.png`。

---

## Fixture：錄一次，離線重跑無數次

```bash
# 錄（預覽中按 s，或直接 --save）
$PY run_live.py --task 1 --station g4_1 --save --export

# 重跑：吃單一檔案或整個資料夾，三種 task 的 fixture 都認得
$PY run_live.py --replay fixtures/

# 匯出 PNG（原圖 / 標註圖 / 高度圖）
$PY run_live.py --replay fixtures/ --export
```

**task3 專屬**：`--redetect` 會對存好的畫面重跑模型（補完 `--no-model` 拍的 fixture，
或試不同 `--conf`），加 `--rewrite` 把新結果寫回原檔。

---

## 相機姿態怎麼調

三個 task 的座標系**不一樣**，各自的旋鈕也不同：

| task | 點雲格式 | 座標處理 | 在哪調 |
|---|---|---|---|
| task3 | `(H, W, 3)` | Z 軸 180° | `RealSenseSource(pc_rotation_deg=)` |
| task2 | 扁平 `(N, 3)` | ±90° + 傾角/高度/鏡像校正 | `CameraPose(tilt, phy_height, flip)` |
| task1 | `(H, W, 3)` | Z 軸 -90°，**校正在演算法內部做** | `pallet_stack.make_calibrator(tilt, phy_height, flip)` |

現場預設值（抄自 `src/config.py`）：task1 `tilt=-35.0, height=2.25`；task2 `tilt=-72.0, height=2.2`。

### 兩步驟校正法（順序不能反）

```bash
# 1. 對著一個你知道實際高度的水平面拍一張
$PY run_live.py --task 2 --position 1,1 --save

# 2. 離線掃描，不需要相機
$PY run_live.py --replay fixtures/<檔名>.npz --sweep
```

掃描表有兩欄關鍵數字：

- **`dy/dz`** — 水平面在深度方向的殘餘斜率。**傾角正確時為 0**，而且完全不受高度影響。
  **先用這欄定 `tilt`。**
- **`base_h`** — 量到的表面高度。`phy_height` 對它是 1:1 平移。tilt 定了之後再用這欄
  把 `base_h` 調到你實際量到的高度。

單次試用 `--tilt -70 --phy-height 2.15 --no-flip`，確定了再寫回 `realsense_source.py` 的常數。

⚠ **改了 pose 就要重新量 `fit_check` 的 `references` / `bounds`。** 那些 ROI 是世界座標下的
x/z 範圍，姿態一改就全部偏掉。它們是 `check_fit()` 的參數，可以覆寫不必改檔案。

⚠ task1 / task2 的 fixture 存的是**未校正**的點雲，所以調 pose 不用重拍。

---

## 把單元搬到別的專案

### 帶走三個檔案

| 要移植的能力 | 單元 | 它的測試 | 它的合成場景 |
|---|---|---|---|
| task3 紙箱尺寸量測 | `box_measure.py` | `tests/test_box_measure.py` | `tests/synthetic.py` |
| task2 擺放位置檢查 | `fit_check.py` | `tests/test_fit_check.py` | `tests/synthetic_fit.py` |
| task1 棧板堆疊判定 | `pallet_stack.py` | `tests/test_pallet_stack.py` | `tests/synthetic_stack.py` |
| task4 讀條碼 | `barcode_read.py` | `tests/test_barcode_read.py` | `tests/synthetic_barcode.py` |

**測試要一起帶。** 那不只是「檢查有沒有壞」——它把座標系契約、三個 bug 的迴歸守門、
以及演算法在合成場景下的量測特性都編碼在裡面。到了新專案 `pytest` 一跑就知道還對不對，
而且不需要相機、不需要模型、1.5 秒跑完。

三個檔案放同一層即可，不需要 `conftest.py`：

```bash
mkdir newproject/vision && cd newproject/vision
cp .../box_measure.py .
cp .../tests/test_box_measure.py .
cp .../tests/synthetic.py .
pytest -q            # 30 passed
```

**不需要帶走的**：`tests/test_adapters.py`（那是這個專案的取幀/偵測/畫圖的整合測試）、
`tests/test_portability.py`、`viz.py`、`run_live.py`。

> `tests/test_portability.py` 用 AST 守著這條規則：單元與它的測試若相依到專案內部模組
> （`viz` / `realsense_source` / `rfdetr_detector` / `config` …）就紅燈。
> 跨層的整合測試請放 `test_adapters.py`。

### 呼叫方式

複製整個檔案，或只挑需要的函數（見上一節的相依地圖），然後餵它三樣東西：

```python
from box_measure import measure_box

result = measure_box(
    color_img,        # (H, W, 3) BGR，原始方向不要預先旋轉
    pc_np,            # (H, W, 3) 點雲，座標系見檔頭 docstring
    detect,           # callable: detect(img) -> (boxes, labels, scores)，框與 img 同方向
    view_rot_k=0,     # 把輸入影像轉正立所需的 rot90 次數；相機正裝就是 0
)
result.box_type    # 箱型或 "Err"
result.lwh         # 量到的長寬高
result.warnings    # 可疑之處（例如框被畫面裁切）
result.trustworthy # 成功且無警告
```

**實拍請連抓多幀再合併。** `measure_box` 只看一幀，單幀的長寬會被深度雜訊帶著晃 ±3–4 cm，
剛好卡在比對門檻邊緣（D455 約 1.5 m：單幀正確率 76–86%）。抓幀是呼叫端的事，合併交給單元：

```python
from box_measure import measure_box, combine_measurements

results = [measure_box(c, pc, detect, view_rot_k=0) for c, pc in frames]   # 例如連抓 5 幀
result = combine_measurements(results)   # 長寬高各取中位數再比對 → 實測 20/20
```

`run_live.py` 的 `measure_frames()` 就是這樣接的，可以照抄。

三個單元的共同約定：

- **不碰相機、不碰檔案系統、不寫檔。** 中間結果全部隨回傳值帶出，要存圖是呼叫端的事。
- **設定內建但可覆寫**：箱型尺寸表、ROI 範圍、工作站區域全部有預設值，也全部是參數。
  task3 的尺寸表一律寫 `(長, 寬, 高)` 且長 ≥ 寬（量到的長寬也會排成這個順序再比對）。
- **契約違反就明確報錯**（`ContractError`），不會靜默給你錯的數字。例如點雲格式錯、
  影像與點雲解析度不符、相機 roll 超出容許值、箱型的 ROI 還沒量、尺寸表長 < 寬。

各檔案開頭的 docstring 寫了完整的座標系契約，搬過去之前先讀那一段。

---

## 相依與安裝

**每個單元的相依不一樣，差距很大。** 只要量紙箱尺寸的話不需要裝 torch。

| 要用什麼 | 要裝的套件 | 體積 |
|---|---|---|
| `box_measure.py`（task3 量測） | `numpy` | 41 MB |
| `fit_check.py`（task2 擺放檢查） | `numpy opencv-python` | 120 MB |
| `pallet_stack.py`（task1 堆疊判定） | `numpy` | 41 MB |
| `pallet_stack.py` 的 **SVR 優先度評分** | 追加 `joblib scikit-learn` | +48 MB |
| `realsense_source.py`（RealSense 取幀） | `pyrealsense2` | 32 MB |
| `rfdetr_detector.py`（RF-DETR 偵測） | `rfdetr`（會拉進 torch） | **約 7 GB**（含 CUDA） |
| `viz.py`（畫圖） | `opencv-python` | 79 MB |
| 跑測試 | 追加 `pytest` | 小 |

三個量測單元**都不需要 torch，也不需要 pyrealsense2**。偵測與取幀是注入進去的，
所以新專案可以用自己的相機、自己的模型，只要滿足契約即可。

```bash
# 最小：只要 task3 的量測
pip install numpy

# 完整的現場環境：照〈安裝〉用 requirements-hardware.txt 裝（版本都鎖好了）
```

`rfdetr_detector.py` 對應 **rfdetr 1.12**（`predict(threshold=..., antialias=True)`）。搬到別的專案時，
rfdetr 版本要 1.12 以上；`antialias=True` 不能拿掉，原因見檔案開頭 `ANTIALIAS` 的註解。

模型權重（`model/checkpoint_0702.pth`、`person-nano.pth`、`pallet_svr_model.joblib`）
不在版控裡，要另外取得。

---

## 複製片段時要一起帶走什麼

實際的移植方式通常不是複製整個檔案，而是把需要的函數挑出來貼進新專案的 class 或模組。
下表是每個函數的**內部相依閉包**——複製它時要一併帶走的同檔函數。

「獨立」代表那個函數只依賴 numpy／cv2，貼過去就能跑。

### `box_measure.py`（task3）

| 函數 | 要一起帶走 |
|---|---|
| `fit_plane_ransac_svd` — RANSAC + SVD 擬合平面 | **獨立** |
| `get_orthonormal_basis` — 由法向量建正交基底 | **獨立** |
| `find_closest_box_type` — 尺寸比對箱型 | **獨立** |
| `_box_center` / `_dist2` / `_rot90_box` / `_clipped_edges` | **獨立** |
| `calculate_box_lwh` — 量長寬高 | `fit_plane_ransac_svd`, `get_orthonormal_basis` |
| `select_top_and_face` — 挑配對的 top/face | `_box_center`, `_dist2` |
| `measure_box` — 完整流程（單幀） | 上面全部（10 個） |
| `combine_measurements` — 多幀取中位數 | `find_closest_box_type` |

### `fit_check.py`（task2）

| 函數 | 要一起帶走 |
|---|---|
| `draw_rotated_rect_on_mask` — 在遮罩上放矩形並算超出比例 | **獨立** |
| `fit_multi_segment_left_edge` — 多段邊界擬合 | **獨立** |
| `roi_mask` / `resolve_rois` / `_fit_status` / `_draw_base_vis` | **獨立** |
| `check_fit_from_rows` — 單次擺放檢查 | `draw_rotated_rect_on_mask`, `fit_multi_segment_left_edge` |
| `find_front_plane_size` — 建高度圖 + 四種嘗試 | 上面 5 個 |
| `check_fit` — 完整流程 | 上面全部（7 個） |

### `pallet_stack.py`（task1）

| 函數 | 要一起帶走 |
|---|---|
| `rotation_matrix` — 歐拉角轉旋轉矩陣 | **獨立** |
| `get_centroid` — ROI 質心 | **獨立** |
| `_fill_hmap` — 點雲投影成高度圖 | **獨立** |
| `_pick_best` — 挑層數最少的位置 | **獨立** |
| `extract_normalized_features` — 10 維特徵 | **獨立** |
| `_prepare_ground_points` / `_make_height_to_layer` / `load_score_model` | **獨立** |
| `make_calibrator` — 產生座標校正函數 | `rotation_matrix` |
| `get_object_3d_entries` — 偵測框轉 3D | `get_centroid` |
| `get_prior_pallet_score` — SVR 評分 | `extract_normalized_features`, `load_score_model` |
| `build_block_list` / `build_tape_block` — 堆疊判定 | 4 個底層函數 |
| `analyze_pallet` — 完整流程 | 上面全部（7 個） |

> 31 個函數裡有 17 個是完全獨立的。挑演算法片段時優先看那些。

**複製時記得一起看的東西**：每個檔案開頭的 docstring 寫了完整的座標系契約，
還有模組層級的常數（尺寸表、ROI 範圍、姿態預設值）。那些常數全部都是函數的預設參數，
不需要跟著複製，但要知道新環境該傳什麼進去。

---

## 常見問題

**Q: 量出來的尺寸普遍偏小、常常拿到 `Err`？**
合成資料實測顯示演算法有系統性低估（L/W 約 86%、H 約 97%，來自 5% 內縮與 2–98 百分位裁剪）。
但**真實資料上沒有出現**——真實點雲會延伸到偵測框之外。如果真的偏小，先看 `result.warnings`
有沒有「框貼到畫面邊緣」。`L/W` 比例守恆，可以用來分辨「整體縮水」還是「真的量錯」。

**Q: 箱子和相機都沒動，長寬卻每次都不一樣、時對時錯？**
看終端機列出的每一幀數字：

- **高度很穩、長寬亂跳** → 深度雜訊。先確認箱子在 1.5 m 內、頂面框夠大（見 task3 一節），
  再確認有在用多幀中位數（`--frames` 預設 5）。單幀本來就會晃 ±3–4 cm。
- **長寬差很多、但兩個數字都介於真實長與寬之間**（例如 0.57×0.50 的箱子量成 0.48×0.54）
  → 頂面太小太斜，PCA 找不到正確的邊方向。拉近距離，換演算法救不回來。
- 同一個 fixture 重跑兩次結果不同 → 不該發生（RANSAC 已固定亂數種子），請回報。

**Q: task2 一直說「基準區域點太少」？**
黃色基準框沒落在要量高度的平面上。用 `--task 2 --preview` 對準，點數不足 50 時畫面會加紅框。

**Q: `--rot-k` 設錯會怎樣？**
模型吃到顛倒的圖 → 偵測失敗或配對不到，`stage` 會顯示「找不到成對的 top 與 face」。
注意畫面只有**一個**箱子時，k 設錯也可能剛好過關（候選只有一個，配對邏輯的 fallback 會救回來），
多箱子時才會現形。偵測器與單元的 `view_rot_k` 不一致會直接拋 `ContractError`。

**Q: `pytest` 還沒開始跑就崩潰？**
ROS 的 pytest 外掛被自動載入了。裝了 ROS 的機器，shell 會自動把 `/opt/ros/humble` 塞進 `PYTHONPATH`，
而且**不管開哪個 venv 都會帶著**；裡面的外掛跟新版 pytest 不相容，會在收集測試前就報錯
（例如 `Argument(s) {'path'} are declared in the hookimpl but can not be found in the hookspec`）。
用 `$PY`（開頭有 `env -u PYTHONPATH`）跑就沒事：

```bash
$PY -m pytest tests -q
```

**Q: 我沒有 RealSense 相機，測試跑得起來嗎？**
可以。照〈安裝〉只裝 `requirements.txt`，之後 `$PY -m pytest tests -q`，
需要 `pyrealsense2`（取幀）和 `joblib`（SVR 評分）的那幾個會自動跳過（122 passed, 5 skipped），
三個量測單元的測試全部照跑。
