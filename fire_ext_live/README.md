# fire_ext_live — 滅火器即時偵測（RF-DETR Medium）

目前還沒有滅火器的資料集，所以先用 **RF-DETR Medium 原始（COCO）權重** 量兩件事：

1. 這個模型要多少算力（TOPS）
2. 在這台電腦上實際跑多快

> **這裡所有實測都是直接用 `.pth` 在 PyTorch 裡跑的，沒有轉成 ONNX 或 TensorRT。**
> 轉成 TensorRT 會更快；Orin 上的推估則是以 TensorRT FP16 為前提，在 Orin 上直接用 `.pth` 跑會慢很多。

> 類別數不影響這些數字：分類 head 只佔一點點。實測 91 類 78.53 GFLOPs、4 類 78.46 GFLOPs，差 0.09%。
> 等滅火器權重訓練好，換上去數字幾乎一樣。

下面的 `$PY` 指的是：

```bash
PY="env -u PYTHONPATH ../fgo/.fgovenv/bin/python"
```

指令都在 repo 根目錄下執行。權重會自動依序找 `model/rf-detr-medium.pth`、`../fgo/model_training/rf-detr-medium.pth`，
都沒有就用 `--weights` 指定。

---

## 功能 1：量算力與速度（不需要相機）

```bash
$PY fire_ext_live/bench.py
```

大約跑 1 分鐘，最後印出一張表。怎麼看：

| 欄位 | 意思 |
|---|---|
| GFLOPs / 張 | 跑一張圖要做幾十億次浮點運算 |
| N FPS → X TOPS | 要每秒跑 N 張，硬體「實際」要做到 X TOPS |
| 前向 ms | 只算模型本身的時間 |
| e2e ms | 呼叫 `predict()` 的完整時間（含縮圖、挑框），**這個比較接近上線時的速度** |
| 有效 TOPS | 這張卡實際做到的算力 |

**選硬體時要注意：** 規格表上的 TOPS 是理論最大值，實際通常只用得到 20~50%。
所以表上寫「30 FPS → 2.36 TOPS」，買硬體時標稱值要抓 2~5 倍（約 5~12 TOPS）。
另外很多邊緣裝置的 TOPS 是 **INT8** 數字，要把模型量化成 INT8 才拿得到。

常用選項：

```bash
$PY fire_ext_live/bench.py --iters 500          # 量久一點，數字比較穩
$PY fire_ext_live/bench.py --device cpu         # 看純 CPU 有多慢
$PY fire_ext_live/bench.py --json result.json   # 結果存檔
$PY fire_ext_live/bench.py --peak-tops 100      # 填硬體標稱 TOPS，順便算使用率
```

### 這台（gt-1，RTX 5060 Laptop）的結果

2026-11-13 量的，**`.pth` + PyTorch（沒有轉 ONNX / TensorRT）**，batch 1，D435 彩色 1920x1080，
200 次平均（筆電每次量會差 10~15%）。jit 是 rfdetr 的 `optimize_for_inference()`（`torch.jit.trace`），
還是在 PyTorch 裡跑。轉成 TensorRT 會更快：

| 跑法 | 只算模型 | rfdetr 原本的 predict() | 快速 predict（live.py 用這個） |
|---|---|---|---|
| eager（沒優化） | 15.0 ms / 67 FPS | 38.8 ms / 26 FPS | 16.8 ms / 60 FPS |
| jit-fp32 | 14.0 ms / 72 FPS | 38.7 ms / 26 FPS | 15.2 ms / 66 FPS |
| jit-fp16（最快） | 7.4 ms / 135 FPS | 28.0 ms / 36 FPS | **8.9 ms / 113 FPS** |

- 參數量 33.7 M，**78.5 GFLOPs / 張**（模型固定把畫面縮成 576x576 再算，所以相機開 720p 還是 1080p，這個數字都不會變）
- 要跑 30 FPS → 需要 **2.36 TOPS 有效算力**；60 FPS → 4.71 TOPS
- 接 D435 1080p@30 實測：**29.1 FPS**（已經是相機上限），每張推論 8.6 ms

**為什麼要另外寫一個「快速 predict」：** rfdetr 原本的 `predict()` 在 CPU 上把整張 1080p 圖轉成 float（約 14 ms），
接著又把整張圖掃一遍檢查數值（約 7 ms），光這兩步就是模型本身的 3 倍。`common.fast_predict()` 把原圖直接丟上 GPU，
在 GPU 上做完這些事，框出來的結果跟原本一樣（有測試對答案）。想比較原本的寫法，加 `--rfdetr-predict`。

**相機也改成背景取幀**：原本是取一幀、推論一張、再取下一幀，兩邊互相等，1080p 只跑得到 18 FPS。

### 換到 Jetson Orin 會怎樣

**算力需求不會變。** 78.5 GFLOPs / 張是模型本身決定的，跟硬體無關。
會變的是「硬體能發揮出幾成」，所以不能直接拿規格表上的 TOPS 來比：

- 規格表寫的 TOPS 是 **INT8、稀疏（sparse）** 的數字。用 FP16 跑的話，實際能用的大約只有標稱值的 1/4
- 同一個模型，換 TensorRT 跑會比 PyTorch 快很多：Roboflow 在 Orin NX 上量到 ONNX 11 → TensorRT 44 FPS
- Orin 的 ARM CPU 比這台筆電弱很多，**前處理一定要放在 GPU 上做**（用 `fast_predict`），不然光前處理就會拖垮 FPS

Medium、1080p@30 FPS、TensorRT FP16 時預估的 GPU 負載：

| 機種 | 標稱 TOPS | 30 FPS 時 GPU 負載（估） | 評估 |
|---|---|---|---|
| Orin Nano 8GB（原版） | 40 | 80% ~ 跑不滿 30 | ❌ 太吃緊，建議降到 15 FPS 或換 Small / Nano 模型 |
| Orin Nano Super（**待驗證**） | 67 | 50 ~ 90% | ⚠️ 勉強可以，但沒有餘裕再跑別的東西 |
| Orin NX 16GB | 100（Super 157，**待驗證**） | 30 ~ 70% | ✅ 可以，有 Roboflow 實測佐證 |
| AGX Orin | 275 | 15 ~ 35% | ✅ 很寬鬆 |

估法：下限用「FP16 算力 ≈ 標稱值 1/4，再打 3 折」推算；上限用 Roboflow 在 Orin NX 實測的
44 FPS（含他們整條推論流程的額外開銷）依 GPU 規模換算。**真正的數字一定要在機器上實測。**

### 目標機種：Orin Nano 8GB，三種大小比較（目標：負載 < 70%）

> **前提：已經轉成 TensorRT FP16 engine。** 在 Orin 上直接用 `.pth` + PyTorch 跑，這張表不成立，會慢很多：
> Roboflow 在 Orin NX 上量到 ONNX 只有 TensorRT 的 1/4；有使用者回報在 Orin Nano 上沒用 GPU 時一張要 1 秒以上。

GFLOPs 是實測值；Nano 8GB 的單張時間是推估值（每秒約做到 2.3~3.0 TOPS，再加約 3 ms 前後處理）：

| 模型 | 輸入 | GFLOPs | 單張（估） | 推論 30 張/秒 | 15 張/秒 | 10 張/秒 |
|---|---|---|---|---|---|---|
| Medium | 576 | 78.5 | 30~37 ms | ❌ 90~110% | ✅ 45~55% | ✅ 30~37% |
| Small | 512 | 59.6 | 23~29 ms | ❌ 70~87% | ✅ 35~44% | ✅ 23~29% |
| Nano | 384 | 31.8 | 14~17 ms | ✅ 42~51% | ✅ 21~26% | ✅ 14~17% |

**負載只看「每秒推論幾張」，跟相機 FPS 無關**，所以用 `live.py --infer-fps 15` 就能把 Medium 壓到 55% 以下。
這台實測：`--infer-fps 15` 時推論佔用時間剛好是每幀都推論的一半（26% → 13%），相機照樣 29 FPS。

**Super 模式（待驗證）**：JetPack 6.2 為 Orin Nano / NX 新增 `MAXN_SUPER` 電源模式，Orin Nano 8GB 標稱值從 40 提高到 67 TOPS。
但光裝 6.2 不一定有：要用新的設定檔刷機、IPC 廠商的 BSP 也要支援，散熱還要撐得住。
上面 Nano 8GB 的表是**原版時脈**估的；確認能開 Super 模式的話，數字會再好一些。在 Jetson 上確認（只讀，不改設定）：

```bash
cat /etc/nv_tegra_release && nvpmodel -q && grep -n "POWER_MODEL" /etc/nvpmodel.conf
```

清單裡有 `MAXN_SUPER` 才是有支援。

---

## 功能 2：即時畫面（手動驗證）

```bash
$PY fire_ext_live/live.py                     # 用 RealSense（預設 1920x1080@30）
$PY fire_ext_live/live.py --source 6          # 用筆電鏡頭（/dev/video6）
$PY fire_ext_live/live.py --source clip.mp4   # 用影片
$PY fire_ext_live/live.py --source 資料夾/     # 用一堆圖片
$PY fire_ext_live/live.py --infer-fps 15      # 相機照樣 30 FPS，每秒只推論 15 張（壓低 GPU 負載）
```

畫面左上角：

- `predict xx ms` — 模型每張花多久（含前後處理）
- `camera xx FPS` — 畫面實際更新多快（最多就是相機的 30 FPS）
- `infer xx FPS (cap ..)` — 實際每秒推論幾張；`cap` 是 `--infer-fps` 設的上限
- `busy xx%` — 最近 2 秒內推論佔掉多少比例的時間。**在 Orin 上要壓在 70% 以下的就是這個數字**
- `thr` — 目前的信心門檻，`n=` — 這張找到幾個

沒有推論的幀會沿用上一次的框。滅火器不會動，每秒 10~15 次就很夠用了。

按鍵：

| 鍵 | 做什麼 |
|---|---|
| `q` / `ESC` | 離開 |
| `SPACE` | 暫停 / 繼續；圖片資料夾模式是「下一張」 |
| `m` | 切換 eager → jit-fp32 → jit-fp16（會卡幾秒），直接比較速度 |
| `[` / `]` | 門檻降低 / 提高 0.05 |
| `s` | 存目前畫面到 `fire_ext_live/snapshots/` |

**原始權重認不出滅火器**（COCO 沒有這個類別），現在畫面上會框出人、椅子之類的東西，
用來確認速度和流程是正常的。只想看某些類別：`--classes person chair`。

### 換成滅火器權重之後

```bash
$PY fire_ext_live/live.py  --weights model/<滅火器權重>.pth --num-classes <類別數>
$PY fire_ext_live/bench.py --weights model/<滅火器權重>.pth --num-classes <類別數>
```

---

## 測試

```bash
$PY -m pytest fire_ext_live -q
```

驗證 FLOPs 計數器的算法正確（拿已知答案的 Linear / Conv 對答案）、畫框不會出錯、
Medium 的總量落在 78 GFLOPs 左右、快速 predict 跟原本的 predict() 框出來的結果一樣、
`--infer-fps` 的節流和佔用比例算得對。不需要相機。

## 檔案

| 檔案 | 做什麼 |
|---|---|
| `bench.py` | 功能 1 |
| `live.py` | 功能 2 |
| `common.py` | 載模型、數 FLOPs、快速 predict，兩邊共用 |
| `test_common.py` | 測試 |
