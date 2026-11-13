#!/usr/bin/env python
"""
bench.py — 量 RF-DETR 的算力需求（FLOPs / TOPS）與實際速度

不需要相機，跑一次約 1~2 分鐘。量三件事：

1. 算力：一張圖要多少 GFLOPs、參數量。
2. 速度：三種跑法（eager / jit-fp32 / jit-fp16）各自的
     - 純模型前向（GPU 上算模型本身花多久）
     - 端到端 predict()（含前處理：縮圖、正規化；後處理：挑框）
3. 換算：要跑 N FPS 需要多少有效 TOPS；這張卡實際跑出多少有效 TOPS。

用法
----
$PY fire_ext_live/bench.py                       # 預設：Medium、原始權重、batch 1
$PY fire_ext_live/bench.py --iters 500           # 量久一點，數字更穩
$PY fire_ext_live/bench.py --modes jit-fp16      # 只量一種
$PY fire_ext_live/bench.py --json out.json       # 結果另存 JSON
$PY fire_ext_live/bench.py --peak-tops 100       # 已知硬體標稱算力時，順便算使用率
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

MODES = ("eager", "jit-fp32", "jit-fp16")
TARGET_FPS = (5, 10, 15, 30, 60)


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def time_loop(fn, device, warmup, iters):
    """回傳每次的毫秒數。每次都 sync，量的是「一張接一張」的實際延遲。"""
    for _ in range(warmup):
        fn()
    sync(device)
    out = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        sync(device)
        out.append((time.perf_counter() - t0) * 1000)
    return out


def summarize(ms):
    s = sorted(ms)
    return {
        "mean_ms": statistics.fmean(s),
        "p50_ms": s[len(s) // 2],
        "p95_ms": s[int(len(s) * 0.95) - 1],
        "fps": 1000 / statistics.fmean(s),
    }


def bench_mode(model, mode, args, frame):
    device = model.model.device
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    net, dtype = common.optimize(model, mode, batch_size=args.batch)
    res = model.model.resolution
    x = torch.randn(args.batch, 3, res, res, device=device, dtype=dtype)

    def fwd():
        with torch.no_grad():
            net(x)

    def e2e():
        model.predict([frame] * args.batch if args.batch > 1 else frame, threshold=0.5)

    def e2e_fast():
        common.fast_predict(model, frame, threshold=0.5)

    r = {"mode": mode,
         "forward": summarize(time_loop(fwd, device, args.warmup, args.iters)),
         "e2e": summarize(time_loop(e2e, device, args.warmup, args.iters))}
    if args.batch == 1:
        r["e2e_fast"] = summarize(time_loop(e2e_fast, device, args.warmup, args.iters))
    if str(device).startswith("cuda"):
        r["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", help="權重路徑（預設：原始 COCO 的 rf-detr-medium.pth）")
    ap.add_argument("--model", default="RFDETRMedium", choices=common.MODEL_CLASSES)
    ap.add_argument("--num-classes", type=int, help="自訓權重才要填")
    ap.add_argument("--device", choices=("cuda", "cpu"), help="預設：有 GPU 就用 GPU")
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--frame-size", default="1920x1080",
                    help="端到端測試用的相機畫面大小 WxH（影響前處理時間，預設 1920x1080 = D435 彩色最高解析度）")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--peak-tops", type=float,
                    help="硬體標稱 TOPS（FP16 或 INT8，看你要比哪個）。有填才算使用率")
    ap.add_argument("--json", help="結果另存成 JSON")
    args = ap.parse_args(argv)

    w, h = (int(v) for v in args.frame_size.lower().split("x"))
    frame = np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)

    model = common.load_model(args.weights, args.model, args.num_classes, args.device)
    device = model.model.device
    if args.device == "cpu" and "jit-fp16" in args.modes:
        args.modes.remove("jit-fp16")   # CPU 不支援 fp16 的大部分 kernel

    fc = common.count_flops(model, batch_size=1)
    gflops = fc.total / 1e9
    params_m = common.count_params(model) / 1e6

    print()
    print("=" * 66)
    print(f"模型      {args.model}   輸入 {model.model.resolution}x{model.model.resolution}   "
          f"分類 head 輸出 {model.model.model.class_embed.out_features}")
    print(f"權重      {args.weights or common.default_weights()}")
    dev_name = torch.cuda.get_device_name(0) if str(device).startswith("cuda") else "CPU"
    print(f"裝置      {dev_name}   torch {torch.__version__}")
    print("-" * 66)
    print(f"參數量    {params_m:.2f} M")
    print(f"算力      {gflops:.2f} GFLOPs / 張（1 乘加 = 2 FLOPs）")
    for op, f in fc.by_op.most_common():
        print(f"            {op:<48s} {f / 1e9:7.2f}")
    print("-" * 66)
    print("要跑到目標 FPS 需要的「有效」算力（= GFLOPs × FPS）：")
    for fps in TARGET_FPS:
        print(f"  {fps:3d} FPS → {gflops * fps / 1000:6.2f} TOPS")
    print("  ※ 硬體標稱 TOPS 通常跑不滿，實際大約只用得到 20~50%，")
    print("    所以選硬體時標稱值要抓上面數字的 2~5 倍。下面的「有效 TOPS」就是這張卡實際做到的。")

    results = []
    for mode in args.modes:
        print(f"\n量測 {mode} ...", flush=True)
        results.append(bench_mode(model, mode, args, frame))

    print()
    print("=" * 66)
    print(f"速度（batch {args.batch}，{args.iters} 次；e2e 輸入 {w}x{h}）")
    hdr = f"{'跑法':<10s}{'前向 ms':>9s}{'p95':>7s}{'FPS':>7s}{'有效TOPS':>9s}  │{'e2e ms':>8s}{'p95':>7s}{'FPS':>7s}"
    if args.batch == 1:
        hdr += f"  │{'快速e2e':>8s}{'FPS':>7s}"
    if results and "peak_mem_mb" in results[0]:
        hdr += f"{'顯存MB':>8s}"
    print(hdr)
    for r in results:
        f, e = r["forward"], r["e2e"]
        eff = gflops * args.batch * f["fps"] / 1000
        r["effective_tops"] = eff
        line = (f"{r['mode']:<10s}{f['mean_ms']:9.2f}{f['p95_ms']:7.2f}{f['fps'] * args.batch:7.1f}"
                f"{eff:9.2f}  │{e['mean_ms']:8.2f}{e['p95_ms']:7.2f}{e['fps'] * args.batch:7.1f}")
        if "e2e_fast" in r:
            line += f"  │{r['e2e_fast']['mean_ms']:8.2f}{r['e2e_fast']['fps']:7.1f}"
        if "peak_mem_mb" in r:
            line += f"{r['peak_mem_mb']:8.0f}"
        if args.peak_tops:
            r["utilization"] = eff / args.peak_tops
            line += f"   使用率 {r['utilization'] * 100:.1f}%"
        print(line)
    print("  前向 = 只算模型；e2e = rfdetr 原本的 model.predict()（前處理在 CPU）；")
    print("  快速e2e = common.fast_predict()（前處理在 GPU，live.py 預設用這個），接近實際上線的速度。")
    print("  FPS 是一張接一張跑的結果（沒有平行管線）。筆電 GPU 受溫度/電源模式影響，插電再量。")

    if args.json:
        out = {"model": args.model, "weights": str(args.weights or common.default_weights()),
               "device": dev_name, "torch": torch.__version__,
               "resolution": model.model.resolution, "class_head_out": model.model.model.class_embed.out_features,
               "batch": args.batch, "frame_size": [w, h], "iters": args.iters,
               "params_m": params_m, "gflops": gflops,
               "tops_needed": {fps: gflops * fps / 1000 for fps in TARGET_FPS},
               "results": results}
        Path(args.json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
        print(f"\n已存 {args.json}")


if __name__ == "__main__":
    main()
