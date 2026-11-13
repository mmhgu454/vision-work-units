#!/usr/bin/env python
"""
live.py — 即時偵測畫面，手動驗證速度與偵測結果

畫面左上角會顯示：跑法、模型延遲（ms）、相機 FPS、推論 FPS、推論佔用時間比例、門檻。

用法
----
$PY fire_ext_live/live.py                          # RealSense 彩色畫面（預設）
$PY fire_ext_live/live.py --source 6               # 一般 webcam（/dev/video6）
$PY fire_ext_live/live.py --source clip.mp4        # 影片檔
$PY fire_ext_live/live.py --source some_dir/       # 圖片資料夾（一張一張看）
$PY fire_ext_live/live.py --mode eager             # 指定起始跑法
$PY fire_ext_live/live.py --classes person "fire hydrant"   # 只畫這些類別
$PY fire_ext_live/live.py --infer-fps 15           # 相機照樣 30 FPS，每秒只推論 15 張

按鍵
----
  q / ESC   離開
  SPACE     暫停 / 繼續（圖片資料夾：下一張）
  m         切換跑法 eager → jit-fp32 → jit-fp16（切換時會卡幾秒）
  [ / ]     門檻 -0.05 / +0.05
  s         存目前畫面到 fire_ext_live/snapshots/

注意：原始 COCO 權重**沒有滅火器這個類別**，現在只能驗證速度與流程。
等滅火器資料集訓練好，用 --weights <新權重> --num-classes <類別數> 換上即可。
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

MODES = ("eager", "jit-fp32", "jit-fp16")
SNAP_DIR = common.HERE / "snapshots"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# ------------------------------------------------------------------ 畫面來源

class RealSenseColor:
    """
    只開彩色串流（不算點雲），避免取幀本身拖慢 FPS。

    取幀在背景執行緒：推論的時候相機照樣收下一幀。
    不這樣做的話「等相機」和「推論」會輪流卡住，1080p 實測只剩 18 FPS。
    read() 永遠拿最新的一幀；同一幀不會給兩次（推論比相機快時會等新幀）。
    """

    def __init__(self, w, h, fps):
        import threading
        import pyrealsense2 as rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
        self.pipe.start(cfg)
        self._cond = threading.Condition()
        self._frame, self._seq, self._given, self._err = None, 0, 0, None
        self._running = True
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self):
        while self._running:
            try:
                f = self.pipe.wait_for_frames(5000)
                img = np.asanyarray(f.get_color_frame().get_data()).copy()
            except Exception as e:  # 拔線之類：交給 read() 丟出來
                with self._cond:
                    self._err = e
                    self._cond.notify_all()
                return
            with self._cond:
                self._frame, self._seq = img, self._seq + 1
                self._cond.notify_all()

    def read(self):
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > self._given or self._err, timeout=5):
                raise RuntimeError("RealSense 5 秒沒有新畫面")
            if self._err:
                raise RuntimeError(f"RealSense 取幀失敗：{self._err}")
            self._given = self._seq
            return self._frame

    def close(self):
        self._running = False
        self._th.join(timeout=6)
        self.pipe.stop()


class CvCapture:
    """webcam 編號或影片檔。影片播完自動從頭再播。"""

    def __init__(self, src, w, h):
        self.is_file = not src.isdigit()
        self.cap = cv2.VideoCapture(src if self.is_file else int(src))
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        if not self.cap.isOpened():
            raise RuntimeError(f"開不了 {src}")

    def read(self):
        ok, img = self.cap.read()
        if not ok and self.is_file:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, img = self.cap.read()
        if not ok:
            raise RuntimeError("讀不到畫面")
        return img

    def close(self):
        self.cap.release()


class ImageFolder:
    still = True   # 一張圖會一直重複推論，按 SPACE 才換下一張

    def __init__(self, d):
        self.files = sorted(p for p in Path(d).iterdir() if p.suffix.lower() in IMG_EXT)
        if not self.files:
            raise RuntimeError(f"{d} 裡沒有圖片")
        self.i = 0

    def next(self):
        self.i = (self.i + 1) % len(self.files)

    def read(self):
        return cv2.imread(str(self.files[self.i]))

    def close(self):
        pass


def open_source(args):
    s = args.source
    if s == "realsense":
        return RealSenseColor(args.width, args.height, args.fps)
    if Path(s).is_dir():
        return ImageFolder(s)
    return CvCapture(s, args.width, args.height)


# ------------------------------------------------------------------ 畫圖

def class_namer(model):
    """原始 COCO 權重的 class_id 是 COCO 的 id（1~90，中間有跳號）；自訓權重是 0 起算的索引。"""
    if getattr(model.model, "class_names", None):
        names = list(model.model.class_names)
        return lambda i: names[i] if 0 <= i < len(names) else str(i)
    from rfdetr.assets.coco_classes import COCO_CLASSES
    return lambda i: COCO_CLASSES.get(int(i), str(i))


def color_of(i):
    rng = np.random.default_rng(int(i) * 7 + 3)
    return tuple(int(v) for v in rng.integers(64, 256, 3))


def draw(img, det, name_of, keep, hud):
    for (x1, y1, x2, y2), cid, sc in zip(det.xyxy.astype(int), det.class_id, det.confidence):
        name = name_of(cid)
        if keep and name not in keep:
            continue
        c = color_of(cid)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
        label = f"{name} {sc:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), c, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    for k, line in enumerate(hud):
        y = 28 + k * 26
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return img


# ------------------------------------------------------------------ 推論節流

class InferThrottle:
    """
    每秒最多推論 fps 張（0 = 每一幀都推論）。

    用時間決定，不用「每 N 張推論一張」：相機掉幀或推論偶爾變慢時，
    推論頻率一樣穩定。落後時不會連續補推好幾張，直接從現在重新計時。
    """

    def __init__(self, fps: float):
        self.interval = 1.0 / fps if fps > 0 else 0.0
        self.next_t = None

    def due(self, now: float) -> bool:
        if self.next_t is not None and now < self.next_t:
            return False
        nxt = (self.next_t if self.next_t is not None else now) + self.interval
        # 準時：照原本節拍排下一次（不會因為幀時間的抖動慢慢飄掉）
        # 落後：從現在重新計時，不連續補推
        self.next_t = nxt if nxt > now else now + self.interval
        return True


class BusyMeter:
    """最近 window 秒內，推論佔掉多少比例的時間（Orin 上要壓在 70% 以下的就是這個）。"""

    def __init__(self, window: float = 2.0):
        self.window = window
        self.items = deque()   # (結束時間, 花費秒數)

    def add(self, t_end: float, dur: float):
        self.items.append((t_end, dur))

    def ratio(self, now: float) -> float:
        while self.items and self.items[0][0] < now - self.window:
            self.items.popleft()
        return sum(d for _, d in self.items) / self.window

    def rate(self, now: float) -> float:
        self.ratio(now)
        return len(self.items) / self.window


# ------------------------------------------------------------------ 主迴圈

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="realsense",
                    help="realsense（預設）/ webcam 編號 / 影片檔 / 圖片資料夾")
    ap.add_argument("--weights", help="權重路徑（預設：原始 COCO 的 rf-detr-medium.pth）")
    ap.add_argument("--model", default="RFDETRMedium", choices=common.MODEL_CLASSES)
    ap.add_argument("--num-classes", type=int, help="自訓權重才要填")
    ap.add_argument("--mode", default="jit-fp16", choices=MODES, help="起始跑法（預設 jit-fp16，最快）")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--classes", nargs="+", help="只畫這些類別名稱")
    ap.add_argument("--width", type=int, default=1920, help="取幀寬（D435 彩色最高 1920x1080@30）")
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=30, help="RealSense 取幀 FPS")
    ap.add_argument("--infer-fps", type=float, default=0,
                    help="每秒最多推論幾張，例如 15（0 = 每一幀都推論，預設）。畫面照樣用相機的 FPS 更新")
    ap.add_argument("--rfdetr-predict", action="store_true",
                    help="改用 rfdetr 原本的 predict()（前處理在 CPU，1080p 慢約 20 ms），比較用")
    args = ap.parse_args(argv)

    import torch
    model = common.load_model(args.weights, args.model, args.num_classes)
    name_of = class_namer(model)
    keep = set(args.classes) if args.classes else None
    mode = args.mode
    common.optimize(model, mode)
    cuda = str(model.model.device).startswith("cuda")

    src = open_source(args)
    still = getattr(src, "still", False)
    win = "fire_ext_live (q: quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    model_ms = deque(maxlen=30)
    loop_t = deque(maxlen=30)
    throttle = InferThrottle(args.infer_fps)
    busy = BusyMeter()
    det = None
    paused, shown = False, None
    print("q/ESC 離開  SPACE 暫停  m 切換跑法  [ ] 調門檻  s 存圖")
    try:
        while True:
            if not paused or shown is None:
                bgr = src.read()
                if det is None or throttle.due(time.perf_counter()):
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    t0 = time.perf_counter()
                    if args.rfdetr_predict:
                        det = model.predict(rgb, threshold=args.threshold)
                    else:
                        det = common.fast_predict(model, rgb, threshold=args.threshold)
                    if cuda:
                        torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    model_ms.append((t1 - t0) * 1000)
                    busy.add(t1, t1 - t0)
                # 沒推論的幀沿用上一次的框
                now = time.perf_counter()
                loop_t.append(now)
                fps = (len(loop_t) - 1) / (loop_t[-1] - loop_t[0]) if len(loop_t) > 1 else 0.0
                cap = f"{args.infer_fps:g}" if args.infer_fps > 0 else "every frame"
                hud = [f"{args.model} {mode}{' (rfdetr predict)' if args.rfdetr_predict else ''}",
                       f"predict {np.mean(model_ms):5.1f} ms  ({1000 / np.mean(model_ms):5.1f} FPS max)",
                       f"camera {fps:5.1f} FPS   infer {busy.rate(now):5.1f} FPS (cap {cap})",
                       f"busy {busy.ratio(now) * 100:4.0f}%   thr {args.threshold:.2f}   n={len(det)}"]
                shown = draw(bgr.copy(), det, name_of, keep, hud)
            view = shown
            if paused:
                view = shown.copy()
                cv2.putText(view, "PAUSED", (10, view.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            cv2.imshow(win, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                if still:
                    src.next()
                    shown = None
                else:
                    paused = not paused
            elif key == ord("m"):
                mode = MODES[(MODES.index(mode) + 1) % len(MODES)]
                print(f"切換成 {mode} ...", flush=True)
                common.optimize(model, mode)
                model_ms.clear()
                loop_t.clear()
                busy = BusyMeter()
            elif key in (ord("["), ord("]")):
                args.threshold = float(np.clip(args.threshold + (0.05 if key == ord("]") else -0.05), 0.05, 0.95))
            elif key == ord("s") and shown is not None:
                SNAP_DIR.mkdir(exist_ok=True)
                p = SNAP_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{mode}.png"
                cv2.imwrite(str(p), shown)
                print(f"已存 {p}")
    finally:
        src.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
