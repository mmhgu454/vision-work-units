"""
common.py — 滅火器即時偵測：載模型、算 FLOPs 的共用工具

bench.py（量算力與速度）和 live.py（即時畫面）都從這裡載模型，
確保兩邊量到的是同一個東西。
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import flop_registry

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

#: 依序找原始 COCO 預訓練權重。滅火器資料集還沒訓練，先用原始權重量。
#: class 數只影響最後的分類 head：實測 91 類 78.53 GFLOPs、4 類 78.46 GFLOPs（差 0.09%）。
WEIGHT_CANDIDATES = (
    REPO / "model" / "rf-detr-medium.pth",
    REPO.parent / "fgo" / "model_training" / "rf-detr-medium.pth",
)

MODEL_CLASSES = ("RFDETRNano", "RFDETRSmall", "RFDETRMedium", "RFDETRLarge")

DTYPES = {"fp32": torch.float32, "fp16": torch.float16}


def default_weights() -> Path:
    for p in WEIGHT_CANDIDATES:
        if p.exists():
            return p
    tried = "\n  ".join(str(p) for p in WEIGHT_CANDIDATES)
    raise FileNotFoundError(f"找不到 rf-detr-medium.pth，找過：\n  {tried}\n請用 --weights 指定。")


def load_model(weights=None, model_cls="RFDETRMedium", num_classes=None, device=None):
    """
    回傳 rfdetr 模型物件（還沒 optimize）。

    num_classes : None = 用權重自帶的類別數（原始權重就是 COCO）。
                  換成自己訓練的權重時要填訓練時的類別數。
    """
    import rfdetr
    weights = Path(weights) if weights else default_weights()
    if not weights.exists():
        # 不讓 rfdetr 自己去下載：路徑打錯時應該要報錯，而不是安靜地下載一份別的權重
        raise FileNotFoundError(f"權重不存在：{weights}")
    kw = {"pretrain_weights": str(weights)}
    if num_classes is not None:
        kw["num_classes"] = num_classes
    if device is not None:
        kw["device"] = device
    # rfdetr 每次載入都會印一串 warning，量測時沒用
    logging.getLogger("rfdetr").setLevel(logging.ERROR)
    return getattr(rfdetr, model_cls)(**kw)


def optimize(model, mode: str, batch_size: int = 1):
    """
    mode:
      eager      — 原生 PyTorch，沒做任何優化（model.predict 預設就是這個）
      jit-fp32   — rfdetr 官方的 optimize_for_inference（torch.jit.trace）
      jit-fp16   — 同上，半精度
    回傳實際跑前向的 nn.Module 與它吃的 dtype。
    """
    if mode == "eager":
        model.remove_optimized_model()
        net = model.model.model.eval()
        return net, torch.float32
    dtype = DTYPES[mode.split("-")[1]]
    model.optimize_for_inference(compile=True, batch_size=batch_size, dtype=dtype)
    return model.model.inference_model, dtype


def fast_predict(model, rgb: "np.ndarray", threshold: float = 0.5):
    """
    與 model.predict(rgb, threshold) 結果相同，但前處理改在 GPU 上做。

    rfdetr 的 predict() 在 CPU 上把整張圖轉成 float（1080p 約 14 ms），
    再全圖檢查一次「有沒有 >1 的值」（約 7 ms）——兩項加起來是模型本身的 3 倍。
    這裡改成把 uint8 原圖直接上傳（6 MB），轉型、縮圖、正規化都在 GPU 上做，
    運算順序與 predict() 相同（先 /255 → resize → normalize），所以框一樣。

    rgb : (H, W, 3) uint8，RGB 順序。
    """
    import supervision as sv
    import torchvision.transforms.functional as F

    m = model.model
    h, w = rgb.shape[:2]
    if model._is_optimized_for_inference:
        net, dtype = m.inference_model, model._optimized_dtype
    else:
        net, dtype = m.model.eval(), torch.float32
    with torch.no_grad():
        x = torch.from_numpy(rgb).to(m.device, non_blocking=True)
        x = x.permute(2, 0, 1).float().div_(255)
        x = F.resize(x, (m.resolution, m.resolution))
        x = F.normalize(x, model.means, model.stds)
        out = net(x[None].to(dtype))
        if isinstance(out, tuple):
            out = {"pred_logits": out[1], "pred_boxes": out[0]}
        r = m.postprocess(out, target_sizes=torch.tensor([(h, w)], device=m.device))[0]
    keep = r["scores"] > threshold
    return sv.Detections(xyxy=r["boxes"][keep].float().cpu().numpy(),
                         confidence=r["scores"][keep].float().cpu().numpy(),
                         class_id=r["labels"][keep].cpu().numpy())


class FlopCounter(TorchDispatchMode):
    """
    數一次前向傳播的浮點運算量（1 次乘加 = 2 FLOPs，與 TOPS 的算法一致）。

    用 torch 官方 flop_counter 的公式表，但不用 FlopCounterMode 本身：
    它掛的 module hook 遇到 RF-DETR 會 AssertionError。
    公式表裡沒有的 op（softmax、grid_sample、加法、激活函數等）不計入，
    這些是逐元素運算，佔比很小，但代表結果是「略為低估」。
    """

    def __init__(self):
        super().__init__()
        self.by_op: Counter = Counter()
        self.uncounted: Counter = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        packet = func._overloadpacket
        if packet in flop_registry:
            self.by_op[str(packet)] += flop_registry[packet](*args, **kwargs, out_val=out)
        else:
            self.uncounted[str(packet)] += 1
        return out

    @property
    def total(self) -> int:
        return sum(self.by_op.values())


def count_flops(model, batch_size: int = 1) -> FlopCounter:
    """
    用 export 模式（與部署時相同的計算圖）跑一次，回傳 FlopCounter。

    attention 強制走 math 實作（拆成矩陣乘法）再數：不同裝置會派到不同的
    attention kernel，CPU 那個不在公式表裡，會漏掉約 14 GFLOPs。
    運算量本身與用哪個 kernel 無關，所以這樣數在任何裝置上都一樣。
    """
    from torch.nn.attention import SDPBackend, sdpa_kernel
    model.optimize_for_inference(compile=False)
    net = model.model.inference_model
    res = model.model.resolution
    x = torch.randn(batch_size, 3, res, res, device=model.model.device)
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH), FlopCounter() as fc:
        net(x)
    model.remove_optimized_model()
    return fc


def count_params(model) -> int:
    return sum(p.numel() for p in model.model.model.parameters())
