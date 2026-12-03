"""
common.py — 滅火器即時偵測：載模型、算 FLOPs 的共用工具

bench.py（量算力與速度）和 live.py（即時畫面）都從這裡載模型、建 predictor，
確保兩邊量到的是同一個東西。對應 rfdetr 1.12。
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
    回傳 rfdetr 模型物件。推論要再用 make_predictor() 建 predictor。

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


#: 跑法。eager = 不編譯的 PyTorch；fp32 / fp16 = rfdetr 1.12 的 model.inference() 編譯過的版本
#: （CUDA 上是 TorchScript + CUDA graph，CPU 上是 TorchScript）。
MODES = ("eager", "fp32", "fp16")

#: rfdetr 1.12 的 predict() 預設縮圖不做反鋸齒，1.6 會做。舊版訓練的權重（含原始 COCO 權重）要開，
#: 見 rfdetr_detector.ANTIALIAS 的實測說明。
ANTIALIAS = True


def make_predictor(model, mode: str, batch_size: int = 1):
    """
    回傳 rfdetr 1.12 的 RFDETRInference：一份獨立的權重副本，原本的 model 不受影響。
    換跑法就重建一個，舊的丟掉即可釋放顯存。fp32/fp16 第一次建要 1~3 秒（編譯）。
    """
    if mode == "eager":
        return model.inference(compile=False)
    return model.inference(compile=True, batch_size=batch_size, dtype=DTYPES[mode])


def predict(predictor, images, threshold: float = 0.5):
    """統一的推論入口：帶上 antialias，且不在結果裡附原圖（省記憶體）。"""
    return predictor.predict(images, threshold=threshold, antialias=ANTIALIAS, include_source_image=False)


def forward_module(predictor):
    """
    predictor 裡實際跑前向的 nn.Module 與它吃的 dtype，只給 bench.py 量「純模型前向」用。
    rfdetr 沒有公開這個入口，這裡讀的是私有屬性；升版改名的話會在這裡直接 AttributeError，
    不會安靜地量錯東西。
    """
    native = predictor._native_model
    return native.model.inference_model, native._optimized_dtype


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
        elif packet is torch.ops.aten._addmm_activation:
            # torch 2.9 會把「Linear + ReLU/GELU」合成這一個 op，公式表沒有它，
            # 不補的話 Medium 會少算約 1.5 GFLOPs。乘加量與 addmm 相同：2 × M × K × N。
            (m, k), n = args[1].shape, args[2].shape[1]
            self.by_op["aten.addmm"] += 2 * m * k * n
        else:
            self.uncounted[str(packet)] += 1
        return out

    @property
    def total(self) -> int:
        return sum(self.by_op.values())


def count_flops(model, batch_size: int = 1) -> FlopCounter:
    """
    用 export 模式（與部署時相同的計算圖）在模型副本上跑一次，回傳 FlopCounter。
    attention 強制走 math 實作（拆成矩陣乘法）再數：不同裝置會派到不同的
    attention kernel，CPU 那個不在公式表裡，會漏掉約 14 GFLOPs。
    運算量本身與用哪個 kernel 無關，所以這樣數在任何裝置上都一樣。
    """
    import copy
    from torch.nn.attention import SDPBackend, sdpa_kernel
    device = model.model.device
    net = copy.deepcopy(model.model.model).to(device).eval()   # 1.12 的基底模型平常放在 CPU
    net.export()
    res = model.model.resolution
    x = torch.randn(batch_size, 3, res, res, device=device)
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH), FlopCounter() as fc:
        net(x)
    return fc


def count_params(model) -> int:
    return sum(p.numel() for p in model.model.model.parameters())
