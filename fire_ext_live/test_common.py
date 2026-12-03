"""跑法：$PY -m pytest fire_ext_live -q（不需要相機；最後一個測試要權重，找不到會跳過）"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import live  # noqa: E402


def test_FLOPs計數器_linear是2倍乘加():
    net = torch.nn.Linear(64, 32)
    with torch.no_grad(), common.FlopCounter() as fc:
        net(torch.randn(10, 64))
    assert fc.total == 2 * 10 * 64 * 32


def test_FLOPs計數器_conv是2倍乘加():
    net = torch.nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False)
    with torch.no_grad(), common.FlopCounter() as fc:
        net(torch.randn(1, 3, 16, 16))
    assert fc.total == 2 * (16 * 16) * 8 * (3 * 3 * 3)


def test_FLOPs計數器_Linear加ReLU合併的op也要算到():
    a, w, bias = torch.randn(10, 64), torch.randn(64, 32), torch.randn(32)
    with torch.no_grad(), common.FlopCounter() as fc:
        torch.ops.aten._addmm_activation(bias, a, w)
    assert fc.total == 2 * 10 * 64 * 32


def test_畫框不會因為類別過濾或空結果出錯():
    img = np.zeros((100, 200, 3), np.uint8)
    det = SimpleNamespace(xyxy=np.array([[10, 20, 50, 60.]]), class_id=np.array([1]),
                          confidence=np.array([0.9]), data={"class_name": np.array(["person"])})
    out = live.draw(img.copy(), det, None, ["hud"])
    assert out.any()
    assert not live.draw(img.copy(), det, {"chair"}, []).any()      # 過濾掉就不畫
    empty = SimpleNamespace(xyxy=np.zeros((0, 4)), class_id=np.zeros(0, int), confidence=np.zeros(0), data={})
    live.draw(img.copy(), empty, {"person"}, [])


def test_權重路徑打錯要報錯而不是去下載(tmp_path):
    with pytest.raises(FileNotFoundError):
        common.load_model(tmp_path / "nope.pth")


@pytest.mark.skipif(not any(p.exists() for p in common.WEIGHT_CANDIDATES), reason="沒有 rf-detr-medium.pth")
def test_Medium算力約78GFLOPs_CPU也數得到attention():
    m = common.load_model(device="cpu")
    g = common.count_flops(m).total / 1e9
    assert 75 < g < 82, g


@pytest.mark.skipif(not any(p.exists() for p in common.WEIGHT_CANDIDATES), reason="沒有 rf-detr-medium.pth")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="fp16 要 GPU")
def test_fp16_predictor與eager結果接近():
    """live.py 預設的 fp16 編譯版，框要跟沒編譯的 fp32 差不多（防止編譯或半精度把結果弄壞）。"""
    import cv2
    png = sorted((common.REPO / "fixtures" / "png").glob("*.png"))
    if not png:
        pytest.skip("沒有 fixtures/png 可以當測試圖")
    rgb = cv2.cvtColor(cv2.imread(str(png[0])), cv2.COLOR_BGR2RGB)
    m = common.load_model()
    a = common.predict(common.make_predictor(m, "eager"), rgb, threshold=0.3)
    b = common.predict(common.make_predictor(m, "fp16"), rgb, threshold=0.3)
    assert len(a) == len(b) > 0
    np.testing.assert_array_equal(a.class_id, b.class_id)
    np.testing.assert_allclose(a.xyxy, b.xyxy, atol=3.0)        # 半精度，3 像素內
    np.testing.assert_allclose(a.confidence, b.confidence, atol=0.02)


def test_infer_fps_節流_30fps相機設15就只推一半():
    th = live.InferThrottle(15)
    hits = sum(th.due(i / 30) for i in range(300))     # 10 秒、每秒 30 幀
    assert 149 <= hits <= 151


def test_infer_fps_0代表每一幀都推論():
    th = live.InferThrottle(0)
    assert all(th.due(i / 30) for i in range(100))


def test_infer_fps_落後時不會連續補推():
    th = live.InferThrottle(10)
    assert th.due(0.0)
    assert th.due(1.0)             # 卡了 1 秒
    assert not th.due(1.05)        # 不會因為落後就馬上再推
    assert th.due(1.1)


def test_推論佔用比例():
    b = live.BusyMeter(window=2.0)
    for i in range(30):            # 2 秒內推論 30 次、每次 20 ms
        b.add(i / 15, 0.020)
    assert abs(b.ratio(29 / 15) - 0.30) < 0.02
    assert abs(b.rate(29 / 15) - 15) < 1
