"""read_barcode_image.py（給同事的單檔版）：不依賴 repo 其他檔案、結果跟 barcode_read 一致。"""

import ast
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
LIB = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(LIB))

import barcode_read as br
import read_barcode_image as rbi
from synthetic_barcode import make_ean13_image

ALLOWED = {"numpy", "cv2", "pyzbar"}


def test_只依賴標準函式庫與三個套件():
    tree = ast.parse((LIB / "read_barcode_image.py").read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "不能用相對 import"
            names.add(node.module.split(".")[0])
    extra = {n for n in names if n not in sys.stdlib_module_names} - ALLOWED
    assert not extra, f"多依賴了 {extra}"


def test_參數跟barcode_read一致():
    assert rbi.CANDIDATE_KERNELS == br.CANDIDATE_KERNELS
    assert rbi.CANDIDATES_PER_KERNEL == br.CANDIDATES_PER_KERNEL


def _same(img):
    return rbi.read_barcodes(img) == [(c.text, c.kind) for c in br.read_barcodes(img)]


def test_合成圖結果跟barcode_read一樣():
    img = make_ean13_image()
    M = cv2.getRotationMatrix2D((320, 240), 12, 1.0)
    for case in (img,
                 cv2.warpAffine(make_ean13_image(module_px=3), M, (640, 480), borderValue=(255, 255, 255)),
                 cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
                 np.full((480, 640, 3), 255, np.uint8)):
        assert _same(case)


def test_指令列結束代碼(tmp_path, capsys):
    ok, blank = tmp_path / "ok.png", tmp_path / "blank.png"
    cv2.imwrite(str(ok), make_ean13_image())
    cv2.imwrite(str(blank), np.full((100, 100, 3), 255, np.uint8))
    assert rbi.main([str(ok)]) == 0
    assert rbi.main([str(ok), str(blank)]) == 1
    assert rbi.main([str(tmp_path / "沒有這張.png")]) == 2
    assert rbi.main([]) == 2
    out = capsys.readouterr().out
    assert "讀不到" in out and "打不開" in out
