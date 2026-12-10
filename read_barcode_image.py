"""
read_barcode_image.py — 讀照片裡的條碼，印出內容。單一檔案，不依賴本 repo 的其他程式。

用法
----
python read_barcode_image.py 照片.png
python read_barcode_image.py a.png b.jpg c.png          # 一次讀多張
python read_barcode_image.py 資料夾/*.png

只吃圖檔路徑，沒有其他選項；所有參數都寫死在程式裡（見下方「參數」）。
每張圖印一行：讀到就印內容與條碼種類，讀不到印「讀不到」。
結束代碼：全部讀到 0、有圖讀不到 1、有圖檔打不開 2。

需要的套件
----------
搬到別台設備只要這一個檔案，加上下面三樣東西。

1. Python 3.8 以上（實測 3.10）

2. Python 套件，三個：
       numpy
       opencv-python        # import cv2；沒有螢幕的設備可改裝 opencv-python-headless
       pyzbar               # 條碼解碼器
   numpy 和 opencv 的版本要搭配，二選一：
       numpy<2  就要配  opencv-python<4.12（4.12 起要求 numpy 2）
       numpy>=2 配新版 opencv 都可以
   安裝（numpy<2 的組合）：
       pip install "numpy<2" "opencv-python<4.12" pyzbar
   實測過、結果一樣的組合（Python 3.10）：
       numpy 1.26.4 + opencv-python 4.11.0 + pyzbar 0.1.9
       numpy 2.2.6  + opencv-python 4.10.0 + pyzbar 0.1.9

3. 系統的 zbar 函式庫（pyzbar 實際解碼靠它）：
       Ubuntu / Debian：sudo apt install libzbar0
       macOS：brew install zbar
       Windows：pyzbar 的 wheel 已內含 zbar，不用另外裝；
                若 import 時說找不到 DLL，要裝 Visual C++ 2013 可轉散發套件

裝完確認（三行都沒出錯就是裝好了）：
    python -c "import numpy; print('numpy', numpy.__version__)"
    python -c "import cv2; print('opencv', cv2.__version__)"
    python -c "from pyzbar import pyzbar; print('pyzbar OK')"

演算法（依序，讀到就停）
------------------------
1. 找條碼候選區：Scharr 算水平/垂直邊緣，取 | |gx|-|gy| |（單一方向邊緣強的地方），
   平滑 + Otsu 二值化，用兩種大小的矩形做閉運算把條紋連成塊：先橫向（條紋直立的條碼），
   讀不到再直向（條碼直立時，橫向閉運算會把條碼跟旁邊文字黏在一起）。
   每種取「夠長、夠扁長」的區塊中面積最大的 8 塊，幾乎重疊的只留一塊。
   每塊依傾角轉正、往外留邊、放大 3 倍，先試 Otsu 二值化、再試銳化 + Otsu，丟給 zbar。
2. 原圖整張直接給 zbar（備援：QR 等 2D 碼、很大的條碼）。

實拍限制
--------
- 每條模組（最細的一條）至少要約 1.3~1.5 px，再小就讀不到。
- 條碼要黑條白底；整張照片的光線不要有半邊陰影或強反光。
- 讀到的內容有 zbar 內建校驗把關，實拍 159 張零讀錯；讀不到就重拍。
"""

import sys

import cv2
import numpy as np

try:
    from pyzbar import pyzbar
except ImportError as e:   # 沒裝 pyzbar，或裝了但找不到系統的 zbar 函式庫
    sys.exit(f"需要 pyzbar：{e}\n"
             "  pip install pyzbar\n"
             "  另外要系統的 zbar：Ubuntu 用 sudo apt install libzbar0、macOS 用 brew install zbar\n"
             "  （細節見本檔開頭「需要的套件」）")

# ------------------------------------------------------------------ 參數（寫死）

#: 閉運算範圍（寬, 高）。大的把條紋連得完整，小的不會黏到相鄰文字列。
CANDIDATE_KERNELS = ((31, 7), (15, 3))
#: 每種閉運算取面積最大的幾塊當候選。
CANDIDATES_PER_KERNEL = 8
#: 候選區長邊至少幾 px、長邊至少是短邊的幾倍，才當成條碼。
MIN_LENGTH_PX = 60
MIN_ASPECT = 2.0
#: 兩個候選區重疊比例（交集 / 聯集）超過這個值就當成同一塊，只解一次。
#: 只去掉幾乎一模一樣的：差一點點的兩塊也可能一塊解得出、一塊解不出。
DUPLICATE_IOU = 0.95
#: 轉正時往外留邊（長邊方向、短邊方向的倍數）與放大倍率。
PAD_LONG, PAD_SHORT = 1.3, 2.2
UPSCALE = 3


# ------------------------------------------------------------------ 演算法

def _otsu(gray):
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def _sharpen(gray):
    return cv2.addWeighted(gray, 2.0, cv2.GaussianBlur(gray, (0, 0), 3), -1.0, 0)


def _zbar(img):
    """回傳 [(內容, 種類), ...]"""
    return [(r.data.decode("utf-8", errors="replace"), r.type) for r in pyzbar.decode(img)]


def _barcode_shaped(rect):
    w, h = max(rect[1]), min(rect[1])
    return w >= MIN_LENGTH_PX and w >= MIN_ASPECT * h


def _iou(a, b):
    kind, pts = cv2.rotatedRectangleIntersection(a, b)
    if kind == cv2.INTERSECT_NONE or pts is None:
        return 0.0
    inter = cv2.contourArea(cv2.convexHull(pts))
    union = a[1][0] * a[1][1] + b[1][0] * b[1][1] - inter
    return inter / union if union > 0 else 0.0


def _candidates(gray):
    """逐一產生候選區（cv2.minAreaRect）。梯度只算一次，先用橫向閉運算、再用直向閉運算。"""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=-1)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=-1)
    stripes = _otsu(cv2.blur(cv2.convertScaleAbs(cv2.subtract(np.abs(gx), np.abs(gy))), (9, 9)))
    seen = []
    for transpose in (False, True):   # 直向閉運算：條碼直立時，橫向閉運算會跟旁邊文字黏在一起
        for kw, kh in CANDIDATE_KERNELS:
            kernel = (kh, kw) if transpose else (kw, kh)
            mask = cv2.morphologyEx(stripes, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, kernel))
            mask = cv2.dilate(cv2.erode(mask, None, iterations=3), None, iterations=3)
            # RETR_LIST：標籤邊緣圍成一圈時，圈內的條碼也要取到
            cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            # 先篩形狀再取前幾塊：不像條碼的大塊不佔名額
            shaped = [r for r in map(cv2.minAreaRect, sorted(cnts, key=cv2.contourArea, reverse=True))
                      if _barcode_shaped(r)]
            for r in shaped[:CANDIDATES_PER_KERNEL]:
                if all(_iou(r, u) < DUPLICATE_IOU for u in seen):   # 幾乎重疊的只留第一個
                    seen.append(r)
                    yield r


def _deskew(gray, rect):
    (cx, cy), (w, h), ang = rect
    if w < h:
        w, h, ang = h, w, ang - 90
    W, H, k = int(w * PAD_LONG), int(h * PAD_SHORT), UPSCALE
    M = cv2.getRotationMatrix2D((cx, cy), ang, k)
    M[0, 2] += W * k / 2 - cx
    M[1, 2] += H * k / 2 - cy
    return cv2.warpAffine(gray, M, (int(W * k), int(H * k)), flags=cv2.INTER_CUBIC, borderValue=255)


def _read_candidates(gray):
    for rect in _candidates(gray):
        roi = _deskew(gray, rect)
        for prep in (_otsu, lambda r: _otsu(_sharpen(r))):
            codes = _zbar(prep(roi))
            if codes:
                return codes
    return []


def read_barcodes(img):
    """img：BGR 或灰階影像。回傳 [(內容, 種類), ...]，同一內容只留一筆；讀不到回傳 []。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    codes = _read_candidates(gray) or _zbar(gray)
    return list(dict.fromkeys(codes))


# ------------------------------------------------------------------ 指令列

def main(paths):
    if not paths or paths[0] in ("-h", "--help"):
        print(__doc__.split("需要的套件")[0].strip())
        return 2
    rc = 0
    for path in paths:
        img = cv2.imread(path)
        if img is None:
            print(f"{path}\t打不開")
            rc = 2
            continue
        codes = read_barcodes(img)
        if codes:
            print(f"{path}\t" + "\t".join(f"{text} ({kind})" for text, kind in codes))
        else:
            print(f"{path}\t讀不到")
            rc = max(rc, 1)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
