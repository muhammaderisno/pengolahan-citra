import cv2
import numpy as np
import matplotlib.pyplot as plt

# ===================== 1. BACA CITRA =====================
img = cv2.imread("dokumen.jpeg")

if img is None:
    print("Gambar tidak ditemukan!")
    exit()

orig = img.copy()

# ===================== 2. PREPROCESS =====================
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5,5), 0)

edges = cv2.Canny(blur, 50, 150)

# ===================== 3. DETEKSI KONTOUR =====================
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

contours = sorted(contours, key=cv2.contourArea, reverse=True)

doc = None

for c in contours:
    if cv2.contourArea(c) < 5000:
        continue

    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)

    if len(approx) == 4:
        doc = approx
        break

# fallback jika gagal
if doc is None:
    h, w = img.shape[:2]
    doc = np.array([[0,0],[w,0],[w,h],[0,h]], dtype="float32")
else:
    doc = doc.reshape(4,2).astype("float32")

# ===================== 4. URUTKAN TITIK =====================
rect = np.zeros((4,2), dtype="float32")

s = doc.sum(axis=1)
rect[0] = doc[np.argmin(s)]   # top-left
rect[2] = doc[np.argmax(s)]   # bottom-right

diff = np.diff(doc, axis=1)
rect[1] = doc[np.argmin(diff)]  # top-right
rect[3] = doc[np.argmax(diff)]  # bottom-left

# ===================== (a) ROTASI / ORIENTASI =====================
# hitung sudut dari bounding box
angle = cv2.minAreaRect(doc)[-1]

if angle < -45:
    angle = 90 + angle

(h, w) = img.shape[:2]
center = (w//2, h//2)

M_rot = cv2.getRotationMatrix2D(center, angle, 1.0)
rotated = cv2.warpAffine(orig, M_rot, (w, h),
                         flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE)

# ===================== (b) CROPPING =====================
(tl, tr, br, bl) = rect

widthA = np.linalg.norm(br - bl)
widthB = np.linalg.norm(tr - tl)
maxW = int(max(widthA, widthB))

heightA = np.linalg.norm(tr - br)
heightB = np.linalg.norm(tl - bl)
maxH = int(max(heightA, heightB))

dst = np.array([
    [0,0],
    [maxW-1,0],
    [maxW-1,maxH-1],
    [0,maxH-1]
], dtype="float32")

M = cv2.getPerspectiveTransform(rect, dst)
cropped = cv2.warpPerspective(rotated, M, (maxW, maxH))

# ===================== (c) PERSPECTIVE CORRECTION =====================
# (sudah termasuk dalam cropping berbasis transformasi perspektif)
final = cropped

# ===================== DISPLAY 4 HASIL =====================
plt.figure(figsize=(12,8))

plt.subplot(2,2,1)
plt.imshow(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB))
plt.title("1. Foto Asli")
plt.axis("off")

plt.subplot(2,2,2)
plt.imshow(edges, cmap="gray")
plt.title("2. Edge Detection")
plt.axis("off")

plt.subplot(2,2,3)
plt.imshow(cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB))
plt.title("3. Setelah Koreksi Orientasi")
plt.axis("off")

plt.subplot(2,2,4)
plt.imshow(cv2.cvtColor(final, cv2.COLOR_BGR2RGB))
plt.title("4. Cropping + Perspective Correction")
plt.axis("off")

plt.tight_layout()
plt.show()