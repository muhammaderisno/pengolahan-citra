import cv2
import numpy as np
import matplotlib.pyplot as plt

# Membaca gambar
img = cv2.imread("foto.jpg")

# Konversi ke RGB
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Brightness
brightness = cv2.convertScaleAbs(img, alpha=1, beta=60)

# Contrast Stretching
min_val = np.min(img)
max_val = np.max(img)

contrast = ((img - min_val) / (max_val - min_val) * 255).astype(np.uint8)

# Konversi RGB untuk matplotlib
brightness_rgb = cv2.cvtColor(brightness, cv2.COLOR_BGR2RGB)
contrast_rgb = cv2.cvtColor(contrast, cv2.COLOR_BGR2RGB)

# Menampilkan gambar
plt.figure(figsize=(12,8))

plt.subplot(2,3,1)
plt.imshow(img_rgb)
plt.title("Citra Asli")

plt.subplot(2,3,2)
plt.imshow(brightness_rgb)
plt.title("Brightness")

plt.subplot(2,3,3)
plt.imshow(contrast_rgb)
plt.title("Contrast Stretching")

# Histogram asli
plt.subplot(2,3,4)
plt.hist(img.ravel(), 256, [0,256])
plt.title("Histogram Asli")

# Histogram brightness
plt.subplot(2,3,5)
plt.hist(brightness.ravel(), 256, [0,256])
plt.title("Histogram Brightness")

# Histogram contrast
plt.subplot(2,3,6)
plt.hist(contrast.ravel(), 256, [0,256])
plt.title("Histogram Contrast")

plt.tight_layout()
plt.show()