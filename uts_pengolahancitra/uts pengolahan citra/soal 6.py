import cv2
import numpy as np
import matplotlib.pyplot as plt

# Membaca gambar
img = cv2.imread('foto.jpeg')

# Konversi BGR ke RGB
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# =========================
# Menambahkan Salt & Pepper Noise
# =========================

noise_img = img_rgb.copy()

jumlah_noise = 5000

for i in range(jumlah_noise):

    x = np.random.randint(0, noise_img.shape[0])
    y = np.random.randint(0, noise_img.shape[1])

    if np.random.rand() < 0.5:
        noise_img[x, y] = [0, 0, 0]
    else:
        noise_img[x, y] = [255, 255, 255]

# =========================
# Mean Filter 3x3
# =========================

mean_filter = cv2.blur(noise_img, (3,3))

# =========================
# Median Filter 3x3
# =========================

median_filter = cv2.medianBlur(noise_img, 3)

# =========================
# Menampilkan hasil
# =========================

plt.figure(figsize=(12,8))

# Citra asli
plt.subplot(2,2,1)
plt.imshow(img_rgb)
plt.title("Citra Asli")
plt.axis('off')

# Citra noise
plt.subplot(2,2,2)
plt.imshow(noise_img)
plt.title("Citra Noise")
plt.axis('off')

# Mean Filter
plt.subplot(2,2,3)
plt.imshow(mean_filter)
plt.title("Mean Filter 3x3")
plt.axis('off')

# Median Filter
plt.subplot(2,2,4)
plt.imshow(median_filter)
plt.title("Median Filter 3x3")
plt.axis('off')

plt.tight_layout()
plt.show()