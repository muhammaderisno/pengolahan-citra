import cv2
import matplotlib.pyplot as plt

# Membaca gambar grayscale
img = cv2.imread('foto.jpg', 0)

# Fungsi kuantisasi
def quantize(image, levels):
    step = 256 // levels
    result = (image // step) * step
    return result

# Kuantisasi
q2 = quantize(img, 2)
q4 = quantize(img, 4)
q8 = quantize(img, 8)
q16 = quantize(img, 16)

# Menghitung estimasi ukuran data
size_2 = q2.size * 1 / 8
size_4 = q4.size * 2 / 8
size_8 = q8.size * 3 / 8
size_16 = q16.size * 4 / 8

# Menampilkan hasil ukuran data
print("Estimasi Ukuran Data")
print("2 Level  :", size_2, "byte")
print("4 Level  :", size_4, "byte")
print("8 Level  :", size_8, "byte")
print("16 Level :", size_16, "byte")

# Menampilkan hasil gambar
plt.figure(figsize=(12,8))

plt.subplot(2,2,1)
plt.imshow(q2, cmap='gray')
plt.title("2 Level")
plt.axis('off')

plt.subplot(2,2,2)
plt.imshow(q4, cmap='gray')
plt.title("4 Level")
plt.axis('off')

plt.subplot(2,2,3)
plt.imshow(q8, cmap='gray')
plt.title("8 Level")
plt.axis('off')

plt.subplot(2,2,4)
plt.imshow(q16, cmap='gray')
plt.title("16 Level")
plt.axis('off')

plt.tight_layout()
plt.show()