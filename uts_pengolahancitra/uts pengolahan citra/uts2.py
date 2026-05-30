import cv2
import matplotlib.pyplot as plt

# Membaca gambar
img = cv2.imread('foto.jpg')

# RGB
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Biner
_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# Menampilkan ukuran array
print("Ukuran Array RGB       :", rgb.shape)
print("Ukuran Array Grayscale :", gray.shape)
print("Ukuran Array Biner     :", binary.shape)

# Menghitung kebutuhan memori
rgb_memory = rgb.size
gray_memory = gray.size
binary_memory = binary.size / 8

print("\nKebutuhan Memori")
print("RGB       :", rgb_memory, "byte")
print("Grayscale :", gray_memory, "byte")
print("Biner     :", binary_memory, "byte")

# Menampilkan gambar
plt.figure(figsize=(12,5))

plt.subplot(1,3,1)
plt.imshow(rgb)
plt.title("RGB")
plt.axis('off')

plt.subplot(1,3,2)
plt.imshow(gray, cmap='gray')
plt.title("Grayscale")
plt.axis('off')

plt.subplot(1,3,3)
plt.imshow(binary, cmap='gray')
plt.title("Biner")
plt.axis('off')

plt.tight_layout()
plt.show()