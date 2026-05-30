import cv2
import matplotlib.pyplot as plt

# Membaca gambar
kampus = cv2.imread("absensi.jpg")
kesehatan = cv2.imread("rontgen.jpg")
keamanan = cv2.imread("cctv.jpg")

# Cek gambar
if kampus is None:
    print("absensi.jpg tidak ditemukan")

if kesehatan is None:
    print("rontgen.jpg tidak ditemukan")

if keamanan is None:
    print("cctv.jpg tidak ditemukan")

# Jika semua ada, lanjut proses
if kampus is not None and kesehatan is not None and keamanan is not None:

    kampus = cv2.cvtColor(kampus, cv2.COLOR_BGR2RGB)
    kesehatan = cv2.cvtColor(kesehatan, cv2.COLOR_BGR2RGB)
    keamanan = cv2.cvtColor(keamanan, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(10,4))

    plt.subplot(1,3,1)
    plt.imshow(kampus)
    plt.title("Absensi Digital")

    plt.subplot(1,3,2)
    plt.imshow(kesehatan)
    plt.title("Rontgen")

    plt.subplot(1,3,3)
    plt.imshow(keamanan)
    plt.title("CCTV")

    plt.show()