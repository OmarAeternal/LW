import cv2
from ultralytics import YOLO

# =========================
# CONFIG
# =========================
MODEL_PATH = "best.pt"   # ganti dengan model hasil training kamu. ini g pake parameter, jadi tulis sesuai namanya
CAMERA_INDEX = 0         # 0 untuk webcam default
CONF_THRESHOLD = 0.25

# =========================
# LOAD MODEL
# =========================
model = YOLO(MODEL_PATH)

# =========================
# OPEN CAMERA
# =========================
cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print("Kamera tidak bisa dibuka.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame tidak terbaca.")
        break

    # Inference
    results = model.predict(frame, conf=CONF_THRESHOLD, verbose=False)

    # Ambil hasil deteksi
    annotated_frame = results[0].plot()

    # Tampilkan frame
    cv2.imshow("YOLOv8 Realtime Detection", annotated_frame)

    # Tekan q untuk keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================
# CLEAN UP
# =========================
cap.release()
cv2.destroyAllWindows()