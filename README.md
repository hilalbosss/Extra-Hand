# Extra-Hand

Repositori ini berisi **firmware ESP32-S3**, **teleoperasi kamera (OpenCV + MediaPipe)**, dan **model simulasi MuJoCo** untuk tangan robot **AmazingHand** (4 jari, 8× servo MG90S dengan feedback potensiometer, dan IMU GY-521).

## Struktur Folder

```text
Extra-Hand/
├── Firmware/        # Firmware ESP32-S3 (PlatformIO) + jembatan serial 50 Hz & script deploy/identifikasi
├── HandTracking/    # Teleoperasi tangan real-time lewat webcam (OpenCV + MediaPipe Tasks API)
└── Simulation/      # Model MuJoCo (world.xml, amazing_hand.xml), mesh/STL, & script uji simulasi
```

## Ringkasan Cepat

### 1. Firmware (`Firmware/`)
- Target MCU: **ESP32-S3-WROOM-1** (`PlatformIO`, default env `esp32s3_uart` @ `500000` baud)
- Driver: **PCA9685** (`0x40`), **GY-521 / MPU6050 (`0x68`, ID `0x72`)**, **8× ADC1** feedback wiper servo
- Dokumentasi lengkap BOM, wiring, kalibrasi, dan protokol biner 50 Hz ada di [Firmware/README.md](Firmware/README.md).

```bash
cd Firmware
pio run -e esp32s3_uart -t upload
pio device monitor -e esp32s3_uart
```

### 2. HandTracking (`HandTracking/`)
Menggerakkan tangan robot secara real-time mengikuti webcam menggunakan **OpenCV**, **MediaPipe `HandLandmarker`** (`hand_landmarker.task`), dan bridge serial 50 Hz dari `Firmware/scripts/protocol_client.py`.

```bash
# Preview kamera saja (tanpa ESP32-S3)
python HandTracking/main.py --dry-run

# Live teleop ke ESP32-S3 (50 Hz)
python HandTracking/main.py
```

Tombol di jendela kamera: `ESC` / `q` = berhenti & matikan servo, `Space` = pause/resume, `r` = reset tangan terbuka.

### 3. Simulation (`Simulation/`)
Berisi file model MuJoCo (`world.xml`, `amazing_hand.xml`), asset mesh (`assets/`), file 3D-print STL (`meshes/`), dan script utilitas (`scripts/`).

```bash
python Simulation/scripts/cek_model.py
```
