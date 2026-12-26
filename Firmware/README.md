# AmazingHand ESP32-S3 Sim-to-Real Firmware & Deploy Bridge

Firmware **ESP32-S3-WROOM-1** berbasis **PlatformIO (Arduino/FreeRTOS)** dan jembatan Python **50 Hz** untuk men-deploy policy Reinforcement Learning (**CPG**, **Q-Learning**, **ARS**, **PPO**, **Open-Loop Table**) dari `RL-AmazingHand` ke tangan robot fisik **AmazingHand** (4 jari, 8 servo MG90S + IMU GY-521).

---

## Daftar Isi
1. [Arsitektur Sistem](#1-arsitektur-sistem)
2. [Daftar Bahan & Komponen (BOM)](#2-daftar-bahan--komponen-bom)
3. [Wiring & Konfigurasi Pin](#3-wiring--konfigurasi-pin)
4. [Struktur Proyek](#4-struktur-proyek)
5. [Instalasi & Persiapan Software](#5-instalasi--persiapan-software)
6. [Panduan Penggunaan (Step-by-Step)](#6-panduan-penggunaan-step-by-step)
7. [Referensi Perintah Serial (Menu ASCII)](#7-referensi-perintah-serial-menu-ascii)
8. [Mode Deploy Python & Identifikasi Mekanik](#8-mode-deploy-python--identifikasi-mekanik)
9. [Protokol Serial Biner 50 Hz & Fitur Keamanan](#9-protokol-serial-biner-50-hz--fitur-keamanan)
10. [Troubleshooting](#10-troubleshooting)

---

## 1. Arsitektur Sistem

```text
[ Laptop (Python: scripts/deploy_rl.py — CPG / Q / ARS / PPO @ 50 Hz) ]
    │  USB Serial 500000 baud (81 B TX sensor <-> 41 B RX target sudut, CRC-8)
    ▼
[ ESP32-S3-WROOM-1 (FreeRTOS: IMU+ADC 200 Hz -> Control Loop 50 Hz) ]
    ├── I2C Bus 400 kHz (GPIO 11 SDA / GPIO 12 SCL, dilindungi Mutex)
    │     ├── 1x PCA9685 (0x40)         ──► PWM 50 Hz ke 8 Servo MG90S (LED5,4,3,2,1,0,6,7)
    │     └── 1x GY-521 MPU6050 (0x68)  ──► 6-DOF Complementary Filter (200 Hz) -> gravity, gyro, acc
    ├── GPIO 14 (PCA9685 OE, Active LOW)──► Cutoff hardware saat boot / ESTOP / Watchdog > 100 ms
    └── 8x ADC1 Internal (GPIO 1,2,4..9)──► Pembacaan wiper potensiometer 8 servo (sag-rejection filter)

[ PSU Eksternal 5V >= 6A + Saklar Fisik ] ──► Terminal V+ & GND PCA9685 (Common GND ke ESP32-S3)
```

### Fitur Utama
- **Dual-Mode Serial (`500000` baud tunggal):** boot otomatis masuk menu interaktif **ASCII** untuk diagnostik/kalibrasi, dan otomatis berpindah ke mode **Biner 50 Hz** saat script deploy mengirim `BIN`.
- **Sampling 200 Hz + Filter Anti-Sag:** Task FreeRTOS khusus membaca IMU GY-521 dan 8 kanal ADC1 pada `200 Hz` (`5 ms`) dengan filter *phase-diverse* 5 sampel (menolak lonjakan *voltage sag* 5V saat servo menarik arus) sebelum dikirim ke loop kontrol `50 Hz` (`20 ms`).
- **Kalibrasi 5-Titik Tersimpan di NVS Flash:** setiap unit servo MG90S dikalibrasi kurva `mV ↔ rad` secara individual dan disimpan permanen di NVS ESP32-S3.
- **Lapisan Keamanan Berlapis:** watchdog komunikasi `100 ms`, cutoff hardware lewat pin `OE` PCA9685 (`GPIO 14`), hard clamping batas pulsa per servo, soft-start ramp `1.5 s`, dan *flip guard* di sisi laptop.

---

## 2. Daftar Bahan & Komponen (BOM)

### A. Komponen Elektronik
| No | Komponen | Jumlah | Spesifikasi / Catatan |
| :-: | :--- | :-: | :--- |
| 1 | **ESP32-S3-WROOM-1** (DevKitC-1) | 1 | Menggunakan port **UART** (chip USB-UART `QinHeng 1a86:55d3`, muncul sebagai `/dev/ttyACM0` atau `/dev/ttyUSB0`). |
| 2 | **PCA9685 16-Channel PWM Driver** | 1 | Alamat I2C default `0x40`, logic `VCC = 3.3 V`, daya servo via terminal `V+ = 5 V`. |
| 3 | **GY-521 (MPU6050 / klon `WHO_AM_I = 0x72`)** | 1 | Sensor IMU 6-DOF pada alamat I2C `0x68`. Firmware membaca register I2C langsung sehingga mendukung baik chip asli (`0x68`) maupun klon (`0x72`). |
| 4 | **Servo MG90S** *(modifikasi feedback)* | 8 | Metal gear 180°. Dimodifikasi dengan menyolder 1 kabel tambahan ke kaki tengah (*wiper*) potensiometer internal. Tegangan wiper maks terukur **`~2.98 V`**, sehingga aman dibaca langsung oleh ADC1 ESP32-S3 (tanpa ADS1115). |
| 5 | **Power Supply Eksternal 5V** | 1 | **5 V DC minimal 6 A** (disarankan 6–10 A) khusus menyuplai daya 8 servo lewat terminal `V+` PCA9685. **Jangan** ambil daya servo dari pin 5V USB ESP32-S3. |
| 6 | **Saklar Fisik Pemutus Daya** | 1 | Dipasang seri pada jalur `+5 V` PSU eksternal sebagai *hardware emergency cutoff*. |
| 7 | **Resistor Pull-Up `10 kΩ`** | 1 | Dipasang antara pin `OE` PCA9685 (`GPIO 14`) dan `3.3 V` agar output servo pasti mati (`OE = HIGH`) saat ESP32-S3 boot atau reset. |
| 8 | **Kabel Jumper & Kabel USB-C Data** | Secukupnya | Kabel daya arus besar untuk jalur `5 V / GND` servo, jumper untuk I2C & ADC wiper, serta kabel USB-C data untuk koneksi ke laptop. |
| 9 | *(Opsional)* Resistor `1 kΩ` + Kapasitor `100 nF` | 8 set | Filter RC low-pass tambahan pada jalur sinyal wiper ADC bila kabel panjang / noise tinggi. |

### B. Komponen Mekanik
| No | Komponen | Keterangan |
| :-: | :--- | :--- |
| 1 | **Rangka 3D-Print AmazingHand** | Telapak (*palm*), 4 jari (*index, middle, ring, thumb*), dan 8× *custom servo horn*. |
| 2 | **Linkage & Ball Joint** | 2 batang linkage per jari (total 8 aktuator / 2 DOF per jari). |
| 3 | **Baut, Mur, & Dudukan IMU** | Pemasangan 8 servo pada telapak dan fiksasi rigid modul GY-521 di bagian telapak. |

> **Spesifikasi Fisik Unit Terukur:** berat total tangan rakitan `~343 gram`, tinggi IMU ke permukaan lantai pada pose berdiri `HOME_CTRL` sekitar `12.3 cm`.

---

## 3. Wiring & Konfigurasi Pin

Konfigurasi pin di bawah mengacu langsung pada [include/config_pins.h](include/config_pins.h). Seluruh 8 feedback servo memakai **ADC1 murni** (`GPIO 1, 2, 4, 5, 6, 7, 8, 9`) dan menghindari seluruh pin strapping/flash/PSRAM pada ESP32-S3-WROOM-1.

### A. Bus I2C, Safety Cutoff (`OE`), & Port USB

| Fungsi | Pin ESP32-S3 | Koneksi Tujuan | Keterangan |
| :--- | :---: | :--- | :--- |
| **I2C SDA** | **`GPIO 11`** | `PCA9685 (SDA)` + `GY-521 (SDA)` | Diparalel (`Wire.begin(11, 12, 400000)`) |
| **I2C SCL** | **`GPIO 12`** | `PCA9685 (SCL)` + `GY-521 (SCL)` | Clock `400 kHz` (logic `3.3 V`) |
| **PCA9685 `OE`** | **`GPIO 14`** | `PCA9685 (OE)` | Aktif `LOW`; tambah pull-up `10 kΩ` ke `3.3 V` |
| **Logic `3.3 V`** | **`3V3`** | `PCA9685 (VCC)` + `GY-521 (VCC)` | Suplai logic I2C `3.3 V` |
| **Ground** | **`GND`** | `PCA9685 (GND)` + `GY-521 (GND)` + `GY-521 (AD0)` + **`PSU 5V (GND)`** | **Common Ground wajib terhubung!** |
| **UART0 (Port `UART`)** | `GPIO 43 / 44` | USB-UART onboard (`esp32s3_uart`) | Dipakai untuk upload & serial deploy — **jangan dipakai GPIO lain** |
| **USB OTG (Port `USB`)** | `GPIO 19 / 20` | Native USB onboard (`esp32s3_native_usb`) | **Jangan dipakai GPIO lain** |

### B. Pemetaan 8 Servo MG90S (PCA9685 PWM + Feedback ADC1)

Urutan index `0..7` cocok 1:1 dengan urutan aktuator di `RL-AmazingHand` (`amazing_hand.xml`):

| Index | Nama di Simulasi | Jari | Channel PCA9685 | Pin Feedback Wiper (ESP32-S3) | Kanal ADC1 | `HOME_CTRL` (rad) |
| :-: | :--- | :--- | :-: | :-: | :-: | :-: |
| `0` | `finger1_motor1` | Index — M1 | **`LED5`** | **`GPIO 1`** | `ADC1_CH0` | `+0.70` |
| `1` | `finger1_motor2` | Index — M2 | **`LED4`** | **`GPIO 2`** | `ADC1_CH1` | `0.00` |
| `2` | `finger2_motor1` | Middle — M1 | **`LED3`** | **`GPIO 4`** *(lewati GPIO 3)* | `ADC1_CH3` | `+0.15` |
| `3` | `finger2_motor2` | Middle — M2 | **`LED2`** | **`GPIO 5`** | `ADC1_CH4` | `-0.15` |
| `4` | `finger3_motor1` | Ring — M1 | **`LED1`** | **`GPIO 6`** | `ADC1_CH5` | `0.00` |
| `5` | `finger3_motor2` | Ring — M2 | **`LED0`** | **`GPIO 7`** | `ADC1_CH6` | `-0.70` |
| `6` | `finger4_motor1` | Thumb — M1 | **`LED6`** | **`GPIO 8`** | `ADC1_CH7` | `-0.60` |
| `7` | `finger4_motor2` | Thumb — M2 | **`LED7`** | **`GPIO 9`** | `ADC1_CH8` | `+0.90` |

### C. Distribusi Daya Servo (PENTING!)
1. Sambungkan **`+5 V`** dari PSU Eksternal (`≥ 6 A`, melalui saklar pemutus fisik) ke terminal blok **`V+`** pada PCA9685.
2. Sambungkan **`GND`** PSU Eksternal ke terminal **`GND`** PCA9685 **dan** ke pin **`GND`** ESP32-S3 (*Common Ground*).
3. Pin **`VCC`** (logic) pada PCA9685 tetap dihubungkan ke **`3V3`** ESP32-S3 (bukan ke `5 V`) agar level sinyal I2C tetap aman `3.3 V`.
4. Kabel sinyal wiper potensiometer dari 8 servo dihubungkan langsung ke `GPIO 1, 2, 4, 5, 6, 7, 8, 9` (pastikan sebelumnya sudah dicek tegangan maksimalnya `≤ 3.1 V`; pada MG90S yang digunakan terukur maks `~2.98 V`).

### D. Orientasi Pemasangan IMU GY-521 & Arah Putar Servo
- **Orientasi GY-521:** dipasang di telapak dengan **IC menghadap ke atas (`+Z`)** dan terputar `180°` terhadap sumbu `Z` dibanding frame simulasi. Firmware otomatis menerapkan `IMU_ACC_SIGN = IMU_GYRO_SIGN = {-1, -1, +1}` sehingga:
  - Saat tangan berdiri diam di `HOME_CTRL`: `grav ≈ [+0.34, -0.10, -0.93]`, `accG ≈ [-0.34, +0.10, +0.93]`, `gyro ≈ [0, 0, 0]`.
  - Menundukkan ujung jari ke bawah → `grav.x` semakin positif (`+`).
  - Memutar tangan berlawanan arah jarum jam (CCW dilihat dari atas) → `gyro.z` positif (`+`).
- **Arah Putar Servo:** pada simulasi, sudut `+rad` berputar **CW** (dilihat dari depan horn). Pada MG90S fisik, putar CW berarti pulsa turun dari `1500 µs → 500 µs` (`DEFAULT_CMD_SIGN = -1`), sedangkan tegangan wiper ADC naik (`~1.7 V → ~2.98 V`). Konversi ini sudah ditangani otomatis di `src/calibration.cpp`.

### E. Pin yang DILARANG Dipakai pada ESP32-S3-WROOM-1
- `GPIO 0, 3, 45, 46` — pin strapping boot / JTAG / `VDD_SPI`
- `GPIO 19, 20` — Native USB OTG (`D- / D+`)
- `GPIO 26 – 37` — SPI Flash & Octal PSRAM internal (pada modul N8R8 / N16R8)
- `GPIO 43, 44` — UART0 (`TX0 / RX0`)
- `GPIO 48` — RGB LED onboard

---

## 4. Struktur Proyek

```text
Firmware/
├── platformio.ini                   # Konfigurasi PlatformIO (default: esp32s3_uart @ 500000 baud)
├── include/
│   ├── config_pins.h                # Mapping pin GPIO, PCA9685, IMU sign, HOME_CTRL, konstanta timing
│   ├── calibration.h                # Struktur kalibrasi 5-titik per servo + penyimpanan NVS
│   ├── sensors.h                    # Driver I2C GY-521 (0x68/0x72), filter 6-DOF 200 Hz, filter ADC
│   ├── servo_driver.h               # Driver PCA9685 + soft-move + watchdog 100 ms + OE cutoff
│   └── protocol.h                   # Parser dual-mode ASCII <-> Biner (81 B TX / 41 B RX + CRC-8)
├── src/
│   ├── main.cpp                     # Entry point, task 200 Hz IMU/ADC, loop 50 Hz, menu ASCII
│   ├── calibration.cpp              # Implementasi NVS, konversi rad <-> pulse_us & mV -> rad
│   ├── sensors.cpp                  # Pembacaan burst MPU6050, gyro bias cal, 5-pt anti-sag ADC filter
│   ├── servo_driver.cpp             # Pengendalian PCA9685, hard-clamp, emergency stop
│   └── protocol.cpp                 # Implementasi CRC-8 (poly 0x07) & state machine paket biner
└── scripts/
    ├── protocol_client.py           # Klien serial Python (auto-detect port, CRC-8, binary framing)
    ├── deploy_rl.py                 # Script utama deploy laptop (check/home/cpg/q/ars/ppo/ol/sysid)
    ├── deploy_rl_manual_thumb.py    # Varian deploy dengan jempol (idx 6 & 7) dikunci sudut manual
    ├── mech_id.py                   # Uji identifikasi fisik (step response, deadband/backlash, lift)
    └── test_deploy_protocol.py      # Unit test offline protokol, CRC-8, dan inferensi semua policy
```

> **Catatan Folder Model RL:** Script di `scripts/` secara default mencari bobot model terlatih pada folder sejajar `../RL-AmazingHand/results/` (misalnya `cpg.json`, `q_table.npy`, `ars_gentle_params.npz`, `ppo_v3/*.pkl`). Kamu juga bisa mengarahkan path file model secara manual lewat flag `--params <path_file>`.

---

## 5. Instalasi & Persiapan Software

### A. PlatformIO CLI & Akses Port Serial (Linux / Ubuntu)
```bash
# 1. Install PlatformIO CLI (atau gunakan ekstensi PlatformIO di VS Code)
pip install -U platformio

# 2. Pasang udev rules agar port ESP32-S3 terdeteksi otomatis tanpa error permission
curl -fsSL https://raw.githubusercontent.com/platformio/platformio-core/develop/platformio/assets/system/99-platformio-udev.rules | sudo tee /etc/udev/rules.d/99-platformio-udev.rules
sudo udevadm control --reload-rules && sudo udevadm trigger

# 3. Tambahkan user ke grup dialout (logout & login ulang setelah ini)
sudo usermod -aG dialout $USER
```

### B. Dependensi Python untuk Script Laptop (`scripts/`)
Script deploy hanya membutuhkan **NumPy** dan **PySerial** (tanpa perlu JAX/PyTorch saat inferensi — bahkan model PPO Brax dijalankan murni dengan NumPy):
```bash
pip install numpy pyserial pytest
```

---

## 6. Panduan Penggunaan (Step-by-Step)

### Langkah 1 — Build & Upload Firmware ke ESP32-S3
Colok kabel USB-C ke port **`UART`** pada board ESP32-S3-WROOM-1, lalu jalankan dari dalam folder `Firmware`:
```bash
# Build & upload (default env: esp32s3_uart)
pio run -e esp32s3_uart -t upload

# Buka Serial Monitor (500000 baud)
pio device monitor -e esp32s3_uart
```
*(Bila mencolok ke port **USB / OTG**, ganti `-e esp32s3_uart` menjadi `-e esp32s3_native_usb`.)*

Saat boot, letakkan tangan **diam** selama `~1 detik` agar kalibrasi bias gyro awal berjalan bersih. Kamu akan melihat:
```text
PCA9685 (0x40): OK | GY-521 (0x68 ID=0x72): OK | NVS Cal: READY
[BOOT] Zeroing gyro bias (0.8s, keep still)...
```

### Langkah 2 — Perakitan Horn Servo di Posisi `90°` (Hanya Saat Assembly)
Sebelum membaut *custom servo horn*, nyalakan PSU 5V lalu ketik di Serial Monitor:
```text
center
```
Semua 8 servo bergerak halus ke `0.0 rad` (`90°` / `1500 µs`). Pasang kedelapan horn sesuai orientasi `90°` mekanik, lalu bila ada sedikit offset gigi gear bisa dihaluskan dengan `trim <ch> <offset_us>`.

### Langkah 3 — Kalibrasi 5-Titik Servo (`autocal`) & Verifikasi Sensor
Pegang tangan di udara agar ke-8 jari bebas bergerak penuh `0°–180°`, lalu ketik di Serial Monitor:
```text
autocal
```
ESP32 akan menyapu tiap servo (`0..7`) pada 5 titik (`-90°, -45°, 0°, +45°, +90°`), membaca `mV` ADC, lalu menyimpan tabel kalibrasi secara permanen ke **NVS Flash**. Setelah selesai:
```text
calshow        # Cek tabel kalibrasi semua channel (kolom cal = Y)
home           # Posisikan tangan ke pose berdiri HOME_CTRL
gyrocal        # Nolkan ulang bias gyro saat tangan diam berdiri
diag           # Pastikan PCA9685=OK, GY521=OK, grav.z negatif (~ -0.93), gyro ~ 0
```
> **PENTING:** Ketik `off` bila ingin mematikan servo, lalu **tutup Serial Monitor (`Ctrl+C`)** sebelum menjalankan script Python di laptop agar port serial `/dev/ttyACM0` tidak bentrok.

### Langkah 4 — Verifikasi Komunikasi 50 Hz (Tanpa Menggerakkan Servo)
```bash
python3 scripts/deploy_rl.py --mode check --duration 5
```
Pastikan tercetak `PCA=True IMU=True CAL=True`, `crc_err=0`, dan `wdt=False`.

### Langkah 5 — Uji Pose Berdiri & Jalan Bertahap
```bash
# 1. Uji ramp halus ke pose berdiri HOME_CTRL
python3 scripts/deploy_rl.py --mode home --duration 10

# 2. Uji CPG open-loop (mulai dari amplitudo 50% dulu agar aman)
python3 scripts/deploy_rl.py --mode cpg --amp-scale 0.5 --duration 10

# 3. Uji policy tertutup (ARS / PPO)
python3 scripts/deploy_rl.py --mode ppo --params v3_as045 --duration 20
```
Tekan **`Ctrl+C`** kapan saja untuk *emergency stop* langsung (ESP32 mematikan `OE` PCA9685 dan kembali ke mode ASCII).

---

## 7. Referensi Perintah Serial (Menu ASCII)

Semua perintah berikut diketik di Serial Monitor (`500000` baud) saat ESP32 berada di mode ASCII:

| Perintah | Fungsi |
| :--- | :--- |
| `help` atau `?` | Menampilkan daftar menu perintah. |
| `diag` | Scan bus I2C (`PCA9685`, `GY-521`) dan cetak 1 snapshot IMU + 8 kanal ADC (`mV` & `rad`). |
| `diag on` / `diag off` | Mengaktifkan / mematikan streaming diagnostik live `5 Hz`. |
| `gyrocal` | Kalibrasi ulang bias gyro & reset orientasi filter 6-DOF (tahan tangan diam ~1 detik). |
| `center` atau `90` | Menggerakkan halus semua 8 servo ke `0.0 rad` (`90°`) untuk pemasangan horn. |
| `home` | Menggerakkan halus semua 8 servo ke pose berdiri `HOME_CTRL`. |
| `autocal [ch]` | Kalibrasi sweep 5 titik (`0°–180°`) untuk semua servo (atau 1 channel `0..7`) dan simpan ke NVS. |
| `calshow` | Menampilkan tabel kalibrasi NVS aktif (zero pulse, batas pulsa, 5 titik `mV`, slope `rad/V`). |
| `calreset` | Mengembalikan tabel kalibrasi NVS ke nilai default belum terkalibrasi. |
| `trim <ch> <offset_us>` | Menggeser titik tengah servo (`1500 + offset_us`, rentang `-300..+300 µs`) dan simpan ke NVS. |
| `limit <ch> <min> <max>` | Membatasi rentang pulsa aman servo (`500..2500 µs`, syarat `min + 200 <= max`) dan simpan ke NVS. |
| `move <ch> <rad>` | Menggerakkan 1 servo ke sudut target (radian, ter-clamp) untuk uji lokal. |
| `off` / `stop` / `estop` | Mematikan output PWM seluruh servo (`OE = HIGH`). |
| `bin` | Masuk secara manual ke mode biner `50 Hz` (otomatis dilakukan oleh `deploy_rl.py`). |

---

## 8. Mode Deploy Python & Identifikasi Mekanik

### A. Script Utama: `scripts/deploy_rl.py`
| Mode (`--mode`) | Deskripsi | Contoh Perintah |
| :--- | :--- | :--- |
| `check` | Baca telemetri 50 Hz saja (PWM mati / aman). | `python3 scripts/deploy_rl.py --mode check --duration 5` |
| `home` | Ramp halus & tahan pose berdiri `HOME_CTRL`. | `python3 scripts/deploy_rl.py --mode home --duration 15` |
| `cpg` | Gait open-loop dari `cpg.json` (mendukung `--amp-scale` & `--cpg-rank`). | `python3 scripts/deploy_rl.py --mode cpg --amp-scale 0.8` |
| `q` | Tabular Q-learning CPG steering (`q_learning.json` + `q_table.npy`). | `python3 scripts/deploy_rl.py --mode q --duration 20` |
| `ars` | Policy linear ARS (`gentle`, `c2`, `c1`, `b1`, `a2`, `a1`, `clock`, `noclock`, atau path `.npz`). | `python3 scripts/deploy_rl.py --mode ars --params c2` |
| `ppo` | Policy MLP PPO Brax pure-NumPy (`v3`/`v3_as045`, `v3_as050`, `v3_best`, `v3_as065`, `v3_as075`, `v3_s2`, `v3_s0`, `d1`, `ppo`, atau path `.pkl`). | `python3 scripts/deploy_rl.py --mode ppo --params v3_as045` |
| `ol` | Tabel aksi open-loop periodik (`*_ol_table.npy`). | `python3 scripts/deploy_rl.py --mode ol --params <nama_tabel>` |
| `sysid` | Eksitasi sinyal chirp `0.5–4.0 Hz` pada 1 servo (`--sysid-ch 0..7`). | `python3 scripts/deploy_rl.py --mode sysid --sysid-ch 0` |

**Opsi CLI Penting:**
- `--port /dev/ttyACM0` : Tentukan port serial manual (default: auto-detect `1a86:55d3` / `ttyACM*`).
- `--duration 20` : Durasi jalan dalam detik (`0` = tanpa batas hingga `Ctrl+C`).
- `--ramp-s 1.5` : Durasi soft-start ramp ke pose awal (detik).
- `--action-scale 0.5` : Override skala aksi (default: otomatis dibaca dari file `.json` pendamping model).
- `--min-upright 0.45` / `--no-flip-guard` : Ambang batas *flip guard* (`-grav.z`) atau nonaktifkan saat pengujian di udara (*bench test*).
- `--log logs/run.csv` : Rekam seluruh telemetri 50 Hz (IMU, `jpos`, `jvel`, `action`, `cmd`) ke file CSV.

### B. Script Override Jempol Manual: `scripts/deploy_rl_manual_thumb.py`
Sama seperti `deploy_rl.py`, namun **servo jempol (`index 6` & `index 7`) dikunci pada sudut manual** (tidak digerakkan oleh model/CPG), sedangkan jari index–ring (`index 0..5`) tetap mengikuti policy:
- Default: **`--thumb6-deg 65`** (`-0.436 rad`) dan **`--thumb7-deg 115`** (`+0.436 rad`) dengan konvensi `90° = 0.0 rad`.
```bash
# Jalankan dengan sudut default jempol (65 deg / 115 deg)
python3 scripts/deploy_rl_manual_thumb.py --mode ppo --params v3_as045

# Ubah sudut jempol langsung lewat CLI tanpa edit kode
python3 scripts/deploy_rl_manual_thumb.py --mode home --thumb6-deg 60 --thumb7-deg 120
```

### C. Identifikasi Mekanik Fisik: `scripts/mech_id.py`
Untuk mengukur parameter fisik aktual tangan (delay, kecepatan slew, backlash/deadband, dan kemampuan angkat jari) sebagai data *domain randomization* simulasi:
```bash
# 1. Uji Step Response (tangan di udara): ukur delay (ms), max_vel (rad/s), ss_err
python3 scripts/mech_id.py --test step --finger 0

# 2. Uji Deadband / Backlash (tangan di udara): scan 1 deg tiap 0.55s
python3 scripts/mech_id.py --test deadband --finger 0

# 3. Uji Lift & Berat Berdiri (tangan di meja datar): ukur clearance ujung jari
python3 scripts/mech_id.py --test lift
```
*(Ganti `--finger 0` dengan `0`=index, `1`=middle, `2`=ring, `3`=thumb.)*

### D. Unit Test Offline (Tanpa Hardware)
```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -v scripts/test_deploy_protocol.py
```

---

## 9. Protokol Serial Biner 50 Hz & Fitur Keamanan

Komunikasi berjalan pada **`500000` baud**, *little-endian*, dengan checksum **CRC-8 (`poly = 0x07`, `init = 0x00`)** atas seluruh byte payload (`[2 .. end-2]`):

- **TX (`ESP32-S3 → Laptop`, `81` byte / `20 ms`):**
  `Header (0xAA 0x55)` | `msg_type (u8)` | `status_flags (u8)` | `seq (u32)` | `t_us (u32)` | `gravity[3] (f32)` | `gyro_rads[3] (f32)` | `acc_g[3] (f32)` | `jpos_rad[8] (f32)` | `crc8 (u8)`
- **RX (`Laptop → ESP32-S3`, `41` byte / `20 ms`):**
  `Header (0x55 0xAA)` | `cmd_mode (u8)` | `flags (u8)` | `seq (u32)` | `target_rad[8] (f32)` | `crc8 (u8)`
  (`cmd_mode`: `0 = ESTOP`, `1 = HOLD_HOME`, `2 = TRACK_RAD`, `4 = EXIT_ASCII`)

### Lapisan Keamanan Aktif
1. **Watchdog `100 ms`:** bila ESP32 tidak menerima frame valid `> 100 ms` saat mode tracking aktif, pin `GPIO 14` (`OE`) langsung ditarik `HIGH` (semua servo mati).
2. **Hard Clamp di ESP32:** setiap `target_rad` di-clamp di `[-π/2, +π/2]` dan dikonversi sesuai batas aman `[pulseMinUs, pulseMaxUs]` di NVS.
3. **Flip Guard di Laptop:** jika tangan miring melebihi batas (`-grav.z < 0.45`), script langsung menghentikan loop dan mengirim `CMD_ESTOP`.
4. **Reset-Safe Handshake:** `protocol_client.py` menunggu `2.5 s` setelah membuka `/dev/ttyACM0` agar proses boot & auto-gyrocal ESP32 selesai sempurna sebelum switch ke mode biner.

---

## 10. Troubleshooting

| Gejala / Error | Penyebab | Solusi |
| :--- | :--- | :--- |
| `Could not open /dev/ttyS0` saat upload | `udev rules` belum terpasang atau kabel bukan kabel data / port belum terdeteksi. | Pasang `99-platformio-udev.rules`, tambahkan user ke `dialout`, cabut-colok USB, atau cek `ls /dev/ttyACM* /dev/ttyUSB*`. |
| `ESP32-S3 did not respond to BIN switch` | Port serial masih dipakai oleh PlatformIO Serial Monitor. | Tutup dulu Serial Monitor (`Ctrl+C`) sebelum menjalankan `deploy_rl.py`. |
| `Servo NVS calibration flag is OFF` | Belum pernah menjalankan kalibrasi servo. | Buka Serial Monitor, jalankan `autocal` sampai tersimpan ke NVS (atau pakai `--allow-uncalibrated` khusus uji darurat). |
| `PCA9685=MISSING` atau `GY521=MISSING` | Kabel I2C terbalik/longgar atau `VCC 3.3V` / `GND` belum tersambung. | Cek `GPIO 11` (SDA), `GPIO 12` (SCL), suplai `3.3 V`, dan pastikan `AD0` GY-521 ke `GND`. |
| `Flip guard tripped` saat baru mulai | Tangan terbalik, diuji di udara dalam posisi miring, atau GY-521 tergeser saat boot. | Letakkan tangan tegak dan ulangi `gyrocal`, atau tambahkan `--no-flip-guard` jika sedang uji di udara. |
| Servo bergetar / ESP32 mendadak restart | Daya servo kurang atau tidak ada Common Ground. | Pastikan PSU eksternal `5 V ≥ 6 A` masuk ke terminal `V+` PCA9685 dan `GND` PSU tersambung ke `GND` ESP32-S3. |
