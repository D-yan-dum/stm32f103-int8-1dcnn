# STM32F103C8T6 Pure-C INT8 1D-CNN Inference Engine

Zero-dependency INT8 quantized 1D-CNN inference engine implemented in pure C99 for **STM32F103C8T6** (ARM Cortex-M3 @ 72 MHz, no FPU, 64 KB Flash / 20 KB SRAM), featuring Ping-Pong activation buffer reuse, DWT cycle-accurate latency profiling, and 0.96" I2C OLED real-time output.

## Key Highlights

- **Zero external AI runtime**: No X-CUBE-AI or TFLite Micro required (X-CUBE-AI 10.2.1 does not support Cortex-M3).
- **Bit-exact verification**: On-device INT8 logits match the Python reference (`[0, 4, 23, 16]`, `Class = 2`).
- **Low memory footprint**: Ping-Pong static activation buffers (`2 × 1024 B = 2 KB` activation RAM).
- **4.27× compiler optimization speedup**: Verified from `-O0` to `-O3` on Keil MDK-ARM V5.

## Hardware & Environment

| Item | Specification |
| --- | --- |
| MCU | STM32F103C8T6 (Cortex-M3, 72 MHz, no FPU) |
| Memory | 64 KB Flash, 20 KB SRAM |
| Display | 0.96" SSD1306 I2C OLED (`PB6` SCL, `PB7` SDA, software I2C) |
| Debugger | ST-LINK V2 (SWD) |
| Toolchain | STM32CubeMX + Keil MDK-ARM V5 (C99, MicroLIB) |
| Host Script | Python 3.12 (standard library only) |

## Resource Footprint

| Metric | Used | Total | Ratio |
| --- | --- | --- | --- |
| **Flash** (`Code + RO + RW`) | `15,360 B` (`15.00 KB`) | `64 KB` | `23.4%` |
| **SRAM** (`RW + ZI`) | `3,240 B` (`3.16 KB`) | `20 KB` | `15.8%` |
| **Model Weights** (`model_weights.h`) | `5.09 KB` | — | — |
| **Activation Buffer** (Ping-Pong) | `2 KB` | — | — |

## Inference Latency Benchmark (Keil Optimization Sweep)

Measured on-chip using `DWT->CYCCNT` at 72 MHz HCLK (`us = cycles / 72`). All levels verified `CLASS=2 [OK]`, `OUT:0,4,23,16`.

| Optimization Level | Latency (ms) | Throughput (FPS) | Speedup vs `-O0` |
| --- | --- | --- | --- |
| `-O0` | `71.99` | `13.9` | `1.00×` |
| `-O1` | `31.55` | `31.7` | `2.28×` |
| `-O2` | `18.02` | `55.5` | `4.00×` |
| `-O3` (Optimize for Time) | `16.86` | `59.3` | `4.27×` |

## Stability Stress Test

- **Duration**: ~10 minutes continuous inference (`HAL_Delay(200)`)
- **Total Frames**: `1,554`
- **Error Frames (`E`)**: `0`
- **Observed Latency**: `17.02 ms` (`-O3`)
- **Result**: `PASS` (no HardFault, no reset, OLED stable, outputs remained `C:2 [OK]`, `OUT:0,4,23,16`)

## Demo Photos

| INT8 1D-CNN Stress Test (`1,554` frames, `E:0`) | MPU-6500 Shared-I2C Bring-Up (`ID:0X70 [OK]`) |
| :---: | :---: |
| ![INT8 1D-CNN Stress Test](docs/oled_stress_test.jpg) | ![MPU-6500 Bring-Up](docs/oled_mpu6500.jpg) |

## Project Structure

```text
.
├── Core
│   ├── Inc
│   │   ├── export_model.py           # Benchmark random INT8 weights & reference frame
│   │   ├── train_gesture_weights.py  # Pure-Python synthetic motion weights generator
│   │   ├── train_real_csv.py         # Real-CSV trainer & INT8 exporter (92.7% held-out)
│   │   ├── model_weights.h           # Exported INT8 weights/biases + test_imu_frame[192]
│   │   ├── tiny_cnn.h        # Inference engine public API
│   │   ├── oled.h            # Software-I2C 0.96" OLED driver header
│   │   └── ...
│   └── Src
│       ├── tiny-cnn.c        # Pure-C INT8 1D-CNN inference engine (Ping-Pong RAM)
│       ├── oled.c            # Software-I2C OLED driver implementation
│       ├── main.c            # DWT timing, OLED display, stress-test loop
│       └── ...
├── data                      # Real recorded MPU-6500 CSV datasets (USART1)
├── docs                      # Demo OLED photos
├── MDK-ARM                   # Keil 5 project files
├── test.ioc                  # STM32CubeMX configuration
└── README.md
```

## Build & Run

1. *(Optional)* Regenerate weights and PC reference output:
   ```bash
   cd Core/Inc
   python export_model.py
   ```
   Expected PC reference: `Logits = [0, 4, 23, 16]`, `Class = 2`.
2. Open the `.uvprojx` project under `MDK-ARM/` in Keil MDK-ARM V5.
3. Build (`F7`) and Flash (`F8`) via ST-LINK V2 (`Connect: Normal`, `Reset and Run` enabled).
4. Observe OLED output (`C:2 [OK]`, `OUT:0,4,23,16`, latency in ms, and error counter `E:0`).

## Real-Data Training & On-Device Verification (`USART1` + `MPU-6500`)

Recorded 4 real motion classes directly from `STM32F103C8T6` → `HW-597` (`USB-SERIAL CH340`, `COM8`, `115200 8N1`) into `data/`:

- `data/0_still.csv` (`190` samples), `data/1_shake_x.csv` (`227` samples), `data/2_shake_y.csv` (`227` samples), `data/3_shake_z.csv` (`228` samples)
- Sliced into `156` sliding windows (`[64, 3]`, `stride = 4`), chronological split `75% train / 25% test`
- Trained `FC(32→4)` with softmax cross-entropy + L2 regularization in pure Python (`Core/Inc/train_real_csv.py`), quantized to exact INT8/INT32 (`shift = 6`)
- **Held-out REAL test accuracy (bit-exact INT8)**: **`38 / 41` (`92.7%`)**
  - `STILL`: `8/8` (`100%`), `SHAKE_X`: `11/11` (`100%`), `SHAKE_Y`: `8/11` (`73%`), `SHAKE_Z`: `11/11` (`100%`)

## Next Steps

- [x] Wire `MPU-6500` IMU over shared I2C (`PB6`/`PB7`) and verify `WHO_AM_I = 0x70` + live 3-axis accelerometer/gyroscope reads.
- [x] Connect live sliding-window `MPU-6500` data to `tiny_cnn_infer()` and display real-time classes (`STILL`, `SHAKE X`, `SHAKE Y`, `SHAKE Z`) on OLED.
- [x] Record real motion sequences over `USART1` (`HW-597`), train & quantize INT8 weights (`92.7%` held-out accuracy), and deploy back to STM32.
- [ ] Upgrade to **6-axis IMU (`AX/AY/AZ + GX/GY/GZ`)** + **motion-trigger gating** for discrete gestures (e.g., swipe, circle, tap) trained end-to-end with PyTorch INT8 quantization.
