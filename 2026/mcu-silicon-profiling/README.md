# Physical Silicon Profiling of Compact Recurrent Models, Transcendental Math, and Classical DSP on 8-Bit AVR and 32-Bit Cortex-M33

Clean-room C99 reference kernels and standalone verification scripts accompanying:

> **H. Jeelani**, *"Parameter-Matched Is Not Compute-Matched: Physical Silicon Profiling of Compact Recurrent Models, Transcendental Math, and Classical DSP on 8-Bit AVR and 32-Bit Cortex-M33 Microcontrollers,"* submitted to *IEEE Embedded Systems Letters (ESL)*, 2026.

## Repository Contents

| File / Folder | Description |
| :--- | :--- |
| `reproduce_mcu_hygiene.py` | Standalone host-reproducible verification harness for **Finding 5** (`-Wdouble-promotion` blind spot, Cortex-M33 `.o` symbol hygiene via `arm-none-eabi-nm -u`, and 91-window single-pulse `NaN` / `+1e30` latch-up & recovery). |
| `mcu_hygiene_verification_log.json` | Verified output log from `reproduce_mcu_hygiene.py` (including `arm-none-eabi-gcc 14.2.1` Cortex-M33 `.o` symbol counts and single-pulse IIR+NLMS recovery MSE). |
| `c99_baselines/iir_nlms_hygiene.c` | Standalone ANSI C99 implementations of `bad_fp64_step`, `bad_lit_step`, strict-aliasing-safe `memcpy` `clean_f32`, and `iir_nlms_step` (**Finding 5**). |
| `c99_baselines/gru_ekf_trig_luts.c` | Clean-room ANSI C99 reference implementations of the standard GRU, trigonometric 2D-rotation recurrent cell (with 1,025-entry sine and 513-entry `tanh` LUTs), and 6-state Error-State EKF (`n=6, m=3`) (**Findings 1 & 4**). |
| `c99_baselines/rsqrt_microbench.c` | Clean-room C99 microbenchmark comparing 2-iteration Newton--Raphson `fast_rsqrtf` (`0x5f375a86u`) against native hardware `sqrtf` / `1.0f/sqrtf` (`VSQRT.F32`/`VDIV.F32`) (**Finding 2**). |
| `c99_baselines/fft4096_hilbert.c` | Clean-room portable radix-2 4,096-point float32 FFT + Hilbert envelope + 40-band spectral front-end (**Finding 4**). |

## Hardware Targets & Toolchains (Findings 1--4)

- **8-Bit FPU-Less MCU:** Microchip `ATmega328P` @ 16 MHz (2 KB SRAM, 32 KB Flash), compiled with `avr-gcc 7.3.0` (Arduino AVR core `1.8.8`), timed via `micros()` excluding serial I/O (`N = 800` steps).
- **32-Bit Hardware-FPU MCU:** Waveshare `RP2350-Zero` (ARM Cortex-M33 @ 150 MHz, 520 KB SRAM, 16 KB 2-way set-associative XIP cache with 8 KB/way stride `0x2000`, 8 B line, 1,024 sets/way; 4 MB QSPI NOR Flash at Pico SDK default QMI `clkdiv=2` [75 MHz SCK]; single-precision `FPv5-SP-D16`), compiled with `arm-none-eabi-gcc 14.2.1` (`PICO_HARD_FLOAT_ABI=1`, `-mcpu=cortex-m33 -mthumb -mfpu=fpv5-sp-d16 -mfloat-abi=hard -O3 -fno-math-errno -std=c99`, `0 malloc`), timed via `DWT_CYCCNT` (and `time_us_64()` for cold-XIP captures) across `N = 500`, `800`, and `10,000` steps.

## Quick Reproduction

### 1. Finding 5 (Host-Reproducible Compiler & Numerical Hygiene)

```bash
python3 reproduce_mcu_hygiene.py --out-json mcu_hygiene_verification_log.json
```

If `arm-none-eabi-gcc`, `arm-none-eabi-nm`, and `arm-none-eabi-size` are installed in `PATH` (or passed via `--arm-bin` / `ARM_TOOLCHAIN_BIN`), the script also cross-compiles the Cortex-M33 `.o` files and audits undefined `__aeabi_d*` symbols automatically.

### 2. Compile & Smoke-Test All Clean-Room C99 Baseline Kernels (Host)

```bash
gcc -O3 -std=c99 -Wall -Wextra -Werror c99_baselines/gru_ekf_trig_luts.c -lm -o /tmp/test_gru_ekf && /tmp/test_gru_ekf
gcc -O3 -std=c99 -Wall -Wextra -Werror c99_baselines/rsqrt_microbench.c -lm -o /tmp/test_rsqrt && /tmp/test_rsqrt
gcc -O3 -std=c99 -Wall -Wextra -Werror c99_baselines/fft4096_hilbert.c -lm -o /tmp/test_fft && /tmp/test_fft
gcc -O3 -std=c99 -Wall -Wextra -Werror -c c99_baselines/iir_nlms_hygiene.c -o /tmp/iir_nlms_hygiene.o
```

## License

MIT License (clean-room educational and benchmarking reference code; contains no proprietary model weights or commercial firmware).
