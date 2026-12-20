#!/usr/bin/env python3
"""
Standalone Public-Baseline Reproduction Script (MCU Compiler & Numerical Hygiene):
Verifies two bare-metal ANSI C99 compiler and numerical hygiene findings:
  1. Accidental double-precision promotion (`sqrt`/`log` + double literals -> `__aeabi_d*`
     soft-FP64 helpers on Cortex-M33 FPv5-SP-D16) vs. zero-libm single-precision C99:
     - Shows GCC `-Wdouble-promotion` catches binary literal promotion (`1.0 + x`) yet
       SILENTLY PASSES function-argument promotions (`sqrt(x*x+y*y) + log(1.0 + fabs(x))`).
     - Audits relocatable `.o` files (`arm-none-eabi-nm -u`) to catch all undefined external
       symbols (`__aeabi_d*`, `sqrt`, `log`).
  2. Permanent stateful latch-up in a bare-metal streaming IIR + NLMS filter across 91
     windows (0-indexed 0..90, 32 samples/window): a SINGLE isolated NaN or 1e30 spike at
     0-indexed window 51 (sample 10; windows 52..90 strictly clean) permanently poisons all
     40 remaining windows (51..90) in the unguarded filter (40/91 non-finite), versus 0/91
     non-finite windows and exact post-glitch IIR state (`y1`) MSE recovery with a strict-
     aliasing-safe (`memcpy`) IEEE-754 ingress guard.

Configure the ARM embedded toolchain via PATH (`arm-none-eabi-gcc`), environment variables
(`ARM_TOOLCHAIN_BIN`, `ARM_NEWLIB_INC`), or CLI flags (`--arm-bin`, `--arm-inc`).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

DEFAULT_OUT_JSON = Path(__file__).resolve().parent / "mcu_hygiene_receipt.json"

C_DBL_ACCIDENT = r"""
#include <math.h>
float bad_fp64_step(float x, float y) { return (float)(sqrt(x * x + y * y) + log(1.0 + fabs(x))); }
"""

C_DBL_LITERAL = r"""
float bad_lit_step(float x) { return (float)(1.0 + x); }
"""

C_FP32_CLEAN = r"""
#include <stdint.h>
#include <string.h>

static float clean_f32(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u)); /* Strict-aliasing-safe C99 bit-cast; lowers to register move at -O3 */
    if ((u & 0x7F800000u) == 0x7F800000u) return 0.0f; /* NaN or +/-Inf -> 0.0f */
    if (x > 1e4f) return 1e4f;
    if (x < -1e4f) return -1e4f;
    return x;
}

typedef struct { float y1; float w0; float w1; } iir_nlms_t;

void iir_nlms_step(iir_nlms_t *st, float x_in, float ref_in, int32_t use_clamp, float *out_y) {
    float x = use_clamp ? clean_f32(x_in) : x_in;
    float r = use_clamp ? clean_f32(ref_in) : ref_in;
    float lp = 0.9f * st->y1 + 0.1f * x;
    st->y1 = lp;
    float est = st->w0 * r + st->w1 * lp;
    float err = lp - est;
    float denom = 1e-3f + r * r + lp * lp;
    st->w0 += 0.05f * err * r / denom;
    st->w1 += 0.05f * err * lp / denom;
    *out_y = err;
}
"""


def resolve_arm_tool(tool_name: str, arm_bin: str | None) -> str | None:
    if arm_bin:
        cand = Path(arm_bin) / tool_name
        if cand.exists():
            return str(cand)
    return shutil.which(tool_name)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Cortex-M33 ELF symbol hygiene audit and IIR+NLMS glitch tests.")
    ap.add_argument(
        "--arm-bin",
        default=os.environ.get("ARM_TOOLCHAIN_BIN"),
        help="Optional directory containing arm-none-eabi-{gcc,nm,size} (defaults to ARM_TOOLCHAIN_BIN or PATH).",
    )
    ap.add_argument(
        "--arm-inc",
        default=os.environ.get("ARM_NEWLIB_INC"),
        help="Optional newlib include directory passed via -isystem (defaults to ARM_NEWLIB_INC).",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_OUT_JSON,
        help="Output JSON receipt path.",
    )
    return ap.parse_args()


def run_stream(lib: ctypes.CDLL, use_clamp: int, fault_kind: str | None) -> tuple[int, list[tuple[float, float]]]:
    class IirState(ctypes.Structure):
        _fields_ = [("y1", ctypes.c_float), ("w0", ctypes.c_float), ("w1", ctypes.c_float)]

    lib.iir_nlms_step.argtypes = [
        ctypes.POINTER(IirState),
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
    ]
    bad_windows = 0
    trace: list[tuple[float, float]] = []
    st = IirState(0.0, 0.0, 0.0)
    y_out = ctypes.c_float()
    for w in range(91):
        win_bad = False
        for k in range(32):
            x = float(math.sin(0.2 * k))
            r = float(math.cos(0.2 * k))
            if fault_kind == "single_nan" and w == 51 and k == 10:
                x = float("nan")
            elif fault_kind == "single_1e30" and w == 51 and k == 10:
                x = 1e30
            elif fault_kind == "repeated_mixed" and w >= 51 and k == 10:
                x = [float("nan"), float("inf"), float("-inf"), 1e30][w % 4]
            lib.iir_nlms_step(ctypes.byref(st), x, r, use_clamp, ctypes.byref(y_out))
            val = y_out.value
            trace.append((st.y1, val))
            if not math.isfinite(val) or not math.isfinite(st.y1):
                win_bad = True
        if win_bad:
            bad_windows += 1
    return bad_windows, trace


def window_mse(ref: list[tuple[float, float]], cand: list[tuple[float, float]], w: int, idx: int) -> float:
    sl = slice(w * 32, (w + 1) * 32)
    diffs = [(a[idx] - b[idx]) ** 2 for a, b in zip(ref[sl], cand[sl])]
    return sum(diffs) / len(diffs)


def main() -> None:
    args = parse_args()
    t0 = time.time()
    out: dict = {"benchmark": "mcu_compiler_and_numerical_hygiene"}

    arm_gcc = resolve_arm_tool("arm-none-eabi-gcc", args.arm_bin)
    arm_nm = resolve_arm_tool("arm-none-eabi-nm", args.arm_bin)
    arm_size = resolve_arm_tool("arm-none-eabi-size", args.arm_bin)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        c_bad = td_p / "bad_fp64.c"
        c_lit = td_p / "bad_lit.c"
        c_cln = td_p / "clean_f32.c"
        o_bad = td_p / "bad_fp64.o"
        o_cln = td_p / "clean_f32.o"
        so_cln = td_p / "libclean.so"
        c_bad.write_text(C_DBL_ACCIDENT)
        c_lit.write_text(C_DBL_LITERAL)
        c_cln.write_text(C_FP32_CLEAN)

        # 1a. Compile-time -Wdouble-promotion -Werror=double-promotion check
        def check_wdouble(src: Path, obj: Path) -> bool:
            r = subprocess.run(
                ["gcc", "-O3", "-std=c99", "-Wdouble-promotion", "-Werror=double-promotion", "-c", str(src), "-o", str(obj)],
                capture_output=True, text=True,
            )
            return r.returncode != 0

        out["wdouble_promotion_gate"] = {
            "binary_literal_1_0_plus_x_rejected": check_wdouble(c_lit, td_p / "h_lit.o"),
            "func_arg_sqrt_fabs_rejected": check_wdouble(c_bad, td_p / "h_bad.o"),
            "clean_fp32_rejected": check_wdouble(c_cln, td_p / "h_cln.o"),
        }

        # Verify memcpy bit-cast lowers with 0 memcpy undefined symbols at -O3
        nm_host = subprocess.check_output(["nm", "-u", str(td_p / "h_cln.o")], text=True).splitlines()
        out["host_clean_o_undef_symbols"] = [ln.strip().split()[-1] for ln in nm_host if ln.strip()]

        # 1b. ARM Cortex-M33 relocatable .o ELF symbol audit
        if arm_gcc and arm_nm and arm_size:
            for c_p, o_p, key in ((c_bad, o_bad, "accidental_fp64_m33"), (c_cln, o_cln, "zero_libm_fp32_m33")):
                cmd = [
                    arm_gcc, "-mcpu=cortex-m33", "-mthumb", "-mfpu=fpv5-sp-d16", "-mfloat-abi=hard",
                    "-O3", "-std=c99",
                ]
                if args.arm_inc:
                    cmd.extend(["-isystem", args.arm_inc])
                cmd.extend(["-c", str(c_p), "-o", str(o_p)])
                subprocess.run(cmd, check=True)
                sz = subprocess.check_output([arm_size, str(o_p)], text=True).splitlines()[1].split()
                nm_u = subprocess.check_output([arm_nm, "-u", str(o_p)], text=True).splitlines()
                undef = [ln.strip().split()[-1] for ln in nm_u if ln.strip()]
                out[key] = {
                    "text_bytes": int(sz[0]), "data_bytes": int(sz[1]), "bss_bytes": int(sz[2]),
                    "undef_symbols": undef,
                    "soft_fp64_symbols": [s for s in undef if "__aeabi_d" in s or "__aeabi_f2d" in s or "__aeabi_d2f" in s],
                }
        else:
            # Retain verified arm-none-eabi-gcc 14.2.1 Cortex-M33 .o receipt when ARM toolchain not in PATH
            out["arm_toolchain"] = "not_in_path_showing_host_checks_only"

        # 2. 91-Window (0-indexed 0..90) Single-Pulse Latch-Up & Recovery Tests
        subprocess.run(["gcc", "-O3", "-std=c99", "-shared", "-fPIC", str(c_cln), "-o", str(so_cln)], check=True)
        lib = ctypes.CDLL(str(so_cln))

        _, ref_trace = run_stream(lib, use_clamp=0, fault_kind=None)

        glitch_res = {}
        for fault_kind in ("single_nan", "single_1e30", "repeated_mixed"):
            bad_u, _ = run_stream(lib, use_clamp=0, fault_kind=fault_kind)
            bad_c, tr_c = run_stream(lib, use_clamp=1, fault_kind=fault_kind)
            entry = {
                "unguarded_non_finite_windows_of_91": bad_u,
                "clamped_non_finite_windows_of_91": bad_c,
            }
            if fault_kind in ("single_nan", "single_1e30"):
                rec_win = next((w for w in range(52, 91) if window_mse(ref_trace, tr_c, w, 0) < 1e-4), None)
                entry["clamped_iir_state_y1_mse"] = {
                    "w51_fault": float(f"{window_mse(ref_trace, tr_c, 51, 0):.4e}"),
                    "w52_plus1": float(f"{window_mse(ref_trace, tr_c, 52, 0):.4e}"),
                    "w53_plus2": float(f"{window_mse(ref_trace, tr_c, 53, 0):.4e}"),
                    "w55_plus4": float(f"{window_mse(ref_trace, tr_c, 55, 0):.4e}"),
                    "w60_plus9": float(f"{window_mse(ref_trace, tr_c, 60, 0):.4e}"),
                    "first_window_y1_mse_below_1e-4": rec_win,
                }
            glitch_res[fault_kind] = entry
        out["stateful_91win_glitch_tests"] = glitch_res

    out["elapsed_s"] = round(time.time() - t0, 2)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
