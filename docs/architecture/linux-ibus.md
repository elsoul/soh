# Linux IBus Host Architecture (`ibus-engine-soh`)

Updated: 2026-11-30. ABI: `SOH_ABI_VERSION = 6` ([`include/soh_core.h`](../../include/soh_core.h)).

## 1. Design Principles

`linux/ibus/` mirrors `macos/SohDev/` on top of the exact same OS-independent C ABI v6 boundary:

- **Single source of state**: `SohIBusEngine` owns one `SohSession` per `IBusInputContext` and keeps zero parallel input state machine.
- **Zero external Rust dependencies**: the host is thin C11 (`libibus-1.0` + `glib-2.0`) linking `target/release/libsoh_ffi.a`.
- **Non-blocking typing path**:
  - `soh_lm_open` runs on a background `GThread` at startup and publishes `SohLm*` atomically (`g_atomic_pointer_set`).
  - `soh_learner_save_file` / `soh_learner_delete_file` run on a dedicated debounced (`1.5 s`) background `pthread` (`soh_ibus_learner.c`) and flush synchronously on `SIGTERM` / `SIGINT` / IBus disconnect.
  - `OPENBLAS_NUM_THREADS` / `OMP_NUM_THREADS` default to `clamp(nproc/2, 1, 6)` before thread creation (honoring explicit environment overrides) so OpenBLAS maintains a bounded warm pool for `<25 ms` LM reranking without desktop core starvation.
- **UTF-16 ↔ Unicode scalar index boundary**: `soh_core.h` reports caret and segment offsets in UTF-16 code units; IBus (`IBusText`, `IBusAttrList`, `cursor_pos`) uses Unicode scalar value indices. `soh_utf16_offset_to_char_index` converts accurately across supplementary-plane characters (`U+10000..U+10FFFF`).
- **5-layer secure input isolation**: on `IBUS_INPUT_PURPOSE_PASSWORD`, `IBUS_INPUT_PURPOSE_PIN`, or `IBUS_INPUT_HINT_PRIVATE`, the engine enforces `set_features(0)`, `clear_context()`, `clear_adaptation()`, `set_lm(NULL)`, and `set_learner(NULL)`.

## 2. Module Map

| File | Role |
| --- | --- |
| `linux/ibus/soh_ibus_logic.{h,c}` | Pure C11 key classification, UTF-16↔char conversion, UTF-8 left-context slicing, candidate paging, secure content policy (no IBus/GLib dependency; unit-tested headless). |
| `linux/ibus/soh_ibus_learner.{h,c}` | Shared `SohLearner` coordinator with `1.5 s` debounced background `0600` persistence via `soh_learner_*` FFI calls and clean shutdown flush. |
| `linux/ibus/soh_ibus_engine.{h,c}` | Thin `IBusEngine` GObject subclass rendering preedit underlines, `IBusLookupTable`, `IBusPropList` menu controls, surrounding text (`B2`/`B3-Ctx`), and secure-field policy. |
| `linux/ibus/main.c` | Startup orchestration, BLAS single-threading env, background LM loader, IBus bus/factory lifecycle, signal handling. |
| `linux/ibus/tests/host_harness.c` | Headless C11 verification suite against `libsoh_ffi.a`. |

## 3. Linux CPU Acceleration (`crates/soh-lm/src/gemm.rs`)

- **Default (zero external library)**: runtime-dispatched x86_64 **AVX2+FMA** kernels (`sgemm_nt`, `unpack_i8_to_f32`, `vma_f32`, `lm_head_tile_lse_row`), cleanly falling back to scalar Rust on older CPUs.
- **Optional `--features cblas`**: links system `libopenblas` for `cblas_sgemm` while keeping AVX2+FMA unpack/VMA/LSE kernels.
- macOS `Accelerate` paths (`#[cfg(target_os = "macos")]`) remain completely unchanged.
