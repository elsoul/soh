# Linux IBus Host Architecture (`ibus-engine-soh`)

Updated: 2026-12-18. ABI: `SOH_ABI_VERSION = 6` ([`include/soh_core.h`](../../include/soh_core.h)).

## 1. Design Principles

`linux/ibus/` mirrors `macos/SohDev/` on top of the exact same OS-independent C ABI v6 boundary:

- **Single source of state**: `SohIBusEngine` owns one `SohSession` per `IBusInputContext` and keeps zero parallel input state machine.
- **Zero external Rust dependencies**: the host is thin C11 (`libibus-1.0` + `glib-2.0`) linking `target/release/libsoh_ffi.a`.
- **Non-blocking typing path**:
  - `soh_engine_new_with_dictionary` and `soh_lm_open` map `system.sohdict` (109.6 MB) and `system.sohlm` (`Soh-LM v5`, 102.4 MB) read-only via POSIX `mmap(..., PROT_READ, MAP_PRIVATE)` (`~30 MiB` steady-state `Private_Dirty`), with `soh_lm_open` running on a background `GThread` at startup and publishing `SohLm*` atomically (`g_atomic_pointer_set`).
  - `soh_learner_save_file` / `soh_learner_delete_file` run on a dedicated debounced (`1.5 s`) background `pthread` (`soh_ibus_learner.c`) and flush synchronously on `SIGTERM` / `SIGINT` / IBus disconnect.
  - Default builds use Soh's built-in zero-dependency bounded worker pool (`LmPool`, up to 4 `std::thread` workers, configurable via `SOH_LM_THREADS`, measured on AMD Ryzen 9 5950X with `Soh-LM v2` at `13.65 ms` p50 idle / `23.46 ms` p50 & `0/100` timeouts under 16-thread CPU saturation). When compiled with optional `--cblas`, `OPENBLAS_NUM_THREADS` / `OMP_NUM_THREADS` default to `clamp(nproc/2, 1, 6)` before thread creation (honoring explicit environment overrides).
- **Executable-relative `.deb` data priority & multi-path fallback (`v0.3.6`)**: `/usr/libexec/ibus-engine-soh` prioritizes `/usr/share/soh` immediately after explicit `$SOH_DICT_PATH` / `$SOH_LM_PATH` overrides so stale `~/.local/share/soh` or `/usr/local/share/soh` developer files cannot shadow `.deb` upgrades, while iterating across all candidate slots (`SohIBusPathSlot`) to skip missing, corrupt, or legacy files cleanly.
- **UTF-16 ↔ Unicode scalar index boundary**: `soh_core.h` reports caret and segment offsets in UTF-16 code units; IBus (`IBusText`, `IBusAttrList`, `cursor_pos`) uses Unicode scalar value indices. `soh_utf16_offset_to_char_index` converts accurately across supplementary-plane characters (`U+10000..U+10FFFF`).
- **5-layer secure input & focus-lifecycle isolation**: on `IBUS_INPUT_PURPOSE_PASSWORD`, `IBUS_INPUT_PURPOSE_PIN`, `IBUS_INPUT_HINT_PRIVATE`, or `IBUS_INPUT_HINT_HIDDEN_TEXT` (verified at compile time via `_Static_assert` against `<ibus.h>`), the engine enforces `set_features(0)`, `clear_context()`, `clear_adaptation()`, `set_lm(NULL)`, and `set_learner(NULL)`. `SohIBusFocusState` resets `secure_field`, surrounding-text state, and volatile context on `focus_out` / `disable` while preserving Wayland pre-focus signals, and `refresh_surrounding_context()` unconditionally calls `g_object_unref` on `IBusText` so raw surrounding document text is never retained on the heap.

## 2. Module Map

| File | Role |
| --- | --- |
| `linux/ibus/soh_ibus_logic.{h,c}` & `soh_ibus_context.c` | Pure C11 key classification, candidate paging, UTF-16↔char conversion, UTF-8 left-context slicing, `SohIBusFocusState` lifecycle, secure content policy, and `SohIBusPathSlot` multi-path dictionary/LM candidate resolution (no IBus/GLib dependency; unit-tested headless; every production file `≤ 400` lines). |
| `linux/ibus/soh_ibus_learner.{h,c}` | Shared `SohLearner` coordinator with `1.5 s` debounced background `0600` persistence via `soh_learner_*` FFI calls and clean shutdown flush. |
| `linux/ibus/soh_ibus_{engine,engine_internal,keys,menu}.{h,c}` | Thin `IBusEngine` GObject subclass split cleanly into lifecycle/secure-field/surrounding-text (`soh_ibus_engine.c`), key/candidate dispatch (`soh_ibus_keys.c`), and preedit underline/`IBusLookupTable`/`IBusPropList` rendering (`soh_ibus_menu.c`). |
| `linux/ibus/main.c` | Startup orchestration, multi-path dictionary & background LM loading, thread-pool env configuration, IBus bus/factory lifecycle, signal handling. |
| `linux/ibus/nl.elsoul.soh.ibus.metainfo.xml.in` | Validated bilingual (`en`/`ja`) Freedesktop AppStream MetaInfo XML bundled into `/usr/share/metainfo/` by `linux/scripts/package-deb.sh`. |
| `linux/ibus/tests/host_harness.c` | Headless C11 verification suite (`273/273` checks) against `libsoh_ffi.a`, paired with `linux/scripts/check.sh` (`5/5` static zero-network, zero-direct-I/O, zero-text-log, and license notice audits). |

## 3. Linux CPU Acceleration (`crates/soh-lm/src/gemm/`)

- **Default (`--no-cblas`, zero external library)**: runtime-dispatched x86_64 **AVX2+FMA** L1-tiled `3×4` `Q8_0`/`Q6_0`/`Q5_0`/`Q4_0` GEMM (and `aarch64` NEON on ARM64 Linux) plus parallel `lm_head` kernels (`crates/soh-lm/src/gemm/{mod.rs,avx2/*,neon/*}`: `sgemm_nt`, `sgemm_nt_q8`, `sgemm_nt_q6`, `sgemm_nt_q5`, `sgemm_nt_q4`, `unpack_i8_to_f32`, `vma_f32`, `lm_head_tile_lse_row`) driven by Soh's bounded worker pool (`LmPool`, default up to 4 threads), cleanly falling back to scalar Rust on non-AVX2 CPUs.
- **Optional `--features cblas` (`./linux/scripts/build.sh --cblas`)**: links system `libopenblas` for `cblas_sgemm` while keeping AVX2+FMA unpack/VMA/LSE kernels.
- macOS `Accelerate` paths (`#[cfg(target_os = "macos")]`) remain completely unchanged.
