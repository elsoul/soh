//! Zero-dependency cross-platform read-only file memory mapping (`PROT_READ` /
//! `PAGE_READONLY`) with automatic heap fallback for immutable `.sohlm` and
//! `.sohdict` binary assets.
//!
//! Design invariants:
//! - Read-only mappings keep `.sohdict` (~104 MiB) and `.sohlm` (~98 MiB) in
//!   clean OS page-cache pages (`0` bytes of process Dirty RAM / `phys_footprint`),
//!   shared across processes on macOS, Linux, and Windows.
//! - Pre-validated file size and header prefix are re-verified after mapping to
//!   prevent TOCTOU size/inode mismatches, and `len <= isize::MAX as usize` is
//!   enforced before constructing any Rust slice.
//! - Non-mappable filesystems seamlessly fall back to a single bounded `Vec<u8>`
//!   allocation (`try_reserve_exact`).

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::ptr::NonNull;

use soh_core::dict::HEADER_BYTES as DICT_HEADER_BYTES;
use soh_core::{Dictionary, Image};

/// Maximum compiled `.sohdict` file size accepted (`2 GiB`).
const MAX_DICTIONARY_FILE_BYTES: u64 = 1 << 31;

/// Opens and validates a compiled `.sohdict` file read-only via OS memory
/// mapping (falling back automatically to `Vec<u8>` on non-mappable filesystems).
///
/// Returns `Some((dictionary, is_mapped))` on success, or `None` if the path
/// is missing, non-regular, oversized, truncated, or fails header/checksum validation.
pub fn open_dictionary_readonly(path: impl AsRef<Path>) -> Option<(Dictionary, bool)> {
    let mut file = File::open(path).ok()?;
    let metadata = file.metadata().ok()?;
    let size = metadata.len();
    if !metadata.is_file() || size < DICT_HEADER_BYTES as u64 || size > MAX_DICTIONARY_FILE_BYTES {
        return None;
    }
    let mut header = [0u8; DICT_HEADER_BYTES];
    file.read_exact(&mut header).ok()?;
    if Dictionary::check_header(&header).ok()? != size {
        return None;
    }
    let backing = BackingBytes::load_file_after_header(&mut file, size, &header).ok()?;
    let is_mapped = backing.is_mapped();
    let dict = Dictionary::from_image(Image::new(backing)).ok()?;
    Some((dict, is_mapped))
}

/// Failure modes when loading a header-validated immutable binary file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadBytesError {
    /// Filesystem I/O failure or non-regular file.
    Io,
    /// Size exceeds address-space slice limits or `try_reserve_exact` failed.
    TooLarge,
    /// File grew, shrank, or changed header bytes concurrently during open.
    SizeChanged,
}

/// Read-only OS virtual-memory mapping of a non-empty regular file.
pub struct MmapBytes {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: `MmapBytes` owns an immutable (`PROT_READ` / `PAGE_READONLY`) virtual
// address range `[ptr, ptr + len)` valid until `Drop` unmaps it; concurrent
// shared `&[u8]` reads require no synchronization and cannot mutate the mapping.
unsafe impl Send for MmapBytes {}
// SAFETY: See `Send` above — all access is strictly read-only `&[u8]`.
unsafe impl Sync for MmapBytes {}

impl MmapBytes {
    /// Attempts to map an open regular `file` read-only for `expected_size` bytes.
    ///
    /// Returns `None` if `expected_size == 0`, exceeds `isize::MAX`, `file` is
    /// not a regular file of exact length `expected_size`, or the OS refuses the
    /// mapping (allowing callers to fall back cleanly to `Vec<u8>`).
    pub fn map_readonly(file: &File, expected_size: u64) -> Option<MmapBytes> {
        if expected_size == 0 {
            return None;
        }
        let len = usize::try_from(expected_size).ok()?;
        if len > isize::MAX as usize {
            return None;
        }
        let meta = file.metadata().ok()?;
        if !meta.is_file() || meta.len() != expected_size {
            return None;
        }
        let mapped = sys::map_file_readonly(file, expected_size, len)?;
        mapped.warm_clean_pages();
        Some(mapped)
    }

    /// Touches one byte per 4 KiB page sequentially at background load time so
    /// the OS page cache and read-only PTEs are populated before the first
    /// `Space` conversion (`0 B` Dirty RAM because pages stay `PROT_READ` /
    /// `PAGE_READONLY` clean file-backed pages across macOS, Linux, and Windows).
    fn warm_clean_pages(&self) {
        let slice = self.as_slice();
        let mut acc = 0u8;
        for &b in slice.iter().step_by(4096) {
            acc = acc.wrapping_add(b);
        }
        std::hint::black_box(acc);
    }

    /// Borrowed byte slice over the read-only mapping.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is non-null, page-aligned, mapped `PROT_READ` /
        // `PAGE_READONLY` for `self.len` bytes (`0 < self.len <= isize::MAX`),
        // and remains valid until `Drop`.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Mapped byte length.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Always `false` because empty mappings are rejected at construction.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl AsRef<[u8]> for MmapBytes {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl core::ops::Deref for MmapBytes {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl Drop for MmapBytes {
    fn drop(&mut self) {
        sys::unmap_readonly(self.ptr, self.len);
    }
}

/// Immutable byte storage backed either by a zero-dirty-RAM read-only OS memory
/// map ([`BackingBytes::Mapped`]) or an owned heap buffer ([`BackingBytes::Owned`]).
pub enum BackingBytes {
    Mapped(MmapBytes),
    Owned(Vec<u8>),
}

impl BackingBytes {
    /// Maps `file` read-only after the caller has already read and validated
    /// `header_prefix` (`file` positioned right after `header_prefix`), falling
    /// back to reading the remainder into an exact-capacity `Vec<u8>` if the
    /// underlying filesystem does not support `mmap`.
    pub fn load_file_after_header(
        file: &mut File,
        expected_size: u64,
        header_prefix: &[u8],
    ) -> Result<BackingBytes, LoadBytesError> {
        let prefix_len_u64 = header_prefix.len() as u64;
        if expected_size < prefix_len_u64 || expected_size == 0 {
            return Err(LoadBytesError::SizeChanged);
        }
        let size_usize = usize::try_from(expected_size).map_err(|_| LoadBytesError::TooLarge)?;
        if size_usize > isize::MAX as usize {
            return Err(LoadBytesError::TooLarge);
        }
        let meta = file.metadata().map_err(|_| LoadBytesError::Io)?;
        if !meta.is_file() {
            return Err(LoadBytesError::Io);
        }
        if meta.len() != expected_size {
            return Err(LoadBytesError::SizeChanged);
        }

        if let Some(mapped) = MmapBytes::map_readonly(file, expected_size) {
            if mapped.as_slice().get(..header_prefix.len()) != Some(header_prefix) {
                return Err(LoadBytesError::SizeChanged);
            }
            return Ok(BackingBytes::Mapped(mapped));
        }

        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size_usize)
            .map_err(|_| LoadBytesError::TooLarge)?;
        bytes.extend_from_slice(header_prefix);
        let remaining = expected_size - prefix_len_u64;
        file.take(remaining.saturating_add(1))
            .read_to_end(&mut bytes)
            .map_err(|_| LoadBytesError::Io)?;
        if bytes.len() != size_usize {
            return Err(LoadBytesError::SizeChanged);
        }
        Ok(BackingBytes::Owned(bytes))
    }

    /// Borrowed byte slice over the backing storage.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            BackingBytes::Mapped(m) => m.as_slice(),
            BackingBytes::Owned(v) => v.as_slice(),
        }
    }

    /// True when backed by a read-only OS memory map (`0` Dirty heap bytes).
    #[inline]
    pub fn is_mapped(&self) -> bool {
        matches!(self, BackingBytes::Mapped(_))
    }

    /// Byte length of the backing storage.
    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// True when empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }
}

impl AsRef<[u8]> for BackingBytes {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl core::ops::Deref for BackingBytes {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

#[cfg(all(
    any(target_os = "macos", target_os = "linux"),
    target_pointer_width = "64"
))]
mod sys {
    use std::fs::File;
    use std::os::fd::AsRawFd;
    use std::ptr::NonNull;

    use super::MmapBytes;

    const PROT_READ: i32 = 0x01;
    const MAP_PRIVATE: i32 = 0x02;
    const POSIX_MADV_WILLNEED: i32 = 3;

    unsafe extern "C" {
        fn mmap(
            addr: *mut core::ffi::c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut core::ffi::c_void;
        fn munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
        fn posix_madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
    }

    pub(super) fn map_file_readonly(
        file: &File,
        expected_size: u64,
        len: usize,
    ) -> Option<MmapBytes> {
        let fd = file.as_raw_fd();
        if fd < 0 {
            return None;
        }
        // SAFETY: `addr` is null (kernel chooses page-aligned mapping), `len > 0`
        // matches the `fstat`-verified regular file length, `PROT_READ` +
        // `MAP_PRIVATE` creates a read-only mapping without mutating the file,
        // and `fd` is an open file descriptor owned by `file`.
        let raw = unsafe { mmap(core::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, fd, 0) };
        let map_failed = (-1isize) as *mut core::ffi::c_void;
        if raw.is_null() || raw == map_failed {
            return None;
        }
        // Re-verify file metadata after `mmap` to close any concurrent truncation race.
        let post_ok = file
            .metadata()
            .ok()
            .is_some_and(|m| m.is_file() && m.len() == expected_size);
        if !post_ok {
            // SAFETY: `raw` and `len` came from the successful `mmap` call above.
            unsafe {
                let _ = munmap(raw, len);
            }
            return None;
        }
        // SAFETY: `raw` is a valid `len`-byte mapping; `POSIX_MADV_WILLNEED`
        // initiates asynchronous kernel page-cache read-ahead without affecting
        // mapping validity regardless of advisory return status.
        unsafe {
            let _ = posix_madvise(raw, len, POSIX_MADV_WILLNEED);
        }
        let ptr = NonNull::new(raw.cast::<u8>())?;
        Some(MmapBytes { ptr, len })
    }

    pub(super) fn unmap_readonly(ptr: NonNull<u8>, len: usize) {
        // SAFETY: `ptr` and `len` were returned by `mmap` in `map_file_readonly`
        // and have not yet been unmapped (`Drop` runs once).
        unsafe {
            let _ = munmap(ptr.as_ptr().cast::<core::ffi::c_void>(), len);
        }
    }
}

#[cfg(all(target_os = "windows", target_pointer_width = "64"))]
mod sys {
    use std::fs::File;
    use std::os::windows::io::AsRawHandle;
    use std::ptr::NonNull;

    use super::MmapBytes;

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x0004;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(
            h_file: *mut core::ffi::c_void,
            attributes: *const core::ffi::c_void,
            protect: u32,
            max_size_high: u32,
            max_size_low: u32,
            name: *const u16,
        ) -> *mut core::ffi::c_void;

        fn MapViewOfFile(
            mapping: *mut core::ffi::c_void,
            desired_access: u32,
            offset_high: u32,
            offset_low: u32,
            bytes_to_map: usize,
        ) -> *mut core::ffi::c_void;

        fn UnmapViewOfFile(base_address: *const core::ffi::c_void) -> i32;
        fn CloseHandle(object: *mut core::ffi::c_void) -> i32;
    }

    pub(super) fn map_file_readonly(
        file: &File,
        expected_size: u64,
        len: usize,
    ) -> Option<MmapBytes> {
        let handle = file.as_raw_handle() as *mut core::ffi::c_void;
        let invalid_handle = (-1isize) as *mut core::ffi::c_void;
        if handle.is_null() || handle == invalid_handle {
            return None;
        }
        let size_high = (expected_size >> 32) as u32;
        let size_low = (expected_size & 0xFFFF_FFFF) as u32;
        // SAFETY: `handle` is an open Win32 file handle from `File`, attributes
        // and name are null (unnamed private section handle), and `PAGE_READONLY`
        // requests an immutable section of `expected_size` bytes.
        let mapping = unsafe {
            CreateFileMappingW(
                handle,
                core::ptr::null(),
                PAGE_READONLY,
                size_high,
                size_low,
                core::ptr::null(),
            )
        };
        if mapping.is_null() {
            return None;
        }
        // SAFETY: `mapping` is a valid section handle; `FILE_MAP_READ` maps
        // `[0, len)` read-only into process address space. Closing `mapping`
        // immediately afterward is standard Win32 practice because the active
        // mapped view retains an internal kernel reference until `UnmapViewOfFile`.
        let view = unsafe {
            let v = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len);
            let _ = CloseHandle(mapping);
            v
        };
        if view.is_null() {
            return None;
        }
        let post_ok = file
            .metadata()
            .ok()
            .is_some_and(|m| m.is_file() && m.len() == expected_size);
        if !post_ok {
            // SAFETY: `view` was returned by `MapViewOfFile` above.
            unsafe {
                let _ = UnmapViewOfFile(view.cast_const());
            }
            return None;
        }
        let ptr = NonNull::new(view.cast::<u8>())?;
        Some(MmapBytes { ptr, len })
    }

    pub(super) fn unmap_readonly(ptr: NonNull<u8>, _len: usize) {
        // SAFETY: `ptr` was returned by `MapViewOfFile` in `map_file_readonly`
        // and has not yet been unmapped (`Drop` runs once).
        unsafe {
            let _ = UnmapViewOfFile(ptr.as_ptr().cast::<core::ffi::c_void>().cast_const());
        }
    }
}

#[cfg(not(any(
    all(
        any(target_os = "macos", target_os = "linux"),
        target_pointer_width = "64"
    ),
    all(target_os = "windows", target_pointer_width = "64")
)))]
mod sys {
    use std::fs::File;
    use std::ptr::NonNull;

    use super::MmapBytes;

    pub(super) fn map_file_readonly(
        _file: &File,
        _expected_size: u64,
        _len: usize,
    ) -> Option<MmapBytes> {
        None
    }

    pub(super) fn unmap_readonly(_ptr: NonNull<u8>, _len: usize) {}
}

#[cfg(test)]
mod tests {
    use std::fs::{self, File};
    use std::io::{Read, Write};
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{BackingBytes, LoadBytesError, MmapBytes};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_path(tag: &str) -> std::path::PathBuf {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        std::env::temp_dir().join(format!("soh-mmap-test-{tag}-{pid}-{seq}.bin"))
    }

    #[test]
    fn maps_regular_file_readonly_and_verifies_header_prefix() {
        let path = temp_path("ok");
        let mut payload = Vec::with_capacity(65_536);
        for i in 0..65_536usize {
            payload.push(((i * 31 + 7) & 0xFF) as u8);
        }
        {
            let mut f = File::create(&path).expect("create temp file");
            f.write_all(&payload).expect("write payload");
            f.sync_all().expect("sync temp file");
        }

        let mut file = File::open(&path).expect("open temp file");
        let mut hdr = [0u8; 64];
        file.read_exact(&mut hdr).expect("read header");
        let backing = BackingBytes::load_file_after_header(&mut file, payload.len() as u64, &hdr)
            .expect("load backing");
        #[cfg(all(
            any(target_os = "macos", target_os = "linux", target_os = "windows"),
            target_pointer_width = "64"
        ))]
        assert!(
            backing.is_mapped(),
            "expected OS read-only mmap on 64-bit host"
        );
        assert_eq!(backing.len(), payload.len());
        assert_eq!(backing.as_slice(), payload.as_slice());

        drop(backing);
        drop(file);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn rejects_empty_and_mismatched_sizes_cleanly() {
        let path = temp_path("empty");
        {
            let _ = File::create(&path).expect("create empty file");
        }
        let mut file = File::open(&path).expect("open empty file");
        assert!(MmapBytes::map_readonly(&file, 0).is_none());
        assert!(MmapBytes::map_readonly(&file, 64).is_none());
        assert_eq!(
            BackingBytes::load_file_after_header(&mut file, 0, &[]).err(),
            Some(LoadBytesError::SizeChanged)
        );
        drop(file);
        let _ = fs::remove_file(&path);

        let path2 = temp_path("mismatch");
        fs::write(&path2, b"0123456789abcdef").expect("write 16 bytes");
        let mut file2 = File::open(&path2).expect("open 16-byte file");
        let mut hdr = [0u8; 8];
        file2.read_exact(&mut hdr).expect("read 8");
        assert_eq!(
            BackingBytes::load_file_after_header(&mut file2, 32, &hdr).err(),
            Some(LoadBytesError::SizeChanged)
        );
        let mut tampered_hdr = hdr;
        tampered_hdr[0] ^= 0xFF;
        assert_eq!(
            BackingBytes::load_file_after_header(&mut file2, 16, &tampered_hdr).err(),
            Some(LoadBytesError::SizeChanged)
        );
        drop(file2);
        let _ = fs::remove_file(&path2);
    }
}
