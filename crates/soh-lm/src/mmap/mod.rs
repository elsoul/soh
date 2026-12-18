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

mod sys;
#[cfg(test)]
mod tests;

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
    pub(super) ptr: NonNull<u8>,
    pub(super) len: usize,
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
