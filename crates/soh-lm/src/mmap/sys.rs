//! OS-specific read-only virtual memory mapping (`PROT_READ` on macOS/Linux,
//! `PAGE_READONLY` / `FILE_MAP_READ` on Windows 64-bit, no-op fallback elsewhere).

#[cfg(all(
    any(target_os = "macos", target_os = "linux"),
    target_pointer_width = "64"
))]
mod imp {
    use std::fs::File;
    use std::os::fd::AsRawFd;
    use std::ptr::NonNull;

    use crate::mmap::MmapBytes;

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

    pub(in crate::mmap) fn map_file_readonly(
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

    pub(in crate::mmap) fn unmap_readonly(ptr: NonNull<u8>, len: usize) {
        // SAFETY: `ptr` and `len` were returned by `mmap` in `map_file_readonly`
        // and have not yet been unmapped (`Drop` runs once).
        unsafe {
            let _ = munmap(ptr.as_ptr().cast::<core::ffi::c_void>(), len);
        }
    }
}

#[cfg(all(target_os = "windows", target_pointer_width = "64"))]
mod imp {
    use std::fs::File;
    use std::os::windows::io::AsRawHandle;
    use std::ptr::NonNull;

    use crate::mmap::MmapBytes;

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

    pub(in crate::mmap) fn map_file_readonly(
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

    pub(in crate::mmap) fn unmap_readonly(ptr: NonNull<u8>, _len: usize) {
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
mod imp {
    use std::fs::File;
    use std::ptr::NonNull;

    use crate::mmap::MmapBytes;

    pub(in crate::mmap) fn map_file_readonly(
        _file: &File,
        _expected_size: u64,
        _len: usize,
    ) -> Option<MmapBytes> {
        None
    }

    pub(in crate::mmap) fn unmap_readonly(_ptr: NonNull<u8>, _len: usize) {}
}

pub(super) use imp::{map_file_readonly, unmap_readonly};
