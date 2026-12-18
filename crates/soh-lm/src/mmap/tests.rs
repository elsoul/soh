#![cfg(test)]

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
