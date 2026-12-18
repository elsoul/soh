//! Safe `.sohlearn` personal learning store file I/O (bounded read-only load
//! and atomic `0700` / `0600` temp-file save).

use soh_core::learner::{HEADER_BYTES as LEARNER_HEADER_BYTES, MAX_LEARNER_FILE_BYTES};
use soh_core::{LearnerError, PersonalLearner};

use crate::{SOH_STATUS_POISONED, SOH_STATUS_STORAGE};

/// Reads and validates a compiled `.sohlearn` personal learning file into
/// memory. Returns `None` on empty path, missing/non-regular file, oversized
/// file, I/O error, or format/checksum failure.
pub(crate) fn read_learner(path: &str) -> Option<PersonalLearner> {
    use std::io::Read;

    if path.is_empty() {
        return None;
    }
    let mut file = std::fs::File::open(path).ok()?;
    let metadata = file.metadata().ok()?;
    let size = metadata.len();
    if !metadata.is_file()
        || size < LEARNER_HEADER_BYTES as u64
        || size > MAX_LEARNER_FILE_BYTES as u64
    {
        return None;
    }
    let mut bytes: Vec<u8> = Vec::new();
    bytes.try_reserve_exact(usize::try_from(size).ok()?).ok()?;
    (&mut file)
        .take(LEARNER_HEADER_BYTES as u64)
        .read_to_end(&mut bytes)
        .ok()?;
    if PersonalLearner::check_header(&bytes).ok()? != size {
        return None;
    }
    (&mut file)
        .take(size - LEARNER_HEADER_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    PersonalLearner::from_bytes(&bytes).ok()
}

/// Atomically writes `learner` to `path` (creating missing parent directories
/// with `0700` and writing a unique sibling temporary file with `0600` +
/// `sync_all` before atomic `rename`).
pub(crate) fn save_learner_atomic(learner: &PersonalLearner, path: &str) -> Result<(), i32> {
    use std::io::Write;
    use std::path::Path;

    if path.is_empty() || path.ends_with(['/', '\\']) || path.contains('\0') {
        return Err(SOH_STATUS_STORAGE);
    }
    let target = Path::new(path);
    if target.is_dir() {
        return Err(SOH_STATUS_STORAGE);
    }
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or(SOH_STATUS_STORAGE)?;
    let bytes = learner.to_bytes().map_err(|err| match err {
        LearnerError::LockPoisoned => SOH_STATUS_POISONED,
        _ => SOH_STATUS_STORAGE,
    })?;

    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => {
            if !p.exists() {
                let mut builder = std::fs::DirBuilder::new();
                builder.recursive(true);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::DirBuilderExt;
                    builder.mode(0o700);
                }
                builder.create(p).map_err(|_| SOH_STATUS_STORAGE)?;
            }
            p
        }
        _ => Path::new("."),
    };

    let pid = std::process::id();
    let tag = (&bytes as *const Vec<u8>) as usize;
    let mut tmp_path = None;
    let mut tmp_file = None;
    for attempt in 0..64u32 {
        let candidate = parent.join(format!(".{file_name}.tmp.{pid}.{tag:x}.{attempt}"));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(file) => {
                tmp_path = Some(candidate);
                tmp_file = Some(file);
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(_) => return Err(SOH_STATUS_STORAGE),
        }
    }
    let (tmp_path, mut file) = match (tmp_path, tmp_file) {
        (Some(p), Some(f)) => (p, f),
        _ => return Err(SOH_STATUS_STORAGE),
    };

    let write_res: std::io::Result<()> = (|| {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        }
        file.write_all(&bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    drop(file);

    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(SOH_STATUS_STORAGE);
    }
    if std::fs::rename(&tmp_path, target).is_err() {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(SOH_STATUS_STORAGE);
    }
    #[cfg(unix)]
    if let Ok(dir) = std::fs::File::open(parent) {
        let _ = dir.sync_all();
    }
    Ok(())
}
