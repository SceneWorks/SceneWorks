//! File access for read-only catalog sources. Records store portable paths relative to the
//! user-selected root. They cannot substitute either the root or an absolute path.

use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use crate::safe_path::{is_link_or_reparse_point, portable_relative_path_parts};

pub const LOCAL_IMAGE_SOURCE_KIND: &str = "local_images";

pub fn canonical_source_directory(path: &Path) -> io::Result<PathBuf> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.is_dir() || is_link_or_reparse_point(&metadata) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Catalog source must be a real directory",
        ));
    }
    path.canonicalize()
}

pub fn require_disjoint_catalog_paths(storage: &Path, source: &Path) -> io::Result<()> {
    let storage = canonical_location(storage)?;
    let source = canonical_location(source)?;
    if storage.starts_with(&source) || source.starts_with(&storage) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Catalog storage and read-only source folders must not overlap",
        ));
    }
    Ok(())
}

// Resolve aliases even when the final storage directory has not been created yet.
fn canonical_location(path: &Path) -> io::Result<PathBuf> {
    if let Ok(path) = path.canonicalize() {
        return Ok(path);
    }
    match fs::symlink_metadata(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            let parent = path.parent().ok_or(error)?;
            let name = path.file_name().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "Invalid catalog location")
            })?;
            Ok(canonical_location(parent)?.join(name))
        }
        Err(error) => Err(error),
        Ok(_) => path.canonicalize(),
    }
}

/// Read a bounded regular file through its configured root without traversing links.
/// Callers retaining an image or clip must also verify the expected content fingerprint.
pub fn read_source_file(root: &Path, relative: &str, max_bytes: u64) -> io::Result<Vec<u8>> {
    if !root.is_absolute() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Catalog source directory must be absolute",
        ));
    }
    let relative = portable_relative_path_parts(relative)
        .map_err(|message| io::Error::new(io::ErrorKind::InvalidInput, message))?;
    let file = open_source_file(root, &relative)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || is_link_or_reparse_point(&metadata) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Catalog source entry is not a regular file",
        ));
    }
    if metadata.len() > max_bytes {
        return Err(source_size_error());
    }
    let mut bytes = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max_bytes {
        return Err(source_size_error());
    }
    Ok(bytes)
}

fn source_size_error() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "Catalog source file exceeds the configured size limit",
    )
}

#[cfg(unix)]
fn open_source_file(root: &Path, relative: &Path) -> io::Result<File> {
    use rustix::fs::{open, openat, Mode, OFlags};
    use std::path::Component;

    let flags = OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK;
    let directory_flags = flags | OFlags::DIRECTORY;
    let mut directory = open("/", directory_flags, Mode::empty())?;
    for component in root
        .components()
        .chain(relative.parent().into_iter().flat_map(Path::components))
    {
        match component {
            Component::RootDir => {}
            Component::Normal(name) => {
                directory = openat(&directory, name, directory_flags, Mode::empty())?;
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Invalid catalog source directory",
                ));
            }
        }
    }
    let file_name = relative.file_name().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "Catalog source path is empty")
    })?;
    Ok(openat(&directory, file_name, flags, Mode::empty())?.into())
}

#[cfg(windows)]
fn open_source_file(root: &Path, relative: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OPEN_REPARSE_POINT;

    let path = root.join(relative);
    let validate = || {
        let mut path = path.as_path();
        loop {
            if is_link_or_reparse_point(&fs::symlink_metadata(path)?) {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "Catalog source cannot follow a link or junction",
                ));
            }
            if path == root {
                break;
            }
            path = path.parent().ok_or(io::ErrorKind::PermissionDenied)?;
        }
        if canonical_source_directory(root)? != root {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        Ok(())
    };
    validate()?;
    let file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(&path)?;
    validate()?;
    if !opened_windows_path(&file)?.starts_with(root) {
        return Err(io::Error::from(io::ErrorKind::PermissionDenied));
    }
    Ok(file)
}

#[cfg(windows)]
#[allow(unsafe_code)]
fn opened_windows_path(file: &File) -> io::Result<PathBuf> {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::GetFinalPathNameByHandleW;

    let mut buffer = vec![0_u16; 512];
    loop {
        // SAFETY: file stays open for the call and buffer is writable for the supplied length.
        // Default flags return the same DOS volume and normalized path used by canonicalize.
        let length = unsafe {
            GetFinalPathNameByHandleW(
                file.as_raw_handle(),
                buffer.as_mut_ptr(),
                buffer.len() as u32,
                0,
            )
        } as usize;
        if length == 0 {
            return Err(io::Error::last_os_error());
        }
        if length < buffer.len() {
            return Ok(PathBuf::from(OsString::from_wide(&buffer[..length])));
        }
        buffer.resize(length + 1, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_read_refuses_unbounded_or_nonportable_input() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        fs::create_dir(root.join("nested")).unwrap();
        fs::write(root.join("nested/photo.txt"), b"caption").unwrap();
        assert_eq!(
            read_source_file(&root, "nested/photo.txt", 7).unwrap(),
            b"caption"
        );
        assert!(read_source_file(&root, "nested/photo.txt", 6).is_err());
        assert!(read_source_file(&root, "../nested/photo.txt", 7).is_err());
        assert!(read_source_file(&root, "nested", 7).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn source_read_rejects_file_and_directory_aliases() {
        let source = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let root = source.path().canonicalize().unwrap();
        let image = outside.path().join("image.png");
        fs::write(&image, b"not in source").unwrap();
        std::os::unix::fs::symlink(image, root.join("link.png")).unwrap();
        std::os::unix::fs::symlink(outside.path(), root.join("other")).unwrap();
        assert!(read_source_file(&root, "link.png", 128).is_err());
        assert!(read_source_file(&root, "other/image.png", 128).is_err());
    }
}
