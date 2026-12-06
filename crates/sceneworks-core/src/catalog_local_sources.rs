//! File access for read-only catalog sources. Records store portable paths relative to the
//! user-selected root. They cannot substitute either the root or an absolute path.

use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use crate::catalog_store::CatalogError;
use crate::safe_path::{is_link_or_reparse_point, portable_relative_path_parts};

pub const LOCAL_IMAGE_SOURCE_KIND: &str = "local_images";
pub const LOCAL_VIDEO_SOURCE_KIND: &str = "local_videos";

pub fn is_read_only_local_source(kind: &str) -> bool {
    matches!(kind, LOCAL_IMAGE_SOURCE_KIND | LOCAL_VIDEO_SOURCE_KIND)
}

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

pub fn require_disjoint_catalog_paths(storage: &Path, source: &Path) -> Result<(), CatalogError> {
    let storage = canonical_location(storage)?;
    let source = canonical_location(source)?;
    if storage.starts_with(&source) || source.starts_with(&storage) {
        return Err(CatalogError::SourceOverlap);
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

/// An opened directory. Names passed to it are single portable components;
/// every descent, file open, and mutation stays relative to the held handle.
#[derive(Debug)]
pub struct CatalogDirectory(File);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CatalogEntryKind {
    Directory,
    File,
    Other,
}

impl CatalogDirectory {
    pub fn open(root: &Path) -> io::Result<Self> {
        open_root_directory(root).map(Self)
    }

    pub fn directory(&self, relative: &Path, create: bool) -> io::Result<Self> {
        let mut directory = self.0.try_clone()?;
        for component in relative.components() {
            let name = component.as_os_str();
            validate_component(name)?;
            directory = open_child_directory(&directory, name, create)?;
        }
        Ok(Self(directory))
    }

    pub(crate) fn create_new_directory(&self, name: &str) -> io::Result<Self> {
        let name = std::ffi::OsStr::new(name);
        validate_component(name)?;
        create_child_directory(&self.0, name).map(Self)
    }

    pub(crate) fn same_directory(&self, other: &Self) -> io::Result<bool> {
        Ok(directory_identity(&self.0)? == directory_identity(&other.0)?)
    }

    pub(crate) fn remove_empty_directory(&self, name: &str, expected: &Self) -> io::Result<()> {
        let name = std::ffi::OsStr::new(name);
        validate_component(name)?;
        let current = Self(open_child_directory(&self.0, name, false)?);
        if !current.same_directory(expected)? {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        drop(current);
        unlink_child_directory(&self.0, name)
    }

    pub fn entries(&mut self) -> io::Result<Vec<(std::ffi::OsString, CatalogEntryKind)>> {
        read_entries(&mut self.0)
    }

    /// Open a regular file relative to a held directory without following a link.
    pub fn open_file(&self, name: &str) -> io::Result<File> {
        let name = std::ffi::OsStr::new(name);
        validate_component(name)?;
        let file = open_child_file(&self.0, name, false)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() || is_link_or_reparse_point(&metadata) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Catalog source entry is not a regular file",
            ));
        }
        Ok(file)
    }

    pub fn read(&self, name: &str, max_bytes: u64) -> io::Result<Vec<u8>> {
        let file = self.open_file(name)?;
        let metadata = file.metadata()?;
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

    /// The caller publishes its reference only after this succeeds. If the
    /// process dies during a write, the next generation validates the bytes.
    pub fn write_new(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        use std::io::Write;
        self.write_new_with(name, |file| file.write_all(bytes))
    }

    pub(crate) fn write_new_with(
        &self,
        name: &str,
        write: impl FnOnce(&mut File) -> io::Result<()>,
    ) -> io::Result<()> {
        let name = std::ffi::OsStr::new(name);
        validate_component(name)?;
        let mut file = open_child_file(&self.0, name, true)?;
        let result = write(&mut file).and_then(|()| file.sync_all());
        drop(file);
        if result.is_err() {
            let _ = unlink_child_file(&self.0, name);
        }
        result
    }

    pub fn remove_file(&self, name: &str) -> io::Result<()> {
        let name = std::ffi::OsStr::new(name);
        validate_component(name)?;
        unlink_child_file(&self.0, name)
    }
}

fn validate_component(name: &std::ffi::OsStr) -> io::Result<()> {
    let value = name.to_str().ok_or(io::ErrorKind::InvalidInput)?;
    if value.contains('/') {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    portable_relative_path_parts(value)
        .map_err(|detail| io::Error::new(io::ErrorKind::InvalidInput, detail))?;
    Ok(())
}

pub fn open_source_file(root: &Path, relative: &str) -> io::Result<File> {
    let relative = portable_relative_path_parts(relative)
        .map_err(|message| io::Error::new(io::ErrorKind::InvalidInput, message))?;
    let parent = relative.parent().ok_or(io::ErrorKind::InvalidInput)?;
    let file_name = relative
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .ok_or(io::ErrorKind::InvalidInput)?;
    CatalogDirectory::open(root)?
        .directory(parent, false)?
        .open_file(file_name)
}

pub fn read_source_file(root: &Path, relative: &str, max_bytes: u64) -> io::Result<Vec<u8>> {
    let relative = portable_relative_path_parts(relative)
        .map_err(|message| io::Error::new(io::ErrorKind::InvalidInput, message))?;
    let parent = relative.parent().ok_or(io::ErrorKind::InvalidInput)?;
    let file_name = relative
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .ok_or(io::ErrorKind::InvalidInput)?;
    CatalogDirectory::open(root)?
        .directory(parent, false)?
        .read(file_name, max_bytes)
}

fn source_size_error() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "Catalog source file exceeds the configured size limit",
    )
}

#[cfg(unix)]
fn open_root_directory(root: &Path) -> io::Result<File> {
    use rustix::fs::{open, openat, Mode, OFlags};
    use std::path::Component;
    if !root.is_absolute() {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let flags = OFlags::RDONLY | OFlags::CLOEXEC | OFlags::DIRECTORY | OFlags::NOFOLLOW;
    let mut directory = open("/", flags, Mode::empty())?;
    for component in root.components() {
        match component {
            Component::RootDir => {}
            Component::Normal(name) => directory = openat(&directory, name, flags, Mode::empty())?,
            _ => return Err(io::ErrorKind::InvalidInput.into()),
        }
    }
    Ok(directory.into())
}

#[cfg(unix)]
fn open_child_directory(parent: &File, name: &std::ffi::OsStr, create: bool) -> io::Result<File> {
    use rustix::fs::{mkdirat, openat, Mode, OFlags};
    use rustix::io::Errno;
    let flags = OFlags::RDONLY | OFlags::CLOEXEC | OFlags::DIRECTORY | OFlags::NOFOLLOW;
    let file = match openat(parent, name, flags, Mode::empty()) {
        Err(Errno::NOENT) if create => {
            match mkdirat(parent, name, Mode::RUSR | Mode::WUSR | Mode::XUSR) {
                Ok(()) | Err(Errno::EXIST) => {}
                Err(error) => return Err(error.into()),
            }
            openat(parent, name, flags, Mode::empty())?
        }
        result => result?,
    };
    Ok(file.into())
}

#[cfg(unix)]
fn create_child_directory(parent: &File, name: &std::ffi::OsStr) -> io::Result<File> {
    use rustix::fs::{mkdirat, Mode};
    mkdirat(parent, name, Mode::RUSR | Mode::WUSR | Mode::XUSR)?;
    open_child_directory(parent, name, false)
}

#[cfg(unix)]
fn unlink_child_directory(parent: &File, name: &std::ffi::OsStr) -> io::Result<()> {
    use rustix::fs::{unlinkat, AtFlags};
    Ok(unlinkat(parent, name, AtFlags::REMOVEDIR)?)
}

#[cfg(unix)]
fn directory_identity(file: &File) -> io::Result<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let metadata = file.metadata()?;
    Ok((metadata.dev(), metadata.ino()))
}

#[cfg(unix)]
fn open_child_file(parent: &File, name: &std::ffi::OsStr, create: bool) -> io::Result<File> {
    use rustix::fs::{openat, Mode, OFlags};
    let flags = OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK;
    Ok(if create {
        openat(
            parent,
            name,
            flags | OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL,
            Mode::RUSR | Mode::WUSR,
        )?
    } else {
        openat(parent, name, flags | OFlags::RDONLY, Mode::empty())?
    }
    .into())
}

#[cfg(unix)]
fn unlink_child_file(parent: &File, name: &std::ffi::OsStr) -> io::Result<()> {
    use rustix::fs::{unlinkat, AtFlags};
    Ok(unlinkat(parent, name, AtFlags::empty())?)
}

#[cfg(unix)]
fn read_entries(parent: &mut File) -> io::Result<Vec<(std::ffi::OsString, CatalogEntryKind)>> {
    use rustix::fs::{statat, AtFlags, Dir, FileType};
    use rustix::io::Errno;
    use std::os::unix::ffi::OsStrExt;
    let mut entries = Vec::new();
    for entry in Dir::read_from(&*parent)? {
        let entry = entry?;
        let name = std::ffi::OsStr::from_bytes(entry.file_name().to_bytes());
        if matches!(name.to_str(), Some("." | "..")) {
            continue;
        }
        let stat = match statat(&*parent, name, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(stat) => stat,
            Err(Errno::NOENT) => continue,
            Err(error) => return Err(error.into()),
        };
        let kind = match FileType::from_raw_mode(stat.st_mode) {
            FileType::Directory => CatalogEntryKind::Directory,
            FileType::RegularFile => CatalogEntryKind::File,
            _ => CatalogEntryKind::Other,
        };
        entries.push((name.to_owned(), kind));
    }
    Ok(entries)
}

#[cfg(windows)]
fn open_root_directory(root: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT,
    };
    if !root.is_absolute() {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let directory = fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
        .open(root)?;
    let metadata = directory.metadata()?;
    if !metadata.is_dir()
        || is_link_or_reparse_point(&metadata)
        || opened_windows_path(&directory)? != root
    {
        return Err(io::ErrorKind::PermissionDenied.into());
    }
    Ok(directory)
}

#[cfg(windows)]
fn open_child_directory(parent: &File, name: &std::ffi::OsStr, create: bool) -> io::Result<File> {
    let mut options = fs_at::OpenOptions::default();
    options.read(true).follow(false);
    let child = match options.open_dir_at(parent, name) {
        Err(error) if create && error.kind() == io::ErrorKind::NotFound => {
            match create_child_directory(parent, name) {
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                    options.open_dir_at(parent, name)?
                }
                result => return result,
            }
        }
        result => result?,
    };
    verified_child_directory(child)
}

#[cfg(windows)]
fn create_child_directory(parent: &File, name: &std::ffi::OsStr) -> io::Result<File> {
    use fs_at::os::windows::OpenOptionsExt;
    use windows_sys::Wdk::Storage::FileSystem::{FILE_DIRECTORY_FILE, FILE_OPEN_REPARSE_POINT};
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_LIST_DIRECTORY, FILE_READ_ATTRIBUTES, FILE_TRAVERSE,
    };

    // fs_at's mkdir_at omits FILE_READ_ATTRIBUTES from the returned handle. Request it in the
    // exclusive creation call so metadata and enumeration use that same newly created directory.
    let mut options = fs_at::OpenOptions::default();
    options
        .create_new(true)
        .create_options(FILE_DIRECTORY_FILE | FILE_OPEN_REPARSE_POINT)
        .desired_access(FILE_LIST_DIRECTORY | FILE_TRAVERSE | FILE_READ_ATTRIBUTES);
    verified_child_directory(options.open_path_at(parent, name)?)
}

#[cfg(windows)]
fn verified_child_directory(child: File) -> io::Result<File> {
    let metadata = child.metadata()?;
    if !metadata.is_dir() || is_link_or_reparse_point(&metadata) {
        return Err(io::ErrorKind::PermissionDenied.into());
    }
    Ok(child)
}

#[cfg(windows)]
fn unlink_child_directory(parent: &File, name: &std::ffi::OsStr) -> io::Result<()> {
    let mut options = fs_at::OpenOptions::default();
    options.follow(false);
    options.rmdir_at(parent, name)
}

#[cfg(windows)]
#[allow(unsafe_code)]
fn directory_identity(file: &File) -> io::Result<(u32, u32, u32)> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION,
    };
    let mut information = std::mem::MaybeUninit::<BY_HANDLE_FILE_INFORMATION>::uninit();
    // A live File owns this handle. On success Win32 initializes the output structure.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), information.as_mut_ptr()) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let information = unsafe { information.assume_init() };
    Ok((
        information.dwVolumeSerialNumber,
        information.nFileIndexHigh,
        information.nFileIndexLow,
    ))
}

#[cfg(windows)]
fn open_child_file(parent: &File, name: &std::ffi::OsStr, create: bool) -> io::Result<File> {
    let mut options = fs_at::OpenOptions::default();
    options.read(true).follow(false);
    if create {
        options
            .write(fs_at::OpenOptionsWriteMode::Write)
            .create_new(true);
    }
    options.open_at(parent, name)
}

#[cfg(windows)]
fn unlink_child_file(parent: &File, name: &std::ffi::OsStr) -> io::Result<()> {
    fs_at::OpenOptions::default().unlink_at(parent, name)
}

#[cfg(windows)]
fn read_entries(parent: &mut File) -> io::Result<Vec<(std::ffi::OsString, CatalogEntryKind)>> {
    use fs_at::os::windows::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::FILE_READ_ATTRIBUTES;

    let names = fs_at::read_dir(parent)?
        .map(|entry| entry.map(|entry| entry.name().to_owned()))
        .collect::<io::Result<Vec<_>>>()?;
    let mut options = fs_at::OpenOptions::default();
    options.desired_access(FILE_READ_ATTRIBUTES).follow(false);
    let mut entries = Vec::new();
    for name in names {
        if matches!(name.to_str(), Some("." | "..")) {
            continue;
        }
        let child = match options.open_path_at(parent, &name) {
            Ok(child) => child,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        let metadata = child.metadata()?;
        let kind = if is_link_or_reparse_point(&metadata) {
            CatalogEntryKind::Other
        } else if metadata.is_dir() {
            CatalogEntryKind::Directory
        } else if metadata.is_file() {
            CatalogEntryKind::File
        } else {
            CatalogEntryKind::Other
        };
        entries.push((name, kind));
    }
    Ok(entries)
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
    fn opens_fresh_nested_directories_and_reopens_the_same_storage() {
        let temp = tempfile::tempdir().unwrap();
        let root = CatalogDirectory::open(&temp.path().canonicalize().unwrap()).unwrap();
        let mut cache = root
            .directory(Path::new("thumbnails/local-videos"), true)
            .unwrap();
        assert!(cache.entries().unwrap().is_empty());
        cache.write_new("thumbnail.jpg", b"owned").unwrap();
        let existing = root
            .directory(Path::new("thumbnails/local-videos"), false)
            .unwrap();
        assert!(existing.same_directory(&cache).unwrap());
        assert_eq!(existing.read("thumbnail.jpg", 16).unwrap(), b"owned");

        let output = root.create_new_directory("dataset").unwrap();
        let mut media = output.create_new_directory("videos").unwrap();
        assert!(media.entries().unwrap().is_empty());
        media.write_new("clip.mp4", b"owned").unwrap();
        assert!(output
            .directory(Path::new("videos"), false)
            .unwrap()
            .same_directory(&media)
            .unwrap());
        assert_eq!(
            output.create_new_directory("videos").unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
    }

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
    fn directory_replacement_does_not_redirect_enumeration_publication_or_cleanup() {
        let temp = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        fs::create_dir(root.join("thumbnails")).unwrap();
        fs::write(outside.path().join("protected.jpg"), b"protected").unwrap();
        let directory = CatalogDirectory::open(&root).unwrap();
        let mut thumbnail_directory = directory.directory(Path::new("thumbnails"), false).unwrap();
        fs::rename(root.join("thumbnails"), root.join("owned")).unwrap();
        std::os::unix::fs::symlink(outside.path(), root.join("thumbnails")).unwrap();

        assert!(thumbnail_directory.entries().unwrap().is_empty());
        assert!(directory.directory(Path::new("thumbnails"), false).is_err());
        thumbnail_directory
            .write_new("protected.jpg", b"thumbnail")
            .unwrap();
        assert_eq!(
            fs::read(root.join("owned/protected.jpg")).unwrap(),
            b"thumbnail"
        );
        thumbnail_directory.remove_file("protected.jpg").unwrap();
        assert_eq!(
            fs::read(outside.path().join("protected.jpg")).unwrap(),
            b"protected"
        );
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
