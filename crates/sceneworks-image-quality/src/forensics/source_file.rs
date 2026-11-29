use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom},
};

/// A seekable file with a fixed logical end, even if the underlying file grows after open.
pub(super) struct SourceFile {
    file: File,
    length: u64,
    offset: u64,
}

impl SourceFile {
    pub(super) fn new(mut file: File, limit: usize) -> io::Result<Self> {
        let metadata = file.metadata()?;
        let length = metadata.len();
        if !metadata.is_file() || length == 0 || length > limit as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "image exceeds encoded byte limit or is not a regular file",
            ));
        }
        file.rewind()?;
        Ok(Self {
            file,
            length,
            offset: 0,
        })
    }

    pub(super) fn len(&self) -> usize {
        self.length as usize
    }
}

impl Read for SourceFile {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let available = self
            .length
            .saturating_sub(self.offset)
            .min(bytes.len() as u64) as usize;
        let read = self.file.read(&mut bytes[..available])?;
        self.offset += read as u64;
        Ok(read)
    }
}

impl Seek for SourceFile {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        let offset = match position {
            SeekFrom::Start(offset) => Some(offset),
            SeekFrom::End(offset) => self.length.checked_add_signed(offset),
            SeekFrom::Current(offset) => self.offset.checked_add_signed(offset),
        }
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid image seek"))?;
        self.offset = self.file.seek(SeekFrom::Start(offset))?;
        Ok(self.offset)
    }
}
