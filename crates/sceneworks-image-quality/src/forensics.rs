//! Pixel diagnostics for AI image analysis. The classifier can consume the original-resolution
//! raster through [`ForensicSource::pixels`](crate::forensics::ForensicSource::pixels), independently of the diagnostics and source format.

use std::{
    borrow::Cow,
    fs::File,
    io::{self, BufRead, BufReader, BufWriter, Cursor, Seek, Write},
};

use image::{
    codecs::jpeg::JpegEncoder,
    error::{LimitError, LimitErrorKind},
    imageops::{self, FilterType},
    DynamicImage, GenericImageView, GrayImage, ImageDecoder, ImageError, ImageFormat, ImageReader,
    ImageResult, Limits, Luma, Rgb, RgbImage, Rgba, RgbaImage,
};
use rustfft::{num_complex::Complex, FftPlannerScalar};
use sceneworks_core::{
    image_decode::ImageDecodeLimits,
    media_convert::{sniff_image_kind, ImageKind},
};

mod heif;
mod heif_grid;
mod openexr;
mod source_file;

// The same pixel envelope used by the upscaler and OpenEXR preview.
const MAX_SOURCE_PIXELS: u64 = 64 * 1024 * 1024;

/// Encoded source ceiling, allowing an uncompressed 8K RGBA32F EXR and its container framing.
pub const MAX_SOURCE_BYTES: usize = 17 * MAX_SOURCE_PIXELS as usize;

const SOURCE_LIMITS: ImageDecodeLimits = ImageDecodeLimits {
    max_bytes: MAX_SOURCE_BYTES,
    max_width: 16_384,
    max_height: 16_384,
    max_pixels: MAX_SOURCE_PIXELS,
    // A 16-bit RGBA raster may occupy 512 MiB. Leave the codec 128 MiB of headroom.
    max_alloc: 10 * MAX_SOURCE_PIXELS,
    catalog_formats_only: false,
};
const MAX_DIAGNOSTIC_EDGE: u32 = 1024;
const ELA_JPEG_QUALITY: u8 = 90;

/// Original-resolution RGB8 and the private format decision for JPEG recompression.
#[derive(Debug)]
pub struct ForensicSource {
    pixels: RgbImage,
    is_jpeg: bool,
}

impl ForensicSource {
    /// Decode source bytes by signature into the stored raster's coordinate system. Accepts PNG,
    /// JPEG, WebP, BMP, TIFF, GIF (the first raster for multi-frame files), flat RGB or
    /// luminance OpenEXR, and AVIF/HEIC/HEIF when the host FFmpeg supports those codecs. EXIF, including
    /// orientation, is ignored.
    ///
    /// Refuses sources over [`MAX_SOURCE_BYTES`] encoded, 16,384 pixels on either axis, or 64 Mi
    /// pixels.
    /// Alpha is composited onto a fixed neutral gray in the decoded sample space. This preserves
    /// positions, makes transparency independent of the viewer background, and avoids exposing
    /// hidden color behind fully transparent pixels.
    pub fn decode(bytes: &[u8]) -> ImageResult<Self> {
        Self::decode_reader(Cursor::new(bytes), bytes.len(), Some(bytes))
    }

    /// Decode an already-open source. Native codecs and OpenEXR read from the file directly.
    /// The stream ends at the file length observed here, regardless of concurrent file growth.
    pub fn decode_file(file: File) -> ImageResult<Self> {
        let file = source_file::SourceFile::new(file, MAX_SOURCE_BYTES)?;
        let length = file.len();
        Self::decode_reader(BufReader::new(file), length, None)
    }

    fn decode_reader(
        mut reader: impl BufRead + Seek,
        length: usize,
        original: Option<&[u8]>,
    ) -> ImageResult<Self> {
        if length == 0 || length > MAX_SOURCE_BYTES {
            return Err(invalid_image("image exceeds encoded byte limit"));
        }

        let mut prefix = [0u8; 4096];
        let header = &mut prefix[..length.min(4096)];
        reader.read_exact(header)?;
        reader.rewind()?;
        match sniff_image_kind(header) {
            Some(ImageKind::OpenExr) => Ok(Self {
                pixels: openexr::decode(reader)?,
                is_jpeg: false,
            }),
            Some(kind @ (ImageKind::Avif | ImageKind::Heif)) => {
                let original = if let Some(bytes) = original {
                    Cow::Borrowed(bytes)
                } else {
                    let mut bytes = vec![0; length];
                    reader.read_exact(&mut bytes)?;
                    Cow::Owned(bytes)
                };
                let decoded = heif::decode(&original, kind)?;
                drop(original);
                Ok(Self {
                    pixels: rgb8(decoded),
                    is_jpeg: false,
                })
            }
            _ => {
                let format = image::guess_format(header)
                    .map_err(|_| invalid_image("image format is unknown"))?;
                Ok(Self {
                    pixels: rgb8(decode_native(reader, format)?),
                    is_jpeg: format == ImageFormat::Jpeg,
                })
            }
        }
    }

    /// The full-resolution raster for detector preprocessing and alignment of spatial outputs.
    pub fn pixels(&self) -> &RgbImage {
        &self.pixels
    }

    /// Compute display diagnostics from the original raster. This is separate from classifier
    /// preprocessing and should not be used as an input to scoring.
    pub fn diagnostics(&self) -> ImageResult<PixelDiagnostics> {
        let (width, height) = self.pixels.dimensions();
        let (display_width, display_height) = diagnostic_dimensions(width, height);
        let display_pixels = if (width, height) == (display_width, display_height) {
            Cow::Borrowed(&self.pixels)
        } else {
            Cow::Owned(imageops::resize(
                &self.pixels,
                display_width,
                display_height,
                FilterType::Triangle,
            ))
        };
        let residual_overlay = high_pass_overlay(&display_pixels);
        let fft_spectrum = fft_spectrum(&display_pixels);
        let jpeg_ela = if self.is_jpeg {
            Some(jpeg_ela(&self.pixels, display_width, display_height)?)
        } else {
            None
        };
        Ok(PixelDiagnostics {
            residual_overlay,
            fft_spectrum,
            jpeg_ela,
        })
    }
}

/// Diagnostic images. The residual overlay and ELA cover the entire source raster, with no crop,
/// rotation, or letterboxing. When the long edge exceeds 1024 pixels, spatial images are scaled to
/// fit that edge. Map diagnostic pixel centers to the source using the respective width and height
/// ratios. The equally sized FFT image is in frequency coordinates, with DC at the center.
#[derive(Debug, PartialEq, Eq)]
pub struct PixelDiagnostics {
    /// High-pass magnitude as the opacity of a white overlay. If resized, the high-pass filter
    /// operates on the reduced raster and can lose fine detail.
    pub residual_overlay: RgbaImage,
    /// Centered 2D FFT log magnitude of luma. The center uses a fixed brightness scale, while
    /// the other frequencies are scaled to show details within this image.
    pub fft_spectrum: GrayImage,
    /// Maximum absolute RGB difference after a quality-90 JPEG round trip, amplified for display.
    /// Available only for decoded JPEG sources. The round trip precedes any display downsampling,
    /// which averages the differences across each display pixel's source area.
    pub jpeg_ela: Option<GrayImage>,
}

fn invalid_image(message: &'static str) -> ImageError {
    ImageError::IoError(io::Error::new(io::ErrorKind::InvalidData, message))
}

fn decode_native(reader: impl BufRead + Seek, format: ImageFormat) -> ImageResult<DynamicImage> {
    let mut limits = Limits::default();
    limits.max_alloc = Some(SOURCE_LIMITS.max_alloc);
    let mut reader = ImageReader::with_format(reader, format);
    reader.limits(limits.clone());
    let mut decoder = reader.into_decoder()?;

    // Use one decoder for both the dimensions and the image. In particular this keeps JPEG from
    // copying the encoded stream once for inspection and again for decoding.
    let (width, height) = decoder.dimensions();
    if width == 0
        || height == 0
        || width > SOURCE_LIMITS.max_width
        || height > SOURCE_LIMITS.max_height
        || u64::from(width) * u64::from(height) > SOURCE_LIMITS.max_pixels
    {
        return Err(invalid_image("image dimensions exceed configured limits"));
    }
    limits.max_image_width = Some(SOURCE_LIMITS.max_width);
    limits.max_image_height = Some(SOURCE_LIMITS.max_height);
    limits.reserve(decoder.total_bytes())?;
    decoder.set_limits(limits)?;
    DynamicImage::from_decoder(decoder)
}

fn rgb8(decoded: DynamicImage) -> RgbImage {
    if decoded.color().has_alpha() {
        RgbImage::from_fn(decoded.width(), decoded.height(), |x, y| {
            let [red, green, blue, alpha] = decoded.get_pixel(x, y).0;
            composite_on_gray([red, green, blue], alpha)
        })
    } else {
        decoded.into_rgb8()
    }
}

fn composite_on_gray(rgb: [u8; 3], alpha: u8) -> Rgb<u8> {
    let alpha = u16::from(alpha);
    Rgb(rgb.map(|value| ((u16::from(value) * alpha + 128 * (255 - alpha) + 127) / 255) as u8))
}

fn diagnostic_dimensions(width: u32, height: u32) -> (u32, u32) {
    let long_edge = width.max(height);
    if long_edge <= MAX_DIAGNOSTIC_EDGE {
        return (width, height);
    }
    let scale = |axis: u32| ((axis * MAX_DIAGNOSTIC_EDGE + long_edge / 2) / long_edge).max(1);
    (scale(width), scale(height))
}

fn high_pass_overlay(image: &RgbImage) -> RgbaImage {
    let (width, height) = image.dimensions();
    RgbaImage::from_fn(width, height, |x, y| {
        // Subtract a 3×3 Gaussian approximation (outer product of [1, 2, 1]). Replicate the
        // boundary so a constant raster has zero residual, including its outermost pixels.
        let xs = [x.saturating_sub(1), x, (x + 1).min(width - 1)];
        let ys = [y.saturating_sub(1), y, (y + 1).min(height - 1)];
        let weights = [1, 2, 1];
        let mut blurred = [0u16; 3];
        for (row, y) in ys.into_iter().enumerate() {
            for (column, x) in xs.into_iter().enumerate() {
                let weight = weights[row] * weights[column];
                for (sum, sample) in blurred.iter_mut().zip(image.get_pixel(x, y).0) {
                    *sum += u16::from(sample) * weight;
                }
            }
        }
        let magnitude = image
            .get_pixel(x, y)
            .0
            .into_iter()
            .zip(blurred)
            .map(|(sample, sum)| sample.abs_diff(((sum + 8) / 16) as u8))
            .fold(0, u8::max);
        Rgba([255, 255, 255, magnitude.saturating_mul(4)])
    })
}

fn fft_spectrum(image: &RgbImage) -> GrayImage {
    let (width, height) = (image.width() as usize, image.height() as usize);
    let mut values: Vec<_> = image
        .pixels()
        .map(|pixel| {
            let [r, g, b] = pixel.0.map(f64::from);
            // Integer coefficients keep the luma scale fixed across display platforms.
            Complex::new((2126.0 * r + 7152.0 * g + 722.0 * b) / 10_000.0, 0.0)
        })
        .collect();

    let mut planner = FftPlannerScalar::new();
    let rows = planner.plan_fft_forward(width);
    let columns = planner.plan_fft_forward(height);
    let mut scratch = vec![
        Complex::default();
        rows.get_inplace_scratch_len()
            .max(columns.get_inplace_scratch_len())
    ];
    rows.process_with_scratch(&mut values, &mut scratch);
    let mut column = vec![Complex::default(); height];
    for x in 0..width {
        for (row, sample) in values.chunks_exact(width).zip(&mut column) {
            *sample = row[x];
        }
        columns.process_with_scratch(&mut column, &mut scratch);
        for (row, sample) in values.chunks_exact_mut(width).zip(&column) {
            row[x] = *sample;
        }
    }

    let pixels = (width * height) as f64;
    let center_max_log = 255.0_f64.ln_1p();
    // Give the strongest off-center frequency the full display range. Log compression keeps
    // weaker peaks visible beside a strong one. The floor avoids amplifying FFT roundoff in
    // a uniform image.
    let strongest_detail = values[1..]
        .iter()
        .map(Complex::norm_sqr)
        .fold(0.0, f64::max)
        .sqrt();
    let detail_range = 1023.0_f64;
    let detail_gain = detail_range / strongest_detail.max(pixels * 1e-8);
    let detail_max_log = detail_range.ln_1p();

    GrayImage::from_fn(image.width(), image.height(), |x, y| {
        let source_x = (x as usize + width.div_ceil(2)) % width;
        let source_y = (y as usize + height.div_ceil(2)) % height;
        let index = source_y * width + source_x;
        let magnitude = values[index].norm();
        let brightness = if index == 0 {
            255.0 * (magnitude / pixels).ln_1p() / center_max_log
        } else {
            255.0 * (magnitude * detail_gain).ln_1p() / detail_max_log
        };
        Luma([brightness.round() as u8])
    })
}

fn jpeg_ela(image: &RgbImage, width: u32, height: u32) -> ImageResult<GrayImage> {
    // The native JPEG decoder owns its input. A file-backed round trip avoids also holding the
    // encoded JPEG in a separate application buffer while the decoder has its own copy.
    let mut encoded = tempfile::tempfile()?;
    {
        let mut writer = BufWriter::new(&mut encoded);
        JpegEncoder::new_with_quality(&mut writer, ELA_JPEG_QUALITY).encode_image(image)?;
        writer.flush()?;
    }
    let encoded = source_file::SourceFile::new(encoded, MAX_SOURCE_BYTES)?;
    let recompressed = decode_native(BufReader::new(encoded), ImageFormat::Jpeg)?.into_rgb8();
    if recompressed.dimensions() != image.dimensions() {
        return Err(ImageError::Limits(LimitError::from_kind(
            LimitErrorKind::DimensionError,
        )));
    }

    // Compare every pixel on the original JPEG grid. Average display cells as we go so a large
    // source needs neither a full-size difference raster nor a second resize buffer.
    Ok(GrayImage::from_fn(width, height, |x, y| {
        let x0 = x * image.width() / width;
        let x1 = (x + 1) * image.width() / width;
        let y0 = y * image.height() / height;
        let y1 = (y + 1) * image.height() / height;
        let samples = (x1 - x0) * (y1 - y0);
        let mut sum = 0u64;
        for y in y0..y1 {
            for x in x0..x1 {
                let magnitude = image
                    .get_pixel(x, y)
                    .0
                    .into_iter()
                    .zip(recompressed.get_pixel(x, y).0)
                    .map(|(original, recompressed)| original.abs_diff(recompressed))
                    .fold(0, u8::max);
                sum += u64::from(magnitude.saturating_mul(8));
            }
        }
        let samples = u64::from(samples);
        Luma([((sum + samples / 2) / samples) as u8])
    }))
}

#[cfg(test)]
mod tests;
