//! Shared single-image fetch and byte verification for catalog materialization.

use image::ImageFormat;

use crate::hashing::sha256_bytes;
use crate::image_decode::{decode_image_bounded, ImageDecodeLimits};
use crate::public_source_fetch::{fetch_public_source_url_bytes, PublicSourceFetchError};

pub const MAX_IMAGE_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_IMAGE_EDGE: u32 = 32_768;
pub const MAX_DECODED_PIXELS: u64 = 268_435_456;

/// One public-URL image after the same SSRF, redirect, encoded-size, format,
/// edge, pixel-count, and decode checks used by the catalog acquisition cache.
#[derive(Debug)]
pub struct VerifiedCatalogImage {
    pub bytes: Vec<u8>,
    pub extension: &'static str,
    pub width: u32,
    pub height: u32,
    pub content_hash: String,
}

pub fn catalog_decode_limits(
    max_bytes: usize,
    max_width: u32,
    max_height: u32,
    max_pixels: u64,
) -> ImageDecodeLimits {
    ImageDecodeLimits {
        max_bytes,
        max_width,
        max_height,
        max_pixels,
        // Preserve the native image decoder's existing 512 MiB allocation ceiling.
        max_alloc: 512 * 1024 * 1024,
        catalog_formats_only: true,
    }
}

pub async fn fetch_verified_catalog_image(
    source_url: &str,
    max_bytes: usize,
) -> Result<VerifiedCatalogImage, PublicSourceFetchError> {
    if max_bytes == 0 || max_bytes > MAX_IMAGE_BYTES {
        return Err(PublicSourceFetchError::Invalid(
            "catalog materialization image limit was invalid".to_owned(),
        ));
    }
    let bytes = fetch_public_source_url_bytes(source_url, max_bytes).await?;
    verify_catalog_image_bytes(bytes, max_bytes)
}

pub fn verify_catalog_image_bytes(
    bytes: Vec<u8>,
    max_bytes: usize,
) -> Result<VerifiedCatalogImage, PublicSourceFetchError> {
    if bytes.is_empty() || bytes.len() > max_bytes || max_bytes > MAX_IMAGE_BYTES {
        return Err(PublicSourceFetchError::Invalid(
            "catalog image exceeds the materialization byte limit".to_owned(),
        ));
    }
    let format = image::guess_format(&bytes).map_err(|_| {
        PublicSourceFetchError::Invalid("catalog image format was invalid".to_owned())
    })?;
    let extension = match format {
        ImageFormat::Png => "png",
        ImageFormat::Jpeg => "jpg",
        ImageFormat::WebP => "webp",
        _ => {
            return Err(PublicSourceFetchError::Invalid(
                "catalog image must be PNG, JPEG, or WebP".to_owned(),
            ))
        }
    };
    let (decoded, _) = decode_image_bounded(
        &bytes,
        catalog_decode_limits(
            max_bytes,
            MAX_IMAGE_EDGE,
            MAX_IMAGE_EDGE,
            MAX_DECODED_PIXELS,
        ),
    )
    .map_err(|error| {
        PublicSourceFetchError::Invalid(format!("catalog image could not be decoded: {error}"))
    })?;
    let (width, height) = (decoded.width(), decoded.height());
    drop(decoded);
    Ok(VerifiedCatalogImage {
        content_hash: sha256_bytes(&bytes),
        bytes,
        extension,
        width,
        height,
    })
}
