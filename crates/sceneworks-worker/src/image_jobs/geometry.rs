//! Caller framing shared by every image and video lane, on both native backends.
use crate::{WorkerError, WorkerResult};
use gen_core::imageops::fit::{FitGeometry, FitMode};
use gen_core::Image;
#[cfg(any(target_os = "macos", test))]
use sceneworks_core::image_request::ImageRequest;

pub(super) fn fit_mode(mode: &str) -> Option<FitMode> {
    match mode {
        "crop" => Some(FitMode::Crop),
        "pad" | "outpaint" => Some(FitMode::Pad),
        _ => None,
    }
}
fn fit_error(error: gen_core::Error) -> WorkerError {
    WorkerError::InvalidPayload(format!("image fit: {error}"))
}
pub(super) fn fit_rgb(
    source: &image::RgbImage,
    width: u32,
    height: u32,
    mode: &str,
) -> WorkerResult<image::RgbImage> {
    let Some(mode) = fit_mode(mode) else {
        return Ok(image::imageops::resize(
            source,
            width,
            height,
            image::imageops::FilterType::Lanczos3,
        ));
    };
    let fit = FitGeometry::new(source.dimensions(), (width, height), mode).map_err(fit_error)?;
    let pixels = fit.apply(source.as_raw(), 3).map_err(fit_error)?;
    image::RgbImage::from_raw(width, height, pixels)
        .ok_or_else(|| WorkerError::InvalidPayload("image fit buffer size mismatch".into()))
}
/// Fit before encoder-specific sizing, so the selector controls the visible framing.
pub(crate) fn fit_engine_image(
    source: Image,
    width: u32,
    height: u32,
    mode: &str,
) -> WorkerResult<Image> {
    if (source.width, source.height) == (width, height)
        && width > 0
        && height > 0
        && (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            == Some(source.pixels.len())
    {
        return Ok(source);
    }
    let rgb = image::RgbImage::from_raw(source.width, source.height, source.pixels)
        .ok_or_else(|| WorkerError::InvalidPayload("image fit buffer size mismatch".into()))?;
    let fitted = fit_rgb(&rgb, width, height, mode)?;
    Ok(Image {
        width,
        height,
        pixels: fitted.into_raw(),
    })
}
/// Fit a reference as it is decoded, retaining the legacy native preparation for `stretch`.
/// Streaming this step avoids holding every full-resolution source and every fitted copy at once.
pub(super) fn fit_reference_image(
    source: Image,
    width: u32,
    height: u32,
    mode: &str,
) -> WorkerResult<Image> {
    if fit_mode(mode).is_none() {
        Ok(source)
    } else {
        fit_engine_image(source, width, height, mode)
    }
}
/// Ordered references share framing in Edit, Character and reference-guided generation.
/// Legacy `stretch` requests retain their model-native preparation.
#[cfg(any(target_os = "macos", test))]
pub(super) fn fit_edit_references(
    references: Vec<Image>,
    request: &ImageRequest,
    width: u32,
    height: u32,
) -> WorkerResult<Vec<Image>> {
    if fit_mode(&request.fit_mode).is_none() {
        return Ok(references);
    }
    references
        .into_iter()
        .map(|image| fit_reference_image(image, width, height, &request.fit_mode))
        .collect()
}
pub(super) fn fit_rgba_reference(
    source: gen_core::RgbaImage,
    width: u32,
    height: u32,
    mode: &str,
) -> WorkerResult<gen_core::RgbaImage> {
    let Some(mode) = fit_mode(mode) else {
        return Ok(source);
    };
    let fit = FitGeometry::new((source.width, source.height), (width, height), mode)
        .map_err(fit_error)?;
    Ok(gen_core::RgbaImage {
        width,
        height,
        pixels: fit.apply(&source.pixels, 4).map_err(fit_error)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_images_honor_fit_in_every_image_mode() {
        for mode in [
            "edit_image",
            "character_image",
            "image_to_image",
            "text_to_image",
        ] {
            for fit in ["crop", "pad"] {
                let payload = serde_json::json!({"projectId":"p","model":"qwen_image_2_1",
                    "mode":mode,"width":8,"height":8,"fitMode":fit});
                let payload = payload.as_object().unwrap();
                let request = ImageRequest::from_resolved(payload, payload).unwrap();
                let source = Image {
                    width: 12,
                    height: 8,
                    pixels: vec![93; 12 * 8 * 3],
                };
                let images =
                    fit_edit_references(vec![source.clone(), source], &request, 8, 8).unwrap();
                assert_eq!(images.len(), 2);
                for image in images {
                    assert_eq!((image.width, image.height), (8, 8));
                    assert_eq!(image.pixels[0], if fit == "crop" { 93 } else { 0 });
                    assert_eq!(image.pixels[(4 * 8 + 4) * 3], 93);
                }
            }
        }
    }

    #[test]
    fn alpha_uses_the_same_framing_and_pad_bars_are_opaque() {
        let source = gen_core::RgbaImage {
            width: 12,
            height: 8,
            pixels: [90, 60, 200, 128].repeat(12 * 8),
        };
        for mode in ["crop", "pad"] {
            let image = fit_rgba_reference(source.clone(), 8, 8, mode).unwrap();
            assert_eq!((image.width, image.height), (8, 8));
            if mode == "pad" {
                assert_eq!(&image.pixels[..4], &[0, 0, 0, 255]);
            }
            assert_eq!(image.pixels[(4 * 8 + 4) * 4 + 3], 128);
        }
    }
}
