use std::io::{Read, Seek};

use exr::{
    image::read::{
        image::ReadLayers, layers::ReadChannels, read, specific_channels::ReadSpecificChannel,
    },
    math::Vec2,
    meta::attribute::Text,
};
use image::{
    error::{DecodingError, ImageFormatHint, LimitError, LimitErrorKind},
    ImageError, ImageFormat, ImageResult, Rgb, RgbImage,
};

use super::{composite_on_gray, MAX_SOURCE_BYTES, SOURCE_LIMITS};

pub(super) fn decode(source: impl Read + Seek) -> ImageResult<RgbImage> {
    let reader = exr::block::read(source, false).map_err(decode_error)?;
    let first = reader
        .headers()
        .first()
        .ok_or_else(|| decode_error("OpenEXR is missing a display window"))?;
    let display = first.shared_attributes.display_window;
    let (width, height) = check_window(display.size)?;
    let mut total_bytes = 0u64;
    for header in reader.headers() {
        let (layer_width, layer_height) = check_window(header.layer_size)?;
        // Bound the decompressed samples and the chunk offset tables, including layers discarded
        // by the RGB reader. The decoder reads only the largest resolution of the selected layer.
        total_bytes = total_bytes
            .saturating_add(
                (u64::from(layer_width) * u64::from(layer_height))
                    .saturating_mul(header.channels.bytes_per_pixel as u64),
            )
            .saturating_add((header.chunk_count as u64).saturating_mul(8));
        // EXR processes these expanded samples block by block, rather than allocating them
        // together. Allow four float channels at the full 64 Mi-pixel envelope plus offsets.
        if total_bytes > MAX_SOURCE_BYTES as u64 {
            return Err(ImageError::Limits(LimitError::from_kind(
                LimitErrorKind::InsufficientMemory,
            )));
        }
    }

    let rgb = ["R", "G", "B"].map(Text::from);
    let has_color = reader.headers().iter().any(|header| {
        !header.deep
            && rgb
                .iter()
                .all(|name| header.channels.find_index_of_channel(name).is_some())
    });
    let largest = read().no_deep_data().largest_resolution_level();
    let (data, position) = if has_color {
        let layer = largest
            .rgba_channels(
                |size, _| RgbImage::new(size.width() as u32, size.height() as u32),
                |pixels, position, (r, g, b, a): (f32, f32, f32, f32)| {
                    write_pixel(pixels, position, [r, g, b], a);
                },
            )
            .first_valid_layer()
            .all_attributes()
            .non_parallel()
            .from_chunks(reader)
            .map_err(decode_error)?
            .layer_data;
        (layer.channel_data.pixels, layer.attributes.layer_position)
    } else {
        let y = Text::from("Y");
        let alternate_chroma = ["RY", "BY"].map(Text::from);
        if reader
            .headers()
            .iter()
            .find(|header| !header.deep && header.channels.find_index_of_channel(&y).is_some())
            .is_some_and(|header| {
                alternate_chroma
                    .iter()
                    .any(|name| header.channels.find_index_of_channel(name).is_some())
            })
        {
            return Err(decode_error(
                "OpenEXR luminance/chroma channels are unsupported",
            ));
        }
        let layer = largest
            .specific_channels()
            .required("Y")
            .optional("A", 1.0_f32)
            .collect_pixels(
                |size, _| RgbImage::new(size.width() as u32, size.height() as u32),
                |pixels, position, (y, a): (f32, f32)| {
                    write_pixel(pixels, position, [y; 3], a);
                },
            )
            .first_valid_layer()
            .all_attributes()
            .non_parallel()
            .from_chunks(reader)
            .map_err(decode_error)?
            .layer_data;
        (layer.channel_data.pixels, layer.attributes.layer_position)
    };
    let offset_x = i64::from(position.x()) - i64::from(display.position.x());
    let offset_y = i64::from(position.y()) - i64::from(display.position.y());
    if (offset_x, offset_y) == (0, 0) && data.dimensions() == (width, height) {
        return Ok(data);
    }
    // EXR can store a crop with a nonzero origin. Align it to the display window instead of
    // treating the crop itself as the image. Pixels outside the data window are black.
    Ok(RgbImage::from_fn(width, height, |x, y| {
        let x = i64::from(x) - offset_x;
        let y = i64::from(y) - offset_y;
        if (0..i64::from(data.width())).contains(&x) && (0..i64::from(data.height())).contains(&y) {
            *data.get_pixel(x as u32, y as u32)
        } else {
            Rgb([0; 3])
        }
    }))
}

fn check_window(size: Vec2<usize>) -> ImageResult<(u32, u32)> {
    let (width, height) = (size.width(), size.height());
    if width == 0
        || height == 0
        || width > SOURCE_LIMITS.max_width as usize
        || height > SOURCE_LIMITS.max_height as usize
        || width as u64 * height as u64 > SOURCE_LIMITS.max_pixels
    {
        return Err(ImageError::Limits(LimitError::from_kind(
            LimitErrorKind::DimensionError,
        )));
    }
    Ok((width as u32, height as u32))
}

fn write_pixel(pixels: &mut RgbImage, position: Vec2<usize>, samples: [f32; 3], alpha: f32) {
    // OpenEXR is scene-linear and conventionally premultiplied. Apply the same fixed per-channel
    // Reinhard/sRGB curve used for EXR previews, ignoring optional color and exposure metadata.
    let alpha = alpha.clamp(0.0, 1.0);
    let pixel = if alpha > 0.0 {
        let rgb = samples.map(|sample| display_sample(sample / alpha));
        composite_on_gray(rgb, (255.0 * alpha + 0.5) as u8)
    } else {
        Rgb([128; 3])
    };
    pixels.put_pixel(position.x() as u32, position.y() as u32, pixel);
}

fn display_sample(linear: f32) -> u8 {
    let linear = if linear.is_finite() {
        linear.max(0.0)
    } else {
        0.0
    };
    let mapped = linear / (1.0 + linear);
    let srgb = if mapped <= 0.0031308 {
        12.92 * mapped
    } else {
        1.055 * mapped.powf(1.0 / 2.4) - 0.055
    };
    (255.0 * srgb + 0.5) as u8
}

fn decode_error(error: impl ToString) -> ImageError {
    ImageError::Decoding(DecodingError::new(
        ImageFormatHint::Exact(ImageFormat::OpenExr),
        error.to_string(),
    ))
}
