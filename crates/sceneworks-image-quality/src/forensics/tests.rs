use std::io::Cursor;

use image::{
    codecs::png::PngEncoder, DynamicImage, ImageDecoder, ImageEncoder, ImageError, ImageReader,
};

use super::*;

fn encode(image: &DynamicImage, format: ImageFormat) -> Vec<u8> {
    let mut bytes = Cursor::new(Vec::new());
    image.write_to(&mut bytes, format).unwrap();
    bytes.into_inner()
}

fn fixture() -> RgbImage {
    RgbImage::from_fn(37, 29, |x, y| {
        Rgb([
            ((x * 23 + y * 11) % 256) as u8,
            ((x * 7 + y * 59) % 256) as u8,
            ((x * 139 + y * 13) % 256) as u8,
        ])
    })
}

// Big-endian EXIF IFD0 containing both orientation=6 and a software tag.
const EXIF: &[u8] =
    b"MM\0\x2a\0\0\0\x08\0\x02\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\x01\x31\0\x02\0\0\0\x04tag\0\0\0\0\0";

#[test]
fn embedded_exif_does_not_change_jpeg_or_png_pixels_or_diagnostics() {
    let image = fixture();
    let plain = encode(&DynamicImage::ImageRgb8(image.clone()), ImageFormat::Jpeg);
    let mut jpeg = plain.clone();
    let mut segment = [0xff, 0xe1].to_vec();
    segment.extend_from_slice(&((EXIF.len() + 8) as u16).to_be_bytes());
    segment.extend_from_slice(b"Exif\0\0");
    segment.extend_from_slice(EXIF);
    jpeg.splice(2..2, segment);

    let mut png = Vec::new();
    let mut encoder = PngEncoder::new(&mut png);
    encoder.set_exif_metadata(EXIF.to_vec()).unwrap();
    encoder
        .write_image(
            image.as_raw(),
            image.width(),
            image.height(),
            image::ExtendedColorType::Rgb8,
        )
        .unwrap();

    for (embedded, stripped) in [
        (jpeg, plain),
        (
            png,
            encode(&DynamicImage::ImageRgb8(image.clone()), ImageFormat::Png),
        ),
    ] {
        let mut decoder = ImageReader::new(Cursor::new(&embedded))
            .with_guessed_format()
            .unwrap()
            .into_decoder()
            .unwrap();
        assert_eq!(
            decoder.orientation().unwrap(),
            image::metadata::Orientation::Rotate90
        );
        assert_eq!(decoder.exif_metadata().unwrap().as_deref(), Some(EXIF));
        let tagged = ForensicSource::decode(&embedded).unwrap();
        let untagged = ForensicSource::decode(&stripped).unwrap();
        assert_eq!(tagged.pixels().dimensions(), image.dimensions());
        assert_eq!(tagged.pixels(), untagged.pixels());
        assert_eq!(
            tagged.diagnostics().unwrap(),
            untagged.diagnostics().unwrap()
        );
    }
}

#[test]
fn equivalent_rasters_only_recompress_jpeg_for_ela() {
    let source_jpeg = encode(&DynamicImage::ImageRgb8(fixture()), ImageFormat::Jpeg);
    let jpeg = ForensicSource::decode(&source_jpeg).unwrap();

    let source_png = encode(
        &DynamicImage::ImageRgb8(jpeg.pixels().clone()),
        ImageFormat::Png,
    );
    let png = ForensicSource::decode(&source_png).unwrap();
    assert_eq!(png.pixels(), jpeg.pixels());

    let png = png.diagnostics().unwrap();
    let diagnostics = jpeg.diagnostics().unwrap();
    assert_eq!(png.residual_overlay, diagnostics.residual_overlay);
    assert_eq!(png.fft_spectrum, diagnostics.fft_spectrum);
    assert!(png.jpeg_ela.is_none());
    let jpeg_ela = diagnostics.jpeg_ela.unwrap();
    assert_eq!(jpeg_ela.dimensions(), jpeg.pixels().dimensions());

    // Pin the diagnostic to a real JPEG round trip instead of a filter that happens to be nonzero.
    let mut recompressed = Vec::new();
    JpegEncoder::new_with_quality(&mut recompressed, 90)
        .encode_image(jpeg.pixels())
        .unwrap();
    let recompressed = image::load_from_memory(&recompressed).unwrap().into_rgb8();
    let mut changed = false;
    for (x, y, difference) in jpeg_ela.enumerate_pixels() {
        let expected = jpeg
            .pixels()
            .get_pixel(x, y)
            .0
            .into_iter()
            .zip(recompressed.get_pixel(x, y).0)
            .map(|(original, reencoded)| original.abs_diff(reencoded))
            .max()
            .unwrap();
        assert_eq!(difference.0, [expected.saturating_mul(8)]);
        changed |= expected != 0;
    }
    assert!(changed, "fixture must have nonzero recompression error");
}

#[test]
fn other_native_still_formats_produce_no_ela() {
    for format in [
        ImageFormat::Bmp,
        ImageFormat::Gif,
        ImageFormat::Tiff,
        ImageFormat::WebP,
    ] {
        let pixels = fixture();
        let source =
            ForensicSource::decode(&encode(&DynamicImage::ImageRgb8(pixels.clone()), format))
                .unwrap();
        assert_eq!(source.pixels().dimensions(), pixels.dimensions());
        let diagnostics = source.diagnostics().unwrap();
        assert_eq!(
            diagnostics.residual_overlay.dimensions(),
            pixels.dimensions()
        );
        assert_eq!(diagnostics.fft_spectrum.dimensions(), pixels.dimensions());
        assert!(diagnostics.jpeg_ela.is_none(), "{format:?}");
    }
}

#[test]
fn alpha_composition_keeps_the_source_grid() {
    let pixels = RgbaImage::from_fn(9, 5, |x, y| {
        if (x, y) == (2, 3) {
            Rgba([255, 0, 128, 128])
        } else {
            Rgba([0, 50, 255, 0])
        }
    });
    let bytes = encode(&DynamicImage::ImageRgba8(pixels), ImageFormat::Png);
    let source = ForensicSource::decode(&bytes).unwrap();
    assert_eq!(source.pixels().dimensions(), (9, 5));
    assert_eq!(source.pixels().get_pixel(0, 0).0, [128, 128, 128]);
    assert_eq!(source.pixels().get_pixel(2, 3).0, [192, 64, 128]);
    let overlay = source.diagnostics().unwrap().residual_overlay;
    assert_eq!(overlay.dimensions(), (9, 5));
    assert!(overlay.get_pixel(2, 3).0[3] > overlay.get_pixel(2, 2).0[3]);
    assert_eq!(overlay.get_pixel(6, 1).0[3], 0);
}

#[test]
fn constant_images_have_zero_residual_and_only_centered_dc() {
    for (w, h) in [(1, 1), (8, 4), (11, 7)] {
        let pixels = RgbImage::from_pixel(w, h, Rgb([200, 200, 200]));
        let overlay = high_pass_overlay(&pixels);
        assert!(overlay.pixels().all(|pixel| pixel.0[3] == 0));
        let spectrum = fft_spectrum(&pixels);
        for (x, y, pixel) in spectrum.enumerate_pixels() {
            if (x, y) == (w / 2, h / 2) {
                assert!(pixel.0[0] > 230, "DC should be centered and visible");
            } else {
                assert_eq!(pixel.0, [0], "{w}×{h} ({x}, {y})");
            }
        }
    }
}

#[test]
fn fft_resolves_frequencies_in_both_axes() {
    let raster = RgbImage::from_fn(12, 10, |x, y| {
        let x_pattern = [60, 0, -60, 0][x as usize % 4];
        let y_pattern = [30, -30][y as usize % 2];
        Rgb([(128 + x_pattern + y_pattern) as u8; 3])
    });
    let spectrum = fft_spectrum(&raster);
    assert_eq!(spectrum.dimensions(), (12, 10));
    assert_eq!(spectrum.get_pixel(3, 5), spectrum.get_pixel(9, 5));
    assert_eq!(spectrum.get_pixel(3, 5), spectrum.get_pixel(6, 0));
    for (x, y, pixel) in spectrum.enumerate_pixels() {
        let has_energy = [(6, 5), (3, 5), (9, 5), (6, 0)].contains(&(x, y));
        assert_eq!(pixel.0[0] > 0, has_energy, "({x}, {y})");
    }
}

#[test]
fn fft_display_shows_faint_patterns_separately_from_mean_brightness() {
    let raster = RgbImage::from_fn(16, 16, |x, y| {
        let base = if x % 2 == 0 { 192 } else { 191 };
        if y % 2 == 0 {
            Rgb([base; 3])
        } else {
            // This RGB change shifts luma by only 0.004.
            Rgb([base + 1, base, base - 3])
        }
    });
    let source =
        ForensicSource::decode(&encode(&DynamicImage::ImageRgb8(raster), ImageFormat::Png))
            .unwrap();
    let spectrum = source.diagnostics().unwrap().fft_spectrum;
    assert_eq!(spectrum.get_pixel(8, 8).0, [242], "mean brightness");
    assert!(spectrum.get_pixel(8, 0).0[0] >= 32, "faint pattern");
    assert_eq!(spectrum.get_pixel(0, 8).0, [255], "stronger pattern");
    assert_eq!(spectrum.get_pixel(3, 4).0, [0], "absent pattern");
}

#[test]
fn diagnostic_display_scales_to_source_and_keeps_original_pixels() {
    for (source_size, display_size) in [((2049, 19), (1024, 9)), ((1, 2301), (1, 1024))] {
        let (width, height) = source_size;
        let image = RgbImage::from_fn(width, height, |x, y| {
            Rgb(if x * 4 > width * 3 || y * 4 > height * 3 {
                [200; 3]
            } else {
                [0; 3]
            })
        });
        let source =
            ForensicSource::decode(&encode(&DynamicImage::ImageRgb8(image), ImageFormat::Jpeg))
                .unwrap();
        assert_eq!(source.pixels().dimensions(), source_size);
        let diagnostics = source.diagnostics().unwrap();
        assert_eq!(diagnostics.residual_overlay.dimensions(), display_size);
        assert_eq!(diagnostics.fft_spectrum.dimensions(), display_size);
        assert_eq!(diagnostics.jpeg_ela.unwrap().dimensions(), display_size);
    }
}

#[test]
fn rejects_huge_dimensions_and_names_bad_source_formats() {
    let too_wide = RgbImage::new(SOURCE_LIMITS.max_width + 1, 1);
    let bytes = encode(&DynamicImage::ImageRgb8(too_wide), ImageFormat::Png);
    let error = ForensicSource::decode(&bytes).unwrap_err();
    assert!(error.to_string().contains("dimensions exceed"), "{error}");

    let unknown = ForensicSource::decode(b"this is not an image").unwrap_err();
    assert!(
        unknown.to_string().contains("format is unknown"),
        "{unknown}"
    );
    let corrupt = ForensicSource::decode(b"\xff\xd8\xff\x00").unwrap_err();
    assert!(matches!(corrupt, ImageError::Decoding(_)), "{corrupt}");
    let heic = b"\0\0\0\x18ftypmif1\0\0\0\0heicmif1";
    let bad_heic = ForensicSource::decode(heic).unwrap_err();
    assert!(matches!(bad_heic, ImageError::Decoding(_)), "{bad_heic}");
    assert!(bad_heic.to_string().contains("HEIC/HEIF"), "{bad_heic}");
}

#[test]
fn openexr_uses_the_display_window_and_ignores_optional_metadata() {
    use exr::prelude::*;

    let encode_exr = |display_width, metadata| {
        let mut attrs = LayerAttributes::named("RGB");
        attrs.layer_position = Vec2(-3, 5);
        if metadata {
            attrs
                .other
                .insert(Text::from("orientation"), AttributeValue::I32(6));
            attrs
                .other
                .insert(Text::from("exposure"), AttributeValue::F32(10.0));
        }
        let layer = Layer::new(
            (3, 2),
            attrs,
            Encoding::SMALL_FAST_LOSSLESS,
            SpecificChannels::rgba(|Vec2(x, y)| match (x, y) {
                (0, 0) => (0.0_f32, 1.0_f32, 20.0_f32, 1.0_f32),
                (1, 0) => (8.0, 0.0, 0.0, 0.0),
                _ => (1.0, 0.0, 0.0, 0.5),
            }),
        );
        let mut image = Image::from_layer(layer);
        image.attributes.display_window = IntegerBounds::new((-5, 4), (display_width, 5));
        let mut bytes = Cursor::new(Vec::new());
        image
            .write()
            .non_parallel()
            .to_buffered(&mut bytes)
            .unwrap();
        bytes.into_inner()
    };

    let source = ForensicSource::decode(&encode_exr(9, false)).unwrap();
    let tagged = ForensicSource::decode(&encode_exr(9, true)).unwrap();
    assert_eq!(source.pixels(), tagged.pixels());
    assert_eq!(source.pixels().dimensions(), (9, 5));
    assert_eq!(source.pixels().get_pixel(0, 0).0, [0, 0, 0]);
    assert_eq!(source.pixels().get_pixel(2, 1).0, [0, 188, 250]);
    assert_eq!(source.pixels().get_pixel(3, 1).0, [128, 128, 128]);
    assert_eq!(source.pixels().get_pixel(4, 2).0, [171, 64, 64]);
    let diagnostics = source.diagnostics().unwrap();
    assert_eq!(diagnostics, tagged.diagnostics().unwrap());
    assert_eq!(diagnostics.residual_overlay.dimensions(), (9, 5));
    assert!(diagnostics.jpeg_ela.is_none());

    let oversized = encode_exr(SOURCE_LIMITS.max_width as usize + 1, false);
    assert!(matches!(
        ForensicSource::decode(&oversized).unwrap_err(),
        ImageError::Limits(_)
    ));
}

#[test]
#[ignore = "requires FFmpeg with AVIF and HEIF still-image decoding"]
fn avif_originals_decode_with_raw_orientation_and_alpha() {
    // The AVIF is a lossless 12×8 raster with a red sample at (2, 3), transparent blue around it,
    // and an irot property that would rotate the display 90° counterclockwise.
    let avif = ForensicSource::decode(include_bytes!("fixtures/rotated-alpha.avif")).unwrap();
    assert_eq!(avif.pixels().dimensions(), (12, 8));
    assert_eq!(avif.pixels().get_pixel(2, 3).0, [255, 0, 0]);
    assert_eq!(avif.pixels().get_pixel(0, 0).0, [128; 3]);
    let diagnostics = avif.diagnostics().unwrap();
    assert_eq!(diagnostics.residual_overlay.dimensions(), (12, 8));
    assert!(diagnostics.jpeg_ela.is_none());
}

#[test]
#[ignore = "requires FFmpeg with HEIF still-image decoding"]
fn single_heic_decodes_its_primary_raster() {
    let heic = ForensicSource::decode(include_bytes!("fixtures/opaque.heic")).unwrap();
    assert_eq!(heic.pixels().dimensions(), (12, 8));
    let [r, g, b] = heic.pixels().get_pixel(2, 3).0;
    assert!(r > 240 && g < 10 && b < 10, "expected red, got {r}/{g}/{b}");
    assert!(heic.diagnostics().unwrap().jpeg_ela.is_none());
}

#[test]
fn primary_heif_grid_descriptors_resolve_all_tiles() {
    let heif_grid::Layout::Grid(heif) =
        heif_grid::inspect(include_bytes!("fixtures/grid.heic")).unwrap()
    else {
        panic!("expected the tiled HEIC primary");
    };
    assert_eq!(heif.dimensions(), (1200, 900));
    assert_eq!(heif.max_tile_pixels(), 512 * 512);
    assert_eq!(
        heif.item_limits().collect::<Vec<_>>(),
        (1..=6).map(|item| (item, 512 * 512)).collect::<Vec<_>>()
    );

    let heif_grid::Layout::Grid(avif) =
        heif_grid::inspect(include_bytes!("fixtures/grid-alpha.avif")).unwrap()
    else {
        panic!("expected the tiled AVIF primary");
    };
    assert_eq!(avif.dimensions(), (240, 180));
    assert_eq!(avif.max_tile_pixels(), 80 * 90);
    assert!(avif.filter().contains("[color][alpha]alphamerge[out]"));
    assert!(matches!(
        heif_grid::inspect(include_bytes!("fixtures/opaque.heic")).unwrap(),
        heif_grid::Layout::Single { alpha: None, .. }
    ));
    let avif = include_bytes!("fixtures/rotated-alpha.avif");
    assert!(matches!(
        heif_grid::inspect(avif).unwrap(),
        heif_grid::Layout::Single {
            primary: 1,
            alpha: Some(2)
        }
    ));
    assert_eq!(heif_grid::avif_alpha_payload(avif, 2).unwrap().len(), 47);
}

#[test]
#[ignore = "requires FFmpeg with AVIF and HEIF still-image decoding"]
fn tiled_heif_originals_reconstruct_color_and_alpha() {
    let heic = ForensicSource::decode(include_bytes!("fixtures/grid.heic")).unwrap();
    assert_eq!(heic.pixels().dimensions(), (1200, 900));
    // Cross both stored 512-pixel tile boundaries, then sample the rightmost partial tile.
    for ((x, y), expected) in [
        ((100, 100), [255, 0, 0]),
        ((900, 100), [0, 255, 0]),
        ((100, 800), [0, 0, 255]),
        ((1150, 800), [240, 220, 0]),
    ] {
        let pixel = heic.pixels().get_pixel(x, y).0;
        assert!(
            pixel
                .into_iter()
                .zip(expected)
                .all(|(a, b)| a.abs_diff(b) <= 5),
            "HEIC pixel at {x}, {y}: {pixel:?}",
        );
    }
    assert_eq!(
        heic.diagnostics().unwrap().residual_overlay.dimensions(),
        (1024, 768)
    );

    let avif = ForensicSource::decode(include_bytes!("fixtures/grid-alpha.avif")).unwrap();
    assert_eq!(avif.pixels().dimensions(), (240, 180));
    assert_eq!(avif.pixels().get_pixel(27, 35).0, [255, 0, 0]);
    assert_eq!(avif.pixels().get_pixel(202, 35).0, [128; 3]);
    assert_eq!(avif.pixels().get_pixel(27, 140).0, [64, 64, 192]);
    assert_eq!(avif.pixels().get_pixel(202, 140).0, [240, 220, 0]);
    assert!(avif.diagnostics().unwrap().jpeg_ela.is_none());
}

#[test]
fn luminance_openexr_expands_to_rgb_with_optional_alpha() {
    use exr::prelude::*;

    let y_only = SpecificChannels::build()
        .with_channel("Y")
        .with_pixel_fn(|Vec2(x, _)| (if x == 4 { 1.0_f32 } else { 0.0_f32 },));
    let mut bytes = Cursor::new(Vec::new());
    Image::from_channels((16, 10), y_only)
        .write()
        .non_parallel()
        .to_buffered(&mut bytes)
        .unwrap();
    let source = ForensicSource::decode(bytes.get_ref()).unwrap();
    assert_eq!(source.pixels().dimensions(), (16, 10));
    assert_eq!(source.pixels().get_pixel(4, 3).0, [188; 3]);
    assert_eq!(source.pixels().get_pixel(7, 3).0, [0; 3]);

    let luminance_and_alpha = SpecificChannels::build()
        .with_channel("Y")
        .with_channel("A")
        .with_pixel_fn(|Vec2(x, _)| (0.5_f32, if x == 4 { 0.5_f32 } else { 0.0_f32 }));
    let mut bytes = Cursor::new(Vec::new());
    Image::from_channels((16, 10), luminance_and_alpha)
        .write()
        .non_parallel()
        .to_buffered(&mut bytes)
        .unwrap();
    let source = ForensicSource::decode(bytes.get_ref()).unwrap();
    assert_eq!(source.pixels().get_pixel(4, 3).0, [158; 3]);
    assert_eq!(source.pixels().get_pixel(7, 3).0, [128; 3]);
    assert!(source.diagnostics().unwrap().jpeg_ela.is_none());
}

#[test]
fn file_decoder_rewinds_and_preserves_pixels() {
    let pixels = fixture();
    for format in [ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::WebP] {
        let bytes = encode(&DynamicImage::ImageRgb8(pixels.clone()), format);
        let expected = ForensicSource::decode(&bytes).unwrap();
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(&bytes).unwrap();
        let decoded = ForensicSource::decode_file(file).unwrap();
        assert_eq!(expected.pixels(), decoded.pixels());
        assert_eq!(
            expected.diagnostics().unwrap(),
            decoded.diagnostics().unwrap()
        );
    }
}

#[test]
fn file_decoder_uses_the_checked_end_even_if_the_file_grows() {
    use std::io::{Read, SeekFrom};

    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(b"image").unwrap();
    let mut bounded = source_file::SourceFile::new(file.reopen().unwrap(), 5).unwrap();
    file.write_all(b"extra").unwrap();
    assert_eq!(bounded.seek(SeekFrom::End(0)).unwrap(), 5);
    bounded.rewind().unwrap();
    let mut original = Vec::new();
    bounded.read_to_end(&mut original).unwrap();
    assert_eq!(original, b"image");
    assert!(source_file::SourceFile::new(file.reopen().unwrap(), 5).is_err());
}

#[test]
#[ignore = "exercises full 8K source allocation"]
fn file_decoder_accepts_the_8k_still_envelope() {
    let source = RgbaImage::from_pixel(8192, 8192, Rgba([24, 48, 96, 255]));
    let mut file = tempfile::tempfile().unwrap();
    PngEncoder::new_with_quality(
        &mut file,
        image::codecs::png::CompressionType::Fast,
        image::codecs::png::FilterType::NoFilter,
    )
    .write_image(source.as_raw(), 8192, 8192, image::ExtendedColorType::Rgba8)
    .unwrap();
    drop(source);

    let source = ForensicSource::decode_file(file).unwrap();
    assert_eq!(source.pixels().dimensions(), (8192, 8192));
    assert_eq!(source.pixels().get_pixel(8191, 8191).0, [24, 48, 96]);
    let diagnostics = source.diagnostics().unwrap();
    assert_eq!(diagnostics.residual_overlay.dimensions(), (1024, 1024));
    assert_eq!(diagnostics.fft_spectrum.dimensions(), (1024, 1024));
}
