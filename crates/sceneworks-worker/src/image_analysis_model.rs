//! Run a verified, locally installed image classifier with the ONNX Runtime CPU provider.
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use image::RgbImage;
use ort::session::Session;
use ort::value::{Tensor, TensorElementType};

use crate::cache_thread::{get_or_load, lock_resetting, Fingerprint};
use crate::{model_io, WorkerError, WorkerResult};

/// The input transform and output contract established by a model's reference implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageAnalysisProfile {
    /// Resize the short edge to 440, center crop to 384, ImageNet RGB normalization, one AI logit.
    ImageNet384,
    /// Resize to 224 square, normalize RGB by 0.5, softmax with FAKE at class index 1.
    ViT224,
}

impl ImageAnalysisProfile {
    fn side(self) -> usize {
        match self {
            Self::ImageNet384 => 384,
            Self::ViT224 => 224,
        }
    }

    fn accepts_input_shape(self, shape: &[i64]) -> bool {
        let side = self.side() as i64;
        let expected = [1, 3, side, side];
        // ORT represents ONNX dimension parameters as -1. CIFAKE declares all
        // four axes symbolically. The actual input is always the fixed NCHW
        // tensor constructed by score for this profile.
        shape.len() == expected.len()
            && shape
                .iter()
                .zip(expected)
                .all(|(&actual, expected)| actual == -1 || actual == expected)
    }

    fn probability(self, shape: &[i64], logits: &[f32]) -> WorkerResult<f64> {
        if !logits.iter().all(|logit| logit.is_finite()) {
            return Err(engine_error("model returned a non-finite logit"));
        }
        let margin = match (self, shape, logits) {
            (Self::ImageNet384, [] | [1] | [1, 1], [ai]) => f64::from(*ai),
            (Self::ViT224, [1, 2], [real, fake]) => f64::from(*fake) - f64::from(*real),
            _ => return Err(engine_error(format!("unexpected output shape {shape:?}"))),
        };
        Ok(sigmoid(margin))
    }
}

fn engine_error(detail: impl std::fmt::Display) -> WorkerError {
    WorkerError::Engine(format!("image analysis CPU inference: {detail}"))
}

fn sigmoid(margin: f64) -> f64 {
    let exp = (-margin.abs()).exp();
    if margin >= 0.0 {
        1.0 / (1.0 + exp)
    } else {
        exp / (1.0 + exp)
    }
}

struct CachedModel<T> {
    path: PathBuf,
    fingerprint: Fingerprint,
    profile: ImageAnalysisProfile,
    session: T,
}

// Shared by single and paired requests. Most recently used at the back.
static MODELS: Mutex<VecDeque<CachedModel<Session>>> = Mutex::new(VecDeque::new());

fn resident<'a, T>(
    cache: &'a mut VecDeque<CachedModel<T>>,
    model_path: &Path,
    profile: ImageAnalysisProfile,
    load: impl FnOnce(&Path, ImageAnalysisProfile) -> WorkerResult<T>,
) -> WorkerResult<&'a mut T> {
    let absolute = std::path::absolute(model_path)?;
    let (Some(directory), Some(name)) = (absolute.parent(), absolute.file_name()) else {
        return Err(engine_error("expected an installed ONNX model file"));
    };
    let path = directory.canonicalize()?.join(name);
    let fingerprint = Fingerprint::of(&path);
    if let Some(index) = cache
        .iter()
        .position(|entry| entry.path == path && entry.profile == profile)
    {
        let entry = cache.remove(index).expect("found resident model");
        if fingerprint != Fingerprint::Unavailable && entry.fingerprint == fingerprint {
            cache.push_back(entry);
            return Ok(&mut cache.back_mut().expect("restored resident model").session);
        }
    }
    if cache.len() == 2 {
        cache.pop_front();
    }
    let session = load(&path, profile)?;
    cache.push_back(CachedModel {
        path,
        fingerprint,
        profile,
        session,
    });
    Ok(&mut cache.back_mut().expect("inserted resident model").session)
}

fn image_tensor(rgb: &RgbImage, profile: ImageAnalysisProfile) -> WorkerResult<Tensor<f32>> {
    let side = profile.side();
    Tensor::from_array(([1, 3, side, side], prepare(rgb, profile)?)).map_err(engine_error)
}

fn predict(
    session: &mut Session,
    profile: ImageAnalysisProfile,
    tensor: &Tensor<f32>,
) -> WorkerResult<f64> {
    let output = session.run(ort::inputs![tensor]).map_err(engine_error)?;
    let (shape, logits) = output[0]
        .try_extract_tensor::<f32>()
        .map_err(engine_error)?;
    profile.probability(shape, logits)
}

/// Return the AI probability for one locally installed model.
pub fn score(
    model_path: &Path,
    profile: ImageAnalysisProfile,
    rgb: &RgbImage,
) -> WorkerResult<f64> {
    let mut cache = lock_resetting(&MODELS, VecDeque::clear);
    let session = resident(&mut cache, model_path, profile, load)?;
    predict(session, profile, &image_tensor(rgb, profile)?)
}

/// Return a weighted-logit probability for two verified ImageNet384 models.
/// The second model receives the complement of first_weight. Check cancellation
/// at phase boundaries, including after each synchronous ORT call.
pub fn score_pair(
    model_paths: [&Path; 2],
    first_weight: f64,
    rgb: &RgbImage,
    mut check_cancelled: impl FnMut() -> WorkerResult<()>,
) -> WorkerResult<f64> {
    check_cancelled()?;
    let mut cache = lock_resetting(&MODELS, VecDeque::clear);
    let profile = ImageAnalysisProfile::ImageNet384;
    let mut tensor = None;
    blend(first_weight, |index| {
        check_cancelled()?;
        let session = resident(&mut cache, model_paths[index], profile, load)?;
        check_cancelled()?;
        // Only create the ORT tensor after the first session has verified the
        // dynamic library. The second forward borrows that same tensor.
        let input = get_or_load(&mut tensor, |_| true, || image_tensor(rgb, profile))?;
        check_cancelled()?;
        let probability = predict(session, profile, input)?;
        check_cancelled()?;
        Ok(100.0 * probability)
    })
}

fn blend(
    first_weight: f64,
    mut component_score: impl FnMut(usize) -> WorkerResult<f64>,
) -> WorkerResult<f64> {
    if !(0.0..=1.0).contains(&first_weight) {
        return Err(engine_error("invalid image classifier weight"));
    }
    let mut total = 0.0;
    for (index, weight) in [first_weight, 1.0 - first_weight].into_iter().enumerate() {
        if weight > 0.0 {
            total += weight * confirmation_logit(component_score(index)?)?;
        }
    }
    Ok(sigmoid(total))
}

fn confirmation_logit(score: f64) -> WorkerResult<f64> {
    if !(0.0..=100.0).contains(&score) {
        return Err(engine_error("invalid image classifier score"));
    }
    // Reproduce the confirmation study's component score scale and clipping,
    // including saturated predictions. Raw ONNX logits are not clipped.
    const EPS: f64 = 1e-12;
    let p = (score / 100.0).clamp(EPS, 1.0 - EPS);
    Ok((p / (1.0 - p)).ln())
}

fn load(path: &Path, profile: ImageAnalysisProfile) -> WorkerResult<Session> {
    // init_from reports missing/incompatible libraries as errors. The implicit load in
    // Session::builder panics instead. Keep the process's established environment options.
    let library = std::env::var_os("ORT_DYLIB_PATH")
        .filter(|path| !path.is_empty())
        .unwrap_or_else(|| {
            format!(
                "{}onnxruntime{}",
                std::env::consts::DLL_PREFIX,
                std::env::consts::DLL_SUFFIX
            )
            .into()
        });
    let _environment = ort::init_from(PathBuf::from(library)).map_err(engine_error)?;
    let builder = Session::builder()
        .map_err(engine_error)?
        .with_no_environment_execution_providers()
        .map_err(engine_error)?
        .with_execution_providers([ort::ep::CPU::default()
            .with_arena_allocator(true)
            .build()
            .error_on_failure()])
        .map_err(engine_error)?
        .with_intra_threads(2)
        .map_err(engine_error)?
        .with_inter_threads(1)
        .map_err(engine_error)?;
    // Keep the qualified CPU numerics on Apple Silicon with SME acceleration.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let builder = builder
        .with_config_entry("mlas.disable_kleidiai", "1")
        .map_err(engine_error)?;
    let session = model_io::ort_session(builder, path, model_io::OnnxStorage::SingleFile)?;
    let ([input], [output]) = (session.inputs(), session.outputs()) else {
        return Err(engine_error(
            "expected one image input and one logits output",
        ));
    };
    let shape = input.dtype().tensor_shape().map(|shape| &shape[..]);
    if input.dtype().tensor_type() != Some(TensorElementType::Float32)
        || !shape.is_some_and(|dims| profile.accepts_input_shape(dims))
        || output.dtype().tensor_type() != Some(TensorElementType::Float32)
    {
        return Err(engine_error(format!(
            "unexpected model signature: {:?} -> {:?}",
            input.dtype(),
            output.dtype()
        )));
    }
    Ok(session)
}

fn prepare(image: &RgbImage, profile: ImageAnalysisProfile) -> WorkerResult<Vec<f32>> {
    let (w, h) = image.dimensions();
    let short = u64::from(w.min(h));
    if short == 0 {
        return Err(WorkerError::InvalidPayload(
            "empty image for CPU inference".into(),
        ));
    }
    let side = profile.side();
    let (width, height, mean, std) = match profile {
        ImageAnalysisProfile::ImageNet384 => (
            u64::from(w) * 440 / short,
            u64::from(h) * 440 / short,
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        ),
        ImageAnalysisProfile::ViT224 => (224, 224, [0.5; 3], [0.5; 3]),
    };
    let horizontal = axis(w, width, side);
    let vertical = axis(h, height, side);
    let plane = side * side;
    let mut chw = vec![0.0; 3 * plane];
    let mut row = vec![[0_i64; 3]; side];
    for (y, filter) in vertical.iter().enumerate() {
        row.fill([0; 3]);
        for (sy, wy) in filter.taps() {
            for (x, filter) in horizontal.iter().enumerate() {
                let mut sum = [0_i64; 3];
                for (sx, wx) in filter.taps() {
                    let rgb = image.get_pixel(sx, sy).0;
                    for (sum, value) in sum.iter_mut().zip(rgb) {
                        *sum += i64::from(value) * wx;
                    }
                }
                for (acc, sum) in row[x].iter_mut().zip(sum) {
                    *acc += i64::from(round_channel(sum)) * wy;
                }
            }
        }
        for (x, pixel) in row.iter().enumerate() {
            for c in 0..3 {
                chw[c * plane + y * side + x] =
                    (f32::from(round_channel(pixel[c])) / 255.0 - mean[c]) / std[c];
            }
        }
    }
    Ok(chw)
}

// Pillow's RGB bilinear resize rounds to 8 bits after each separable pass.
// Compute only samples inside the final crop so even wide panoramas never
// allocate an intermediate sized to a 440-pixel short edge.
const UNIT: i64 = 1 << 22;

fn round_channel(sum: i64) -> u8 {
    ((sum + UNIT / 2) / UNIT).clamp(0, 255) as u8
}

struct Filter {
    first: u32,
    weights: Vec<i64>,
}

impl Filter {
    fn taps(&self) -> impl Iterator<Item = (u32, i64)> + '_ {
        (self.first..).zip(self.weights.iter().copied())
    }
}

fn axis(source: u32, resized: u64, crop: usize) -> Vec<Filter> {
    let offset = ((resized - crop as u64) as f64 * 0.5).round_ties_even();
    let scale = f64::from(source) / resized as f64;
    let support = scale.max(1.0);
    (0..crop)
        .map(|index| {
            let center = (offset + index as f64 + 0.5) * scale;
            let first = (center - support + 0.5) as u32;
            let end = ((center + support + 0.5) as u32).min(source);
            let weight = |i: u32| (1.0 - ((f64::from(i) + 0.5 - center) / support).abs()).max(0.0);
            let total: f64 = (first..end).map(weight).sum();
            let weights = (first..end)
                .map(|i| (weight(i) / total * UNIT as f64).round() as i64)
                .collect();
            Filter { first, weights }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;
    use sha2::{Digest, Sha256};

    #[test]
    fn weighted_scores_match_confirmation_including_saturated_predictions() {
        // Golden probabilities are confirm.py blend results on its 0-100 input scale.
        for (scores, expected) in [
            ([100.0, 0.0], 0.000999009278205707),
            ([0.0, 100.0], 0.9990010127995206),
            ([0.0, 0.0], 1.0000000000000028e-12),
            ([100.0, 100.0], 0.999999999999),
            ([37.5, 82.25], 0.682828601631481),
            ([50.0, 50.0], 0.5),
        ] {
            let probability = blend(0.375, |index| Ok(scores[index])).unwrap();
            assert!(
                (probability - expected).abs() <= 3e-15 * expected,
                "{scores:?}: {probability}"
            );
        }
        for invalid in [f64::NAN, f64::INFINITY, -1.0, 101.0] {
            assert!(blend(0.5, |_| Ok(invalid)).is_err());
        }
        for invalid in [f64::NAN, f64::INFINITY, -0.01, 1.01] {
            assert!(blend(invalid, |_| panic!("no forward for invalid weight")).is_err());
        }
        for (weight, only) in [(0.0, 1), (1.0, 0)] {
            let result = blend(weight, |index| {
                assert_eq!(index, only);
                Ok(50.0)
            })
            .unwrap();
            assert_eq!(result, 0.5);
        }
    }

    #[test]
    fn stopped_pair_does_not_load_a_model_or_return_a_partial_score() {
        let missing = Path::new("no-model");
        assert!(matches!(
            score_pair([missing; 2], 0.375, &RgbImage::new(0, 0), || Err(
                WorkerError::Canceled("stopped".into())
            )),
            Err(WorkerError::Canceled(_))
        ));
        assert!(matches!(
            blend(0.375, |index| if index == 0 {
                Ok(20.0)
            } else {
                Err(WorkerError::Canceled("stopped".into()))
            }),
            Err(WorkerError::Canceled(_))
        ));
    }

    #[test]
    fn two_resident_sessions_survive_repeated_pair_and_single_calls() {
        let directory = tempfile::tempdir().unwrap();
        let paths = ["a", "b", "c"].map(|name| directory.path().join(name));
        for path in &paths {
            std::fs::write(path, b"original").unwrap();
        }
        let mut cache = VecDeque::new();
        let mut loads = 0;
        let mut request = |index: usize| {
            let result = *resident(
                &mut cache,
                &paths[index],
                ImageAnalysisProfile::ImageNet384,
                |_, _| {
                    loads += 1;
                    Ok(loads)
                },
            )
            .unwrap();
            assert!(cache.len() <= 2);
            result
        };
        assert_eq!(
            [request(0), request(1), request(0), request(1), request(1)],
            [1, 2, 1, 2, 2]
        );
        std::fs::write(&paths[1], b"reinstalled").unwrap();
        assert_eq!(
            [request(1), request(0), request(2), request(0), request(1)],
            [3, 1, 4, 1, 5]
        );
    }

    #[test]
    fn reference_rgb_transforms_match_pillow() {
        // Whole NCHW f32 tensors from scripts/image_analysis/models.py using Pillow
        // 11.3 / NumPy 1.26. Covers scaling up/down, aspect ratio and odd center crops.
        for (profile, w, h, expected) in [
            (
                ImageAnalysisProfile::ImageNet384,
                517,
                631,
                "34eda67cf85dfe5ac7a82941854ec49e4aea9dd36504e0b58ee4ec19be18e78a",
            ),
            (
                ImageAnalysisProfile::ImageNet384,
                7,
                9,
                "5d627a2d995faeb5c4ed6375186c8bf0def5b5ce583fca2ae29ff72bdec1b90b",
            ),
            (
                ImageAnalysisProfile::ViT224,
                801,
                593,
                "4c5d116e133cce0d29d95cb4929b883a320c7610f02dc7cdc73048f75cb6f06d",
            ),
            (
                ImageAnalysisProfile::ViT224,
                13,
                4,
                "5d47d963623a4124fa94ba35c97a716947877462c9323e37c9f092d8cd35f006",
            ),
        ] {
            let image = RgbImage::from_fn(w, h, |x, y| {
                Rgb([
                    (13 * x + 17 * y) as u8,
                    (x ^ y) as u8,
                    (7 * x + 11 * y + x * y) as u8,
                ])
            });
            let mut hash = Sha256::new();
            for pixel in prepare(&image, profile).unwrap() {
                hash.update(pixel.to_le_bytes());
            }
            assert_eq!(
                format!("{:x}", hash.finalize()),
                expected,
                "{profile:?} {w}x{h}"
            );
        }
    }

    #[test]
    fn accepts_symbolic_cifake_axes_and_checks_every_concrete_axis() {
        let profile = ImageAnalysisProfile::ViT224;
        assert!(profile.accepts_input_shape(&[-1, -1, -1, -1]));
        assert!(profile.accepts_input_shape(&[1, 3, -1, 224]));
        assert!(profile.accepts_input_shape(&[1, 3, 224, 224]));
        for wrong in [
            &[1, 3, 224][..],
            &[2, 3, 224, 224],
            &[1, 4, 224, 224],
            &[1, 3, 384, 224],
            &[1, 3, 224, 384],
            &[1, 3, -2, -1],
        ] {
            assert!(!profile.accepts_input_shape(wrong), "{wrong:?}");
        }
    }

    #[test]
    fn validates_logits_before_exposing_a_probability() {
        let single = ImageAnalysisProfile::ImageNet384;
        let pair = ImageAnalysisProfile::ViT224;
        assert_eq!(single.probability(&[1, 1], &[-1000.0]).unwrap(), 0.0);
        assert_eq!(pair.probability(&[1, 2], &[-1000.0, 1000.0]).unwrap(), 1.0);
        assert_eq!(pair.probability(&[1, 2], &[99.0, 99.0]).unwrap(), 0.5);
        assert!(pair.probability(&[2, 1], &[0.0, 1.0]).is_err());
        assert!(single.probability(&[1], &[f32::NAN]).is_err());
    }
}
