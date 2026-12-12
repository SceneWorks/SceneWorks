//! SW-F396 — the `image_dlss5` job end to end with a stand-in for the user's program.
//!
//! The stand-in is this test binary run again as a child process, so spawning, pipes, exit codes,
//! killing and the written files are all real. Only the pixels it produces are made up.

use super::*;
use image::{Rgba, RgbaImage};
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const MODE_ENV: &str = "SW_DLSS5_STAND_IN";
const IN_ENV: &str = "SW_DLSS5_STAND_IN_INPUT";
const OUT_ENV: &str = "SW_DLSS5_STAND_IN_OUTPUT";
const REAL_TOOL: &str = "real";

/// The child process. It is an ordinary empty test unless [`MODE_ENV`] is set.
#[test]
fn stand_in_tool() {
    let Ok(mode) = std::env::var(MODE_ENV) else {
        return;
    };
    let input = PathBuf::from(std::env::var(IN_ENV).unwrap());
    let out = PathBuf::from(std::env::var(OUT_ENV).unwrap());
    let save = |image: &RgbaImage| image.save(out.join("source.png_nr.png")).unwrap();
    let mut result = image::open(&input).unwrap().into_rgba8();
    match mode.as_str() {
        "ok" => {
            // Invert the picture and drop its transparency, which the job must put back.
            for pixel in result.pixels_mut() {
                *pixel = Rgba([255 - pixel[0], 255 - pixel[1], 255 - pixel[2], 255]);
            }
            save(&result);
        }
        "wrong-size" => save(&RgbaImage::new(300, 300)),
        "no-output" => {}
        "error" => {
            println!("ERROR: gpu.cpp:890  failed: Map");
            println!("    HRESULT 0x887A0005: The GPU device instance has been suspended.");
            std::process::exit(1);
        }
        "crash" => std::process::exit(3),
        "hang" => {
            std::fs::write(out.join("started"), std::process::id().to_string()).unwrap();
            std::thread::sleep(Duration::from_secs(120));
        }
        other => panic!("unknown stand-in mode {other}"),
    }
}

struct Run {
    outcome: WorkerResult<()>,
    posts: Vec<Value>,
    project_path: PathBuf,
    elapsed: Duration,
    _data: tempfile::TempDir,
}

impl Run {
    fn error(&self) -> String {
        self.outcome
            .as_ref()
            .expect_err("the job fails")
            .to_string()
    }

    /// Every image file in the project besides the source's own.
    fn results(&self) -> Vec<PathBuf> {
        let images = self.project_path.join("assets/images");
        std::fs::read_dir(images)
            .unwrap()
            .flat_map(|set| std::fs::read_dir(set.unwrap().path()).unwrap())
            .map(|file| file.unwrap().path())
            .filter(|path| {
                !path
                    .components()
                    .any(|part| part.as_os_str() == "genset_src")
            })
            .collect()
    }
}

async fn run(mode: &'static str, source: DynamicImage, cancel: bool) -> Run {
    run_on("cpu", mode, source, cancel).await
}

/// `mode` names what the stand-in does; [`REAL_TOOL`] runs the user's program on `gpu_id` instead.
async fn run_on(gpu_id: &str, mode: &'static str, source: DynamicImage, cancel: bool) -> Run {
    let data = tempfile::tempdir().unwrap();
    let store = ProjectStore::new(data.path().to_path_buf(), "test");
    let project = store.create_project("DLSS 5").unwrap();
    let project_path = PathBuf::from(&project.path);
    let source_rel = "assets/images/genset_src/source.png";
    std::fs::create_dir_all(project_path.join("assets/images/genset_src")).unwrap();
    source.save(project_path.join(source_rel)).unwrap();
    store
        .persist_generated_asset(
            &project.id,
            "job-src",
            "genset_src",
            &json!({
                "assetId": "asset_source1", "mediaPath": source_rel, "mimeType": "image/png",
                "width": source.width(), "height": source.height(), "displayName": "Harbor",
                "mode": "text_to_image", "createdAt": "2026-12-04T00:00:00Z",
                "model": "m", "adapter": "a", "prompt": "", "loras": [],
            }),
        )
        .unwrap();

    let mut job_json = crate::tests::job_snapshot_json("job-dlss5", false);
    job_json["type"] = json!("image_dlss5");
    job_json["payload"] = json!({
        "projectId": project.id,
        "sourceAssetId": "asset_source1",
        "settings": { "style": "natural", "strength": 1.5, "skin": 0.5 },
    });
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let (url, posts) = crate::tests::test_api_stub::smoke_api(
        job_json.clone(),
        crate::tests::test_api_stub::smoke_worker(
            "worker-test",
            "job-dlss5",
            "2026-12-04T00:00:00Z",
        ),
        Some(cancel_flag.clone()),
    )
    .await;
    let settings = Settings {
        api_url: url,
        gpu_id: gpu_id.to_owned(),
        ..Settings::for_test(data.path().to_path_buf())
    };
    let api = ApiClient::new(&settings);
    let job: JobSnapshot = serde_json::from_value(job_json).unwrap();

    let started = Instant::now();
    let outcome = run_image_dlss5_job_using(&api, &settings, &job, |input, out, options| {
        if mode == REAL_TOOL {
            let tool = Dlss5Tool::for_gpu(gpu_id).expect("DLSS 5 is set up for this GPU");
            return tool.command(input, out, options);
        }
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args(["--exact", "dlss5_jobs::tests::stand_in_tool", "--nocapture"])
            .env(MODE_ENV, mode)
            .env(IN_ENV, input)
            .env(OUT_ENV, out);
        if cancel {
            // Cancel only once the program is running.
            let started = out.join("started");
            let flag = cancel_flag.clone();
            tokio::spawn(async move {
                while !started.exists() {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                flag.store(true, Ordering::SeqCst);
            });
        }
        command
    })
    .await;
    let posts = posts
        .lock()
        .unwrap()
        .iter()
        .map(|(_, body)| body.clone())
        .collect();
    Run {
        outcome,
        posts,
        project_path,
        elapsed: started.elapsed(),
        _data: data,
    }
}

fn opaque() -> DynamicImage {
    DynamicImage::ImageRgb8(image::RgbImage::from_fn(320, 256, |x, y| {
        image::Rgb([(x % 256) as u8, (y % 256) as u8, 7])
    }))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pass_writes_one_child_of_the_same_size_and_keeps_transparency() {
    let source = RgbaImage::from_fn(320, 256, |x, y| {
        Rgba([(x % 256) as u8, (y % 256) as u8, 7, (x % 256) as u8])
    });
    let run = run("ok", DynamicImage::ImageRgba8(source.clone()), false).await;
    run.outcome.as_ref().expect("the job completes");

    // SW-7063 (`LANE-4`): public `assets/images` must remain untouched before API promotion;
    // the output lives privately under `.staging/attempts/job-dlss5/...`.
    assert!(
        run.results().is_empty(),
        "public mediaPath must not exist before API promotion"
    );
    let completed = run.posts.last().expect("a terminal post");
    assert_eq!(completed["status"], "completed");
    let fact = &completed["result"]["assetWrites"][0];
    let staged_rel = fact[sceneworks_core::attempt_staging::STAGED_MEDIA_PATH_KEY]
        .as_str()
        .expect("DLSS 5 fact carries stagedMediaPath");
    let staged_path = run.project_path.join(staged_rel);
    assert!(staged_path.is_file());
    let mut promoted_fact = fact.clone();
    sceneworks_core::attempt_staging::promote_asset_write_staged_files(
        &run.project_path,
        "job-dlss5",
        None,
        &mut promoted_fact,
    )
    .expect("staged DLSS 5 PNG promotes cleanly");

    let results = run.results();
    assert_eq!(results.len(), 1, "{results:?}");
    let result = image::open(&results[0]).unwrap();
    assert_eq!(result.color(), image::ColorType::Rgba8);
    let result = result.into_rgba8();
    assert_eq!(result.dimensions(), (320, 256));
    let (before, after) = (source.get_pixel(40, 9), result.get_pixel(40, 9));
    assert_eq!(after.0, [255 - before[0], 255 - before[1], 248, before[3]]);

    assert_eq!(fact["displayName"], "Harbor (DLSS 5)");
    assert_eq!(fact["parents"], json!(["asset_source1"]));
    assert_eq!(fact["rawAdapterSettings"]["dlss5"]["style"], "natural");
    assert_eq!(fact["rawAdapterSettings"]["dlss5"]["strength"], 1.5);
    assert_eq!(fact["rawAdapterSettings"]["dlss5"]["skin"], 0.5);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_opaque_image_stays_opaque() {
    let run = run("ok", opaque(), false).await;
    run.outcome.as_ref().expect("the job completes");
    let completed = run.posts.last().expect("a terminal post");
    let staged_rel = completed["result"]["assetWrites"][0]
        [sceneworks_core::attempt_staging::STAGED_MEDIA_PATH_KEY]
        .as_str()
        .expect("stagedMediaPath");
    let result = image::open(run.project_path.join(staged_rel)).unwrap();
    assert_eq!(result.color(), image::ColorType::Rgb8);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_failure_is_reported_and_writes_nothing() {
    for (mode, expected) in [
        (
            "error",
            "gpu.cpp:890  failed: Map (HRESULT 0x887A0005: The GPU device instance has been suspended)",
        ),
        ("crash", "stopped unexpectedly"),
        ("no-output", "wrote 0 images instead of one"),
        ("wrong-size", "is 300×300, but the image is 320×256"),
    ] {
        let run = run(mode, opaque(), false).await;
        assert!(run.error().contains(expected), "{mode}: {}", run.error());
        assert!(run.results().is_empty(), "{mode}");
        assert!(
            run.posts.iter().all(|post| post["status"] != "completed"),
            "{mode}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unsupported_size_never_reaches_the_program() {
    let tiny = DynamicImage::ImageRgb8(image::RgbImage::new(64, 64));
    let run = run("ok", tiny, false).await;
    assert!(
        run.error().contains("at least 256 pixels"),
        "{}",
        run.error()
    );
    assert!(run.results().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn canceling_stops_the_program_and_writes_nothing() {
    let run = run("hang", opaque(), true).await;
    assert!(matches!(run.outcome, Err(WorkerError::Canceled(_))));
    // The stand-in would otherwise hold its pipes open for two minutes, and the runner reaps it
    // before returning.
    assert!(run.elapsed < Duration::from_secs(60), "{:?}", run.elapsed);
    assert_eq!(run.posts.last().unwrap()["status"], "canceled");
    assert!(run.results().is_empty());
}

#[tokio::test]
async fn a_program_that_cannot_start_points_at_the_setup() {
    let settings = crate::tests::test_settings("http://127.0.0.1:0".to_owned(), None);
    let api = ApiClient::new(&settings);
    let missing = tempfile::tempdir().unwrap().path().join(dlss5::TOOL_EXE);
    let error = run_tool(&api, &settings, "job", Command::new(missing))
        .await
        .expect_err("nothing to start");
    assert!(error.to_string().contains("Settings > Device"), "{error}");
}

#[test]
fn the_setup_names_one_program_and_this_gpus_adapter() {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path().to_str().unwrap();
    let tool = Dlss5Tool::from_setup(dir, "0=1,1=0", "0");
    assert_eq!(
        tool.is_some(),
        cfg!(windows),
        "DLSS 5 is available on Windows only"
    );
    if let Some(tool) = tool {
        assert_eq!(tool.adapter, 1);
        assert_eq!(tool.program, Path::new(dir).join("video2dlssnr.exe"));
        let command = tool.command(
            Path::new("in.png"),
            Path::new("out"),
            &Dlss5Settings::default(),
        );
        let args: Vec<_> = command
            .as_std()
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            args[..7],
            [
                "--nr-run",
                "--in",
                "in.png",
                "--out",
                "out",
                "--adapter",
                "1"
            ]
        );
        assert!(args.join(" ").contains("--nr-arch-spoof 0"));
    }
    assert_eq!(Dlss5Tool::from_setup(dir, "0=1,1=0", "2"), None);
    assert_eq!(Dlss5Tool::from_setup("", "0=0", "0"), None);
    assert_eq!(Dlss5Tool::from_setup("tools", "0=0", "0"), None);
}

/// Run by hand on a set-up PC: the whole job with the user's own program, on every card in
/// `SCENEWORKS_DLSS5_ADAPTERS`. Takes the picture `SW_DLSS5_REAL_IMAGE` and leaves the results in the
/// folder `SW_DLSS5_REAL_OUT` to look at.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs a Blackwell card and the user's tool"]
async fn the_real_tool_changes_a_picture_on_every_card() {
    let source = image::open(std::env::var("SW_DLSS5_REAL_IMAGE").unwrap()).unwrap();
    let out = PathBuf::from(std::env::var("SW_DLSS5_REAL_OUT").unwrap());
    for pair in std::env::var(dlss5::ADAPTERS_ENV).unwrap().split(',') {
        let gpu_id = pair.split('=').next().unwrap();
        let run = run_on(gpu_id, REAL_TOOL, source.clone(), false).await;
        run.outcome.as_ref().expect("the job completes");
        let completed = run.posts.last().expect("a terminal post");
        let mut fact = completed["result"]["assetWrites"][0].clone();
        sceneworks_core::attempt_staging::promote_asset_write_staged_files(
            &run.project_path,
            "job-dlss5",
            None,
            &mut fact,
        )
        .expect("staged DLSS 5 PNG promotes cleanly");
        let results = run.results();
        let result = image::open(&results[0]).unwrap();
        assert_eq!(result.dimensions(), source.dimensions());
        let (before, after) = (source.to_rgba8(), result.to_rgba8());
        assert!(
            before
                .pixels()
                .zip(after.pixels())
                .all(|(a, b)| a[3] == b[3]),
            "the transparency is unchanged"
        );
        let moved: u64 = before
            .iter()
            .zip(after.iter())
            .map(|(a, b)| u64::from(a.abs_diff(*b)))
            .sum();
        assert!(moved > 0, "the picture changed");
        std::fs::copy(&results[0], out.join(format!("gpu{gpu_id}.png"))).unwrap();
        println!(
            "GPU {gpu_id}: {:?}, mean change {:.3}",
            run.elapsed,
            moved as f64 / before.len() as f64
        );
    }
}
