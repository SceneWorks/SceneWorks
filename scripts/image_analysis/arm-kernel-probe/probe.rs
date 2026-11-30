//! Dedicated CPU validation process; dynamically load one exact ORT C ABI per invocation.
use std::{env, error::Error, fs, path::Path};

use ort::{ep, session::Session, value::Tensor};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let [library, model, policy, original, upscaled] = args.as_slice() else {
        return Err("expected library, model, policy and two frozen f32 tensor files".into());
    };
    if env::var("GITHUB_EVENT_NAME").as_deref() != Ok("workflow_dispatch")
        || env::var("GITHUB_REPOSITORY").as_deref() != Ok("SceneWorks/SceneWorks")
        || env::var("IMAGE_ANALYSIS_CPU_QUALIFICATION").as_deref() != Ok("1")
    {
        return Err("CPU model execution requires the dedicated validation dispatch".into());
    }
    ort::init_from(Path::new(library))?.commit();
    let mut builder = Session::builder()?
        .with_no_environment_execution_providers()?
        .with_execution_providers([ep::CPU::default()
            .with_arena_allocator(true)
            .build()
            .error_on_failure()])?
        .with_intra_threads(2)?
        .with_inter_threads(1)?;
    match policy.as_str() {
        "default" => {}
        "disable_kleidiai" => builder = builder.with_config_entry("mlas.disable_kleidiai", "1")?,
        _ => return Err("unknown CPU kernel policy".into()),
    }
    let mut session = builder.commit_from_memory(&fs::read(model)?)?;
    println!("{}", ort::info());
    for file in [original, upscaled] {
        let bytes = fs::read(file)?;
        if bytes.len() != 3 * 384 * 384 * 4 {
            return Err("unexpected FP32 tensor length".into());
        }
        let (words, _) = bytes.as_chunks::<4>();
        let data: Vec<f32> = words.iter().copied().map(f32::from_le_bytes).collect();
        let tensor = Tensor::from_array(([1_usize, 3, 384, 384], data))?;
        let outputs = session.run(ort::inputs![&tensor])?;
        let (_, logits) = outputs[0].try_extract_tensor::<f32>()?;
        let [margin] = logits else {
            return Err("expected one logit".into());
        };
        if !margin.is_finite() {
            return Err("nonfinite CPU margin".into());
        }
        println!("{}", f64::from(*margin));
    }
    Ok(())
}
