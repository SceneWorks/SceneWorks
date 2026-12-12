//! No-backend ("neither") platform boundary (`SW-7064` / `LANE-5`).
//!
//! Used by off-macOS builds compiled without `backend-candle` (e.g., the desktop/API build and
//! Linux parity CI). Provides empty provider registries and explicit refusal stubs without linking
//! any tensor runtime.

use std::path::Path;
use std::sync::OnceLock;

use gen_core::core_llm::TextLlmRegistry;
use gen_core::ProviderRegistry;

pub(crate) fn empty_media() -> &'static ProviderRegistry {
    static EMPTY: OnceLock<ProviderRegistry> = OnceLock::new();
    EMPTY.get_or_init(|| {
        gen_core::ProviderRegistryBuilder::new()
            .build()
            .expect("an empty media registry is valid")
    })
}

pub(crate) fn empty_memory_contract_surface_registry() -> gen_core::Result<ProviderRegistry> {
    gen_core::ProviderRegistryBuilder::new().build()
}

pub(crate) fn empty_text() -> &'static TextLlmRegistry {
    static EMPTY: OnceLock<TextLlmRegistry> = OnceLock::new();
    EMPTY.get_or_init(|| {
        gen_core::core_llm::TextLlmRegistryBuilder::new()
            .build()
            .expect("an empty text registry is valid")
    })
}

pub(crate) fn convert_flux2_klein_diffusers(
    _source_file: &Path,
    _base_dir: &Path,
    _out_dir: &Path,
) -> Result<(), String> {
    Err(
        "FLUX.2-klein conversion requires the candle backend (Windows/CUDA, --features \
         backend-candle) or macOS (mlx-gen-flux2)."
            .to_owned(),
    )
}
