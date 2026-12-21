# MOSS-Image

Base and SFT generate images from text. Use multilingual prose, tags, or your own JSON exactly as authored. Layout JSON is text interpreted by the model, including `summary.caption`, `items`, `yxyx`/`abs_centralized` and a matching canvas. It does not supply spatial tensors or reference images.

Ordinary defaults are 50 requested steps, CFG 3, schedule shift 5, training shift 1 and context 4096. The author schedule rounds onto its training grid, so actual denoise steps can be fewer. Unconditional skipped layer 22 is the default; `[]` disables skipping. Optional skip-layer guidance has layers 0–41, a nonnegative scale and an ordered interval within 0–1.

Base, SFT and imported fine-tunes offer **8-step acceleration**, initially OFF; Base and SFT each have their own LoRA. Enable it deliberately and download its selected package. It starts with Euler on the MOSS training grid, 8 steps and CFG 1, and stayed clean at 4 megapixels in our tests. Standard and Full precision both use the same 1.2 GB LoRA. ER-SDE is also available, but it can look harsh and over-textured with this LoRA.

The **Sampler** menu keeps the adapter's first sampling method as **Original 8-step · up to 2 MP**. Above about 2 megapixels it can repeat heads or text, so use Euler for larger images. It needs its own download: Standard adds replacement time weights to the LoRA, and Full uses the already distilled 20 GB FP32 transformer instead. Its steps 1–8 choose trained prefixes with fixed noise. Saved recipes and presets that used it keep using it.

**8-step DMD2 (data-archetype)** is a second eight-step LoRA to compare, a separate 1.6 GB download. It starts with the LCM sampler on its own schedule, 8 steps and CFG 1. You can change the sampler, scheduler and steps.

In every 8-step method CFG, negative prompts, skip layers, SLG and schedule shift are disabled. Switching OFF restores ordinary controls.

**Normalized Attention Guidance (NAG)** in **Sampling** steers away from a separate **NAG negative prompt** inside the model's attention, such as `blurry text, extra fingers, watermark`. It replaces CFG and the ordinary negative prompt: set CFG to **1** first, and the negative prompt is not sent while NAG is on. **Phi** sets the strength (initial **4.0**), **Alpha** blends the guided result with the unguided one (initial **0.25**) and **Tau** caps how far a step can be pushed (initial **2.5**); Phi or Alpha at **0** turns NAG off. Keep PAG off while NAG is on.

In **Edit** mode both models edit through the MOSS edit adapter: install it once, add one to four reference images in order, and describe the change. Neither model supports masks, poses or character conditioning. Install and memory errors identify the selected components; the worker never silently substitutes ordinary SFT for an acceleration request.

Base, SFT and imported fine-tunes offer the Euler, ER-SDE and LCM samplers, with MOSS training grid, Simple, Beta, Normal and SGM Uniform schedules. Euler with the MOSS training grid remains the default. Choose an output preset up to 2048x2048 (4MP).

SFT also offers a 4-step mode, which uses CFG 1 and the release Euler schedule. **Acceleration precision** chooses its download: Standard adds a 1.2 GB LoRA to the installed SFT transformer, and Full replaces the transformer with a 20 GB FP32 one that needs more memory and takes longer per step. Start with four steps at 1024 square; use six around 1536 wide or eight at 2048 square, as recommended by the distilled model author. Switching Off restores ordinary sampling choices.

You can also import a MOSS-Image transformer file, including INT8 ones, which render faster and use less GPU memory than the standard BF16 weights on NVIDIA cards. Base and SFT files look the same to SceneWorks, so choose the MOSS-Image family and the right version when you import. Both versions have the sampler and scheduler menus and the Standard-precision 8-step modes; SFT adds the 4-step mode. Imported files take the same LoRAs as Base and SFT. Full precision is not available for imported files. To change the version of a file you already imported, import it again.

On NVIDIA cards, **Experimental: lossy attention** offers INT8 attention for text-to-image. It is off by default, makes each step a little faster and changes small details.
