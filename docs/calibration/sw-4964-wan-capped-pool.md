# SW-4964 — Wan 2.2 A14B CUDA memory fit

The previous Q8 32 GiB fit claim relied on the CUDA pool's concurrent-live high watermark and a memory-balloon experiment. On Windows, the balloon could leave a render able to complete through WDDM even if the pool did not fit in the remaining dedicated VRAM. Render time did not distinguish those possibilities. The actual allocator-capped experiment supersedes that inference for the tested request.

## Request and measurement

The native tests in [inference PR 1650](https://github.com/SceneWorks/inference/pull/1650) use the normal Wan provider registry and generator with `OffloadPolicy::Sequential`, 1280×720, 77 frames, four Lightning steps and guidance 1.0. The Q8 tests use the respective pinned SceneWorks GGML packed expert snapshots; BF16 uses the dense upstream Diffusers snapshots. The source-bound native model-proof workflow binds the declared snapshot paths to actual readers and reserves the same physical RTX PRO 6000 Blackwell GPU on Windows for each run. Each proof is a fresh process, with physical GPU cleanup verified afterward. The receipts establish actual reader binding and case execution; they do not independently attest checkpoint bytes or establish isolation from every other GPU context.

The constructor installs the CUDA pool for the proof's Candle allocations. It reports driver-maintained continuous live and reserved pool high watermarks separately. The test also samples whole-device usage and subtracts the currently reserved pool to observe outside-pool memory. Outside-pool and whole-device peaks are sampled, so they have no continuous upper-bound guarantee. All amounts below are GiB of 2³⁰ bytes.

### Roomy 64 GiB pool

All four cases completed and produced nondegenerate 77-frame clips at the exact native revision `4f784d90189a4816d7554fb0d034c2bb7896182b`.

| Route | Pool live peak | Pool reserved peak | Sampled outside-pool peak | Actual run |
| --- | ---: | ---: | ---: | --- |
| T2V Q8 | 28.359 | 33.438 | 0.617 | [50579398095](https://github.com/SceneWorks/inference/actions/runs/50579398095) |
| I2V Q8 | 28.420 | 33.250 | 0.617 | [50579399977](https://github.com/SceneWorks/inference/actions/runs/50579399977) |
| T2V BF16 | 38.430 | 44.500 | 0.632 | [50579401928](https://github.com/SceneWorks/inference/actions/runs/50579401928) |
| I2V BF16 | 38.490 | 44.594 | 1.085 | [50579403864](https://github.com/SceneWorks/inference/actions/runs/50579403864) |

### Target budgets

The Q8 cases first tried a conservative 31 GiB pool (32 GiB less 1 GiB outside-pool reserve). Both routes ran out of memory during actual generation ([T2V](https://github.com/SceneWorks/inference/actions/runs/50590016389), [I2V](https://github.com/SceneWorks/inference/actions/runs/50586618511)). A separate [8 GiB negative control](https://github.com/SceneWorks/inference/actions/runs/50579405952) encountered a CUDA allocation failure with the actual pool reserved high watermark at the configured cap, demonstrating that the cap binds the model run.

The more precise Q8 tests configured a cap of 33,695,989,760 bytes (31.3818359375 GiB), reserving the measured outside-pool peak and a 1 MiB allowance. Both failed when the allocator requested 1,990,656,000 bytes. The allocator trimmed the pool and retried unsuccessfully. The driver rounded the actual reserved high watermark up to 33,722,204,160 bytes (31.40625 GiB), 25 MiB above the configured cap. Even this extra reservation did not allow the allocation to succeed.

| Route | Live high watermark (bytes) | Live at failed allocation (bytes) | Reserved after trim (bytes) | Actual run |
| --- | ---: | ---: | ---: | --- |
| T2V Q8 | 29,893,726,528 | 27,692,175,680 | 33,118,224,384 | [50598753765](https://github.com/SceneWorks/inference/actions/runs/50598753765) |
| I2V Q8 | 30,022,627,648 | 27,821,076,800 | 33,386,659,840 | [50598751935](https://github.com/SceneWorks/inference/actions/runs/50598751935) |

The exact revision `8d535b4abf45638a538e31253f36b2a7ae42bb32` expected the reserved high watermark to stay at or below the configured cap, causing its reporting assertion to fail after the actual allocator error. The allocation, trim and retry logs preserve the failure evidence independently. The revised diagnostic reports both cap and actual reserved high watermark before checking fit, and requires successful capped renders to fit the stated target using the actual reserved high watermark plus sampled outside-pool memory. It also checks sampled total device usage. The final exact revision `bf26c622ba58da97c428299caec5451b3bbb7cf0` verified this reporting path in a repeated I2V Q8 trial ([50603097876](https://github.com/SceneWorks/inference/actions/runs/50603097876)). It reported `completed=false`, cap 33,695,989,760 bytes, actual reserved high 33,722,204,160 bytes, rounding difference 26,214,400 bytes, live high 29,997,199,680 bytes, sampled outside-pool peak 662,700,032 bytes across 694 samples, and sampled total peak 34,015,805,440 bytes. The same 1,990,656,000-byte allocation failed again after trimming and retry. The total reserved high plus sampled outside peak was 32.0234375 GiB. The physical GPU lease was released and postverified.

The BF16 T2V case with a 47 GiB pool completed a real 77-frame clip ([50593224051](https://github.com/SceneWorks/inference/actions/runs/50593224051)). Live and reserved peaks were 38.430 and 44.500 GiB, with sampled outside usage 0.617 GiB and sampled whole-device peak 45.115 GiB. The configured cap plus sampled outside-pool peak stayed under 48 GiB. The I2V BF16 case used the separately measured outside-pool reserve, with an exact 50,373,591,040-byte (46.9140625 GiB) pool at revision `8d535b4abf45638a538e31253f36b2a7ae42bb32`. It completed 77 frames ([50598755615](https://github.com/SceneWorks/inference/actions/runs/50598755615)), with a 41,328,706,248-byte (38.490 GiB) live peak, 47,882,174,464-byte (44.594 GiB) reserved peak, and 662,700,032-byte (0.617 GiB) sampled outside-pool peak across 14,131 samples. Sampled whole-device peak was 48,544,874,496 bytes (45.211 GiB); the configured cap plus outside-pool peak was 47.531 GiB. The successful receipt verifies release and post-execution device checks.

## Interpretation

The observed Q8 failures invalidate the previous 32 GiB claim for these Sequential 720p requests. They do not establish the minimum memory for every possible request geometry or set of memory optimizations. Both BF16 results support the tested 48 GiB budget on the capped native path. The physical GPU still has approximately 96 GiB of dedicated VRAM, and the cap governs the proof pool rather than total physical device capacity. A successful capped render is evidence about this request and allocator configuration, with the sampling limitation above.

The staged request measured here differs from the fully resident and fully optimized memory-anchor compositions. These diagnostics are supplemental evidence. The model estimator continues to use its separately maintained two-anchor measurements; the Q8 UI description communicates the observed risk without introducing a new memory admission restriction. The calibration owner received the exact run references and composition so updated anchors can use their own required measurement contract.
