// Bundled third-party license corpus for the About → Licenses screen (sc-3778).
//
// Single source of truth is apps/desktop/licenses/ — the same tracked files that
// build-sidecar.mjs stages next to the bundled binaries (ffmpeg GPLv3 §6 text,
// onnxruntime MIT notice). We import that corpus directly (manifest metadata as
// JSON, and license text as emitted local assets rather than keeping a second copy
// here. The Licenses screen loads a selected notice on demand, so the corpus cannot
// drift from what ships and does not inflate the application JavaScript.
import imageAnalysisNotice from "../../../desktop/licenses/image-ai-analysis/NOTICE.txt?url&no-inline";
import mossTurbo4Declaration from "../../../desktop/licenses/moss-image-sft-4-steps/LICENSE-DECLARATION.txt?url&no-inline";
import manifest from "../../../desktop/licenses/manifest.json";
import flux3ImageKleinPupApache from "../../../desktop/licenses/flux3-image-klein-pup/Apache-2.0.txt?url&no-inline";
import zimageTurboTrainingAdaptersApache from "../../../desktop/licenses/zimage-turbo-training-adapters/Apache-2.0.txt?url&no-inline";
import mpFacemeshV2Apache from "../../../desktop/licenses/mp-facemesh-v2/Apache-2.0.txt?url&no-inline";
import depthAnythingV2SmallApache from "../../../desktop/licenses/depth-anything-v2-small/Apache-2.0.txt?url&no-inline";
import vitposePlusBaseApache from "../../../desktop/licenses/vitpose-plus-base/Apache-2.0.txt?url&no-inline";
import sapiensNormalCcByNc from "../../../desktop/licenses/sapiens-normal-0.3b/CC-BY-NC-4.0.txt?url&no-inline";
import flux3BaseQwenApache from "../../../desktop/licenses/flux3-image-klein-base/Qwen-Text-Encoder-Apache-2.0.txt?url&no-inline";
import tinyImageAutoencodersMit from "../../../desktop/licenses/tiny-image-autoencoders/MIT.txt?url&no-inline";
import tinyVideoAutoencodersMit from "../../../desktop/licenses/tiny-video-autoencoders/MIT.txt?url&no-inline";
import depthAnythingV2CcByNc from "../../../desktop/licenses/depth-anything-v2-base-large/CC-BY-NC-4.0.txt?url&no-inline";
import hybrikMit from "../../../desktop/licenses/hybrik-resnet34/MIT.txt?url&no-inline";
import elatentlpipsWeightsNotice from "../../../desktop/licenses/elatentlpips-weights/NOTICE.txt?url&no-inline";
import attentionRsSourceNotice from "../../../desktop/licenses/attention-rs-source/NOTICE.txt?url&no-inline";
import attentionRsSourceMit from "../../../desktop/licenses/attention-rs-source/MIT.txt?url&no-inline";
import ffmpegNotice from "../../../desktop/licenses/ffmpeg/NOTICE.txt?url&no-inline";
import ffmpegGpl from "../../../desktop/licenses/ffmpeg/COPYING.GPLv3?url&no-inline";
import onnxruntimeNotice from "../../../desktop/licenses/onnxruntime/NOTICE.txt?url&no-inline";
import onnxruntimeLicense from "../../../desktop/licenses/onnxruntime/LICENSE?url&no-inline";
import cudaNotice from "../../../desktop/licenses/cuda/NOTICE.txt?url&no-inline";
import flashAttentionLicense from "../../../desktop/licenses/flash-attention/LICENSE.txt?url&no-inline";
import cutlassLicense from "../../../desktop/licenses/cutlass/LICENSE.txt?url&no-inline";
import flashAttentionAuthors from "../../../desktop/licenses/flash-attention/AUTHORS.txt?url&no-inline";
// Re-hosted AI model weights (sc-5604). Upstream license text reproduced so the
// redistribution attribution travels with the app. The three Wan2.2 models are
// each redistributed under Apache-2.0; the LTX-2.3 bundle carries two restricted
// licenses (LTX-2 Community License + Google Gemma Terms).
import wanTi2v5bApache from "../../../desktop/licenses/wan2.2-ti2v-5b/Apache-2.0.txt?url&no-inline";
import wanI2vA14bApache from "../../../desktop/licenses/wan2.2-i2v-a14b/Apache-2.0.txt?url&no-inline";
import wanT2vA14bApache from "../../../desktop/licenses/wan2.2-t2v-a14b/Apache-2.0.txt?url&no-inline";
import ltxLicense from "../../../desktop/licenses/ltx-2.3/LTX-2-Community-License.txt?url&no-inline";
import ltxGemma from "../../../desktop/licenses/ltx-2.3/Gemma-Terms.txt?url&no-inline";
import ltx23IcLorasNotice from "../../../desktop/licenses/ltx-2.3-ic-loras/NOTICE.txt?url&no-inline";
// LTX-2.5 (sc-18785, epic 18755): a DIFFERENT, later LTX-2.x Community License
// (License date: August 11, 2026, vs 2.3's January 5, 2026 text — see the
// ltx-2.5/NOTICE.txt diff) plus a Gemma-4-12B text encoder. Gemma 4 itself is
// Apache-2.0 (not the restrictive Gemma Terms of Use that govern 2.3's Gemma
// 3), with the separate Gemma Prohibited Use Policy still applying on top.
import ltx25License from "../../../desktop/licenses/ltx-2.5/LTX-2-Community-License.txt?url&no-inline";
import ltx25GemmaApache from "../../../desktop/licenses/ltx-2.5/Apache-2.0.txt?url&no-inline";
import ltx25GemmaProhibitedUse from "../../../desktop/licenses/ltx-2.5/Gemma-Prohibited-Use-Policy.txt?url&no-inline";
import ltx25Notice from "../../../desktop/licenses/ltx-2.5/NOTICE.txt?url&no-inline";
// Audio model weights (epic 13400, sc-13402). All permissive (Apache-2.0 / MIT) —
// downloaded on first use from the upstream Hugging Face repos and run natively
// (Candle) on every platform.
import kokoroApache from "../../../desktop/licenses/kokoro-82m/Apache-2.0.txt?url&no-inline";
import mossApache from "../../../desktop/licenses/moss-soundeffect-v2/Apache-2.0.txt?url&no-inline";
import acestepMit from "../../../desktop/licenses/acestep-v15-turbo/MIT.txt?url&no-inline";
// ACE-Step SFT Cover-restyle checkpoint (sc-13821, epic 13678): the Cover-only co-requisite of the
// Turbo Music model (transformer cover DiT + FSQ audio_tokenizer/detokenizer), MIT, same ACE-Step org.
import acestepSftCoverMit from "../../../desktop/licenses/acestep-v15-sft-cover/MIT.txt?url&no-inline";
import openvoiceMit from "../../../desktop/licenses/openvoice-v2/MIT.txt?url&no-inline";
// Chatterbox (Resemble AI, epic 13678): all three components are MIT (Copyright (c)
// 2025 Resemble AI). chatterboxTtsMit covers the PRIMARY T3/s3gen weights
// (t3_cfg.safetensors + s3gen.safetensors from ResembleAI/chatterbox); chatterboxMit
// covers the voice encoder (ve.safetensors, same repo); chatterboxPerthMit covers the
// Perth provenance watermarker staged on every clone render (SceneWorks/perth-implicit).
import chatterboxTtsMit from "../../../desktop/licenses/chatterbox-tts/MIT.txt?url&no-inline";
import chatterboxMit from "../../../desktop/licenses/chatterbox-ve/MIT.txt?url&no-inline";
import chatterboxPerthMit from "../../../desktop/licenses/chatterbox-perth/MIT.txt?url&no-inline";
// MOSS TTS speech models + their pinned codec co-requisites (epic 13678, sc-13681).
// Both the AR checkpoints and the codecs (XY_Tokenizer / MOSS-Audio-Tokenizer) are
// Apache-2.0, downloaded on first use from the upstream OpenMOSS-Team repos.
import mossTtsdApache from "../../../desktop/licenses/moss-ttsd-v05/Apache-2.0.txt?url&no-inline";
import xyTokenizerApache from "../../../desktop/licenses/xy-tokenizer-ttsd/Apache-2.0.txt?url&no-inline";
import mossTtsRealtimeApache from "../../../desktop/licenses/moss-tts-realtime/Apache-2.0.txt?url&no-inline";
import mossAudioTokenizerApache from "../../../desktop/licenses/moss-audio-tokenizer/Apache-2.0.txt?url&no-inline";
// YuE lyrics2song (epic sc-19373, sc-19383): the stage-1/stage-2 LMs and their xcodec codec +
// Vocos co-requisite, all Apache-2.0 (HKUST / M-A-P) and re-hosted on the SceneWorks HF org. Each
// re-host's LICENSE (Apache-2.0 plus the YuE license agreement & disclaimer) and its NOTICE — which
// Apache-2.0 Section 4(d) requires every redistribution to retain — are reproduced verbatim.
import yueLicense from "../../../desktop/licenses/yue/LICENSE.txt?url&no-inline";
import yueNotice from "../../../desktop/licenses/yue/NOTICE.txt?url&no-inline";
import xcodecMiniInferLicense from "../../../desktop/licenses/xcodec-mini-infer/LICENSE.txt?url&no-inline";
import xcodecMiniInferNotice from "../../../desktop/licenses/xcodec-mini-infer/NOTICE.txt?url&no-inline";
// MMAudio video→audio (Foley) — RESEARCH / NON-COMMERCIAL only (epic 13678, sc-13684). Three upstream
// licenses across three repos: CC-BY-NC-4.0 (hkchengrex/MMAudio weights), the Apple ML Research Model
// License (apple/DFN5B-CLIP conditioner, the research-only gate), and MIT (nvidia/bigvgan_v2 44k vocoder).
import mmaudioCcByNc from "../../../desktop/licenses/mmaudio/CC-BY-NC-4.0.txt?url&no-inline";
import mmaudioAppleAmlr from "../../../desktop/licenses/mmaudio/Apple-ML-Research-License.txt?url&no-inline";
import mmaudioBigvganMit from "../../../desktop/licenses/mmaudio/MIT.txt?url&no-inline";
// Whisper base (ASR) + LAION CLAP (audio embedder) — Apache-2.0 audio-validation utility models (sc-13684).
import whisperBaseApache from "../../../desktop/licenses/whisper-base/Apache-2.0.txt?url&no-inline";
import clapHtsatApache from "../../../desktop/licenses/clap-htsat-unfused/Apache-2.0.txt?url&no-inline";

// Image / video / utility model weights (sc-13803). The About→Licenses page recorded only the
// bundled binaries, the Wan2.2/LTX video models and the audio models; every other shipped catalog
// primary was missing its upstream attribution. Each license below was verified against the
// upstream Hugging Face cardData, or against the LICENSE file shipped inside the SceneWorks
// re-host where cardData declared none. Several are RESTRICTED (non-commercial, RAIL use-based
// restrictions, or revenue-threshold community licenses) and are surfaced as such.
import animaCircleStoneLabsNonCommercialLicense from "../../../desktop/licenses/anima/CircleStone-Labs-Non-Commercial-License.txt?url&no-inline";
import berniniApache20 from "../../../desktop/licenses/bernini/Apache-2.0.txt?url&no-inline";
import chroma1Apache20 from "../../../desktop/licenses/chroma1/Apache-2.0.txt?url&no-inline";
import flux1DevFLUX1DevNonCommercialLicense from "../../../desktop/licenses/flux1-dev/FLUX.1-dev-Non-Commercial-License.txt?url&no-inline";
import flux1SchnellApache20 from "../../../desktop/licenses/flux1-schnell/Apache-2.0.txt?url&no-inline";
import flux2DevFLUX2DevNonCommercialLicense from "../../../desktop/licenses/flux2-dev/FLUX.2-dev-Non-Commercial-License.txt?url&no-inline";
import flux2KleinFLUXNonCommercialLicense from "../../../desktop/licenses/flux2-klein/FLUX-Non-Commercial-License.txt?url&no-inline";
import ideogram46Terms from "../../../desktop/licenses/ideogram-4-6-dev/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL.txt?url&no-inline";
import ideogram4IdeogramNonCommercialModelAgreement from "../../../desktop/licenses/ideogram-4/Ideogram-Non-Commercial-Model-Agreement.txt?url&no-inline";
import illustriousXlV1CreativeMLOpenRAILM from "../../../desktop/licenses/illustrious-xl-v1/CreativeML-Open-RAIL++-M.txt?url&no-inline";
import illustriousXlV2CreativeMLOpenRAILM from "../../../desktop/licenses/illustrious-xl-v2/CreativeML-Open-RAIL-M.txt?url&no-inline";
import kolorsKolorsModelLicense from "../../../desktop/licenses/kolors/Kolors-Model-License.txt?url&no-inline";
import krea2NOTICE from "../../../desktop/licenses/krea-2/NOTICE.txt?url&no-inline";
import qwenImageApache20 from "../../../desktop/licenses/qwen-image/Apache-2.0.txt?url&no-inline";
import qwenImage21ResearchLicense from "../../../desktop/licenses/qwen-image-2-1/Qwen-RESEARCH-LICENSE-AGREEMENT.txt?url&no-inline";
import realvisxlCreativeMLOpenRAILM from "../../../desktop/licenses/realvisxl/CreativeML-Open-RAIL++-M.txt?url&no-inline";
import sanaApacheLicense from "../../../desktop/licenses/sana/Apache-2.0.txt?url&no-inline";
import sanaGemma from "../../../desktop/licenses/sana/Gemma-Terms.txt?url&no-inline";
import sd35StabilityAICommunityLicense from "../../../desktop/licenses/sd3.5/Stability-AI-Community-License.txt?url&no-inline";
import sdxlCreativeMLOpenRAILM from "../../../desktop/licenses/sdxl/CreativeML-Open-RAIL++-M.txt?url&no-inline";
import sensenovaU1Apache20 from "../../../desktop/licenses/sensenova-u1/Apache-2.0.txt?url&no-inline";
import zImageApache20 from "../../../desktop/licenses/z-image/Apache-2.0.txt?url&no-inline";
import ltx23ErosLTX2CommunityLicense from "../../../desktop/licenses/ltx-2.3-eros/LTX-2-Community-License.txt?url&no-inline";
import kreaRealtimeApache20 from "../../../desktop/licenses/krea-realtime/Apache-2.0.txt?url&no-inline";
// MiniMax-H3 / Hailuo 3.0 (epic 17137, sc-17158). TWO notices, like the LTX-2.3 bundle: the DiT
// weights are under MiniMax's own restricted community licence, while the text encoder is
// byte-for-byte Qwen3-VL-32B-Instruct and stays Apache-2.0. Both entries — `minimax_h3` and
// `minimax_h3_ref` — download the same components, so one component covers both.
// The NOTICE is a THIRD document (sc-17227): §III.4 of the community licence requires
// distributions to be accompanied by a "NOTICE" text file carrying a specific attribution
// sentence, and About → Licenses is where SceneWorks serves it.
import minimaxH3Notice from "../../../desktop/licenses/minimax-h3/NOTICE.txt?url&no-inline";
import minimaxH3CommunityLicense from "../../../desktop/licenses/minimax-h3/MiniMax-H3-Community-License.txt?url&no-inline";
import minimaxH3QwenApache20 from "../../../desktop/licenses/minimax-h3/Apache-2.0.txt?url&no-inline";
// MiniMax-H3-Image (SW-7100): its OWN community licence and §III.4 NOTICE, plus the Apache-2.0
// text of the Qwen3-VL-32B text encoder it shares with MiniMax-H3.
import minimaxH3ImageNotice from "../../../desktop/licenses/minimax-h3-image/NOTICE.txt?url&no-inline";
import minimaxH3ImageCommunityLicense from "../../../desktop/licenses/minimax-h3-image/MiniMax-H3-Image-Community-License.txt?url&no-inline";
import minimaxH3ImageQwenApache20 from "../../../desktop/licenses/minimax-h3-image/Apache-2.0.txt?url&no-inline";
// MiniMax-H3-Image-PE (SW-7102): its own §III.4 NOTICE; the agreement is MiniMax-H3-Image's.
import minimaxH3ImagePeNotice from "../../../desktop/licenses/minimax-h3-image-pe/NOTICE.txt?url&no-inline";
// MiniMax-H3-Image training adapter (SW-F369): its own §III.4 NOTICE; the agreement is MiniMax-H3-Image's.
import minimaxH3ImageTrainingAdapterNotice from "../../../desktop/licenses/minimax-h3-image-training-adapter/NOTICE.txt?url&no-inline";
// ostris' MiniMax-H3-Image training adapter (SW-F369): its repo publishes no NOTICE, so this is the
// §III.4 notice SceneWorks writes for it; the agreement is MiniMax-H3-Image's.
import minimaxH3ImageOstrisTrainingAdapterNotice from "../../../desktop/licenses/minimax-h3-image-ostris-training-adapter/NOTICE.txt?url&no-inline";
import wan21VaeApache20 from "../../../desktop/licenses/wan2_1_t2v_14b_diffusers/Apache-2.0.txt?url&no-inline";
import scail2MIT from "../../../desktop/licenses/scail2/MIT.txt?url&no-inline";
import svdStableVideoDiffusionCommunityLicense from "../../../desktop/licenses/svd/Stable-Video-Diffusion-Community-License.txt?url&no-inline";
import wan22VaceFunApache20 from "../../../desktop/licenses/wan2.2-vace-fun/Apache-2.0.txt?url&no-inline";
import auraSrV2Apache20 from "../../../desktop/licenses/aura-sr-v2/Apache-2.0.txt?url&no-inline";
import sam3License from "../../../desktop/licenses/sam3/SAM-License.txt?url&no-inline";
import sam2Apache20 from "../../../desktop/licenses/sam2/Apache-2.0.txt?url&no-inline";
import yolo11Agpl30 from "../../../desktop/licenses/yolo11/AGPL-3.0.txt?url&no-inline";
import controlnetTileSdxlApache20 from "../../../desktop/licenses/controlnet-tile-sdxl/Apache-2.0.txt?url&no-inline";
import pidNVIDIALicense from "../../../desktop/licenses/pid/NVIDIA-License.txt?url&no-inline";
import realEsrganBSD3Clause from "../../../desktop/licenses/real-esrgan/BSD-3-Clause.txt?url&no-inline";
import qwen3VlCaptionApache20 from "../../../desktop/licenses/qwen3-vl-caption/Apache-2.0.txt?url&no-inline";
import senseNovaLoopApache20 from "../../../desktop/licenses/sensenova-loop-9b/Apache-2.0.txt?url&no-inline";
import qwen38DescriberApache20 from "../../../desktop/licenses/qwen3.8-27b-describer/Apache-2.0.txt?url&no-inline";
import qwen38DspineApache20 from "../../../desktop/licenses/qwen3.8-27b-dspine-draft/Apache-2.0.txt?url&no-inline";
import qwen38Dflash2Apache20 from "../../../desktop/licenses/qwen3.8-27b-dflash2-draft/Apache-2.0.txt?url&no-inline";
import qwen38Dflash2DomainApache20 from "../../../desktop/licenses/qwen3.8-27b-dflash2-domain-draft/Apache-2.0.txt?url&no-inline";
import qwen4DescriberApache20 from "../../../desktop/licenses/qwen4-35b-a3b-describer/Apache-2.0.txt?url&no-inline";
import qwen4Dflash2Apache20 from "../../../desktop/licenses/qwen4-35b-a3b-dflash2-draft/Apache-2.0.txt?url&no-inline";
import qwen4Dflash2DomainApache20 from "../../../desktop/licenses/qwen4-35b-a3b-dflash2-domain-draft/Apache-2.0.txt?url&no-inline";
import gemma431bDescriberApache20 from "../../../desktop/licenses/gemma4-31b-describer/Apache-2.0.txt?url&no-inline";
import gemma426bA4bDescriberApache20 from "../../../desktop/licenses/gemma4-26b-a4b-describer/Apache-2.0.txt?url&no-inline";
import gemma431bAssistantDraftApache20 from "../../../desktop/licenses/gemma4-31b-assistant-draft/Apache-2.0.txt?url&no-inline";
import seedvr2Apache20 from "../../../desktop/licenses/seedvr2/Apache-2.0.txt?url&no-inline";
// DWPose (sc-17634): mmpose's OWN LICENSE file, not the stock Apache text — it carries the
// "Copyright 2018-2020 Open-MMLab. All rights reserved." notice, which is the attribution that has
// to travel with the two ONNX graphs SceneWorks re-hosts at SceneWorks/dwpose-onnx.
import dwposeApache20 from "../../../desktop/licenses/dwpose/Apache-2.0.txt?url&no-inline";
// InsightFace SCRFD + ArcFace weights (sc-19708): upstream publishes NO standalone weights
// license — the governing terms live in the project README, so the notice reproduces those
// statements VERBATIM (code MIT; models trained on InsightFace's annotated data are for
// non-commercial research purposes only). Not a generic license template on purpose.
import insightfaceModelNotice from "../../../desktop/licenses/insightface/InsightFace-Model-License-Notice.txt?url&no-inline";
// Production third-party source/data compiled into the inference runtimes (sc-14403).
import cephesBsd3Clause from "../../../desktop/licenses/cephes/BSD-3-Clause.txt?url&no-inline";
import mageMit from "../../../desktop/licenses/mage/MIT.txt?url&no-inline";
import flux3ImageKleinFLUXKommunityLicense from "../../../desktop/licenses/flux3-image-klein/FLUX-Kommunity-License-v1.0.md?url&no-inline";
import iris3bApache20 from "../../../desktop/licenses/iris-3b/Apache-2.0.txt?url&no-inline";
import supra2ImgApache20 from "../../../desktop/licenses/supra2-img/Apache-2.0.txt?url&no-inline";
import supra2ImgSdVaeMit from "../../../desktop/licenses/supra2-img/SD-VAE-FT-MSE-MIT-DECLARATION.txt?url&no-inline";
import kandinskyImagesr2Mit from "../../../desktop/licenses/kandinsky-imagesr-2/MIT.txt?url&no-inline";
import kandinskyImagesr2VaeApache20 from "../../../desktop/licenses/kandinsky-imagesr-2/Apache-2.0.txt?url&no-inline";
import irisRepaTeacherApache20 from "../../../desktop/licenses/iris-repa-teacher/Apache-2.0.txt?url&no-inline";
// Iris restoration TRAINING-only resources (sc-25688): VGG16 / LPIPS / OpenCLIP critic trunk.
import irisRestoreTrainingTorchvisionBsd3 from "../../../desktop/licenses/iris-restore-training/torchvision-BSD-3-Clause.txt?url&no-inline";
import irisRestoreTrainingLpipsBsd2 from "../../../desktop/licenses/iris-restore-training/LPIPS-BSD-2-Clause.txt?url&no-inline";
import irisRestoreTrainingOpenClipMit from "../../../desktop/licenses/iris-restore-training/OpenCLIP-MIT.txt?url&no-inline";
import cmudictBsd2Clause from "../../../desktop/licenses/cmudict/BSD-2-Clause.txt?url&no-inline";
// Upstream CONTENT (not an algorithm port) reproduced in the native captioners: the JoyCaption
// prompt taxonomy. This is fpgaminer/joycaption's own LICENSE file, kept verbatim because it
// carries the upstream copyright line the generic Apache template does not (sc-15191 review).
import joycaptionApache20 from "../../../desktop/licenses/joycaption-source/Apache-2.0.txt?url&no-inline";
// Source-only attribution for the native body-loss architecture ports; model terms stay separate.
import aiToolkitPerceptualSourceMit from "../../../desktop/licenses/ai-toolkit-perceptual-source/MIT.txt?url&no-inline";
import aiToolkitPerceptualSourceNotice from "../../../desktop/licenses/ai-toolkit-perceptual-source/NOTICE.txt?url&no-inline";
// Upstream algorithm + vocabulary ported into sceneworks-core's YuE2 score tools (sc-22997): the
// yue2-music skill's own LICENSE file, kept verbatim.
import yue2ScoreToolsApache20 from "../../../desktop/licenses/yue2-score-tools-source/Apache-2.0.txt?url&no-inline";
// The conditional recording-cover closure has its own noncommercial terms. Keep the weights
// separate from the native port so neither implies permission to re-host the checkpoints.
import sheetsage2WeightsCcByNc from "../../../desktop/licenses/sheetsage2-weights/CC-BY-NC-4.0.txt?url&no-inline";
import mertV2FullSongWeightsCcByNc from "../../../desktop/licenses/mert-v2-fullsong-weights/CC-BY-NC-4.0.txt?url&no-inline";
import sheetsage2PortCcByNc from "../../../desktop/licenses/sheetsage2-port/CC-BY-NC-4.0.txt?url&no-inline";
// YuE2 — EXPERIMENTAL, NON-COMMERCIAL (epic sc-22988, sc-22998). Three sets of terms, kept apart:
// the CC BY-NC 4.0 weights (YuE2-3B + both VAEs, downloaded from the upstream m-a-p repos, never
// re-hosted) with the notices those repos ship; the Qwen tokenizer's Tongyi Qianwen Agreement +
// Notice (the YuE2-3B repo ships neither); and the Apache-2.0 source the native engine is ported
// from, with its MIT Oobleck VAE / SnakeBeta notices. Every file is byte-identical to the copy the
// inference crate candle-audio-yue2 vendors and pins by SHA-256 (`license::LICENSE_TEXTS`).
import yue2WeightsCcByNc from "../../../desktop/licenses/yue2/LICENSE.txt?url&no-inline";
import yue2WeightsNotices from "../../../desktop/licenses/yue2/THIRD_PARTY_NOTICES.txt?url&no-inline";
import yue2WeightsSnakeBetaMit from "../../../desktop/licenses/yue2/SnakeBeta-NVIDIA-MIT.txt?url&no-inline";
import yue2WeightsStableAudioToolsMit from "../../../desktop/licenses/yue2/stable-audio-tools-MIT.txt?url&no-inline";
import yue2QwenTiktokenLicense from "../../../desktop/licenses/yue2-qwen-tiktoken/LICENSE.txt?url&no-inline";
import yue2QwenTiktokenNotice from "../../../desktop/licenses/yue2-qwen-tiktoken/NOTICE.txt?url&no-inline";
import yue2SourceApache20 from "../../../desktop/licenses/yue2-source/Apache-2.0.txt?url&no-inline";
import yue2SourceNotices from "../../../desktop/licenses/yue2-source/THIRD_PARTY_NOTICES.txt?url&no-inline";
import yue2SourceSnakeBetaMit from "../../../desktop/licenses/yue2-source/SnakeBeta-NVIDIA-MIT.txt?url&no-inline";
import yue2SourceStableAudioToolsMit from "../../../desktop/licenses/yue2-source/stable-audio-tools-MIT.txt?url&no-inline";

// MOSS official Apache snapshots and optional DMD's published model-card declaration.
import mossImageBaseApache from "../../../desktop/licenses/moss-image-base/Apache-2.0.txt?url&no-inline";
import mossImageSftApache from "../../../desktop/licenses/moss-image-sft/Apache-2.0.txt?url&no-inline";
import mossImageProvenance from "../../../desktop/licenses/moss-image-base/PROVENANCE.txt?url&no-inline";
import mossImageDmdDeclaration from "../../../desktop/licenses/moss-image-sft-8-steps-dmd/DMD-LICENSE-DECLARATION.txt?url&no-inline";
import mossImageBaseDmdDeclaration from "../../../desktop/licenses/moss-image-base-8-steps-dmd/DMD-LICENSE-DECLARATION.txt?url&no-inline";
import mossImageDmd2Apache from "../../../desktop/licenses/moss-image-base-dmd2/LICENSE.txt?url&no-inline";

import cargoDependencyNotices from "../../../desktop/licenses/cargo-dependencies/CARGO_THIRD_PARTY_NOTICES.txt?url&no-inline";
import npmDependencyNotices from "../../../desktop/licenses/npm-dependencies/NPM_THIRD_PARTY_NOTICES.txt?url&no-inline";

// Maps each manifest document key to its bundled text asset URL. New components: add the
// files under apps/desktop/licenses/<id>/, list them in manifest.json, and wire
// their keys here. Vite emits these with the app instead of embedding the full corpus in JavaScript.
const DOCUMENT_URL = {
  "flux3-image-klein-base-qwen-apache": flux3BaseQwenApache,
  "tiny-image-autoencoders-mit": tinyImageAutoencodersMit,
  "tiny-video-autoencoders-mit": tinyVideoAutoencodersMit,
  "depth-anything-v2-base-large-cc-by-nc": depthAnythingV2CcByNc,
  "flux3-image-klein-pup-apache": flux3ImageKleinPupApache,
  "zimage-turbo-training-adapters-apache": zimageTurboTrainingAdaptersApache,
  "mp-facemesh-v2-apache": mpFacemeshV2Apache,
  "depth-anything-v2-small-apache": depthAnythingV2SmallApache,
  "vitpose-plus-base-apache": vitposePlusBaseApache,
  "sapiens-normal-0.3b-cc-by-nc": sapiensNormalCcByNc,
  "hybrik-resnet34-mit": hybrikMit,
  "elatentlpips-weights-notice": elatentlpipsWeightsNotice,
  "attention-rs-source-notice": attentionRsSourceNotice,
  "attention-rs-source-mit": attentionRsSourceMit,
  "cargo-dependencies-notices": cargoDependencyNotices,
  "npm-dependencies-notices": npmDependencyNotices,
  "moss-image-base-apache": mossImageBaseApache,
  "moss-image-sft-apache": mossImageSftApache,
  "moss-image-turbo4-declaration": mossTurbo4Declaration,
  "moss-image-provenance": mossImageProvenance,
  "moss-image-dmd-declaration": mossImageDmdDeclaration,
  "moss-image-base-dmd-declaration": mossImageBaseDmdDeclaration,
  "moss-image-dmd2-apache": mossImageDmd2Apache,
  "ffmpeg-notice": ffmpegNotice,
  "ffmpeg-gpl": ffmpegGpl,
  "onnxruntime-notice": onnxruntimeNotice,
  "onnxruntime-license": onnxruntimeLicense,
  "cuda-notice": cudaNotice,
  "flash-attention-license": flashAttentionLicense,
  "cutlass-license": cutlassLicense,
  "flash-attention-authors": flashAttentionAuthors,
  "wan2.2-ti2v-5b-apache": wanTi2v5bApache,
  "wan2.2-i2v-a14b-apache": wanI2vA14bApache,
  "wan2.2-t2v-a14b-apache": wanT2vA14bApache,
  "ltx-2.3-license": ltxLicense,
  "ltx-2.3-gemma": ltxGemma,
  "ltx-2.3-ic-loras-notice": ltx23IcLorasNotice,
  "ltx-2.5-license": ltx25License,
  "ltx-2.5-gemma-apache": ltx25GemmaApache,
  "ltx-2.5-gemma-prohibited-use": ltx25GemmaProhibitedUse,
  "ltx-2.5-notice": ltx25Notice,
  "kokoro-82m-apache": kokoroApache,
  "moss-soundeffect-v2-apache": mossApache,
  "acestep-v15-turbo-mit": acestepMit,
  "acestep-v15-sft-cover-mit": acestepSftCoverMit,
  "openvoice-v2-mit": openvoiceMit,
  "chatterbox-tts-mit": chatterboxTtsMit,
  "chatterbox-ve-mit": chatterboxMit,
  "chatterbox-perth-mit": chatterboxPerthMit,
  "moss-ttsd-v05-apache": mossTtsdApache,
  "xy-tokenizer-ttsd-apache": xyTokenizerApache,
  "moss-tts-realtime-apache": mossTtsRealtimeApache,
  "moss-audio-tokenizer-apache": mossAudioTokenizerApache,
  "yue-license": yueLicense,
  "yue-notice": yueNotice,
  "xcodec-mini-infer-license": xcodecMiniInferLicense,
  "xcodec-mini-infer-notice": xcodecMiniInferNotice,
  "mmaudio-cc-by-nc": mmaudioCcByNc,
  "mmaudio-apple-amlr": mmaudioAppleAmlr,
  "mmaudio-bigvgan-mit": mmaudioBigvganMit,
  "whisper-base-apache": whisperBaseApache,
  "image-ai-analysis-notice": imageAnalysisNotice,
  "clap-htsat-unfused-apache": clapHtsatApache,
  "anima-circlestone-labs-non-commercial-license": animaCircleStoneLabsNonCommercialLicense,
  "bernini-apache": berniniApache20,
  "chroma1-apache": chroma1Apache20,
  "flux1-dev-flux-1-dev-non-commercial-license": flux1DevFLUX1DevNonCommercialLicense,
  "flux1-schnell-apache": flux1SchnellApache20,
  "flux2-dev-flux-2-dev-non-commercial-license": flux2DevFLUX2DevNonCommercialLicense,
  "flux2-klein-flux-non-commercial-license": flux2KleinFLUXNonCommercialLicense,
  "ideogram-4-6-dev-non-commercial": ideogram46Terms,
  "ideogram-4-ideogram-non-commercial-model-agreement": ideogram4IdeogramNonCommercialModelAgreement,
  "illustrious-xl-v1-creativeml-open-rail-m": illustriousXlV1CreativeMLOpenRAILM,
  "illustrious-xl-v2-creativeml-open-rail-m": illustriousXlV2CreativeMLOpenRAILM,
  "kolors-kolors-model-license": kolorsKolorsModelLicense,
  "krea-2-notice": krea2NOTICE,
  "qwen-image-apache": qwenImageApache20,
  "qwen-image-2-1-research": qwenImage21ResearchLicense,
  "realvisxl-creativeml-open-rail-m": realvisxlCreativeMLOpenRAILM,
  "sana-apache-2.0": sanaApacheLicense,
  "sana-gemma": sanaGemma,
  "sd3.5-stability-ai-community-license": sd35StabilityAICommunityLicense,
  "sdxl-creativeml-open-rail-m": sdxlCreativeMLOpenRAILM,
  "sensenova-u1-apache": sensenovaU1Apache20,
  "z-image-apache": zImageApache20,
  "ltx-2.3-eros-ltx-2-community-license": ltx23ErosLTX2CommunityLicense,
  "krea-realtime-apache": kreaRealtimeApache20,
  "minimax-h3-notice": minimaxH3Notice,
  "minimax-h3-community-license": minimaxH3CommunityLicense,
  "minimax-h3-qwen-apache": minimaxH3QwenApache20,
  "minimax-h3-image-notice": minimaxH3ImageNotice,
  "minimax-h3-image-community-license": minimaxH3ImageCommunityLicense,
  "minimax-h3-image-qwen-apache": minimaxH3ImageQwenApache20,
  "minimax-h3-image-pe-notice": minimaxH3ImagePeNotice,
  "minimax-h3-image-training-adapter-notice": minimaxH3ImageTrainingAdapterNotice,
  "minimax-h3-image-ostris-training-adapter-notice": minimaxH3ImageOstrisTrainingAdapterNotice,
  "wan2.1-vae-alternate-apache": wan21VaeApache20,
  "scail2-mit": scail2MIT,
  "svd-stable-video-diffusion-community-license": svdStableVideoDiffusionCommunityLicense,
  "wan2.2-vace-fun-apache": wan22VaceFunApache20,
  "aura-sr-v2-apache": auraSrV2Apache20,
  "sam3-license": sam3License,
  "sam2-apache": sam2Apache20,
  "yolo11-agpl": yolo11Agpl30,
  "controlnet-tile-sdxl-apache": controlnetTileSdxlApache20,
  "pid-nvidia-license": pidNVIDIALicense,
  "real-esrgan-bsd-3-clause": realEsrganBSD3Clause,
  "qwen3-vl-caption-apache": qwen3VlCaptionApache20,
  "sensenova-loop-9b-apache": senseNovaLoopApache20,
  "qwen3.8-27b-describer-apache": qwen38DescriberApache20,
  "qwen3.8-27b-dspine-apache": qwen38DspineApache20,
  "qwen3.8-27b-dflash2-apache": qwen38Dflash2Apache20,
  "qwen3.8-27b-dflash2-domain-apache": qwen38Dflash2DomainApache20,
  "qwen4-35b-a3b-describer-apache": qwen4DescriberApache20,
  "qwen4-35b-a3b-dflash2-apache": qwen4Dflash2Apache20,
  "qwen4-35b-a3b-dflash2-domain-apache": qwen4Dflash2DomainApache20,
  "gemma4-31b-describer-apache": gemma431bDescriberApache20,
  "gemma4-26b-a4b-describer-apache": gemma426bA4bDescriberApache20,
  "gemma4-31b-assistant-draft-apache": gemma431bAssistantDraftApache20,
  "seedvr2-apache": seedvr2Apache20,
  "dwpose-apache": dwposeApache20,
  "insightface-model-notice": insightfaceModelNotice,
  "cephes-bsd-3-clause": cephesBsd3Clause,
  "mage-mit": mageMit,
  "flux3-image-klein-flux-kommunity-license": flux3ImageKleinFLUXKommunityLicense,
  "iris-3b-apache": iris3bApache20,
  "supra2-img-apache": supra2ImgApache20,
  "supra2-img-sd-vae-mit": supra2ImgSdVaeMit,
  "kandinsky-imagesr-2-mit": kandinskyImagesr2Mit,
  "kandinsky-imagesr-2-vae-apache": kandinskyImagesr2VaeApache20,
  "iris-repa-teacher-apache": irisRepaTeacherApache20,
  "iris-restore-training-torchvision-bsd-3-clause": irisRestoreTrainingTorchvisionBsd3,
  "iris-restore-training-lpips-bsd-2-clause": irisRestoreTrainingLpipsBsd2,
  "iris-restore-training-open-clip-mit": irisRestoreTrainingOpenClipMit,
  "cmudict-bsd-2-clause": cmudictBsd2Clause,
  "joycaption-source-apache": joycaptionApache20,
  "ai-toolkit-perceptual-source-mit": aiToolkitPerceptualSourceMit,
  "ai-toolkit-perceptual-source-notice": aiToolkitPerceptualSourceNotice,
  "yue2-score-tools-source-apache": yue2ScoreToolsApache20,
  "sheetsage2-weights-cc-by-nc": sheetsage2WeightsCcByNc,
  "mert-v2-fullsong-weights-cc-by-nc": mertV2FullSongWeightsCcByNc,
  "sheetsage2-port-cc-by-nc": sheetsage2PortCcByNc,
  "yue2-weights-cc-by-nc": yue2WeightsCcByNc,
  "yue2-weights-third-party-notices": yue2WeightsNotices,
  "yue2-weights-snakebeta-mit": yue2WeightsSnakeBetaMit,
  "yue2-weights-stable-audio-tools-mit": yue2WeightsStableAudioToolsMit,
  "yue2-qwen-tiktoken-license": yue2QwenTiktokenLicense,
  "yue2-qwen-tiktoken-notice": yue2QwenTiktokenNotice,
  "yue2-source-apache": yue2SourceApache20,
  "yue2-source-third-party-notices": yue2SourceNotices,
  "yue2-source-snakebeta-mit": yue2SourceSnakeBetaMit,
  "yue2-source-stable-audio-tools-mit": yue2SourceStableAudioToolsMit,
};

export const bundledLicenses = (manifest.components ?? []).map((component) => ({
  ...component,
  documents: (component.documents ?? [])
    .map((doc) => ({ key: doc.key, label: doc.label, url: DOCUMENT_URL[doc.key] }))
    .filter((doc) => typeof doc.url === "string"),
}));

export const licensesIntro = manifest.description ?? "";

/**
 * The bundled licence component that PRIMARILY attributes a catalog model, or null.
 *
 * Matches on `models[]` — the exclusive primary-attribution field `check-license-coverage` uses —
 * and deliberately NOT on `appliesToModels[]`, which lists products a component's terms merely
 * COMPOSE with (the Wan 2.1 alternate decoder applies to five models it does not license). Used to
 * label a model's persistent licence row with the licence's real name (sc-24108); the catalog entry
 * carries `licenseUrl`/`licenseNotice` but no human licence name of its own.
 *
 * @param {string} modelId
 * @param {Array<object>} [components]
 */
export function licenseComponentForModel(modelId, components = bundledLicenses) {
  if (!modelId) {
    return null;
  }
  return (
    (components ?? []).find(
      (component) => Array.isArray(component?.models) && component.models.includes(modelId),
    ) ?? null
  );
}
