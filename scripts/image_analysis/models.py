"""Pinned offline CPU candidates for the manual image analysis qualification."""
from __future__ import annotations

import hashlib
import importlib.util
import math
import shutil
import sys
import urllib.request
from types import SimpleNamespace

COMMFOR = "6076002bf0d9dd37537f965ee2f06f826c333b61"
INT8 = "e3cfe99f2841930a040a6281682c10c989965603"
DETECTRA = "2bbc31161daa46932e05ee6f96e7016ee817bbde"
FRONTIER = "16db135220b318d811b207db576d90368980b595"
SAFE = "4e998724651b227def64f5be0cd60c0aa1552c35"
UNIVFD = "030495aea3300a8b54c0ec37ec7fe1dd7e63c619"
PATCH = "bbbce9dfb36d86c36fc49585d2e24962644f296c"
HF = "https://huggingface.co"
GH = "https://raw.githubusercontent.com"
MS = f"https://www.modelscope.cn/api/v1/datasets/aemilia/AIGCDetectionBenchMark/repo?Revision={PATCH}&FilePath=PatchCraft/"
CLIP = "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836"

# Only immutable, digest-verified assets enter the execution process. Each
# evaluator uses the CPU path from the authors' pinned model and test transforms.
ASSETS = {
    "commfor": {
        "model.safetensors": (f"{HF}/OwensLab/commfor-model-384/resolve/{COMMFOR}/model.safetensors", "b89f36275f3bf5e2b040eee36597a8f19db051bff9a473a9cf7b2466284fb387"),
        "LICENSE": ("https://raw.githubusercontent.com/JeongsooP/Community-Forensics/ee5b71d43db0f3779e1edd64ee927b13f2dd6ad4/LICENSE", "7ca7b8f7aaf663c7941e3bb851a4c1bbfdef51d5503be93711614f528569a5c6"),
    },
    "cifake-int8": {
        "model.onnx": (f"{HF}/onnx-community/ai-image-detection-ONNX/resolve/{INT8}/onnx/model_int8.onnx", "08b349f1b535f2f0cc2a8610bbf57c27593a0364e78b6c91205c0ff2bf29d714"),
    },
    "detectra-v3": {
        "model.onnx": (f"{HF}/TensorFold/detectra-v1/resolve/{DETECTRA}/model.onnx", "1414b9aafaa01a644ed706224973f09b53a1388282104409862df9893b1b962b"),
    },
    "frontier-2026-08": {
        "model.onnx": (f"{HF}/Thermostatic/community-forensics-frontier-detector-2026-08/resolve/{FRONTIER}/community_forensics_frontier_fp16.onnx", "d75791ba2fa59146025d342cfaafa9ddeab24af117642a94f752ee4c1619375d"),
    },
    "safe": {
        "model.pth": (f"{GH}/Ouxiang-Li/SAFE/{SAFE}/checkpoint/checkpoint-best.pth", "b3f5ecfb46a154ed553aaaf4bf3ba59182310726ddb0cbb1fe42bd0e22d2f20e"),
        "resnet.py": (f"{GH}/Ouxiang-Li/SAFE/{SAFE}/models/resnet.py", "f0d3956e8586f0c122a06f2b674799f21b82d65690b3460b06e15679ae7be528"),
    },
    "univfd": {
        "head.pth": (f"{GH}/WisconsinAIVision/UniversalFakeDetect/{UNIVFD}/pretrained_weights/fc_weights.pth", "477100745713bcc957beb2b40859536859b6483fd6301b3b9293151b194c7847"),
        "model.py": (f"{GH}/WisconsinAIVision/UniversalFakeDetect/{UNIVFD}/models/clip/model.py", "c071d011e92226f1ca0a6f7c5098d8d7d08eadc7d6db125a81b52fc234b1ec59"),
        "clip.pt": (f"https://openaipublic.azureedge.net/clip/models/{CLIP}/ViT-L-14.pt", CLIP),
    },
    "patchcraft": {
        "model.pth": (MS + "weights/RPTC.pth", "c1c9612cc47215d7c4cbdc5ddff52a4312519d697fd0830ce478f63f58e733fd"),
        "patch_network/RPTC.py": (MS + "networks/RPTC.py", "27d7d4151b15d033fc930be25a812c47d75657aceaaae1985eb5bbc245d48aa9"),
        "patch_network/srm_filter_kernel.py": (MS + "networks/srm_filter_kernel.py", "fec65520d17bfe3ccbe5680dd6db2b35fd86f09f9c28abfa6b1739840fccb7da"),
        "process.py": (MS + "data/process.py", "cb1fe73e4ba2ac31af6583dbab4c78377475242ecc18a9e0110cea6fb9ad1268"),
    },
}
CANDIDATES = {
    "commfor": {"revision": COMMFOR, "license": "MIT", "format": "FP32 timm single-logit ViT-S/16, exported to ONNX opset 17", "reference": "https://github.com/JeongsooP/Community-Forensics/tree/ee5b71d43db0f3779e1edd64ee927b13f2dd6ad4"},
    "cifake-int8": {"revision": INT8, "license": "Apache-2.0", "format": "published INT8 ONNX ViT", "reference": f"{HF}/onnx-community/ai-image-detection-ONNX/tree/{INT8}"},
    "safe": {"revision": SAFE, "license": "Apache-2.0", "format": "PyTorch ResNet with DWT, requires wavelet transform", "reference": f"https://github.com/Ouxiang-Li/SAFE/tree/{SAFE}"},
    "univfd": {"revision": UNIVFD, "license": "MIT", "format": "FP32 OpenAI CLIP ViT-L/14 vision features and trained linear head", "reference": f"https://github.com/WisconsinAIVision/UniversalFakeDetect/tree/{UNIVFD}"},
    "patchcraft": {"revision": PATCH, "license": "Apache-2.0 (author ModelScope collection)", "format": "PyTorch RPTC, fixed-seed patch sampling and SRM", "reference": "https://modelscope.cn/datasets/aemilia/AIGCDetectionBenchMark/files"},
    "detectra-v3": {"revision": DETECTRA, "license": "MIT", "format": "FP16 ONNX opset 17, FP32 pixel_values and logit", "reference": f"{HF}/TensorFold/detectra-v1/tree/{DETECTRA}"},
    "frontier-2026-08": {"revision": FRONTIER, "license": "MIT", "format": "FP16 ONNX opset 17, FP32 images and logits", "reference": f"{HF}/Thermostatic/community-forensics-frontier-detector-2026-08/tree/{FRONTIER}"},
}
CANDIDATE_SETS = {
    "original": ("commfor", "cifake-int8", "safe", "univfd", "patchcraft"),
    "frontier": ("detectra-v3", "frontier-2026-08"),
}
# Both fine-tunes retain the original 440px short-side / 384px center-crop
# geometry, ImageNet normalization and positive synthetic-class logit.
COMMFOR_MODELS = ("commfor", *CANDIDATE_SETS["frontier"])
EXCLUSIONS = {
    "deeclip": {"revision": "7ad13c436b807aead918c8a6d4761c1c1f4e9135", "reference": "https://github.com/Mamadou-Keita/DeeCLIP/tree/7ad13c436b807aead918c8a6d4761c1c1f4e9135", "reason": "The authors link Dropbox weights without a checksum or an explicit weight license. No repository license file."}
}
IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def stage(candidate, cache):
    folder = cache / candidate
    for name, (url, digest) in ASSETS[candidate].items():
        path = folder / name
        if path.is_file() and sha256(path) == digest:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".partial")
        with urllib.request.urlopen(url, timeout=90) as response, tmp.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        if sha256(tmp) != digest:
            raise ValueError(f"Asset digest mismatch for {candidate}/{name}")
        tmp.replace(path)


def source_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def commfor_reference(folder):
    import timm
    from safetensors.torch import load_file

    model = timm.create_model("vit_small_patch16_384.augreg_in21k_ft_in1k", pretrained=False, num_classes=1)
    state = load_file(str(folder / "model.safetensors"), device="cpu")
    model.load_state_dict({k.removeprefix("vit."): v for k, v in state.items()}, strict=True)
    return model.eval()


def input_array(image, candidate):
    """Reproduce torchvision PIL Resize+CenterCrop or ViTFeatureExtractor."""
    import numpy as np
    from PIL import Image

    if candidate in COMMFOR_MODELS:
        w, h = image.size
        short = min(w, h)
        w, h = w * 440 // short, h * 440 // short
        # torchvision CenterCrop rounds .5 to even.
        left, top = round((w - 384) / 2), round((h - 384) / 2)
        image = image.resize((w, h), Image.Resampling.BILINEAR).crop(
            (left, top, left + 384, top + 384))
        mean, std = IMAGENET
    else:
        image = image.resize((224, 224), Image.Resampling.BILINEAR)
        mean = std = [0.5] * 3
    arr = np.asarray(image, dtype=np.float32) / 255
    arr = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None])


def onnx_session(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def load_detector(candidate, cache):
    folder = cache / candidate
    if candidate in COMMFOR_MODELS or candidate == "cifake-int8":
        session = onnx_session(folder / "model.onnx")
        name = session.get_inputs()[0].name

        def predict_onnx(image):
            logits = session.run(None, {name: input_array(image, candidate)})[0][0]
            if candidate in COMMFOR_MODELS:
                margin = float(logits.item())
            else:
                margin = float(logits[1] - logits[0])
            # Branch to avoid overflow on saturated logits.
            if margin >= 0:
                return 1 / (1 + math.exp(-margin))
            exp_margin = math.exp(margin)
            return exp_margin / (1 + exp_margin)
        return predict_onnx

    import torch
    from torchvision import transforms as T

    torch.set_num_threads(2)
    if candidate == "safe":
        model = source_module("safe_resnet", folder / "resnet.py").resnet50(num_classes=2)
        model.load_state_dict(torch.load(folder / "model.pth", map_location="cpu", weights_only=True)["model"])
        prepare = T.Compose([T.CenterCrop(256), T.ToTensor()])
    elif candidate == "univfd":
        model_source = source_module("univfd_clip", folder / "model.py")
        jit = torch.jit.load(str(folder / "clip.pt"), map_location="cpu")
        # Upstream CLIP forward uses the unnormalized image embedding.
        vision = model_source.build_model(jit.state_dict()).visual.float()
        del jit
        head = torch.nn.Linear(768, 1)
        head.load_state_dict(torch.load(folder / "head.pth", map_location="cpu", weights_only=True))
        model = torch.nn.Sequential(vision, head)
        prepare = T.Compose([T.CenterCrop(224), T.ToTensor(), T.Normalize(
            [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])])
    elif candidate == "patchcraft":
        sys.path.insert(0, str(folder))
        from patch_network.RPTC import Net
        process = source_module("patch_process", folder / "process.py")
        model = Net()
        states = torch.load(folder / "model.pth", map_location="cpu", weights_only=True)
        model.load_state_dict({k.removeprefix("module."): v for k, v in states["netC"].items()})
        options = SimpleNamespace(patch_num=3, loadSize=256)

        def prepare(image):
            # Freeze spatial sampling for repeatable evidence, independent of order.
            torch.manual_seed(42)
            return process.processing_RPTC(image, options)
    else:
        raise ValueError(candidate)
    model.eval()

    @torch.inference_mode()
    def predict(image):
        logits = model(prepare(image).unsqueeze(0))
        if candidate == "safe":
            return logits.softmax(1)[0, 1].item()
        return logits.sigmoid().item()
    return predict
