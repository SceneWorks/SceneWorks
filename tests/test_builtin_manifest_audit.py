"""Structural audits of the live ``config/manifests/builtin.models.jsonc``.

These assertions guard the shipped catalog config, NOT worker runtime behaviour.
They were originally embedded in ``tests/test_worker_image_adapters.py`` (the
retired Python worker's adapter suite), which meant a future ``apps/worker``
deletion (epic 8283, Python eradication) would silently take the live-catalog
gates down with it. sc-8861 (F-059) extracts them here so the coverage survives
that deletion: this module parses the manifest file DIRECTLY and imports no
``scene_worker`` symbol at module scope.

The manifest is a JSONC file (the Rust API owns the canonical parser). Two
self-contained readers are inlined below rather than imported from
``tests/worker_runtime_shared.py`` (that helper module top-imports
``scene_worker``, which would re-couple these audits to the retired worker):

  * ``_strip_jsonc_comments`` + ``_load_builtin_models_manifest`` parse the file
    to a dict for every capability, UI-wiring, and per-model ``mlx`` audit.

The three character_image ENGINE-WIRING guards that used to live here additionally
cross-referenced the retired Python worker's ``MODEL_TARGETS`` table via a lazy
``importorskip``, so they degraded to a clean SKIP once ``apps/worker`` was deleted
(epic 8283) — losing their coverage. sc-9513 (F-059 follow-up) reimplemented them
against the Rust worker's own character-image engine wiring, reading this SAME
embedded manifest, in ``crates/sceneworks-worker/src/engines.rs`` (the tests
``character_image_capability_implies_engine_or_tuning_declaration`` /
``kolors_declares_strict_pose_controlnet`` /
``models_with_engine_block_advertise_character_image``). This module now imports no
``scene_worker`` symbol at all.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import subprocess
from functools import lru_cache
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "config" / "manifests" / "builtin.models.jsonc"
SCHEMA_PATH = ROOT / "packages" / "schemas" / "model-manifest.schema.json"
EVIDENCE_PATH = ROOT / "config" / "manifests" / "registry" / "evidence.json"
ENGINE_TABLE_PATH = ROOT / "crates" / "sceneworks-worker" / "src" / "engines.rs"
WORKER_SOURCE_PATH = ROOT / "crates" / "sceneworks-worker" / "src"
CONTROL_WEIGHTS_PATH = ROOT / "crates" / "sceneworks-core" / "src" / "control_weights.rs"

EXPECTED_SHIPPED_CONTROL_WEIGHTS = frozenset(
    {
        (
            "flux1_dev_control",
            "Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0",
            "diffusion_pytorch_model.safetensors",
            "5d700aaad96c5ddcdf8a38ef9b22a82aac2c38e5",
        ),
        (
            "flux2_dev_control",
            "alibaba-pai/FLUX.2-dev-Fun-Controlnet-Union",
            "FLUX.2-dev-Fun-Controlnet-Union-2602.safetensors",
            "b3dcd7836a0e926248dac3ccba8fc0853495764b",
        ),
        (
            "z_image_turbo_control",
            "alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1",
            "Z-Image-Turbo-Fun-Controlnet-Union-2.1-8steps.safetensors",
            "5155fc56d17821007d6f62ac192c09e0f0e72016",
        ),
        (
            "z_image_control",
            "alibaba-pai/Z-Image-Fun-Controlnet-Union-2.1",
            "Z-Image-Fun-Controlnet-Union-2.1.safetensors",
            "755999a934909bd5832e20718bb7c639d2a63eb9",
        ),
        (
            "z_image_control",
            "alibaba-pai/Z-Image-Fun-Controlnet-Union-2.1",
            "diffusion_pytorch_model.safetensors",
            "755999a934909bd5832e20718bb7c639d2a63eb9",
        ),
        (
            "qwen_image_control",
            "SceneWorks/qwen-image-2512-fun-controlnet-union",
            "q4/model.safetensors",
            "a061fbc42a4744d6a7ec206370fbd3a37d4a7cca",
        ),
        (
            "qwen_image_control",
            "SceneWorks/qwen-image-2512-fun-controlnet-union",
            "q8/model.safetensors",
            "a061fbc42a4744d6a7ec206370fbd3a37d4a7cca",
        ),
        (
            "qwen_image_control",
            "SceneWorks/qwen-image-2512-fun-controlnet-union",
            "bf16/model.safetensors",
            "a061fbc42a4744d6a7ec206370fbd3a37d4a7cca",
        ),
        (
            "sdxl",
            "xinsir/controlnet-openpose-sdxl-1.0",
            "diffusion_pytorch_model.safetensors",
            "23f966cd5cfdd3f7729c903e243d87152162d2b7",
        ),
        (
            "kolors_control",
            "Kwai-Kolors/Kolors-ControlNet-Pose",
            "diffusion_pytorch_model.safetensors",
            "83e35a8033a89d2e75044b412d0e2474111578f7",
        ),
        (
            "krea_2_turbo_control",
            "SceneWorks/krea2-pose-controlnet-beta",
            "control_step5000.safetensors",
            "cb3a0ac7590f5ec594a4eeb43b95ee1da0b5a0ac",
        ),
    }
)


def _strip_jsonc_comments(body: str) -> str:
    """Mirror scripts/check-scaffold.mjs::stripJsoncComments so the audit reads
    the real `config/manifests/builtin.models.jsonc` without a JSONC dependency.
    Walks the body char-by-char, suppressing // line and /* block */ comments
    but leaving them intact when they appear inside string literals.
    """
    result: list[str] = []
    in_string = False
    escaped = False
    i = 0
    while i < len(body):
        char = body[i]
        nxt = body[i + 1] if i + 1 < len(body) else ""
        if in_string:
            result.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            i += 1
            continue
        if char == '"':
            in_string = True
            result.append(char)
            i += 1
            continue
        if char == "/" and nxt == "/":
            while i < len(body) and body[i] != "\n":
                i += 1
            result.append("\n")
            continue
        if char == "/" and nxt == "*":
            i += 2
            while i < len(body) - 1 and not (body[i] == "*" and body[i + 1] == "/"):
                i += 1
            i += 2
            continue
        result.append(char)
        i += 1
    return "".join(result)


@lru_cache(maxsize=None)
def _cached_jsonc(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8")
    return json.loads(_strip_jsonc_comments(raw))


@lru_cache(maxsize=None)
def _cached_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_builtin_models_manifest() -> dict:
    # Legacy structural audits exercise the effective catalog shape. The authored v2 file
    # keeps only product fields; the core catalog projects these measured rows at load time.
    manifest = copy.deepcopy(_cached_jsonc(MANIFEST_PATH))
    evidence = _cached_json(EVIDENCE_PATH)
    for model in manifest["models"]:
        row = evidence.get(model["id"], {})
        model.update(copy.deepcopy(row.get("model", {})))
        for backend in ("mlx", "candle"):
            if backend in row:
                model[backend].update(copy.deepcopy(row[backend]))
        for measured in row.get("downloads", []):
            keys = ("provider", "repo", "revision", "variant", "files")
            matches = [
                download for download in model.get("downloads", [])
                if all(download.get(key) == measured.get(key) for key in keys)
                and ("platforms" not in measured or download.get("platforms") == measured["platforms"])
            ]
            assert len(matches) == 1, f"{model['id']}: ambiguous measured download"
            matches[0]["footprint"].update(copy.deepcopy(measured["footprint"]))
    manifest["schemaVersion"] = 1
    return manifest


RETIRED_VIDEO_MODES = {
    "video_to_video",
    "reference_video_to_video",
    "multi_video_to_video",
    "ads2v",
}


def test_builtin_catalog_excludes_retired_models():
    retired_ids = {
        # SW-F384 (image)
        "boogu_image",
        "boogu_image_turbo",
        "boogu_image_edit",
        "lens",
        "lens_turbo",
        "mage_flow_base",
        "mage_flow",
        "mage_flow_turbo",
        "mage_flow_edit_base",
        "mage_flow_edit",
        "mage_flow_edit_turbo",
        "taef2",
        # SW-F407 (video, image and utility)
        "bernini",
        "bernini_image",
        "krea_realtime_14b",
        "svd",
        "aura_sr_v2",
        # SW-F408 (Chroma and SenseNova-U1 8B / Infographic V2)
        "chroma1_hd",
        "chroma1_base",
        "chroma1_flash",
        "sensenova_u1_8b",
        "sensenova_u1_8b_fast",
        "sensenova_u1_8b_infographic_v2",
        "sensenova_u1_8b_infographic_v2_fast",
    }
    # SenseNova-U1 retires by exact catalog ID only: Infographic V3 keeps the `sensenova-u1`
    # family and `sensenova_u1` adapter, so neither is a retired family identity.
    retired_families = {"bernini", "krea-realtime", "svd", "aura-sr", "chroma"}
    models = _load_builtin_models_manifest()["models"]
    model_ids = {model["id"] for model in models}
    assert not (reintroduced := model_ids & retired_ids), sorted(reintroduced)
    for model in models:
        identities = {model.get(key) for key in ("family", "adapter")}
        assert not (identities & retired_families), (model["id"], identities & retired_families)
        assert not (set(model.get("loraCompatibility", {}).get("families", [])) & retired_families), model["id"]
        offered = set(model.get("capabilities", [])) | set(model.get("ui", {}).get("recommendedFor", []))
        assert not (offered & RETIRED_VIDEO_MODES), (model["id"], sorted(offered & RETIRED_VIDEO_MODES))
    # Retained families stay offered: representative image and video models remain.
    for retained in ("krea_2_turbo", "z_image_turbo", "wan_2_2", "ltx_2_3", "minimax_h3_ref"):
        assert retained in model_ids, retained
    reference = next(model for model in models if model["id"] == "minimax_h3_ref")
    assert "reference_to_video" in reference["capabilities"]


def test_v2_product_manifest_keeps_memory_evidence_out_of_authored_rows() -> None:
    product = _cached_jsonc(MANIFEST_PATH)
    assert product["schemaVersion"] == 2
    schema = _load_schema(SCHEMA_PATH)
    assert not list(jsonschema.Draft202012Validator(schema).iter_errors(product))
    projected = _load_builtin_models_manifest()["models"]
    assert product["models"], "the v2 product manifest ships models"
    assert len(product["models"]) == len(projected)
    assert [model["id"] for model in product["models"]] == [model["id"] for model in projected]
    measured = {"minMemoryGb", "minMemoryGbByTier", "memoryStrategyContract",
                "memoryStrategyCapabilities", "memoryStrategyStructuralExemptions", "calibrations",
                "vramGbByTier", "vramMeasuredPixels", "supportsSequentialOffload",
                "sequentialPeakGb", "measured", "imageActivationGbPerMegapixel", "turboFit",
                "control", "memoryDeclarationWithhold", "measuredSiblingActiveDiskFraction"}
    for model in product["models"]:
        assert "minMemoryGb" not in model
        for backend in ("mlx", "candle"):
            assert not (measured & model.get(backend, {}).keys()), model["id"]
        for download in model.get("downloads", []):
            assert not ({"residentMemoryBytes", "peakMemoryBytes", "measuredPixels"}
                        & download.get("footprint", {}).keys()), model["id"]


def _load_schema(path: Path) -> dict:
    return copy.deepcopy(_cached_json(path))


def test_cached_manifest_and_schema_loaders_return_isolated_copies():
    first_manifest = _load_builtin_models_manifest()
    original_id = first_manifest["models"][0]["id"]
    first_manifest["models"][0]["id"] = "mutated"
    assert _load_builtin_models_manifest()["models"][0]["id"] == original_id

    first_schema = _load_schema(SCHEMA_PATH)
    original_type = first_schema["type"]
    first_schema["type"] = "mutated"
    assert _load_schema(SCHEMA_PATH)["type"] == original_type


def test_ltx25_builtin_manifest_uses_published_tier_sizes_and_geometry():
    """sc-18781: one selected tier installs both published transformer identities."""
    manifest = _load_builtin_models_manifest()
    model = next(model for model in manifest["models"] if model["id"] == "ltx_2_5")
    co_requisites = [row for row in model["downloads"] if row.get("coRequisite") is True]
    audio_encoder = {
        "provider": "huggingface",
        "repo": "SceneWorks/ltx-2.5-mlx",
        "revision": "081658ce6886cacba20817ce0359bbefef706ff2",
        "componentId": "ltx25_clip_audio_encoder",
        "variant": "q4",
        "coRequisite": True,
        "required": "soft",
        "files": ["bundles/dev/int8-convrot/vae/ltx-2.5-audio-vae-bf16.safetensors"],
        "expectedSha256": "c52733d37f6a7fb7949c3dc0fb468c6cb2169e4d836983a73babb9f0d54837a5",
        "expectedSizeBytes": 364_866_540,
        "estimatedSizeBytes": 364_866_540,
        "platforms": list(_OSES),
    }
    assert [row for row in co_requisites if row.get("required") == "soft"] == [audio_encoder]
    # Exact published-directory bytes per (repository, tier). SW-7285: off-Mac the packed q4/q8 come
    # from the Candle-native GGML twin (its own published sizes); bf16 is the MLX re-host everywhere.
    expected_bytes = {
        ("SceneWorks/ltx-2.5-mlx", "q4"): 82_001_054_462,
        ("SceneWorks/ltx-2.5-mlx", "q8"): 83_672_150_720,
        ("SceneWorks/ltx-2.5-mlx", "bf16"): 145_561_765_732,
        ("SceneWorks/ltx-2.5-candle", "q4"): 84_763_815_118,
        ("SceneWorks/ltx-2.5-candle", "q8"): 83_671_205_120,
    }
    for os_name in _OSES:
        visible = _downloads_for_os(model, os_name)
        assert [
            row for row in visible if row.get("componentId") == audio_encoder["componentId"]
        ] == [audio_encoder], os_name
        primary_rows = [row for row in visible if row.get("coRequisite") is not True]
        tiers = {row["variant"]: row for row in primary_rows}
        assert len(primary_rows) == len(tiers) == 3, os_name
        assert set(tiers) == {"q4", "q8", "bf16"}, os_name
        mlx_repo = "SceneWorks/ltx-2.5-mlx"
        expected_q4 = (
            (mlx_repo, "081658ce6886cacba20817ce0359bbefef706ff2")
            if os_name == "macos"
            else ("SceneWorks/ltx-2.5-candle", "7ff1e7230bb555f37c55cd55a343e51289e3897e")
        )
        assert (tiers["q4"]["repo"], tiers["q4"]["revision"]) == expected_q4, os_name
        for tier, row in tiers.items():
            expected_repo = (
                _packed_tier_repo_for_os(model, mlx_repo, os_name) if tier != "bf16" else mlx_repo
            )
            assert row["repo"] == expected_repo, (os_name, tier)
            assert row["files"] == [f"distilled/{tier}/*", f"dev/{tier}/*"]
            measured_bytes = expected_bytes[(row["repo"], tier)]
            assert row["estimatedSizeBytes"] == measured_bytes
            assert row["footprint"]["diskSizeBytes"] == measured_bytes
            # Unmeasured: the MLX rows declare it as null evidence; the twin carries no evidence row.
            assert row["footprint"].get("residentMemoryBytes") is None
            assert row["footprint"].get("peakMemoryBytes") is None

    expected_co_requisites = {
        ("enhancer/*",): 23_951_748_129,
        ("distilled_lora/ltx-2.5-22b-distilled-lora-450-bf16.safetensors",): 8_899_889_568,
    }
    hard_co_requisites = [row for row in co_requisites if row.get("required") != "soft"]
    assert len(hard_co_requisites) == len(expected_co_requisites)
    for row in hard_co_requisites:
        expected_platforms = ["macos"] if row["files"] == ["enhancer/*"] else ["macos", "windows", "linux"]
        assert row["platforms"] == expected_platforms
        assert row["estimatedSizeBytes"] == expected_co_requisites[tuple(row["files"])]

    assert model["defaults"]["steps"] == 8
    assert model["limits"]["steps"] == [8, 30]
    assert model["limits"]["requiresDimensionsMultipleOf"] == 64
    assert "maxPixels" not in model["limits"]


def test_ltx25_builtin_manifest_declares_the_exact_backend_memory_ladders():
    """sc-18800: static declarations mirror the two provider contracts without false exemptions."""
    manifest = _load_builtin_models_manifest()
    model = next(model for model in manifest["models"] if model["id"] == "ltx_2_5")

    assert model["mlx"]["memoryStrategyCapabilities"] == {
        "bounded_decode": {
            "parameters": {"decodeTileEdge": 192, "decodeOverlap": 64},
            "overlays": ["none", "lora"],
        },
        "bounded_attention": {
            "parameters": {"attentionChunkSize": 16_777_216},
            "overlays": ["none", "lora"],
        },
        "bounded_transformer_residency": {
            "parameters": {
                "transformerWindowSize": 1,
                "transformerWindowComponent": "Dit",
            },
            "overlays": ["none"],
        },
    }
    assert model["candle"] == {
        "memoryStrategyCapabilities": {
            "bounded_decode": {
                "parameters": {"decodeTileEdge": 192, "decodeOverlap": 64},
                "overlays": ["none", "lora"],
                "tiers": ["q4", "q8", "bf16"],
            },
            "bounded_attention": {
                "parameters": {"attentionChunkSize": 16_777_216},
                "overlays": ["none", "lora"],
                "tiers": ["q4", "q8", "bf16"],
            },
            "bounded_transformer_residency": {
                "parameters": {
                    "transformerWindowSize": 1,
                    "transformerWindowComponent": "Dit",
                },
                "overlays": ["none"],
                "tiers": ["q4", "q8", "bf16"],
            },
        }
    }
    for backend in ("mlx", "candle"):
        assert "memoryStrategyStructuralExemptions" not in model[backend]
    assert "supportsSequentialOffload" not in model["candle"]


def test_minimax_h3_sibling_dit_partition_ships_wherever_its_tier_does():
    """sc-22738: `transformer_ref/` is part of the MINIMUM LOADABLE SET, not a Ref2VA extra.

    Both engines open `transformer/config.json` AND `transformer_ref/config.json` on every load
    regardless of task, so a platform that gets the tier's base DiT and not its sibling gets an
    install that cannot render at all. The `transformer_ref` co-requisites were scoped
    ``["macos"]`` while the packed q4/q8 primaries shipped to all three platforms, which made the
    off-Mac q4/q8 install a hard load failure by construction: CUDA campaign run 34356681566
    fetched both tier roots on the Windows box and every ``minimax_h3``/``minimax_h3_ref`` q4/q8
    cell still planned ``weights_missing`` naming ``transformer_ref/config.json``.

    The rule asserted here is the parity, not a literal platform list: whatever platforms a tier's
    primary rehost row ships to, that tier's sibling partition ships to the same ones. bf16 is
    therefore free to stay macOS-only on ``minimax_h3`` — its primary is — because the off-Mac
    dense leg loads from the ``MiniMaxAI/MiniMax-H3`` snapshot root instead.
    """
    models = {model["id"]: model for model in _load_builtin_models_manifest()["models"]}
    mlx_rehost = "SceneWorks/minimax-h3-mlx"
    for (model_id, primary_partition, sibling_partition), os_name in [
        (pair, os_name)
        for pair in [
            ("minimax_h3", "transformer", "transformer_ref"),
            ("minimax_h3_ref", "transformer_ref", "transformer"),
        ]
        for os_name in _OSES
    ]:
        # Per OS, the tier rows of whichever re-host that OS installs packed tiers from (SW-7285:
        # the Candle-native twin off-Mac), plus the MLX re-host for the dense bf16 partitions.
        packed = _packed_tier_repo_for_os(models[model_id], mlx_rehost, os_name)
        rows = [
            d for d in _downloads_for_os(models[model_id], os_name)
            if d["repo"] == (mlx_rehost if d.get("variant") == "bf16" else packed)
        ]
        for tier in ("q4", "q8", "bf16"):
            primary = [
                d for d in rows
                if d.get("variant") == tier
                and d.get("files") == [f"{tier}/{primary_partition}/*"]
            ]
            sibling = [
                d for d in rows
                if d.get("variant") == tier
                and d.get("files") == [f"{tier}/{sibling_partition}/*"]
            ]
            if not primary and not sibling:
                # This OS installs the tier's DiT pair from elsewhere (the off-Mac base-entry
                # bf16 is the upstream snapshot root).
                continue
            assert len(primary) == 1, (model_id, os_name, tier, primary_partition)
            assert len(sibling) == 1, (model_id, os_name, tier, sibling_partition)
            assert sibling[0]["platforms"] == primary[0]["platforms"], (
                f"{model_id}:{tier}: {sibling_partition} ships to "
                f"{sibling[0]['platforms']} but {primary_partition} ships to "
                f"{primary[0]['platforms']}; both engines probe "
                f"{sibling_partition}/config.json on EVERY load, so the narrower row makes that "
                "platform's install unloadable"
            )



def _model_table_default_repos() -> dict[str, str]:
    """Read the worker's pure-data ``MODEL_TABLE`` without importing Rust.

    Each row is deliberately flat, so anchoring the two string fields inside a
    ``ModelRow`` block is sufficient and keeps this catalog audit independent of
    target-specific worker compilation.
    """
    source = ENGINE_TABLE_PATH.read_text(encoding="utf-8")
    table = source.split("pub(crate) const MODEL_TABLE", maxsplit=1)[1].split("];", maxsplit=1)[0]
    rows: dict[str, str] = {}
    for block in re.findall(r"ModelRow\s*\{(.*?)\n\s*\},", table, flags=re.DOTALL):
        model_id = re.search(r'sceneworks_id:\s*"([^"]+)"', block)
        default_repo = re.search(r'default_repo:\s*"([^"]+)"', block)
        assert model_id and default_repo, f"unparseable MODEL_TABLE row:\n{block}"
        assert model_id.group(1) not in rows, f"duplicate MODEL_TABLE id: {model_id.group(1)}"
        rows[model_id.group(1)] = default_repo.group(1)
    assert rows, "MODEL_TABLE parser found no rows"
    return rows


def test_every_model_table_default_repo_is_installed_by_a_builtin_model():
    """sc-14476: a worker fallback may only name a repo the model installer stages.

    Built-ins intentionally have no top-level ``repo``; the worker lanes therefore
    resolve through ``MODEL_TABLE.default_repo``. Keep the assertion direction
    table -> downloads: co-requisites and shared components legitimately add extra
    download repos that need no table row.
    """
    manifest = _load_builtin_models_manifest()
    downloads_by_id = {
        model["id"]: {
            download["repo"]
            for download in model.get("downloads", [])
            if download.get("provider", "huggingface") == "huggingface" and download.get("repo")
        }
        for model in manifest["models"]
    }
    installed_repos = set().union(*downloads_by_id.values())
    mismatches = {
        model_id: {
            "default_repo": default_repo,
            "installed_repos": sorted(downloads_by_id.get(model_id, set())),
        }
        for model_id, default_repo in _model_table_default_repos().items()
        # Legacy request aliases may retain MODEL_TABLE rows after their standalone
        # manifest entries are collapsed (qwen_image_edit / _2509 -> _2511).
        # They are safe only while another built-in stages the identical repo.
        if default_repo not in installed_repos
    }
    assert not mismatches, (
        "MODEL_TABLE defaults must be staged by a builtin model download; "
        f"unstaged defaults: {mismatches}"
    )


def test_builtin_models_do_not_declare_a_top_level_repo():
    """Document the contract that makes each lane's catalog default authoritative."""
    offenders = [
        model["id"]
        for model in _load_builtin_models_manifest()["models"]
        if model.get("repo")
    ]
    assert not offenders, (
        "built-in repo ownership lives under downloads[]; top-level repo readers must retain an "
        f"installed fallback. Unexpected declarations: {offenders}"
    )


def _assert_exact_shipped_control_weight_registry(source: str) -> None:
    """Audit the central strict-control authority without compiling target-specific lanes."""
    table = source.split("pub const SHIPPED_CONTROL_WEIGHTS", maxsplit=1)[1].split(
        "];", maxsplit=1
    )[0]
    rows: set[tuple[str, str, str, str]] = set()
    blocks = re.findall(r"ShippedControlWeight\s*\{(.*?)\n\s*\},", table, flags=re.DOTALL)
    for block in blocks:
        fields = {}
        for field in ("engine_id", "repo", "file", "revision"):
            match = re.search(rf'{field}:\s*"([^"]+)"', block)
            assert match, f"unparseable SHIPPED_CONTROL_WEIGHTS {field}:\n{block}"
            fields[field] = match.group(1)
        row = (fields["engine_id"], fields["repo"], fields["file"], fields["revision"])
        assert row not in rows, f"duplicate shipped control-weight tuple: {row}"
        rows.add(row)

    assert rows == EXPECTED_SHIPPED_CONTROL_WEIGHTS, (
        "central strict-control authority changed; audit exact engine/repo/file/revision tuples: "
        f"added={sorted(rows - EXPECTED_SHIPPED_CONTROL_WEIGHTS)}, "
        f"removed={sorted(EXPECTED_SHIPPED_CONTROL_WEIGHTS - rows)}"
    )
    for engine_id, repo, filename, revision in rows:
        assert re.fullmatch(r"[0-9a-f]{40}", revision), (
            f"{engine_id} {repo}/{filename}: revision must be an immutable lowercase 40-hex commit"
        )


def test_shipped_control_weight_registry_is_exact_complete_and_pinned():
    """sc-13639: central authority replaces seven retired manifest repo/modelPath readers."""
    _assert_exact_shipped_control_weight_registry(
        CONTROL_WEIGHTS_PATH.read_text(encoding="utf-8")
    )


def _assert_strict_control_consumers_use_central_pinned_authority(
    sources: dict[str, str],
) -> None:
    expected_consumers = {
        "image_jobs/flux1_control.rs",
        "image_jobs/flux1_control_candle.rs",
        "image_jobs/flux2.rs",
        "image_jobs/flux2_control_candle.rs",
        "image_jobs/kolors_control.rs",
        "image_jobs/krea_control.rs",
        "image_jobs/krea_control_candle.rs",
        "image_jobs/krea_imported.rs",
        "image_jobs/qwen.rs",
        "image_jobs/qwen_control.rs",
        "image_jobs/sdxl_control.rs",
        "image_jobs/zimage.rs",
        "image_jobs/zimage_control.rs",
    }
    actual_consumers = {
        path
        for path, source in sources.items()
        if path != "image_jobs/strict_control.rs"
        and "trusted_control_weight_revision(" in source
    }
    assert actual_consumers == expected_consumers, (
        "strict-control central-authority consumer inventory changed; "
        f"added={sorted(actual_consumers - expected_consumers)}, "
        f"removed={sorted(expected_consumers - actual_consumers)}"
    )
    # The invariant is that the centrally-authorized tuple resolves ONLY through
    # `snapshots/<revision>`, never a mutable repo cache root. Two seams satisfy it, and a consumer
    # must use one of them:
    #
    #   * `huggingface_pinned_snapshot_dir` directly — the download-on-first-use lanes;
    #   * `resolve_hf_component_file` — the shared CACHE-ONLY resolver epic 17625 (AC9) requires of
    #     any lane added since, which itself dispatches a pinned revision to
    #     `huggingface_pinned_snapshot_dir`.
    #
    # Accepting the shared seam is not a loosening: membership in this inventory is defined by
    # calling `trusted_control_weight_revision`, and that function returns either a shipped
    # artifact's pinned revision or a catalog-authorized one it validates as 40 lowercase hex — the
    # exact form `is_pinned_hf_revision` admits. So a consumer in this set always hands
    # `resolve_hf_component_file` a pinned revision, and the mutable-root branch is unreachable
    # from here.
    pinned_resolution_seams = ("huggingface_pinned_snapshot_dir", "resolve_hf_component_file")
    for path in expected_consumers:
        assert any(seam in sources[path] for seam in pinned_resolution_seams), (
            f"{path}: central tuple must resolve only through snapshots/<revision>, "
            "never a mutable repo cache root — use `huggingface_pinned_snapshot_dir` or the "
            "shared cache-only `resolve_hf_component_file`"
        )

    strict_control = sources["image_jobs/strict_control.rs"]
    assert (
        "sceneworks_core::control_weights::shipped_control_weight(engine_id, repo, file)"
        in strict_control
    ), "strict_control.rs must authorize the exact engine/repo/file tuple centrally"


def test_strict_control_consumers_use_central_pinned_authority():
    sources = {
        path.relative_to(WORKER_SOURCE_PATH).as_posix(): path.read_text(encoding="utf-8")
        for path in WORKER_SOURCE_PATH.rglob("*.rs")
        if "tests" not in path.relative_to(WORKER_SOURCE_PATH).parts
        and path.name != "tests.rs"
    }
    _assert_strict_control_consumers_use_central_pinned_authority(sources)


def _must_fail_assertion(callback, message: str) -> None:
    try:
        callback()
    except AssertionError:
        return
    raise AssertionError(message)


def test_control_weight_authority_audit_detects_absence_and_fallback_mutations():
    """Mutation guard: missing tuples/pins and bypassed central consumers must fail this audit."""
    registry = CONTROL_WEIGHTS_PATH.read_text(encoding="utf-8")
    table_start = registry.index("pub const SHIPPED_CONTROL_WEIGHTS")
    missing_row = registry[:table_start] + re.sub(
        r"\s*ShippedControlWeight\s*\{.*?\n\s*\},",
        "",
        registry[table_start:],
        count=1,
        flags=re.DOTALL,
    )
    _must_fail_assertion(
        lambda: _assert_exact_shipped_control_weight_registry(missing_row),
        "removing one central tuple must fail the exact registry audit",
    )
    mutable_pin = registry.replace(
        "5d700aaad96c5ddcdf8a38ef9b22a82aac2c38e5", "main", 1
    )
    _must_fail_assertion(
        lambda: _assert_exact_shipped_control_weight_registry(mutable_pin),
        "replacing one immutable pin with a mutable revision must fail the registry audit",
    )

    sources = {
        path.relative_to(WORKER_SOURCE_PATH).as_posix(): path.read_text(encoding="utf-8")
        for path in WORKER_SOURCE_PATH.rglob("*.rs")
        if "tests" not in path.relative_to(WORKER_SOURCE_PATH).parts
        and path.name != "tests.rs"
    }
    bypassed = dict(sources)
    bypassed["image_jobs/flux1_control_candle.rs"] = bypassed[
        "image_jobs/flux1_control_candle.rs"
    ].replace("trusted_control_weight_revision(", "bypassed_revision(")
    _must_fail_assertion(
        lambda: _assert_strict_control_consumers_use_central_pinned_authority(bypassed),
        "removing one central-authority consumer must fail the inventory audit",
    )
    unpinned = dict(sources)
    unpinned["image_jobs/krea_control.rs"] = unpinned["image_jobs/krea_control.rs"].replace(
        "huggingface_pinned_snapshot_dir", "huggingface_repo_cache_path"
    )
    _must_fail_assertion(
        lambda: _assert_strict_control_consumers_use_central_pinned_authority(unpinned),
        "replacing an immutable snapshot resolver with a mutable fallback must fail",
    )


AUDITED_TOP_LEVEL_MANIFEST_REPO_LANES = {
    # Shared resolver receives MODEL_TABLE's default (or the frozen canonical FLUX3 identity).
    "image_jobs/artifact_resolution.rs": "unwrap_or(default_repo)",
    # These production readers were formerly hidden by an early cfg(test) import.
    "image_jobs/flux2_control_candle.rs": "FLUX2_CONTROL_CANDLE_BASE_REPO",
    "image_jobs/kolors_control.rs": "KOLORS_CONTROL_DEFAULT_REPO",
    "image_jobs/krea_control.rs": "KREA_CONTROL_MLX_REPO",
    "image_jobs/qwen_control.rs": "QWEN_CONTROL_DEFAULT_REPO",
    "image_jobs/zimage_control.rs": "zimage_control_base_default_repo(&request.model)",
    "image_jobs/flux1_control_candle.rs": "crate::engines::default_repo_for(&request.model)",
    "image_jobs/flux_ipadapter.rs": "flux_ipadapter_default_repo(&request.model)",
    "image_jobs/instantid.rs": "INSTANTID_SDXL_REPO",
    "image_jobs/kolors_ipadapter.rs": "default_repo_for(&request.model)",
    "image_jobs/krea_control_candle.rs": "default_repo_for(&request.model)",
    "image_jobs/krea_edit_candle.rs": "default_repo_for(&request.model)",
    "image_jobs/pulid.rs": "PULID_FLUX_REPO",
    "image_jobs/pulid_candle.rs": "PULID_CANDLE_FLUX_REPO",
    "image_jobs/qwen_edit_candle.rs": "crate::engines::MODEL_TABLE",
    "image_jobs/sdxl_edit_candle.rs": "sdxl_edit_candle_default_repo(&request.model)",
    "image_jobs/sdxl_ipadapter.rs": "sdxl_ipadapter_default_repo(&request.model)",
    "image_jobs/zimage_edit_candle.rs": "default_repo_for(&request.model)",
    "sensenova_jobs.rs": "default_repo_for(&request.model)",
    "video_jobs/candle.rs": "candle_wan_tier_repo_from_downloads(request, engine_id)",
}


def _before_test_module(source: str) -> str:
    # A cfg(test) import is not the end of production. Stop at the actual inline/external test module.
    return re.split(r"\n#\[cfg\(test\)\]\s*(?:#\[[^\n]+\]\s*)*mod\s+\w+\s*(?:\{|;)", source, maxsplit=1)[0]


def _worker_sources() -> dict[str, str]:
    return {
        path.relative_to(WORKER_SOURCE_PATH).as_posix(): path.read_text(encoding="utf-8")
        for path in WORKER_SOURCE_PATH.rglob("*.rs")
    }


def _assert_top_level_manifest_repo_readers_have_audited_installed_fallbacks(
    sources: dict[str, str], audited_lanes: dict[str, str]
) -> None:
    actual_lanes = {
        relative_path
        for relative_path, source in sources.items()
        if re.search(
            r"\.model_manifest_entry\s*\.get\(\"repo\"\)",
            _before_test_module(source),
        )
    }
    assert actual_lanes == set(audited_lanes), (
        "top-level model_manifest_entry.repo lane inventory changed; audit every added/removed lane: "
        f"added={sorted(actual_lanes - set(audited_lanes))}, "
        f"removed={sorted(set(audited_lanes) - actual_lanes)}"
    )
    for relative_path, fallback_marker in audited_lanes.items():
        source = _before_test_module(sources[relative_path])
        reads = list(re.finditer(r"\.model_manifest_entry\s*\.get\(\"repo\"\)", source))
        assert reads, f"{relative_path}: inventoried lane no longer contains a top-level repo read"
        for read in reads:
            resolution = source[read.end() : read.end() + 900]
            assert fallback_marker in resolution, (
                f"{relative_path}: top-level repo read no longer resolves through audited source "
                f"{fallback_marker!r}"
            )
    for relative_path in (
        "image_jobs/flux_ipadapter.rs",
        "image_jobs/sdxl_edit_candle.rs",
        "image_jobs/sdxl_ipadapter.rs",
        "image_jobs/zimage_control.rs",
    ):
        source = sources[relative_path]
        assert "default_repo_for(model)" in source, (
            f"{relative_path}: per-family fallback no longer delegates to MODEL_TABLE"
        )


def test_every_top_level_manifest_repo_reader_has_an_audited_installed_fallback():
    """sc-14476 lane inventory and regression guard.

    The marker names the effective installed resolution source in each lane. Explicit constants are
    permitted only when a built-in download stages that exact repo; video's generic lane instead
    selects from the request's own downloads. Any new reader must be consciously added here.
    """
    _assert_top_level_manifest_repo_readers_have_audited_installed_fallbacks(
        _worker_sources(), AUDITED_TOP_LEVEL_MANIFEST_REPO_LANES
    )


def _assert_minimax_h3_candle_uses_exact_installed_roots(source: str) -> None:
    production = _before_test_module(source)
    assert '.model_manifest_entry.get("repo")' not in production, (
        "MiniMax-H3 Candle must not accept a top-level manifest repo override; its q4/q8 and "
        "bf16/shared components come from two separately pinned installed snapshots"
    )
    # Three exact authorities: the upstream snapshot (bf16 + shared floor), the Candle-native GGML
    # rehost (q4/q8), and the MLX rehost (off-Mac only for the dense bf16 Ref2VA pair). The tier
    # root picks between the two rehosts by whether a packed tier was requested. Compared with
    # whitespace collapsed so the check does not depend on line endings or rustfmt wrapping.
    flat = " ".join(production.split())
    for declaration, use in (
        (
            'const CANDLE_MINIMAX_H3_REPO: &str = "MiniMaxAI/MiniMax-H3";',
            "candle_minimax_h3_snapshot_dir(settings, CANDLE_MINIMAX_H3_REPO)?",
        ),
        (
            'const CANDLE_MINIMAX_H3_TIER_REPO: &str = "SceneWorks/minimax-h3-candle";',
            "let tier_repo = if quant.is_some() { CANDLE_MINIMAX_H3_TIER_REPO } else {",
        ),
        (
            'const CANDLE_MINIMAX_H3_BF16_TIER_REPO: &str = "SceneWorks/minimax-h3-mlx";',
            "} else { CANDLE_MINIMAX_H3_BF16_TIER_REPO };",
        ),
        (
            "let tier_repo = if quant.is_some() {",
            "candle_minimax_h3_snapshot_dir(settings, tier_repo)",
        ),
    ):
        assert declaration in flat, f"missing exact MiniMax-H3 repo authority: {declaration}"
        assert use in flat, f"MiniMax-H3 resolver no longer consumes {use}"


def test_minimax_h3_candle_repo_audit_rejects_override_and_root_mutations():
    source = _worker_sources()["video_jobs/minimax_h3.rs"]
    _assert_minimax_h3_candle_uses_exact_installed_roots(source)

    for label, mutated in (
        (
            "upstream root",
            source.replace(
                'const CANDLE_MINIMAX_H3_REPO: &str = "MiniMaxAI/MiniMax-H3";',
                'const CANDLE_MINIMAX_H3_REPO: &str = "mutable/upstream";',
            ),
        ),
        (
            "packed tier rehost root",
            source.replace(
                'const CANDLE_MINIMAX_H3_TIER_REPO: &str = "SceneWorks/minimax-h3-candle";',
                'const CANDLE_MINIMAX_H3_TIER_REPO: &str = "mutable/rehost";',
            ),
        ),
        (
            "bf16 tier rehost root",
            source.replace(
                'const CANDLE_MINIMAX_H3_BF16_TIER_REPO: &str = "SceneWorks/minimax-h3-mlx";',
                'const CANDLE_MINIMAX_H3_BF16_TIER_REPO: &str = "mutable/rehost";',
            ),
        ),
        (
            "packed tier read from the MLX rehost",
            source.replace(
                "if quant.is_some() {",
                "if quant.is_none() {",
            ),
        ),
        (
            "manifest override",
            source.replace(
                "let root = candle_minimax_h3_snapshot_dir(settings, CANDLE_MINIMAX_H3_REPO)?;",
                'let root = request.model_manifest_entry.get("repo").unwrap();',
            ),
        ),
    ):
        _must_fail_assertion(
            lambda mutated=mutated: _assert_minimax_h3_candle_uses_exact_installed_roots(mutated),
            f"the MiniMax-H3 Candle audit must reject a {label} mutation",
        )


def test_manifest_model_path_is_only_an_optional_override():
    """sc-14476: converted installs may inject ``modelPath``; normal installs do not.

    Every production reader must therefore inspect it inside an optional branch
    and continue to repo resolution (or decline an imported-only lane) when it
    is absent.
    """
    # The typed accessors split request/manifest reads across lines. Scan the whole file:
    # image_jobs.rs also has production functions after its first inline test module.
    expected_readers = {
        "image_jobs.rs",
        "image_jobs/artifact_resolution.rs",
        "image_jobs/flux1_control_candle.rs",
        "image_jobs/flux_ipadapter.rs",
        "image_jobs/flux2_control_candle.rs",
        "image_jobs/krea_control.rs",
        "image_jobs/krea_control_candle.rs",
        "image_jobs/krea_imported.rs",
        "image_jobs/qwen_control.rs",
        "image_jobs/qwen_edit_candle.rs",
        "image_jobs/sdxl_edit_candle.rs",
        "image_jobs/sdxl_imported.rs",
        "image_jobs/sdxl_ipadapter.rs",
        "image_jobs/zimage_control.rs",
        "image_jobs/zimage_edit_candle.rs",
    }
    actual_readers: list[str] = []
    for path in WORKER_SOURCE_PATH.rglob("*.rs"):
        source = path.read_text(encoding="utf-8")
        for match in re.finditer(
            r'request\s*\.\s*model_manifest_entry\s*\.\s*get\("modelPath"\)',
            source,
        ):
            relative_path = path.relative_to(WORKER_SOURCE_PATH).as_posix()
            # This one assertion inspects the absence of a manifest override; it is not a reader.
            if relative_path == "image_jobs/qwen_edit_candle.rs" and source[
                match.end() :
            ].startswith(".is_none()"):
                continue
            actual_readers.append(relative_path)
            prefix = re.sub(r"\s+", " ", source[max(0, match.start() - 280) : match.start()])
            assert (
                ("if let Some(path) = request" in prefix
                 or "let Some(raw_path) = request" in prefix
                 or relative_path == "image_jobs.rs" and "let raw_path = request" in prefix)
                and '.advanced_text("modelPath")' in prefix
                and ".or_else(|| {" in prefix
            ), (
                f"{relative_path}: modelPath is no longer read through an "
                "optional branch"
            )
    assert len(actual_readers) == len(set(actual_readers)), (
        f"multiple production modelPath reads require individual fallback audit: {actual_readers}"
    )
    assert set(actual_readers) == expected_readers, (
        "modelPath reader inventory changed; audit every added/removed reader for an absence "
        f"fallback: added={sorted(set(actual_readers) - expected_readers)}, "
        f"removed={sorted(expected_readers - set(actual_readers))}"
    )


def test_builtin_models_manifest_satisfies_authoring_schema():
    """sc-12338: the builtin catalog's $schema is an enforced CI contract."""
    manifest = _load_builtin_models_manifest()
    schema = _load_schema(SCHEMA_PATH)
    jsonschema.Draft202012Validator.check_schema(schema)
    errors = sorted(
        jsonschema.Draft202012Validator(schema).iter_errors(manifest),
        key=lambda error: list(error.absolute_path),
    )
    assert not errors, "builtin.models.jsonc violates model-manifest.schema.json:\n" + "\n".join(
        f"- {'.'.join(map(str, error.absolute_path)) or '<root>'}: {error.message}"
        for error in errors
    )



def test_krea_evidence_provenance_preserves_shortcut_and_requires_codegraph_captures():
    schema = _load_schema(SCHEMA_PATH)
    validator = jsonschema.Draft202012Validator({
        "$ref": "#/$defs/kreaTurboEvidenceRecord", "$defs": schema["$defs"],
    })
    model = next(m for m in _load_builtin_models_manifest()["models"] if m["id"] == "krea_2_turbo")
    legacy = copy.deepcopy(model["candle"]["turboFit"]["evidenceRecords"][0])
    legacy.pop("sourceCaptureIds", None)
    legacy.update(sourceStory="sc-1", sourceActivity=1)
    assert not list(validator.iter_errors(legacy))
    current = copy.deepcopy(legacy)
    current["sourceStory"] = "SW-7285"
    current.pop("sourceActivity")
    current["sourceCaptureIds"] = [f"imc-{number:020x}" for number in range(4)]
    assert not list(validator.iter_errors(current))
    missing_legacy_activity = copy.deepcopy(legacy)
    missing_legacy_activity.pop("sourceActivity")
    for invalid in [
        missing_legacy_activity,
        dict(legacy, sourceCaptureIds=current["sourceCaptureIds"]),
        {key: value for key, value in current.items() if key != "sourceCaptureIds"},
        dict(current, sourceActivity=123),
        dict(current, sourceCaptureIds=current["sourceCaptureIds"][:3]),
        dict(current, sourceCaptureIds=[current["sourceCaptureIds"][0]] * 4),
        dict(current, sourceCaptureIds=["imc-invalid"] * 4),
        dict(current, sourceStory="SW-0"),
    ]:
        assert list(validator.iter_errors(invalid)), "invalid or mixed provenance must be rejected"


def test_starvector_terminal_candidate_schema_is_closed_and_mutation_resistant():
    """SC-22261: the permanent-pin terminal candidate is exact and mutation resistant."""
    manifest = _load_builtin_models_manifest()
    schema = _load_schema(SCHEMA_PATH)
    validator = jsonschema.Draft202012Validator(schema)
    model = next(model for model in manifest["models"] if model["id"] == "starvector_8b")
    candidate = model["vector"]["deviceAdmission"]["terminalCandidate"]
    plan = json.loads((ROOT / "release/starvector-terminal-campaign-v1.json").read_text())
    assert candidate["inferenceRevision"] == plan["inference_contract"]["revision"]
    assert candidate["corpusSha256"] == "757370c4eed38a52a29ac80c258fdedd7e437ab891637bcb1c916aa608bf32b5"
    assert not list(validator.iter_errors({"schemaVersion": 1, "models": [model]}))
    # Preserve packaged provenance: integrity is required, source currency is advisory.
    # Controlled JS fixtures verify that changed source bytes change the closure.
    subprocess.run(
        [
            "node", "--input-type=module", "--eval",
            "import { validateProductionClosureShape } from './scripts/starvector-production-closure.mjs'; "
            "validateProductionClosureShape(JSON.parse(process.argv[1]));",
            json.dumps(candidate["productionClosure"]),
        ],
        cwd=ROOT, check=True, capture_output=True, text=True, timeout=30,
    )
    assert model["vector"]["providers"] == {
        "mlx": {"id": "mlx-starvector-8b", "available": True},
        "candle": {"id": "candle-starvector-8b", "available": True},
    }
    assert candidate["supportedDevices"]["mlx"] == [
        {"deviceClass": "apple_unified_memory", "totalBytes": 137438953472}
    ]
    assert candidate["supportedDevices"]["candle"] == [
        {
            "deviceClass": "nvidia_dedicated_vram",
            "deviceName": "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
            "totalBytes": 102641958912,
        }
    ]

    def rejected(mutate):
        changed = copy.deepcopy(model)
        mutate(changed["vector"]["deviceAdmission"]["terminalCandidate"])
        return list(validator.iter_errors({"schemaVersion": 1, "models": [changed]}))

    mutations = [
        lambda value: value.clear(),
        lambda value: value.update({"exception": "permanent"}),
        lambda value: value.update({"inferenceRevision": "a" * 39}),
        lambda value: value["model"].update({"revision": "floating-main"}),
        lambda value: value["providers"].update({"other": "cloud-starvector"}),
        lambda value: value.update(
            {
                "productionClosure": {
                    "schemaVersion": 1,
                    "sha256": "a" * 64,
                    "entries": [
                        {"path": "../Cargo.toml", "byteSize": 1, "sha256": "b" * 64}
                    ],
                }
            }
        ),
        lambda value: value["supportedDevices"].update(
            {
                "candle": [
                    {"deviceClass": "nvidia_dedicated_vram", "totalBytes": 1}
                ]
            }
        ),
    ]
    for mutate in mutations:
        assert rejected(mutate), "terminal candidate mutation must be rejected by the schema"

    without_candidate = copy.deepcopy(model)
    del without_candidate["vector"]["deviceAdmission"]["terminalCandidate"]
    assert list(
        validator.iter_errors({"schemaVersion": 1, "models": [without_candidate]})
    ), "starvector_8b may not remove its terminal candidate contract"


def _measured_contract_rows():
    """Every hand-authored (non engine-projected) memoryStrategyContract row in the catalog."""
    manifest = _load_builtin_models_manifest()
    for model in manifest["models"]:
        for backend in ("mlx", "candle"):
            contract = (model.get(backend) or {}).get("memoryStrategyContract")
            if not contract:
                continue
            for index, row in enumerate(contract["implementations"]):
                if str(row.get("source", "")).startswith("config/engine-capabilities/"):
                    continue
                yield model["id"], backend, index, row


def test_only_overlay_bearing_rows_may_omit_their_calibration_identity():
    """sc-22730: an absent `fingerprint` is an ENGINE WITHHOLDING, never an authoring oversight.

    `candle-gen-sd3`'s `production_calibration_identity` returns `None` whenever
    `!receipt.adapters.is_empty()` (inference
    `crates/media/candle-gen/candle-gen-sd3/src/memory_strategy.rs:876-886`), so the six SD3.5 lora
    rows CANNOT name an identity: the engine never publishes one for that load shape. The schema
    therefore admits an overlay-bearing measured row with no `fingerprint`, and that permission is
    wider than the truth.

    STRUCTURAL HALF ONLY (sc-22738, SW-7070). This test checks the SHAPE claim over every measured
    contract row in the catalog: an omission of `fingerprint` implies the row is overlay-bearing.
    The clean-base half is enforced structurally, and asserted below against the real schema.
    """
    omitted = [
        (model_id, backend, index, row)
        for model_id, backend, index, row in _measured_contract_rows()
        if "fingerprint" not in row
    ]
    # Not a count: the claim is only that the population is non-empty, so the loop below is not
    # vacuous. A catalog in which every measured row named its identity would make this test
    # meaningless rather than wrong, and that is what this says.
    assert omitted, (
        "no measured contract row omits its calibration identity, so the omission rule below "
        "guards nothing — has the engine started publishing under adapters?"
    )
    # An omission is earned ONLY by being overlay-bearing: a clean base row that drops its
    # fingerprint is an authoring oversight, and this is what catches it.
    for model_id, backend, index, row in omitted:
        assert [
            overlay for overlay in row["overlays"] if overlay != "none"
        ] or row.get("providerOverlay", "none") != "none", (
            f"{model_id}:{backend}[{index}] omits fingerprint but declares no overlay; only an "
            "engine that withholds the identity under adapters may leave it out"
        )


def test_schema_requires_a_calibration_identity_on_clean_base_rows_only():
    """sc-22730: the schema's own two-sided behaviour, exercised on the real manifest.

    Mutating the catalog rather than a hand-built document keeps the assertion where the rows live:
    a schema that stopped distinguishing the two shapes would pass a synthetic fixture built to the
    same (wrong) rule.
    """
    validator = jsonschema.Draft202012Validator(_load_schema(SCHEMA_PATH))

    def errors_after(mutate):
        manifest = _load_builtin_models_manifest()
        model = next(m for m in manifest["models"] if m["id"] == "sd3_5_large")
        rows = model["candle"]["memoryStrategyContract"]["implementations"]
        mutate(rows)
        return list(validator.iter_errors(manifest))

    # Bind the two fixture rows by shape, so a reordered contract cannot leave this testing the
    # wrong pair while still passing.
    fixture = next(m for m in _load_builtin_models_manifest()["models"] if m["id"] == "sd3_5_large")
    fixture_rows = fixture["candle"]["memoryStrategyContract"]["implementations"]
    assert fixture_rows[0]["overlays"] == ["none"] and "fingerprint" in fixture_rows[0]
    assert fixture_rows[1]["overlays"] == ["lora"] and "fingerprint" not in fixture_rows[1]

    # Row 0 is the clean base (overlays ["none"]): dropping its identity must be REJECTED.
    assert errors_after(lambda rows: rows[0].pop("fingerprint")), (
        "the schema no longer requires a fingerprint on a clean base row"
    )
    # Row 1 is the lora row: it is already fingerprint-free and must validate. Putting one back is
    # legal to the schema (which cannot see the engine) — the test above is what forbids it.
    assert not errors_after(lambda rows: None), "the committed lora rows must validate as authored"
    # The other measured requirements survive the relaxation on the overlay-bearing row.
    for field in ("engagedRungs", "parameters", "parameterRanges"):
        assert errors_after(lambda rows, field=field: rows[1].pop(field)), (
            f"an overlay-bearing measured row may still omit {field}"
        )


def test_memory_request_provider_mode_schema_admits_public_character_image():
    """SC-20798: provider-owned Character routes keep their public typed coordinate."""
    schema = _load_schema(SCHEMA_PATH)
    provider_modes = []

    def visit(value):
        if isinstance(value, dict):
            properties = value.get("properties", {})
            if "providerMode" in properties:
                provider_modes.append(properties["providerMode"])
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(schema)
    assert len(provider_modes) == 1
    assert provider_modes[0]["enum"] == [
        "text_to_image",
        "image_to_image",
        "edit_image",
        "character_image",
    ]


def test_memory_declaration_withhold_is_authorable_on_both_backends():
    """sc-20246: the withhold the declaration projector honors must pass the authoring schema.

    `memoryDeclarationWithhold` is how a backend block records that it declares LESS than
    `config/engine-capabilities/capabilities.<backend>.json` dumps, on purpose, because a measurement
    says the wider claim is wrong. No committed entry needs one today — the dumps happen to agree with
    every recorded verdict — so without this test the property's FIRST real use would red
    `test_builtin_models_manifest_satisfies_authoring_schema` at the moment somebody needed it, which
    is precisely when a red is least useful. Validated against the real manifest plus a synthetic
    withhold rather than against a hand-built document, so the property is exercised where it lives.
    """
    schema = _load_schema(SCHEMA_PATH)
    validator = jsonschema.Draft202012Validator(schema)

    def validate_with(withhold, backend):
        manifest = _load_builtin_models_manifest()
        model = next(
            candidate
            for candidate in manifest["models"]
            if candidate.get(backend) is not None
        )
        model[backend]["memoryDeclarationWithhold"] = withhold
        return sorted(
            validator.iter_errors(manifest), key=lambda error: list(error.absolute_path)
        )

    for backend in ("mlx", "candle"):
        for rungs in (["bounded_decode", "bounded_attention"], "all"):
            errors = validate_with(
                {
                    "rungs": rungs,
                    "story": "SC-15525",
                    "reason": "rung 2 is withheld on quality: the production latent drifts 84/255.",
                },
                backend,
            )
            assert not errors, (backend, rungs, [error.message for error in errors])

    # Uncited or malformed withholds must be REJECTED, matching what `withheldRungs` throws on.
    for bad in (
        {"rungs": ["bounded_decode"], "reason": "no story"},
        {"rungs": ["bounded_decode"], "story": "SC-15525"},
        {"rungs": [], "story": "SC-15525", "reason": "empty"},
        {"rungs": ["not_a_rung"], "story": "SC-15525", "reason": "unknown rung"},
        {"rungs": "everything", "story": "SC-15525", "reason": "not the all literal"},
        {
            "rungs": "all",
            "story": "SC-15525",
            "reason": "extra key",
            "unexpected": True,
        },
    ):
        assert validate_with(bad, "mlx"), bad


def test_sensenova_models_do_not_advertise_lora_compatibility():
    """sc-18476: SenseNova has no diffusion-LoRA merge path, so advertise none."""
    manifest = _load_builtin_models_manifest()
    sensenova = {
        model["id"]: model
        for model in manifest["models"]
        if model.get("family") == "sensenova-u1"
    }
    assert set(sensenova) == {
        "sensenova_u1_8b_infographic_v3",
        "sensenova_u1_8b_infographic_v3_fast",
    }
    for model_id, model in sensenova.items():
        assert "loraCompatibility" not in model, (
            f"{model_id} must omit the LoRA advertisement; the SenseNova worker accepts no "
            "user adapters"
        )


def test_schema_accepts_mlx_sequential_offload_capability():
    """SC-18377: MLX staged-residency declarations are part of the authoring contract."""
    schema = _load_schema(SCHEMA_PATH)
    validator = jsonschema.Draft202012Validator(schema)
    entry = _model_entry_with_download(
        {"provider": "huggingface", "repo": "namespace/model", "files": []}
    )
    entry["mlx"] = {"supportsSequentialOffload": True}

    errors = list(validator.iter_errors({"schemaVersion": 1, "models": [entry]}))

    assert not errors, [
        (error.validator, list(error.absolute_path), error.message) for error in errors
    ]


def test_cleanup_with_model_is_boolean_and_requires_a_corequisite():
    """SC-18902: only an explicitly exclusive co-requisite may follow a cleanup tombstone."""
    schema = _load_schema(SCHEMA_PATH)
    validator = jsonschema.Draft202012Validator(schema)
    download = {
        "provider": "huggingface",
        "repo": "namespace/exclusive-adapter",
        "coRequisite": True,
        "cleanupWithModel": True,
    }
    valid = _model_entry_with_download(download)
    assert not list(validator.iter_errors({"schemaVersion": 1, "models": [valid]}))

    without_corequisite = _model_entry_with_download(
        {key: value for key, value in download.items() if key != "coRequisite"}
    )
    errors = list(
        validator.iter_errors({"schemaVersion": 1, "models": [without_corequisite]})
    )
    assert any(
        error.validator == "required"
        and "coRequisite" in error.message
        for error in errors
    ), [(error.validator, list(error.absolute_path), error.message) for error in errors]

    wrong_type = _model_entry_with_download({**download, "cleanupWithModel": "yes"})
    errors = list(validator.iter_errors({"schemaVersion": 1, "models": [wrong_type]}))
    assert any(
        error.validator == "type"
        and list(error.absolute_path)[-1:] == ["cleanupWithModel"]
        for error in errors
    ), [(error.validator, list(error.absolute_path), error.message) for error in errors]


def _cleanup_with_model_ownership_errors(manifest: dict) -> list[str]:
    owners_by_repo: dict[str, set[str]] = {}
    cleanup_rows: list[tuple[str, str]] = []
    for model in manifest["models"]:
        for download in model.get("downloads", []):
            repo = download.get("repo")
            if repo:
                owners_by_repo.setdefault(repo, set()).add(model["id"])
            if download.get("cleanupWithModel") is True:
                cleanup_rows.append((model["id"], repo))
    return [
        f"{model_id}:{repo} is referenced by {sorted(owners_by_repo.get(repo, set()))}"
        for model_id, repo in cleanup_rows
        if owners_by_repo.get(repo, set()) != {model_id}
    ]


def test_cleanup_with_model_repositories_are_exclusive_to_one_parent():
    """Deleting a cleanup tombstone may recursively remove only a repo no sibling model uses."""
    manifest = _load_builtin_models_manifest()
    assert not _cleanup_with_model_ownership_errors(manifest)

    mutated = copy.deepcopy(manifest)
    eros = next(model for model in mutated["models"] if model["id"] == "ltx_2_3_eros")
    exclusive = next(
        download for download in eros["downloads"] if download.get("cleanupWithModel") is True
    )
    sibling = next(model for model in mutated["models"] if model["id"] == "ltx_2_3")
    sibling["downloads"].append(
        {
            "provider": exclusive["provider"],
            "repo": exclusive["repo"],
            "files": exclusive.get("files", []),
        }
    )
    errors = _cleanup_with_model_ownership_errors(mutated)
    assert errors and "ltx_2_3" in errors[0] and "ltx_2_3_eros" in errors[0], errors

def test_memory_strategy_overlay_vocabularies_match_runtime_contract():
    """Static capabilities and exact provider contracts share one overlay vocabulary.

    The matrix generator and Candle selector both recognize identity-conditioned cells. Keeping
    the two authoring-schema locations exact prevents an identity-capable manifest from validating
    in one memory-strategy declaration while being rejected in the other.
    """
    schema = _load_schema(SCHEMA_PATH)
    expected = {"none", "lora", "identity", "control"}
    static_overlays = schema["$defs"]["staticMemoryStrategyCapability"]["properties"][
        "overlays"
    ]["items"]["enum"]
    contract_overlays = schema["properties"]["models"]["items"]["properties"]["mlx"][
        "properties"
    ]["memoryStrategyContract"]["properties"]["implementations"]["items"]["properties"][
        "overlays"
    ]["items"]["enum"]
    assert set(static_overlays) == set(contract_overlays) == expected


def test_measured_memory_rows_declare_their_workload_geometry():
    """sc-16020: geometry is data, not a prose assumption.

    Stated as derivations rather than catalog head-counts (sc-20799 round 2): a pinned row count
    only ever records how many rows existed on the day it was written, and every legitimate
    add/remove edits the integer instead of testing anything. What actually has to hold is that the
    populations partition cleanly and that every member of each satisfies its geometry invariant —
    which is what prevents a new row from silently escaping the normalization contract or an
    unmeasured tier gate from presenting itself as a calibrated measurement.
    """
    manifest = _load_builtin_models_manifest()
    mlx_rows = []
    candle_rows = []
    for model in manifest["models"]:
        for download in model.get("downloads", []):
            footprint = download.get("footprint", {})
            if footprint.get("peakMemoryBytes") is not None:
                mlx_rows.append((model["id"], download.get("variant"), footprint))
        candle = model.get("candle", {})
        if "vramGbByTier" in candle:
            candle_rows.append((model["id"], candle))

    # Both populations must exist at all — an `all(...)` over an empty list is vacuously true, and
    # a filter that silently stopped selecting anything is exactly the failure these guards exist
    # to catch. Existence, not cardinality.
    assert mlx_rows, "no download declares a measured peak; the mlx filter selected nothing"
    assert candle_rows, "no model declares vramGbByTier; the candle filter selected nothing"

    # Per-row invariant: every measured MLX peak is priced at the calibrated 1024² workload.
    assert all(row[2].get("measuredPixels") == 1024 * 1024 for row in mlx_rows), mlx_rows
    assert all(isinstance(row[1].get("measured"), bool) for row in candle_rows), candle_rows

    measured_rows = [row for row in candle_rows if row[1]["measured"]]
    unmeasured_rows = [row for row in candle_rows if not row[1]["measured"]]
    # measured ∪ unmeasured == candle_rows, and the two are disjoint. `measured` is asserted to be a
    # bool above, so a row cannot sit outside both; this pins that neither branch drops or
    # double-counts a row, which is the property the two head-counts were standing in for.
    assert measured_rows and unmeasured_rows
    measured_ids = {row[0] for row in measured_rows}
    unmeasured_ids = {row[0] for row in unmeasured_rows}
    assert measured_ids.isdisjoint(unmeasured_ids), measured_ids & unmeasured_ids
    assert measured_ids | unmeasured_ids == {row[0] for row in candle_rows}

    measured_image_rows = [
        row
        for row in measured_rows
        if row[0] not in {"scail2_14b", "minimax_h3", "minimax_h3_ref"}
    ]
    assert all(
        row[1].get("vramMeasuredPixels") == 1024 * 1024
        for row in measured_image_rows
    ), measured_image_rows
    scail = [row for row in measured_rows if row[0] == "scail2_14b"]
    assert len(scail) == 1
    assert scail[0][1].get("vramMeasuredPixels") == 832 * 480
    minimax_h3 = [
        row for row in measured_rows if row[0] in {"minimax_h3", "minimax_h3_ref"}
    ]
    assert {row[0] for row in minimax_h3} == {"minimax_h3", "minimax_h3_ref"}
    assert all(row[1].get("vramMeasuredPixels") == 1344 * 768 for row in minimax_h3)

    # Unmeasured rows still declare the geometry of their estimate or conservative gate, but they
    # do not enter the calibrated 1024² set. FLUX.2-dev is deliberately the sole 256² gate: its
    # durable runs establish a safe high-water, not a 1024² calibration.
    non_calibration_geometry = [
        (model_id, candle["vramMeasuredPixels"])
        for model_id, candle in unmeasured_rows
        if candle["vramMeasuredPixels"] != 1024 * 1024
    ]
    assert non_calibration_geometry == [("flux2_dev", 256 * 256)]
    flux2_dev = next(
        candle for model_id, candle in unmeasured_rows if model_id == "flux2_dev"
    )
    assert flux2_dev["measured"] is False
    assert flux2_dev["vramGbByTier"] == {"q4": 42.7, "q8": 70.8}


def test_scail2_candle_admission_matches_the_validated_shared_package_evidence():
    """sc-20744 receipts own q4/q8; bf16 is the inference#1692 re-measurement, in GiB."""
    manifest = _load_builtin_models_manifest()
    scail = next(model for model in manifest["models"] if model["id"] == "scail2_14b")
    candle = scail["candle"]
    assert candle == {
        "minMemoryGb": 64,
        "vramGbByTier": {"q4": 61.260, "q8": 64.928, "bf16": 67.962},
        "vramMeasuredPixels": 832 * 480,
        "measured": True,
    }
    assert candle["minMemoryGb"] == math.ceil(
        candle["vramGbByTier"]["q4"] + 2
    )
    # The proof marker reports decimal GB; the catalog and the admission gate use GiB.
    assert math.isclose(candle["vramGbByTier"]["bf16"], 72.973e9 / 2**30, abs_tol=0.002)
    assert (
        "64 GB for q4, 67 GB for q8, and 70 GB for bf16 at 832x480; bf16 at 1280x704 needs 87 GB"
        in scail["ui"]["description"]
    )

    # Per OS (SW-7285): macOS installs the packed tiers from the MLX re-host, Windows/Linux from the
    # Candle-native GGML twin built from that same MLX revision; bf16 is the MLX re-host everywhere.
    twin_revision = {
        "SceneWorks/scail2-mlx": "ce88cfdb1008f395e9c820e525e6db7b6695f7b3",
        "SceneWorks/scail2-candle": "b091ec1e6b8e528b55707d4dc88c4f49a4c1ae6e",
    }
    for os_name in _OSES:
        variants = {
            download["variant"]: download for download in _downloads_for_os(scail, os_name)
        }
        assert set(variants) == {"q4", "q8", "bf16"}, os_name
        packed = _packed_tier_repo_for_os(scail, "SceneWorks/scail2-mlx", os_name)
        assert packed == (
            "SceneWorks/scail2-mlx" if os_name == "macos" else "SceneWorks/scail2-candle"
        )
        for tier in ("q4", "q8"):
            assert variants[tier]["files"] == [f"{tier}/*"]
            assert variants[tier]["repo"] == packed, (os_name, tier)
            assert variants[tier]["revision"] == twin_revision[packed], (os_name, tier)
        assert variants["bf16"]["repo"] == "SceneWorks/scail2-mlx"
        assert variants["bf16"]["platforms"] == ["macos", "windows", "linux"]
        assert variants["q4"]["default"] is True

    raw = MANIFEST_PATH.read_text(encoding="utf-8")
    scail_section = raw.split('"id": "scail2_14b"', 1)[1].split(
        "// MiniMax-H3 / Hailuo 3.0", 1
    )[0]
    for exact_evidence in [
        "3174984b20334bb029170e367be234de0b3f8753",
        "ce88cfdb1008f395e9c820e525e6db7b6695f7b3",
        "31455292141",
        "93667700921",
        "9089420126",
        "de62f67b175ca91519602d5e024baf5342907b9fbe8d1297ad5abb561748bac9",
        "overallPeakGb=102.115",
        "overallPeakGb=72.973",
    ]:
        assert exact_evidence in scail_section


def test_schema_requires_geometry_for_every_peak_memory_evidence_shape():
    """Mutation guard for both lane-owned measurement shapes."""
    schema = _load_schema(SCHEMA_PATH)
    validator = jsonschema.Draft202012Validator(schema)

    mlx_entry = _model_entry_with_download(
        {
            "provider": "huggingface",
            "repo": "namespace/model",
            "files": [],
            "footprint": {
                "diskSizeBytes": 1,
                "peakMemoryBytes": 2,
            },
        }
    )
    mlx_errors = list(
        validator.iter_errors({"schemaVersion": 1, "models": [mlx_entry]})
    )
    assert any(
        error.validator == "required"
        and "measuredPixels" in error.validator_value
        and list(error.absolute_path)[-1:] == ["footprint"]
        for error in mlx_errors
    ), [(error.validator, list(error.absolute_path), error.message) for error in mlx_errors]

    candle_entry = _model_entry_with_download(
        {"provider": "huggingface", "repo": "namespace/model", "files": []}
    )
    candle_entry["candle"] = {"vramGbByTier": {"q4": 12.5}}
    candle_errors = list(
        validator.iter_errors({"schemaVersion": 1, "models": [candle_entry]})
    )
    assert any(
        error.validator == "required"
        and "vramMeasuredPixels" in error.validator_value
        and list(error.absolute_path)[-1:] == ["candle"]
        for error in candle_errors
    ), [(error.validator, list(error.absolute_path), error.message) for error in candle_errors]
    assert any(
        error.validator == "required"
        and "measured" in error.validator_value
        and list(error.absolute_path)[-1:] == ["candle"]
        for error in candle_errors
    ), [(error.validator, list(error.absolute_path), error.message) for error in candle_errors]


def test_builtin_schema_rejects_an_unknown_closed_model_key():
    """Mutation guard: a typo/decorative builtin key must make the CI gate fail."""
    manifest = _load_builtin_models_manifest()
    manifest["models"][0]["recommendded"] = True
    schema = _load_schema(SCHEMA_PATH)
    errors = list(jsonschema.Draft202012Validator(schema).iter_errors(manifest))
    assert any("recommendded" in error.message for error in errors)


def _sample_audio_model_entry() -> dict:
    """A representative `type: "audio"` entry exercising every field of the new
    `audio` capability sub-block (sc-13401, epic 13400). Not a shipped model —
    real audio entries land in sc-13402 — so it lives in the test, not the
    builtin manifest.
    """
    return {
        "id": "sample_audio_speech",
        "name": "Sample Audio Speech",
        "family": "sample_audio",
        "type": "audio",
        # `audio` is a picker (non-utility) type, so the schema now requires a
        # `ui.promptGuide` with a title/path (sc-13783, reconciled with
        # scripts/check-scaffold.mjs). Kept minimal; this fixture never ships.
        "ui": {
            "promptGuide": {
                "title": "Sample Audio Prompt Guide",
                "path": "/prompt-guides/sample-audio.md",
            }
        },
        "audio": {
            "voices": [
                {
                    "id": "af_heart",
                    "label": "Heart",
                    "gender": "female",
                    "accent": "american",
                    "language": "en-US",
                },
                {"id": "bm_george", "gender": "male", "accent": "british"},
            ],
            "languages": ["en-US", "en-GB"],
            "sampleRates": [24000, 48000],
            "maxDurationSecs": 30.0,
            "editModes": ["extend", "inpaint", "cover"],
            "supportsMultiSpeaker": True,
            "maxSpeakers": 2,
            "conditioning": ["AudioEdit", "ReferenceAudio", "VoiceEmbedding"],
        },
    }


def test_schema_accepts_audio_type_and_audio_sub_block():
    """sc-13401: a `type: "audio"` entry with a populated `audio` sub-block
    validates against the authoring schema (the new sibling of mlx/candle)."""
    schema = _load_schema(SCHEMA_PATH)
    jsonschema.Draft202012Validator.check_schema(schema)
    manifest = {"schemaVersion": 1, "models": [_sample_audio_model_entry()]}
    errors = list(jsonschema.Draft202012Validator(schema).iter_errors(manifest))
    assert not errors, "sample audio entry must satisfy the schema:\n" + "\n".join(
        f"- {'.'.join(map(str, error.absolute_path)) or '<root>'}: {error.message}"
        for error in errors
    )


def test_model_schema_requires_entry_identity():
    """Every model entry carries the id, display name, family, and type used by
    routing and catalog consumers."""
    schema = _load_schema(SCHEMA_PATH)
    for field in ("id", "name", "family", "type"):
        entry = _sample_audio_model_entry()
        del entry[field]
        errors = list(
            jsonschema.Draft202012Validator(schema).iter_errors(
                {"schemaVersion": 1, "models": [entry]}
            )
        )
        assert any(
            error.validator == "required"
            and field in error.validator_value
            and list(error.absolute_path) == ["models", 0]
            for error in errors
        ), f"a model entry without `{field}` must be rejected by the entry identity contract"


def test_schema_rejects_unknown_field_under_audio_sub_block():
    """Mutation guard: the `audio` block is additionalProperties:false, so a typo
    / undeclared field under it must fail validation."""
    schema = _load_schema(SCHEMA_PATH)
    entry = _sample_audio_model_entry()
    entry["audio"]["bogusField"] = True
    manifest = {"schemaVersion": 1, "models": [entry]}
    errors = list(jsonschema.Draft202012Validator(schema).iter_errors(manifest))
    assert any("bogusField" in error.message for error in errors), (
        "an unknown key under `audio` must be rejected by additionalProperties:false"
    )


def test_schema_rejects_audio_voice_without_id():
    """A voice object requires `id` so the picker always has a backend key."""
    schema = _load_schema(SCHEMA_PATH)
    entry = _sample_audio_model_entry()
    entry["audio"]["voices"] = [{"label": "No Id", "gender": "female"}]
    manifest = {"schemaVersion": 1, "models": [entry]}
    errors = list(jsonschema.Draft202012Validator(schema).iter_errors(manifest))
    # Discriminate on the jsonschema error's shape, not a substring of its
    # message: a loose `"id" in error.message` incidentally matches unrelated
    # errors (e.g. a type-enum error listing "video", which contains "id"), so
    # it could false-green under a full schema revert. Pin the `required`
    # keyword, its `["id"]` value, and the path at the voice item instead — this
    # only holds while the voice object's `required: ["id"]` is present.
    assert any(
        error.validator == "required"
        and error.validator_value == ["id"]
        and list(error.absolute_path) == ["models", 0, "audio", "voices", 0]
        for error in errors
    ), (
        "a voice entry without `id` must be rejected by the voice object's "
        "required:['id'] (a `required` error at models/0/audio/voices/0)"
    )


def test_schema_rejects_unknown_model_type():
    """Negative control: the `type` enum still rejects an out-of-set value even
    after `audio` was added, so the enum is not accidentally open."""
    schema = _load_schema(SCHEMA_PATH)
    entry = _sample_audio_model_entry()
    entry["type"] = "hologram"
    manifest = {"schemaVersion": 1, "models": [entry]}
    errors = list(jsonschema.Draft202012Validator(schema).iter_errors(manifest))
    assert any(
        error.validator == "enum"
        and list(error.absolute_path) == ["models", 0, "type"]
        for error in errors
    ), "the model type must fail the enum validator exactly at models/0/type"


# The seeded audio catalog (sc-13402, epic 13400). Each id is a live candle-audio
# provider registered in `crates/audio/candle-audio-catalog`; the second element is
# the `audio` capability sub-block key that MUST be populated for the Audio Studio to
# build its pickers/mode gates without probing the backend.
_SEEDED_AUDIO_MODELS = {
    "kokoro_82m": "voices",
    "moss_sfx_v2": "sampleRates",
    "acestep_v15_turbo": "editModes",
    "openvoice_v2": "conditioning",
    "chatterbox_ve": "conditioning",
}


def test_builtin_manifest_ships_the_seeded_audio_models():
    """sc-13402: the five live audio providers (Kokoro, MOSS-SFX, ACE-Step,
    OpenVoice V2, Chatterbox-VE) are seeded as `type: "audio"` entries, each
    carrying a populated `audio` capability sub-block (not just the schema-legal
    shape proven by sc-13401, but the ACTUAL shipped entries). Kokoro is the
    recommended Speech model."""
    manifest = _load_builtin_models_manifest()
    by_id = {m.get("id"): m for m in manifest["models"]}

    for model_id, required_cap_key in _SEEDED_AUDIO_MODELS.items():
        entry = by_id.get(model_id)
        assert entry is not None, f"seeded audio model {model_id} is missing from the manifest"
        assert entry.get("type") == "audio", f"{model_id} must be type:audio"
        audio = entry.get("audio")
        assert isinstance(audio, dict) and audio, f"{model_id} must carry a populated `audio` block"
        assert required_cap_key in audio, (
            f"{model_id}.audio must advertise `{required_cap_key}` (populated from backend "
            f"Capabilities, not an empty stub)"
        )
        # Every audio entry must be installable/downloadable like image/video models.
        downloads = entry.get("downloads") or []
        assert downloads and downloads[0].get("repo"), (
            f"{model_id} must define a download entry with a repo (install/download parity)"
        )
        assert entry.get("paths", {}).get("model"), f"{model_id} must define paths.model"

    # Kokoro's real voice surface: the 28 English packs the pinned snapshot ships,
    # each an object with an `id` (discriminates against an empty/placeholder list).
    kokoro_voices = by_id["kokoro_82m"]["audio"]["voices"]
    assert len(kokoro_voices) == 28, "Kokoro advertises its 28 shipped English voices"
    assert all(isinstance(v, dict) and v.get("id") for v in kokoro_voices)
    assert by_id["kokoro_82m"].get("recommended") is True, "Kokoro is the recommended Speech model"

    # ACE-Step's real edit surface (Conditioning::AudioEdit → repaint task modes). `cover` (sc-13821)
    # is the whole-clip restyle backed by the `sft_cover` coRequisite — advertised here so the Music
    # studio surfaces it, matching the backend descriptor's audio_edit_modes (Inpaint/Repaint/Extend/Cover).
    assert set(by_id["acestep_v15_turbo"]["audio"]["editModes"]) == {
        "inpaint",
        "repaint",
        "extend",
        "cover",
    }
    assert "AudioEdit" in by_id["acestep_v15_turbo"]["audio"]["conditioning"]


# sc-22998 (epic sc-22988). Every V1/V2 separation check runs against the REAL YuE1 entries (epic
# sc-19373: family `yue`, ids `yue_{en,zh,jp_kr}_{cot,icl}`, `SceneWorks/yue-*-candle` re-hosts) that
# now ship beside `yue2` in the builtin catalog (epic acceptance test 5).
_YUE1_IDS = tuple(
    f"yue_{language}_{mode}" for language in ("en", "zh", "jp_kr") for mode in ("cot", "icl")
)


def _model_repos(model: dict) -> set[str]:
    rows = list(model.get("downloads", [])) + list(model.get("conditionalComponents", []))
    return {row["repo"] for row in rows if row.get("repo")}


def _yue_family_separation_violations(models: list[dict]) -> list[str]:
    """Everything that could let YuE2 stand in for YuE1 (or the reverse) at a resolution point: a
    shared id, a family claim, a shared download/cache repo, a shared install path, or a YuE2 row
    that is not the pinned upstream original (a re-host would need a recorded distribution basis)."""
    v1 = [m for m in models if m.get("family") == "yue"]
    v2 = [m for m in models if m.get("family") == "yue2"]
    violations: list[str] = []
    for model in v1:
        if not re.fullmatch(r"yue_(en|zh|jp_kr)_(cot|icl)", model["id"]):
            violations.append(f"{model['id']}: family yue claimed by a non-YuE1 id")
    for model in v2:
        if model["id"] != "yue2":
            violations.append(f"{model['id']}: family yue2 claimed by a non-YuE2 id")
    if any(m["id"] == "yue2" and m.get("family") != "yue2" for m in models):
        violations.append("yue2: not in family yue2")
    v1_repos = set().union(*(_model_repos(m) for m in v1)) if v1 else set()
    for model in v2:
        shared = _model_repos(model) & v1_repos
        if shared:
            violations.append(f"{model['id']}: shares repos with YuE1: {sorted(shared)}")
        for repo in _model_repos(model):
            if not repo.startswith("m-a-p/"):
                violations.append(f"{model['id']}: {repo} is not the upstream original")
        v1_paths = {m.get("paths", {}).get("model") for m in v1}
        if model.get("paths", {}).get("model") in v1_paths:
            violations.append(f"{model['id']}: install path collides with YuE1")
        pointer = model.get("commercialUse", {}).get("alternativeFamily")
        if pointer != "yue":
            violations.append(f"{model['id']}: commercial pointer {pointer!r} is not YuE1")
    return violations


def test_yue2_is_explicitly_experimental_noncommercial_and_licence_gated():
    """AC2: the CC BY-NC 4.0 restriction is carried by the fields the pre-download gate, the model
    card and the Simple UI read (`requiresLicenseAcknowledgment` + `licenseNotice`, `nonCommercial`,
    `experimental`), and a commercial-use route is refused with a pointer to YuE1 that claims no
    unrelated rights clearance.

    *Mutation that reds this:* dropping `requiresLicenseAcknowledgment` (the API then fetches without
    the notice), or rewording the pointer note to imply the alternative clears output rights.
    """
    yue2 = next(m for m in _load_builtin_models_manifest()["models"] if m["id"] == "yue2")
    assert yue2["experimental"] is True
    assert yue2["nonCommercial"] is True
    assert yue2["requiresLicenseAcknowledgment"] is True
    notice = yue2["licenseNotice"]
    for term in ("EXPERIMENTAL", "NONCOMMERCIAL", "CC BY-NC 4.0", "Tongyi Qianwen", "YuE1"):
        assert term in notice, term
    assert "does not clear rights" in notice
    assert yue2["commercialUse"]["eligible"] is False
    assert "does not clear rights" in yue2["commercialUse"]["alternativeNote"]
    assert yue2["ui"]["description"].startswith("EXPERIMENTAL · NONCOMMERCIAL (CC BY-NC 4.0)")


def test_yue1_and_yue2_identities_stay_disjoint_with_swapped_model_negative_fixtures():
    """AC1 / E1: ids, families, download + cache repos and install paths never overlap, so no
    upgrade, fallback, rehost alias or saved recipe can resolve one family to the other.

    *Mutation that reds this:* pointing a YuE2 row at a `SceneWorks/yue-*` re-host, or relabelling
    the entry's family to `yue`.
    """
    models = _load_builtin_models_manifest()["models"]
    by_id = {m["id"]: m for m in models}
    for model_id in _YUE1_IDS:
        assert by_id[model_id]["family"] == "yue", model_id
    assert _yue_family_separation_violations(models) == []

    yue2 = by_id["yue2"]
    yue_en_cot = by_id["yue_en_cot"]
    # The checker is not vacuous: each swapped-model fixture below must be caught.
    v1_claims_v2_family = copy.deepcopy(yue_en_cot) | {"family": "yue2"}
    v2_claims_v1_family = copy.deepcopy(yue2) | {"family": "yue"}
    v2_on_v1_rehost = copy.deepcopy(yue2)
    v2_on_v1_rehost["downloads"][0]["repo"] = yue_en_cot["downloads"][0]["repo"]
    v1_on_v2_weights = copy.deepcopy(by_id["yue_zh_cot"])
    v1_on_v2_weights["downloads"][0]["repo"] = "m-a-p/YuE2-3B"
    v2_pointing_at_itself = copy.deepcopy(yue2)
    v2_pointing_at_itself["commercialUse"]["alternativeFamily"] = "yue2"
    for label, swapped in [
        ("V1 claims family yue2", [yue2, v1_claims_v2_family]),
        ("V2 claims family yue", [v2_claims_v1_family, yue_en_cot]),
        ("V2 row on a V1 re-host", [v2_on_v1_rehost, yue_en_cot]),
        ("V1 row on the V2 weights", [yue2, v1_on_v2_weights]),
        ("V2 commercial pointer at itself", [v2_pointing_at_itself]),
    ]:
        assert _yue_family_separation_violations(swapped), label


def test_locally_derived_tiers_fetch_exactly_their_source_variant():
    """AC3 / E7: a `localDerivation` tier downloads the verified original it is derived from — the
    same repo, revision and files as that variant's row — so no tier selection can fetch a re-host.

    *Mutation that reds this:* pointing the q4 row at `SceneWorks/yue2-3b-q4` or at `q4/*` files.
    """
    derived = 0
    for model in _load_builtin_models_manifest()["models"]:
        rows = model.get("downloads", [])
        for row in rows:
            derivation = row.get("localDerivation")
            if not derivation:
                continue
            derived += 1
            source = [
                r
                for r in rows
                if r.get("variant") == derivation["fromVariant"] and not r.get("coRequisite")
            ]
            assert len(source) == 1, (model["id"], row["variant"])
            assert "localDerivation" not in source[0]
            for key in ("provider", "repo", "revision", "files"):
                assert row.get(key) == source[0].get(key), (model["id"], row["variant"], key)
            # A conversion belongs to the backend that loads it (sc-26241: FLUX 3's Candle GGML
            # q4/q8 off-Mac, its MLX affine q4/q8 on macOS), so a derived row may narrow its
            # source's platforms — never widen them to a host the original does not install on.
            source_platforms = source[0].get("platforms")
            if source_platforms is None:
                assert row.get("platforms") is None or row["platforms"], (model["id"], row["variant"])
            else:
                assert set(row.get("platforms") or source_platforms) <= set(source_platforms), (
                    model["id"],
                    row["variant"],
                    "platforms",
                )
            assert row["footprint"]["diskSizeBytes"] > source[0]["footprint"]["diskSizeBytes"]
    # Shape, not population: the catalog declares at least one derived tier (so the loop above
    # judged something), and every one of them resolved its `fromVariant` row above.
    assert derived >= 1, "the catalog declares no locally derived tier; this test judged nothing"


def test_choice_groups_declare_one_default_and_cover_components_are_never_downloads():
    """AC3: YuE2 installs YuE2-3B + its tokenizer + ONE decoder. The two decoders are one choice
    group with exactly one default, and the cover closure (SheetSage2 + MERT-v2-FullSong) is a
    conditional cover component that no install, tier or co-requisite path can reach. Since the
    owner's 2026-09-27 decision (sc-23002) it is acquirable for covers — no `blocked` record — and
    declared noncommercial CC BY-NC 4.0 with the port-code basis and a pinned weights digest.

    *Mutation that reds this:* marking both decoders `default`, moving SheetSage2 into
    `downloads`, re-adding a `blocked` record, or dropping `nonCommercial` / `licenseBasis`.
    """
    yue2 = next(m for m in _load_builtin_models_manifest()["models"] if m["id"] == "yue2")
    choices = [row["choice"] for row in yue2["downloads"] if "choice" in row]
    assert sorted(c["option"] for c in choices) == ["legacy", "standard"]
    assert {c["group"] for c in choices} == {"decoder"}
    assert [c["option"] for c in choices if c.get("default")] == ["standard"]
    by_option = {row["choice"]["option"]: row for row in yue2["downloads"] if "choice" in row}
    assert by_option["standard"]["componentId"] == "vae"
    assert by_option["legacy"]["componentId"] == "vae_legacy"

    cover = yue2["conditionalComponents"]
    assert {c["componentId"] for c in cover} == {"yue2_sheetsage2", "yue2_mert_v2_fullsong"}
    download_repos = {row["repo"] for row in yue2["downloads"]}
    for component in cover:
        assert component["requiredFor"] == ["cover"]
        assert component["repo"] not in download_repos
        assert "blocked" not in component, component["componentId"]
        assert component["license"] == "cc-by-nc-4.0"
        assert component["nonCommercial"] is True
        assert "CC BY-NC 4.0" in component["licenseBasis"]
        assert "noncommercial" in component["licenseBasis"]
        assert re.fullmatch(r"[0-9a-f]{64}", component["weightsSha256"])
        assert re.fullmatch(r"[0-9a-f]{40}", component["revision"])
        assert "model.safetensors" in component["files"]


def test_yue_entries_advertise_their_backend_audio_capabilities():
    """sc-19383 (epic 19373): each YuE entry's `audio` block mirrors the candle-audio-yue descriptor
    — segmented lyrics, repetition penalty and the Clamp/Rescale output limiter on every variant;
    ReferenceAudio conditioning and the reference window only on the ICL checkpoints. The audio
    polarity is ABSENT MEANS FALSE, so a dropped key silently hides the control.

    *Mutation that reds this:* deleting any of those keys from one entry, or advertising
    `conditioning` / `supportsReferenceRegion` on a CoT checkpoint.
    """
    by_id = {m.get("id"): m for m in _load_builtin_models_manifest()["models"]}
    for model_id in _YUE1_IDS:
        audio = by_id[model_id]["audio"]
        icl = model_id.endswith("_icl")
        for key in (
            "supportsSegmentedLyrics",
            "supportsRepetitionPenalty",
            "supportsOutputLimiter",
            "supportsGuidance",
        ):
            assert audio.get(key) is True, f"{model_id}.audio.{key} must be true"
        assert audio.get("supportsReferenceRegion") is icl, model_id
        assert ("ReferenceAudio" in audio.get("conditioning", [])) is icl, model_id


def _duplicate_default_downloads(manifest: dict) -> list[str]:
    """Return model/platform pairs with ambiguous primary download selection."""
    ambiguous: list[str] = []
    for model in manifest["models"]:
        downloads = model.get("downloads", [])
        for platform in ("macos", "windows", "linux"):
            defaults = [
                download
                for download in downloads
                if download.get("default") is True
                and download.get("coRequisite") is not True
                and (
                    "platforms" not in download
                    or platform in download.get("platforms", [])
                )
            ]
            if len(defaults) > 1:
                ambiguous.append(f"{model['id']}:{platform}")
    return ambiguous


def test_builtin_download_defaults_are_unique_per_platform():
    """A model may have one primary default per OS, never two applicable defaults."""
    assert not _duplicate_default_downloads(_load_builtin_models_manifest())


def test_download_default_guard_rejects_an_ambiguous_platform_mutation():
    """Mutation guard for the platform-aware replacement of schema maxContains."""
    manifest = _load_builtin_models_manifest()
    model = next(model for model in manifest["models"] if model["id"] == "wan_2_2")
    windows_download = next(
        download
        for download in model["downloads"]
        if download.get("variant") == "q8" and "windows" in download.get("platforms", [])
    )
    windows_download["default"] = True
    assert _duplicate_default_downloads(manifest) == ["wan_2_2:windows", "wan_2_2:linux"]


# ---------------------------------------------------------------------------
# F-029 download-revision pin authority (sc-13659).
#
# A download entry's optional `revision` is the immutable-commit pin the worker
# fetches into `snapshots/<sha>/`; absent means the worker resolves `main`. The
# JSON Schema constrains its FORMAT (`^[0-9a-f]{40}$`), but the
# "coRequisite: true REQUIRES a revision" invariant lives here (and in the Rust
# builtin_manifests.rs backstop) because JSON Schema cannot grandfather the
# sc-13591 pin migration still in flight.
# ---------------------------------------------------------------------------

_FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

# `(model_id, repo)` co-requisite download pairs whose F-029 pin migration is
# still IN FLIGHT under sc-13591. Each is a KNOWN, tracked gap: the immutable
# commit SHA lives in the sc-13591 inventory but is applied by a later per-family
# story, not sc-13659 (schema + plumbing + enforcement only — it must not add
# real pins). A brand-new co-requisite may NOT join this list; pin its `revision`
# instead. Kept in lockstep with the identical Rust allowlist in
# crates/sceneworks-core/src/builtin_manifests.rs.
_COREQUISITE_REVISION_MIGRATION_PENDING: frozenset[tuple[str, str]] = frozenset(
    {
        # ("ltx_2_3", "SceneWorks/ltx-2.3-mlx") pinned in sc-13683 (the gemma coRequisite now carries
        # the full 40-hex LTX_BUNDLE_REVISION); removed here + in the Rust twin to keep both green.
    }
)


def _corequisite_revision_gaps(manifest: dict) -> set[tuple[str, str]]:
    """`(model_id, repo)` co-requisite pairs NOT pinned to a full 40-hex SHA."""
    gaps: set[tuple[str, str]] = set()
    for model in manifest["models"]:
        for download in model.get("downloads", []):
            if download.get("coRequisite") is not True:
                continue
            revision = download.get("revision")
            if not (isinstance(revision, str) and _FULL_SHA_RE.match(revision)):
                gaps.add((model["id"], download.get("repo", "")))
    return gaps


def test_corequisite_downloads_pin_a_full_sha_revision():
    """F-029 (sc-13659): every coRequisite download pins an immutable 40-hex commit.

    A co-requisite is a FETCH-ALL companion the runtime resolves offline via a
    pinned-SHA `hf_get_pinned` reading `snapshots/<sha>/`; leaving it on `main`
    lands the wrong snapshot and hard-fails offline. The only tolerated gaps are
    the sc-13591 pins still being migrated by later stories.
    """
    manifest = _load_builtin_models_manifest()
    unexpected = _corequisite_revision_gaps(manifest) - _COREQUISITE_REVISION_MIGRATION_PENDING
    assert not unexpected, (
        "co-requisite downloads must pin a 40-hex commit SHA (F-029, sc-13659); these are "
        f"unpinned and NOT tracked for the sc-13591 migration: {sorted(unexpected)}"
    )


def test_first_party_downloads_pin_a_full_sha_revision():
    """SceneWorks controls these repositories, so the shipped catalog must never
    silently move an installed artifact when a repository's main branch changes."""
    gaps = []
    for model in _load_builtin_models_manifest()["models"]:
        for download in model.get("downloads", []):
            repo = download.get("repo", "")
            if repo.startswith("SceneWorks/") and not _FULL_SHA_RE.fullmatch(
                download.get("revision", "")
            ):
                gaps.append((model["id"], repo, download.get("variant")))
    assert not gaps, f"first-party downloads must pin immutable revisions: {gaps}"


def test_corequisite_revision_migration_allowlist_has_no_stale_entries():
    """Self-cleaning guard: an allowlist row that no longer names an unpinned
    co-requisite must be deleted, so pinning one in a later sc-13591 story forces
    its removal instead of the allowlist silently excusing an already-compliant
    entry (a test asserting a default is a false green — the allowlist must shrink).
    """
    manifest = _load_builtin_models_manifest()
    stale = _COREQUISITE_REVISION_MIGRATION_PENDING - _corequisite_revision_gaps(manifest)
    assert not stale, (
        "stale F-029 migration allowlist entries (now pinned or removed) must be deleted from "
        f"_COREQUISITE_REVISION_MIGRATION_PENDING: {sorted(stale)}"
    )


def test_corequisite_revision_guard_flags_a_new_unpinned_corequisite():
    """Mutation guard: the rule is LIVE for new entries, not decoration. A brand-new
    co-requisite with no revision (and not on the migration allowlist) is caught.
    """
    manifest = _load_builtin_models_manifest()
    kokoro = next(model for model in manifest["models"] if model["id"] == "kokoro_82m")
    kokoro.setdefault("downloads", []).append(
        {"provider": "huggingface", "repo": "example/new-corequisite", "coRequisite": True}
    )
    new_pair = ("kokoro_82m", "example/new-corequisite")
    assert new_pair in _corequisite_revision_gaps(manifest)
    assert new_pair not in _COREQUISITE_REVISION_MIGRATION_PENDING
    unexpected = _corequisite_revision_gaps(manifest) - _COREQUISITE_REVISION_MIGRATION_PENDING
    assert new_pair in unexpected


def _model_entry_with_download(download: dict) -> dict:
    """A minimal schema-valid model entry carrying a single `downloads` entry, for
    exercising the download-item schema in isolation."""
    return {
        "id": "sample_pinned_model",
        "name": "Sample Pinned Model",
        "family": "sample",
        "type": "image",
        # `image` is a picker (non-utility) type, so the schema now requires a
        # `ui.promptGuide` with a title/path (sc-13783, reconciled with
        # scripts/check-scaffold.mjs). Kept minimal; this fixture never ships.
        "ui": {
            "promptGuide": {
                "title": "Sample Prompt Guide",
                "path": "/prompt-guides/sample.md",
            }
        },
        "downloads": [download],
    }


def test_schema_pins_download_revision_to_a_40hex_sha():
    """sc-13659: the authoring schema constrains `revision` to a full 40-hex commit
    (the F-029 pin authority), accepting a valid SHA and rejecting a branch/tag/
    short/uppercase/wrong-length value via the `pattern` keyword.
    """
    schema = _load_schema(SCHEMA_PATH)
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)

    def revision_errors(revision: str) -> list:
        manifest = {
            "schemaVersion": 1,
            "models": [
                _model_entry_with_download(
                    {
                        "provider": "huggingface",
                        "repo": "namespace/model",
                        "files": [],
                        "revision": revision,
                    }
                )
            ],
        }
        return list(validator.iter_errors(manifest))

    assert not revision_errors("a" * 40), "a full 40-hex SHA must satisfy the schema"
    for bad in ("main", "v1.0", "abc123", "A" * 40, "g" * 40, "a" * 39, "a" * 41):
        errors = revision_errors(bad)
        # Discriminate on the failing keyword so a full schema revert (dropping the
        # pattern) turns this red rather than passing on some unrelated error.
        assert any(error.validator == "pattern" for error in errors), (
            f"revision {bad!r} must be rejected by the 40-hex pattern"
        )


def test_schema_accepts_a_component_id_on_a_corequisite_download():
    """sc-13679: a coRequisite download may carry a `componentId` — the explicit repo→component
    mapping the worker's `resolve_co_requisites` seam reads to stage `LoadSpec::components`. The
    authoring schema accepts lowercase snake_case and native kebab-case component ids, rejecting
    capitals / path separators / a leading digit / empty via the `pattern` keyword.
    """
    schema = _load_schema(SCHEMA_PATH)
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)

    def component_errors(component_id: str) -> list:
        manifest = {
            "schemaVersion": 1,
            "models": [
                _model_entry_with_download(
                    {
                        "provider": "huggingface",
                        "repo": "ResembleAI/chatterbox",
                        "files": ["ve.safetensors"],
                        "revision": "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18",
                        "coRequisite": True,
                        "componentId": component_id,
                    }
                )
            ],
        }
        return list(validator.iter_errors(manifest))

    assert not component_errors("voice_embedding"), "a lowercase snake_case componentId must validate"
    for valid in ("voice-embedding", "moss-shared-snapshot", "moss-dmd-transformer"):
        assert not component_errors(valid), f"native component id {valid!r} must validate"
    for bad in ("Perth", "voice/embedding", "1codec", ""):
        errors = component_errors(bad)
        # Discriminate on the failing keyword so dropping the pattern turns this red rather than
        # passing on some unrelated error.
        assert any(error.validator == "pattern" for error in errors), (
            f"componentId {bad!r} must be rejected by the component id pattern"
        )


def test_schema_rejects_a_component_id_on_a_non_corequisite_download():
    """sc-13771: a `componentId` names a component PROVISIONED by a coRequisite, so it is valid ONLY on
    `coRequisite: true` entries. This is a MANIFEST-LOCAL invariant (checkable without any inference-side
    descriptor knowledge), so the authoring schema enforces it via an allOf conditional — catching a
    mis-tagged manifest at authoring time instead of only at runtime in `resolve_co_requisites`.

    The COMPLEMENTARY half — that a `componentId` matches some model's `ModelDescriptor::required_components`
    (and vice-versa) — is deliberately NOT enforced here: the manifest audit has no visibility into the
    inference-side descriptor `required_components` sets, so that cross-check stays a runtime error (covered
    by the `a_required_component_with_no_matching_component_id_is_a_manifest_error` unit test in
    crates/sceneworks-worker/src/model_jobs.rs).
    """
    schema = _load_schema(SCHEMA_PATH)
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)

    base = {
        "provider": "huggingface",
        "repo": "ResembleAI/chatterbox",
        "files": ["ve.safetensors"],
        "revision": "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18",
    }

    def errors_for(download: dict) -> list:
        manifest = {
            "schemaVersion": 1,
            "models": [_model_entry_with_download(download)],
        }
        return list(validator.iter_errors(manifest))

    # Valid: componentId ON a coRequisite: true entry.
    assert not errors_for({**base, "coRequisite": True, "componentId": "voice_embedding"}), (
        "a componentId on a coRequisite: true download must validate"
    )

    # Invalid: componentId with NO coRequisite flag — the allOf conditional requires coRequisite.
    missing = errors_for({**base, "componentId": "voice_embedding"})
    assert any(
        error.validator == "required" and "coRequisite" in error.message for error in missing
    ), (
        "a componentId with no coRequisite flag must be rejected (coRequisite required); "
        f"got {[(e.validator, e.message) for e in missing]}"
    )

    # Invalid: componentId with coRequisite: false — the allOf conditional pins coRequisite to true.
    false_flag = errors_for({**base, "coRequisite": False, "componentId": "voice_embedding"})
    assert any(
        error.validator == "const" and error.absolute_path and error.absolute_path[-1] == "coRequisite"
        for error in false_flag
    ), (
        "a componentId on a coRequisite: false download must be rejected (coRequisite must be true); "
        f"got {[(e.validator, list(e.absolute_path)) for e in false_flag]}"
    )


def test_builtin_manifest_component_ids_are_all_on_corequisite_downloads():
    """sc-13771 mutation guard: the schema invariant above is LIVE against the real catalog. Every
    `componentId` in builtin.models.jsonc must sit on a `coRequisite: true` download — proving the guard
    is not merely decoration on a synthetic fixture, and that no real entry mis-tags a componentId.
    """
    manifest = _load_builtin_models_manifest()
    misplaced = [
        (model["id"], download.get("repo"), download["componentId"])
        for model in manifest["models"]
        for download in model.get("downloads", [])
        if "componentId" in download and download.get("coRequisite") is not True
    ]
    assert not misplaced, (
        "a componentId may appear only on a coRequisite: true download (sc-13771); these are "
        f"mis-tagged: {sorted(misplaced)}"
    )


def test_manifest_constraint_contract_registry_is_complete_and_live():
    """sc-12304: constraint declarations may not silently become decoration.

    The schema is the author-facing registry; this test makes its custom contract
    annotations a CI gate. It checks both directions (manifest -> registry and
    registry -> manifest), and binding entries must name production readers that
    contain the exact key. Advisory/descriptive entries are explicitly allowed not
    to reject requests, which is materially different from an accidental dead key.
    """
    manifest = _load_builtin_models_manifest()
    schema = _load_schema(SCHEMA_PATH)
    model_properties = schema["properties"]["models"]["items"]["properties"]

    declared: set[str] = set()
    for model in manifest["models"]:
        declared.update(f"limits.{key}" for key in model.get("limits", {}))
        for backend in ("mlx", "candle"):
            block = model.get(backend, {})
            if "minMemoryGb" in block:
                declared.add(f"{backend}.minMemoryGb")
            declared.update(f"{backend}.limits.{key}" for key in block.get("limits", {}))

    limits_properties = model_properties["limits"]["properties"]
    registry = {f"limits.{key}": value for key, value in limits_properties.items()}
    for backend in ("mlx", "candle"):
        backend_properties = model_properties[backend]["properties"]
        if "minMemoryGb" in backend_properties:
            registry[f"{backend}.minMemoryGb"] = backend_properties["minMemoryGb"]
        backend_limits = backend_properties.get("limits", {})
        if "$ref" in backend_limits:
            sampler_properties = schema["$defs"]["samplerLimits"]["properties"]
            for key, value in sampler_properties.items():
                registry[f"{backend}.limits.{key}"] = value

    allowed_undeclared = {
        path
        for path, contract in registry.items()
        if contract.get("x-sceneworks-allow-undeclared")
        or (
            path.startswith("candle.limits.")
            and model_properties["candle"]["properties"]["limits"].get(
                "x-sceneworks-allow-undeclared"
            )
        )
    }
    assert declared <= set(registry) and set(registry) - declared <= allowed_undeclared, (
        "constraint contract drift: every declared constraint must be registered, "
        "and every registry entry must be exercised by the builtin manifest; "
        f"unregistered={sorted(declared - set(registry))}, "
        f"undeclared={sorted(set(registry) - declared)}"
    )

    allowed_classes = {"binding", "advisory", "descriptive"}
    for path, contract in registry.items():
        classification = contract.get("x-sceneworks-contract")
        assert classification in allowed_classes, f"{path}: missing/invalid contract classification"
        readers = contract.get("x-sceneworks-readers", [])
        exemption = contract.get("x-sceneworks-reader-exemption")
        assert readers or exemption, (
            f"{path}: every contract needs anchored production readers or an explicit tracked exemption"
        )
        if exemption:
            assert re.search(r"\bsc-\d+\b", exemption), (
                f"{path}: reader exemption must cite a tracked Shortcut story"
            )
        for reader in readers:
            assert set(reader) == {"path", "anchor"}, f"{path}: malformed reader metadata"
            reader_path = ROOT / reader["path"]
            assert reader_path.is_file(), f"{path}: reader does not exist: {reader['path']}"
            assert reader["anchor"] in reader_path.read_text(encoding="utf-8"), (
                f"{path}: reader {reader['path']} no longer contains anchor {reader['anchor']!r}"
            )


# ---------------------------------------------------------------------------
# Per-model `mlx` block structural audits (parsed JSONC manifest).
# Extracted from tests/test_worker_image_adapters.py (sc-8861 / F-059).
# ---------------------------------------------------------------------------


def test_flux_manifest_has_mlx_block():
    # Manifest-driven auto-dispatch + Model Manager memory tier (sc-1970).
    # The Rust API owns the canonical jsonc parser; here we just confirm both
    # FLUX entries carry an `mlx` block and the contents look right.
    models = {model["id"]: model for model in _load_builtin_models_manifest()["models"]}

    for model_id in ("flux_schnell", "flux_dev"):
        mlx = models[model_id]["mlx"]
        assert mlx["quantize"] in {3, 4, 5, 6, 8}, (
            f"{model_id} mlx.quantize must be a supported quant level (sc-1970)"
        )
        assert mlx["minMemoryGb"] > 0, (
            f"{model_id} mlx.minMemoryGb must be a positive int (sc-1970)"
        )


def test_qwen_image_manifest_has_mlx_block():
    # sc-1972: qwen_image carries an mlx block + sampler/scheduler limits
    # override (mflux's loop is sealed on "linear" — match the wan_2_2
    # precedent of restricting the menu to default-only when the MLX path is
    # the active backend, epic 1753 §14).
    model = next(
        model
        for model in _load_builtin_models_manifest()["models"]
        if model["id"] == "qwen_image"
    )
    mlx = model["mlx"]
    assert mlx["quantize"] in {3, 4, 5, 6, 8}, (
        "qwen_image mlx.quantize must be a supported quant level (sc-1972)"
    )
    assert mlx["minMemoryGb"] > 0, (
        "qwen_image mlx.minMemoryGb must be a positive int (sc-1972)"
    )
    # MLX sampler/scheduler menu (epic 7114 P5, sc-7126): the native MLX engine now
    # routes through the unified curated sampler/scheduler framework (the old mflux
    # linear-only loop is gone), so the mlx block advertises the curated menu.
    assert {"dpmpp_2m", "uni_pc"} <= set(mlx["limits"]["samplers"]), (
        "qwen_image mlx must advertise the curated sampler menu (epic 7114)"
    )
    assert "sgm_uniform" in mlx["limits"]["schedulers"], (
        "qwen_image mlx must advertise the curated scheduler menu (epic 7114)"
    )


def test_flux2_true_v2_manifest_install_time_conversion():
    # sc-2235: the entry must declare the install-time conversion contract the
    # Rust convert job + adapter rely on.
    model = next(
        model
        for model in _load_builtin_models_manifest()["models"]
        if model["id"] == "flux2_klein_9b_true_v2"
    )
    # sc-20529: `macOnly` is REMOVED, not flipped. For an image entry the flag is a no-op label
    # (only video entries and the vision captioner read it), and the FLUX.2-klein converter has a
    # real candle twin (sc-7459), so claiming macOS-only contradicted the shipped off-Mac convert
    # lane. Availability is driven by the routing tables, not this flag.
    assert "macOnly" not in model
    assert model["adapter"] == "mlx_flux2"
    # Only the bf16 single-file is pulled (not the whole 73 GB repo).
    assert model["downloads"][0]["files"] == ["Flux2-Klein-9B-True-v2-bf16.safetensors"]
    # Undistilled defaults differ from the 4-step distill.
    assert model["defaults"]["steps"] == 24
    mlx = model["mlx"]
    assert mlx["requiresConversion"] is True
    assert mlx["converter"] == "flux2_klein_diffusers"
    assert mlx["convertSourceRepo"] == "wikeeyang/Flux2-Klein-9B-True-V2"
    # sc-14978: the convert borrows the base VAE/text-encoder/tokenizer from the ungated
    # re-host the base klein card actually installs (NOT the gated upstream, which no card
    # installs), reading them from its per-tier bf16/ subdir.
    assert mlx["convertBaseRepo"] == "SceneWorks/flux2-klein-9b-mlx"
    assert mlx["convertBaseSubdir"] == "bf16"
    # SC-18460: the converted transformer is a fixed dense BF16 artifact — there is no packed tier
    # to default to. `resolve_quant` maps `<= 0` to dense/no-quant, and OMITTING the key would
    # default to q8, so 0 is the only correct declaration here. The former `== 8` described a tier
    # this entry never ships.
    assert mlx["quantize"] == 0


def test_flux2_dev_carries_no_inert_mac_only_flag():
    """sc-20530: `flux2_dev` is candle-routed off-Mac (epic 6564) AND MLX on Apple Silicon, so the
    `macOnly: true` it used to carry was inert *and* misleading — the flag is read only by the video
    catalog-withdrawal contract (`video_model_withdrawn_on_platform`, gated on `type == "video"`)
    and by the id-pinned vision captioner in the web eligibility helpers, neither of which sees an
    image entry with this id. Removed, not flipped to false, and pinned absent like the klein pair
    so it cannot creep back (sc-20529 removed `macOnly` from `flux2_klein_9b_true_v2` too — see
    `test_flux2_true_v2_manifest_install_time_conversion` above).
    """
    model = next(
        model
        for model in _load_builtin_models_manifest()["models"]
        if model["id"] == "flux2_dev"
    )
    assert model["type"] == "image"
    assert "macOnly" not in model


def test_flux2_klein_manifest_entries_present():
    # Both flux2_klein_9b and flux2_klein_9b_kv must be present in the
    # builtin manifest with the expected adapter + family + mlx block.
    models = {model["id"]: model for model in _load_builtin_models_manifest()["models"]}
    # Both ids expose the same capability set: -kv is no longer gated to
    # character_image only — it runs plain txt2img on par with the base 9B,
    # the cache just doesn't engage without a reference (sc-2173).
    for model_id in ("flux2_klein_9b", "flux2_klein_9b_kv"):
        model = models[model_id]
        assert model["adapter"] == "mlx_flux2", model_id
        assert model["family"] == "flux2-klein", model_id
        # sc-20530: `macOnly` is REMOVED from both entries, not flipped to false. The flag is read
        # only by the video catalog-withdrawal contract (`video_model_withdrawn_on_platform`, which
        # requires `type == "video"`) and by the id-pinned vision captioner in the web eligibility
        # helpers, so on an image entry it never gated anything — it only read like a platform
        # contract these candle-routed entries do not have. Pinned absent so it cannot creep back.
        assert "macOnly" not in model, model_id
        # sc-8711 (epic 8506): re-hosted as a public, ungated SceneWorks MLX quant-matrix
        # turnkey (q4/q8/bf16), so the entry is `gated: false` with no credentialHost — the
        # FLUX Non-Commercial LICENSE.md travels with the weights.
        assert model["gated"] is False, model_id
        # quantize records the DEFAULT tier (q4); the load Quant is forced to None so the
        # dense bf16 Qwen3 TE is preserved (DENSE_TE_TIER_MODELS).
        assert model["mlx"]["quantize"] == 4, f"{model_id}: default tier should be q4 (sc-8711)"
        assert {"text_to_image", "character_image"} <= set(model["capabilities"]), model_id


def test_z_image_turbo_manifest_has_mlx_block():
    # sc-2145: z_image_turbo carries an mlx block + sampler/scheduler limits
    # override (mflux's loop is sealed on "linear" — match the wan_2_2 /
    # qwen_image precedents of restricting the menu to default-only when the
    # MLX path is the active backend, epic 1753 §14).
    model = next(
        model
        for model in _load_builtin_models_manifest()["models"]
        if model["id"] == "z_image_turbo"
    )
    mlx = model["mlx"]
    assert mlx["quantize"] in {3, 4, 5, 6, 8}, (
        "z_image_turbo mlx.quantize must be a supported quant level (sc-2145)"
    )
    assert mlx["minMemoryGb"] > 0, (
        "z_image_turbo mlx.minMemoryGb must be a positive int (sc-2145)"
    )
    # epic 7114 P5 (sc-7126): the native MLX engine adopted the unified curated
    # sampler/scheduler framework, so the mflux linear-only restriction is gone.
    assert {"dpmpp_2m", "uni_pc"} <= set(mlx["limits"]["samplers"]), (
        "z_image_turbo mlx must advertise the curated sampler menu (epic 7114)"
    )
    assert "sgm_uniform" in mlx["limits"]["schedulers"], (
        "z_image_turbo mlx must advertise the curated scheduler menu (epic 7114)"
    )


def test_krea_2_turbo_candle_vram_tiers_match_measured_peaks():
    """sc-12126/sc-13108/sc-15206/sc-16211: pin peaks and composition-keyed Turbo evidence."""
    manifest = _load_builtin_models_manifest()
    krea = next(model for model in manifest["models"] if model["id"] == "krea_2_turbo")
    measured_tiers = {
        tier: krea["candle"]["vramGbByTier"][tier] for tier in ("q4", "q8", "bf16")
    }

    assert measured_tiers == {
        "q4": 25.7,
        "q8": 35.2,
        "bf16": 47.2,
    }
    turbo_fit = krea["candle"]["turboFit"]
    assert {
        key: turbo_fit[key]
        for key in (
            "calibrationAbi",
            "loadShape",
            "calibrationFingerprint",
            "sceneWorksRevision",
            "inferenceRevision",
            "measured",
        )
    } == {
        # sc-17097 re-measured every curve under gen_core::MEMORY_CALIBRATION_ABI 3 on the CUDA box;
        # SW-7285 measured the native q4/q8 artifacts at the recorded producer pin.
        # The stamp follows those captures; historical bf16 records retain their own provenance.
        "calibrationAbi": 3,
        "loadShape": "deferred_materialization",
        "calibrationFingerprint": "krea-turbo-cuda-phase-curves-v1",
        "sceneWorksRevision": "sc-15449-contract-v1",
        "inferenceRevision": "97bc1f3406f162b1ee13307d0e2c8358bf66bb86",
        "measured": True,
    }
    assert turbo_fit["strategyParameters"] == {
        "resident": {},
        "threeStage": {},
        "tiledVae": {"decodeTileEdge": 512, "decodeOverlap": 128},
        "chunkedAttention": {
            "decodeTileEdge": 512,
            "decodeOverlap": 128,
            "attentionChunkSize": 134217728,
        },
        "streamedBlocks": {
            "decodeTileEdge": 512,
            "decodeOverlap": 128,
            "attentionChunkSize": 134217728,
            "transformerWindowSize": 1,
        },
    }
    assert set(turbo_fit["verification"]) == {
        "hardware",
        "stories",
        "method",
        "numericPolicy",
        "outputParity",
    }
    assert turbo_fit["verification"]["stories"] == [
        "sc-15117",
        "sc-15205",
        "sc-15206",
        "sc-17097",
        "sc-21714",
        "SW-7285",
    ]
    assert {
        (record["tier"], record["width"], record["height"])
        for record in turbo_fit["evidenceRecords"]
    } == {
        ("q4", 768, 768),
        ("q4", 1024, 1024),
        ("q8", 768, 768),
        ("q8", 1024, 1024),
        ("bf16", 768, 768),
        ("bf16", 1024, 1024),
    }
    for record in turbo_fit["evidenceRecords"]:
        assert set(record["predictedPeaksGb"]) == {
            "threeStage",
            "tiledVae",
            "chunkedAttention",
            "streamedBlocks",
        }
        assert set(record["observedPeaksGb"]) == set(record["predictedPeaksGb"])
        if record["evidenceScope"] == "exact_request":
            assert record["parity"]["result"] == "passed"
        else:
            assert record["evidenceScope"] == "phase_fit_only"
            assert "parity" not in record
            assert set(record["observedPhasesGb"]) == set(record["predictedPeaksGb"])
        assert len(record["sceneWorksCommit"]) == 40
        assert len(record["inferenceCommit"]) == 40
        if record["tier"] in ("q4", "q8"):
            assert record["sourceStory"] == "SW-7285"
            assert "sourceActivity" not in record
            assert len(record["sourceCaptureIds"]) == (4 if record["evidenceScope"] == "phase_fit_only" else 5)
            assert record["sceneWorksCommit"] == "c680b58320dcf002af3afd7e158c43c6119f5e17"
            assert record["inferenceCommit"] == "97bc1f3406f162b1ee13307d0e2c8358bf66bb86"
    assert "fffb2961181c54e5ab3c06ba160c4487ca900f4c" in turbo_fit["verification"]["outputParity"]
    assert turbo_fit["maxMeasuredPixels"] == 1024 * 1024
    assert set(turbo_fit["phaseCurvesByTier"]) == {"q4", "q8", "bf16"}
    for tier in ("q4", "q8", "bf16"):
        assert set(turbo_fit["phaseCurvesByTier"][tier]) == {
            "threeStage",
            "tiledVae",
            "chunkedAttention",
            "streamedBlocks",
        }
    # sc-17097 ABI-3 re-measurement. Two shape changes worth reading rather than skimming:
    # the three-stage DECODE phase is now the dominant, strongly resolution-dependent term
    # (26.51 + 9.75/MP, against the ABI-1 capture's near-flat 26.47 + 0.08/MP), and the
    # streamed-block decode is no longer the 0.30 + 3.27/MP ramp - it measured flat at 4.48.
    assert turbo_fit["phaseCurvesByTier"]["bf16"] == {
        "threeStage": {
            "text": {"fixedGb": 7.90, "perMpxGb": 0.07},
            "denoise": {"fixedGb": 22.19, "perMpxGb": 7.43},
            "decode": {"fixedGb": 26.51, "perMpxGb": 9.75},
        },
        "tiledVae": {
            "text": {"fixedGb": 8.10, "perMpxGb": 0.00},
            "denoise": {"fixedGb": 22.14, "perMpxGb": 7.36},
            "decode": {"fixedGb": 24.56, "perMpxGb": 0.07},
        },
        "chunkedAttention": {
            "text": {"fixedGb": 8.10, "perMpxGb": 0.00},
            "denoise": {"fixedGb": 25.54, "perMpxGb": 0.21},
            "decode": {"fixedGb": 24.60, "perMpxGb": 0.00},
        },
        "streamedBlocks": {
            "text": {"fixedGb": 8.10, "perMpxGb": 0.00},
            "denoise": {"fixedGb": 7.34, "perMpxGb": 1.03},
            "decode": {"fixedGb": 4.48, "perMpxGb": 0.00},
        },
    }


def _committed_phase_curves(manifest: dict) -> dict:
    """Every ``(tier, rung, phase)`` phase curve committed to the builtin manifest.

    Keyed by a readable coordinate so a failure names the curve rather than an index.
    """
    krea = next(model for model in manifest["models"] if model["id"] == "krea_2_turbo")
    curves = {}
    for tier, rungs in krea["candle"]["turboFit"]["phaseCurvesByTier"].items():
        for rung, phases in rungs.items():
            for phase, curve in phases.items():
                curves[f"{tier}.{rung}.{phase}"] = curve
    return curves


def test_image_lane_phase_curves_carry_no_temporal_coefficient():
    """sc-18812: the whole shipped image lane is still two-coefficient, all 36 curves of it.

    This is the precondition that keeps
    ``test_krea_q8_and_bf16_phase_slopes_are_fitted_from_their_own_two_points`` honest. That test
    reads ``perMpxGb`` and compares it against a measured two-point delta, which is a COMPLETE
    account of the curve only while no temporal term exists. Add ``perMpxFrameGb`` to any of these
    curves and the slope comparison would keep passing while describing a different function.

    The existing literal-dict assertion above covers bf16's 12 curves; this covers all 36, which is
    what "no image curve moved" actually requires.
    """
    curves = _committed_phase_curves(_load_builtin_models_manifest())
    assert len(curves) == 36, (
        f"3 tiers x 4 rungs x 3 phases expected, found {len(curves)} - a changed population "
        "means this guard is covering something other than what it claims"
    )
    for label, curve in curves.items():
        assert set(curve) == {"fixedGb", "perMpxGb"}, (
            f"{label} declares {sorted(curve)}; the image lane must stay two-coefficient so its "
            "fitted slope remains the whole geometry response"
        )


def test_schema_admits_the_temporal_coefficient_additively():
    """sc-18812: the temporal term is OPTIONAL, bounded, and does not disturb existing manifests.

    Three claims, each with its own direction:

    1. The unmodified shipped manifest still validates. That is the migration claim.
    2. A curve that ADDS ``perMpxFrameGb`` validates - so the change is genuinely additive and a
       video curve can ship without a schema bump.
    3. A negative or wrong-typed ``perMpxFrameGb`` is REJECTED, and so is a curve that drops
       ``perMpxGb`` in favour of it - the term extends the area form, it does not replace it.
       (Replacing it is what ``latent_tokens``/``output_voxels`` would have required, which is
       precisely why sc-18812 adopted ``cross`` instead.)
    """
    manifest = _load_builtin_models_manifest()
    schema = _load_schema(SCHEMA_PATH)
    validator = jsonschema.Draft202012Validator(schema)
    krea_index = next(
        index
        for index, model in enumerate(manifest["models"])
        if model["id"] == "krea_2_turbo"
    )
    assert not list(validator.iter_errors(manifest)), "the shipped manifest must still validate"

    def curve_of(candidate):
        return candidate["models"][krea_index]["candle"]["turboFit"]["phaseCurvesByTier"]["q8"][
            "threeStage"
        ]["decode"]

    def mutated(mutate):
        candidate = copy.deepcopy(manifest)
        mutate(candidate)
        return list(validator.iter_errors(candidate))

    assert not mutated(
        lambda candidate: curve_of(candidate).update({"perMpxFrameGb": 0.2998482076533136})
    ), "adding the temporal coefficient must not require a schema bump"
    assert not mutated(
        lambda candidate: candidate["models"][krea_index]["candle"]["turboFit"].update(
            {"maxMeasuredVoxels": 1024 * 1024 * 100}
        )
    ), "declaring the temporal envelope bound must validate"

    for label, mutate in (
        ("negative temporal coefficient", lambda c: curve_of(c).update({"perMpxFrameGb": -0.1})),
        ("non-numeric temporal coefficient", lambda c: curve_of(c).update({"perMpxFrameGb": "0.3"})),
        (
            "temporal coefficient REPLACING the area term",
            lambda c: curve_of(c).clear() or curve_of(c).update(
                {"fixedGb": 2.5, "perMpxFrameGb": 0.3}
            ),
        ),
        ("misspelled temporal coefficient", lambda c: curve_of(c).update({"perMpxFrame": 0.3})),
        (
            "zero temporal envelope bound",
            lambda c: c["models"][krea_index]["candle"]["turboFit"].update(
                {"maxMeasuredVoxels": 0}
            ),
        ),
    ):
        assert mutated(mutate), f"{label} must be rejected by the schema"

    # sc-18812 review pass: an evidence record must be ABLE to state the frame count it was
    # captured at. Without this property the matrix generator would key every record as `WxH` and
    # characterize a video capture as a one-frame design point nobody measured.
    def record_of(candidate):
        return candidate["models"][krea_index]["candle"]["turboFit"]["evidenceRecords"][0]

    assert not mutated(
        lambda candidate: record_of(candidate).update({"frames": 241})
    ), "an evidence record must be able to declare its frame count"
    for label, mutate in (
        ("zero frames", lambda c: record_of(c).update({"frames": 0})),
        ("fractional frames", lambda c: record_of(c).update({"frames": 24.5})),
        ("string frames", lambda c: record_of(c).update({"frames": "241"})),
        ("misspelled frames", lambda c: record_of(c).update({"frameCount": 241})),
    ):
        assert mutated(mutate), f"{label} must be rejected by the schema"


def _tiers_declaring_a_temporal_curve(turbo_fit: dict) -> set:
    """Tiers whose committed phase curves carry ``perMpxFrameGb`` on any rung or phase."""
    declaring = set()
    for tier, rungs in turbo_fit.get("phaseCurvesByTier", {}).items():
        for phases in rungs.values():
            if any("perMpxFrameGb" in curve for curve in phases.values()):
                declaring.add(tier)
    return declaring


def _evidence_records_missing_frames(turbo_fit: dict) -> list:
    """Evidence records that support a TEMPORAL curve without saying how many frames they measured.

    This is the fabricated-rank hazard: treating an absent ``frames`` as 1 is correct for the
    image lane and a silent invention on a tier whose curve has a temporal coefficient to
    determine.
    """
    declaring = _tiers_declaring_a_temporal_curve(turbo_fit)
    return [
        f"{record['tier']} {record['width']}x{record['height']} "
        f"({record['sourceStory']})"
        for record in turbo_fit.get("evidenceRecords", [])
        if record["tier"] in declaring and "frames" not in record
    ]


def test_temporal_curve_tiers_declare_frames_on_their_evidence_records():
    """sc-18812: a tier carrying ``perMpxFrameGb`` may not have frame-silent evidence.

    Inert on the shipped manifest — no committed curve declares the temporal term — so the guard is
    exercised in BOTH directions against mutated manifests rather than asserted vacuously. Without
    it, adding a temporal coefficient in one place and a video capture in another would silently
    characterize that capture as a one-frame design point: a fabricated contribution to the design
    matrix rank, which over-claims harder than the axis collapse sc-18812 set out to fix.
    """
    manifest = _load_builtin_models_manifest()
    krea = next(model for model in manifest["models"] if model["id"] == "krea_2_turbo")
    turbo_fit = krea["candle"]["turboFit"]

    # The live guard. Trivially satisfied while the image lane stays two-coefficient (which
    # ``test_image_lane_phase_curves_carry_no_temporal_coefficient`` is what enforces), and the
    # first thing to fire on the day a temporal curve ships without its evidence catching up.
    assert _evidence_records_missing_frames(turbo_fit) == []

    # Direction 1: declare the term, change nothing else. Every record of that tier is now a
    # frame-silent supporter of a temporal curve, and the audit must name them.
    declared = copy.deepcopy(turbo_fit)
    declared["phaseCurvesByTier"]["q8"]["threeStage"]["decode"]["perMpxFrameGb"] = 0.2998
    assert _tiers_declaring_a_temporal_curve(declared) == {"q8"}
    offenders = _evidence_records_missing_frames(declared)
    assert offenders, "a temporal curve with frame-silent evidence must be rejected"
    assert all(entry.startswith("q8 ") for entry in offenders), offenders
    assert len(offenders) == sum(
        1 for record in turbo_fit["evidenceRecords"] if record["tier"] == "q8"
    ), "every q8 record supports the q8 curve, so every one of them must be named"

    # Direction 2: the same manifest with the frame counts stated is accepted. So the rejection
    # above is attributable to the missing property and not to the declaration.
    repaired = copy.deepcopy(declared)
    for record in repaired["evidenceRecords"]:
        if record["tier"] == "q8":
            record["frames"] = 1
    assert _evidence_records_missing_frames(repaired) == []

    # ...and it is per TIER, not global: q4's records stay frame-silent and stay legal, because no
    # q4 curve has a temporal coefficient to determine.
    assert all(
        "frames" not in record
        for record in repaired["evidenceRecords"]
        if record["tier"] == "q4"
    )


def test_krea_q8_and_bf16_phase_slopes_are_fitted_from_their_own_two_points():
    """sc-16514: equal cross-tier slopes are allowed only when same-tier deltas prove them.

    sc-18812 precondition: this reads ``perMpxGb`` as the whole geometry response, which holds
    only while no curve carries a temporal term. ``test_image_lane_phase_curves_carry_no_temporal
    _coefficient`` is what enforces that, and it must stay green for this comparison to mean
    anything.
    """
    manifest = _load_builtin_models_manifest()
    krea = next(model for model in manifest["models"] if model["id"] == "krea_2_turbo")
    curves = krea["candle"]["turboFit"]["phaseCurvesByTier"]
    records = krea["candle"]["turboFit"]["evidenceRecords"]
    measured = {
        tier: {
            rung: tuple(
                next(
                    record["observedPhasesGb"][rung]
                    for record in records
                    if record["tier"] == tier and record["width"] == edge
                )
                for edge in (768, 1024)
            )
            for rung in ("threeStage", "tiledVae", "chunkedAttention", "streamedBlocks")
        }
        for tier in ("q8", "bf16")
    }
    megapixel_delta = (1024**2 - 768**2) / 1_000_000

    for tier, rungs in measured.items():
        for rung, (lower, upper) in rungs.items():
            for phase in ("text", "denoise", "decode"):
                measured_slope = max(
                    0.0,
                    (upper[phase] - lower[phase]) / megapixel_delta,
                )
                fitted_slope = curves[tier][rung][phase]["perMpxGb"]
                assert measured_slope <= fitted_slope + 1e-9
                assert fitted_slope < measured_slope + 0.02, (
                    f"{tier}.{rung}.{phase} slope {fitted_slope:.4f} must be the "
                    f"conservative two-decimal fit of same-tier measured slope "
                    f"{measured_slope:.4f}"
                )


def test_krea_turbo_fit_schema_rejects_stale_or_incomplete_contract_evidence():
    """sc-15449: calibrated optimization evidence stays closed and revision-bound."""
    manifest = _load_builtin_models_manifest()
    schema = _load_schema(SCHEMA_PATH)
    validator = jsonschema.Draft202012Validator(schema)
    krea_index = next(
        index
        for index, model in enumerate(manifest["models"])
        if model["id"] == "krea_2_turbo"
    )

    def assert_rejected(label, mutate):
        candidate = copy.deepcopy(manifest)
        turbo_fit = candidate["models"][krea_index]["candle"]["turboFit"]
        mutate(turbo_fit)
        assert list(validator.iter_errors(candidate)), label

    assert_rejected("unknown calibration ABI", lambda fit: fit.__setitem__("calibrationAbi", 2))
    assert_rejected(
        "superseded calibration ABI",
        lambda fit: fit.__setitem__("calibrationAbi", 1),
    )
    assert_rejected("missing load shape", lambda fit: fit.pop("loadShape"))
    assert_rejected(
        "unknown load shape",
        lambda fit: fit.__setitem__("loadShape", "lazy_materialization"),
    )
    assert_rejected(
        "malformed calibration fingerprint",
        lambda fit: fit.__setitem__("calibrationFingerprint", "Krea Turbo"),
    )
    assert_rejected(
        "stale SceneWorks contract",
        lambda fit: fit.__setitem__("sceneWorksRevision", "sc-15449-contract-v0"),
    )
    assert_rejected(
        "mutable inference revision",
        lambda fit: fit.__setitem__("inferenceRevision", "main"),
    )
    assert_rejected("estimated evidence", lambda fit: fit.__setitem__("measured", False))
    assert_rejected(
        "missing output parity evidence",
        lambda fit: fit["verification"].pop("outputParity"),
    )
    assert_rejected(
        "unknown verification evidence",
        lambda fit: fit["verification"].__setitem__("notes", "unchecked"),
    )
    assert_rejected(
        "incomplete cumulative parameters",
        lambda fit: fit["strategyParameters"]["chunkedAttention"].pop("decodeOverlap"),
    )
    assert_rejected(
        "resident optimization parameter",
        lambda fit: fit["strategyParameters"]["resident"].__setitem__("window", 1),
    )
    assert_rejected(
        "missing exact evidence records",
        lambda fit: fit.pop("evidenceRecords"),
    )
    assert_rejected(
        "evidence without observed peak",
        lambda fit: fit["evidenceRecords"][0]["observedPeaksGb"].pop("streamedBlocks"),
    )
    assert_rejected(
        "mutable artifact revision",
        lambda fit: fit["evidenceRecords"][0].__setitem__("sceneWorksCommit", "main"),
    )
    assert_rejected(
        "unexecuted parity",
        lambda fit: fit["evidenceRecords"][0]["parity"].__setitem__("result", "not_run"),
    )
    assert_rejected(
        "exact request without geometry-specific parity",
        lambda fit: fit["evidenceRecords"][0].pop("parity"),
    )
    assert_rejected(
        "phase-fit record pretending tier parity is geometry-specific",
        lambda fit: fit["evidenceRecords"][2].__setitem__(
            "parity", copy.deepcopy(fit["evidenceRecords"][3]["parity"])
        ),
    )



def test_wan_2_2_candle_vram_tiers_match_measured_peaks():
    """sc-13175: never regress the measured 5B SEQUENTIAL peaks (or slide back to the resident ones).

    Re-dropped onto the sequential-offload path (sc-12757 flushes the UMT5 TE + z48 VAE off-GPU around
    the dense denoise), so these SUPERSEDE the resident numbers sc-12631 shipped (q4 46.1 / q8 48.7 /
    bf16 54.0, minMemoryGb 48). Measured on an idle RTX PRO 6000 at wan_2_2's own shipped default
    (832x480, 121 frames, 20 steps, CFG on, CANDLE_GEN_OFFLOAD=sequential), each tier in its own process.
    The peak is the tier-blind denoise attention transient, not the weights -- so q4 and q8 land on the
    SAME pool high-water and only the dense bf16 DiT is heavier; the z48 vae22 decode is the lower phase,
    which makes these card-independent. The numbers are the nvidia-smi POOL high-water (the real max
    device footprint, since cudarc never frees the pool), NOT the lower USED_MEM_HIGH concurrent-live
    (10.61/10.61/11.67 GiB) -- gating at the pool bound is the conservative answer to the sc-13174
    pool-vs-USED_MEM_HIGH caveat, so all three ship `measured: true` with no small-card packdown assumption.
    """
    manifest = _load_builtin_models_manifest()
    wan = next(model for model in manifest["models"] if model["id"] == "wan_2_2")
    candle = wan["candle"]

    assert candle["measured"] is True
    assert {tier: candle["vramGbByTier"][tier] for tier in ("q4", "q8", "bf16")} == {
        "q4": 12.1,
        "q8": 12.1,
        "bf16": 14.5,
    }
    # minMemoryGb gates the default/lightest (q4) tier + the fit gate's 2 GB headroom (12.1 + ~2).
    assert candle["minMemoryGb"] == 14
    # The re-drop's whole point: the heaviest tier's peak + the gate's 2 GB headroom still clears a 24 GB
    # card (the resident 46.1 needed ~48). If this regresses, the 5B silently walls off the card it targets.
    assert candle["vramGbByTier"]["bf16"] + 2 < 24


def test_wan_a14b_candle_all_tiers_measured_q8_admits_32gb():
    """sc-13174 (completing sc-12631): the A14B q4/q8/bf16 candle peaks are ALL MEASURED, and q8 now
    admits a 32 GB card.

    After the sequential-offload / expert-swap / bf16-TE / free-aware-tiling / finer-sdpa rework (epic
    sc-12732), the A14B renders one 14B expert at a time. Its measured `USED_MEM_HIGH` peaks at the
    1280x720/81f/4-step Lightning default are ~22 (q4) / ~28 (q8) / ~39 (bf16) GiB -- not the ~386 GiB
    OOM-floor these blocks used to carry. sc-12631 shipped q4 measured but DEFERRED q8/bf16; sc-13174
    completes them:
      * q8's live peak is ~28 GiB, but its nvidia-smi pool high-water (~34-36, which cudarc never frees)
        left it unproven whether a <=32 GB card packs down to the live peak. A GPU-memory-balloon
        emulation (64 GiB balloon -> ~31 GiB free) reproduced the SAME ~28 live peak with no apparent
        spill, so q8 is gated at its live peak and ADMITS a 32 GB RTX 5090 -- the epic goal.
      * bf16 was staged (dense fp32 diffusers, after downloading the missing transformer_2 shards) and
        measured at ~39 GiB (one bf16 expert + activations), REPLACING the old conservative derived 56
        bound: the real number admits a 48 GB card but stays refused on 32.

    WARNING -- the q8/bf16 <=32/<=48 admissions are UNPROVEN (sc-16091 -> sc-16118). The balloon argument
    behind them is circular: `balloon(64) + live(28) = 92 < 96` substitutes the LIVE figure for the pool
    high-water, which is only valid if the pool trimmed -- the very claim under test. Under the competing
    hypothesis it reads 64 + 34.4 = 98.4 > 95.6, a ~2.8 GiB overcommit. And "a spill would inflate wall
    time" is measured FALSE on that host (sc-15791): a 1.48 GiB overcommit completed at 1.07x, faster in a
    sibling run. Both hypotheses predict what was observed, since USED_MEM_HIGH reports LIVE bytes either
    way. bf16 has no independent evidence at all -- it was granted 48 on the same q8 inference.

    The values below are therefore pinned as SHIPPED, not as VERIFIED. This test guards against silent
    drift; it does not certify the small-card fit. sc-16118 re-validates both under an ENFORCED pool cap
    (`CUmemPoolProps.maxSize` + `cuDeviceSetMemPool`) instead of a balloon, which is not a ceiling on that
    hardware. If a tier fails there, these numbers change and this docstring's premise goes with them.

    Pinning the exact values (not just measured:true) mutation-checks the flip -- ripping a tier out or
    regressing q8 back to its pool bound goes RED here. This is the inverse of the sc-12631
    `..._q4_measured_admits_32gb_q8_bf16_deferred` tripwire it replaces.
    """
    manifest = _load_builtin_models_manifest()
    expected = {
        "wan_2_2_t2v_14b": {"q4": 22.13, "q8": 27.95, "bf16": 38.56},
        "wan_2_2_i2v_14b": {"q4": 22.20, "q8": 28.02, "bf16": 38.62},
    }
    for model_id, tiers in expected.items():
        entry = next(m for m in manifest["models"] if m["id"] == model_id)
        candle = entry["candle"]
        # q4/q8/bf16 are all measured now, so the block is honestly measured:true.
        assert candle["measured"] is True, f"{model_id}: q8+bf16 now measured, so measured flips to true"
        assert candle["vramGbByTier"] == tiers, (
            f"{model_id}: the measured q4/q8/bf16 peaks must not regress, got {candle['vramGbByTier']}"
        )
        assert candle["minMemoryGb"] == 24, f"{model_id}: minMemoryGb should gate q4 (~22 + 2)"
        # q4 AND q8 now fit a 32 GB card (each + the fit gate's 2 GB headroom); bf16 does not.
        assert tiers["q4"] + 2 < 32, f"{model_id}: q4 (+headroom) must fit a 32 GB card, got {tiers['q4']}"
        assert tiers["q8"] + 2 < 32, (
            f"{model_id}: q8 (+headroom) now fits a 32 GB card after the <=32 GB balloon validation, "
            f"got {tiers['q8']}"
        )
        # bf16 stays refused on a 32 GB card, but its measured peak now admits a 48 GB card (the derived
        # 56 bound refused 48).
        assert tiers["bf16"] + 2 > 32, f"{model_id}: bf16 must stay refused on a 32 GB card, got {tiers['bf16']}"
        assert tiers["bf16"] + 2 <= 48, (
            f"{model_id}: the measured bf16 peak must now admit a 48 GB card, got {tiers['bf16']}"
        )
        # Heavier tier => heavier peak (ordering sanity).
        assert tiers["q4"] < tiers["q8"] < tiers["bf16"], f"{model_id}: heavier tier => heavier peak"


def test_sdxl_manifest_has_mlx_block():
    # sdxl carries an mlx block (no `limits` override here — the MLX SDXL schedule
    # matches the torch EulerDiscrete default, and there's no per-model sampler menu
    # in the sdxl manifest entry to limit).
    model = next(
        model
        for model in _load_builtin_models_manifest()["models"]
        if model["id"] == "sdxl"
    )
    assert model["mlx"]["minMemoryGb"] > 0, (
        "sdxl mlx.minMemoryGb must be a positive int"
    )


# ---------------------------------------------------------------------------
# character_image capability / UI-wiring audits (manifest-parsed dict).
# Extracted from tests/test_worker_image_adapters.py (sc-8861 / F-059).
#
# The three character_image ENGINE-WIRING guards that used to live here
# (test_character_image_capability_implies_engine_or_tuning_declaration /
# test_kolors_declares_strict_pose_controlnet /
# test_models_with_engine_block_advertise_character_image) cross-referenced the
# retired Python worker's MODEL_TARGETS table, so they were reimplemented against
# the Rust worker's own character-image engine wiring in
# crates/sceneworks-worker/src/engines.rs (sc-9513). The manifest-only symmetry
# guard below has no worker dependency and stays here.
# ---------------------------------------------------------------------------


def test_hide_reference_strength_models_declare_a_variation_knob():
    """Identity/edit models need their effective tuning control, while native
    AE-only reference conditioning must not advertise an ineffective strength axis.
    The worker's live-route honesty guard independently verifies native dispatch.
    """
    manifest = _load_builtin_models_manifest()
    unbalanced: list[str] = []
    for model in manifest.get("models", []):
        ui = model.get("ui") or {}
        if not ui.get("hideReferenceStrength"):
            continue
        if model.get("family") == "flux3":
            # No img2img noise initialization or identity scale exists on this native route.
            # Keep its real reference shape AND absence of a fake variation knob load-bearing.
            assert "variationStrength" not in ui, model["id"]
            assert model["limits"]["maxReferenceAssets"] == 10, model["id"]
            assert {"edit_image", "image_to_image", "character_image"} <= set(model["capabilities"]), model["id"]
            continue
        if not ui.get("variationStrength"):
            unbalanced.append(model["id"])
    assert not unbalanced, (
        f"Models hide the Reference-strength slider without declaring "
        f"`ui.variationStrength`: {unbalanced}. The picker would leave the user "
        f"with NO identity tuning control. Add `variationStrength` or drop "
        f"`hideReferenceStrength`."
    )


# ---------------------------------------------------------------------------
# sc-13606 (F-037): even out schema enforcement across the SIBLING builtin
# catalogs (loras / styles / control_overlays / recipe-presets).
#
# Before this, only builtin.models.jsonc got full JSON-Schema CI validation
# (sc-12338, the audits above). The lora schema required nothing per entry and
# left `source` wide open (additionalProperties:true), so a typo'd
# `source.repo`/`source.file` — the sc-12288 field class behind a silent failed
# download — passed; builtin.styles.jsonc declared a `$schema` NO check
# validated; builtin.control_overlays.jsonc had no schema at all. Authoring
# errors therefore surfaced at runtime (failed downloads, missing overlays /
# styles) instead of in CI. These tests mirror the model audit above: load each
# JSONC catalog, validate it against its schema, and prove each new constraint
# catches a deliberately-broken entry with a schema-keyword-DISCRIMINATING
# mutation check — NOT a test that merely asserts the current catalog passes.
#
# The check-scaffold registry (scripts/check-scaffold.mjs) is kept in lockstep:
# it now lists all five schema/manifest pairs so the scaffold/parity lane knows
# the styles + control-overlays pairs exist and reference a real schema; the
# DEEP jsonschema validation is this pytest lane's job (the scaffold has no
# jsonschema dependency), the same division of labour the model catalog uses.
# ---------------------------------------------------------------------------

LORA_MANIFEST_PATH = ROOT / "config" / "manifests" / "builtin.loras.jsonc"
LORA_SCHEMA_PATH = ROOT / "packages" / "schemas" / "lora-manifest.schema.json"
STYLES_MANIFEST_PATH = ROOT / "config" / "manifests" / "builtin.styles.jsonc"
STYLES_SCHEMA_PATH = ROOT / "packages" / "schemas" / "styles.schema.json"
CONTROL_OVERLAYS_MANIFEST_PATH = ROOT / "config" / "manifests" / "builtin.control_overlays.jsonc"
CONTROL_OVERLAYS_SCHEMA_PATH = ROOT / "packages" / "schemas" / "control-overlays.schema.json"
RECIPE_PRESETS_MANIFEST_PATH = ROOT / "config" / "manifests" / "builtin.recipe-presets.jsonc"
RECIPE_PRESET_SCHEMA_PATH = ROOT / "packages" / "schemas" / "recipe-preset.schema.json"


def _load_jsonc(path: Path) -> dict:
    """Generalization of `_load_builtin_models_manifest` for the sibling catalogs."""
    return copy.deepcopy(_cached_jsonc(path))


def _schema_errors(manifest: dict, schema_path: Path) -> list:
    """Validate `manifest` against the schema at `schema_path`, returning the
    (path-sorted) validation errors. Also asserts the schema itself is a legal
    Draft 2020-12 document (a broken schema is a silent all-pass otherwise)."""
    schema = _load_schema(schema_path)
    jsonschema.Draft202012Validator.check_schema(schema)
    return sorted(
        jsonschema.Draft202012Validator(schema).iter_errors(manifest),
        key=lambda error: list(error.absolute_path),
    )


def _format_errors(errors) -> str:
    return "\n".join(
        f"- {'.'.join(map(str, error.absolute_path)) or '<root>'}: {error.message}"
        for error in errors
    )


# --- LoRA catalog (builtin.loras.jsonc) ------------------------------------


def _sample_lora_entry() -> dict:
    """A minimal schema-valid LoRA entry for exercising the entry/source schema in
    isolation (never shipped — real entries live in builtin.loras.jsonc)."""
    return {
        "id": "sample_lora",
        "name": "Sample LoRA",
        "family": "krea_2",
        "compatibility": {"families": ["krea_2"]},
        "defaultWeight": 1.0,
        "source": {
            "provider": "huggingface",
            "repo": "namespace/sample-lora",
            "file": "sample.safetensors",
        },
    }


def test_builtin_loras_manifest_satisfies_authoring_schema():
    """sc-13606: builtin.loras.jsonc is now a full-jsonschema CI contract, not just
    a shallow root-key check (parity with the model catalog)."""
    errors = _schema_errors(_load_jsonc(LORA_MANIFEST_PATH), LORA_SCHEMA_PATH)
    assert not errors, "builtin.loras.jsonc violates lora-manifest.schema.json:\n" + _format_errors(errors)


def test_lora_schema_requires_entry_identity():
    """Every LoRA entry carries the complete identity consumed by catalog and
    compatibility paths: id, display name, and normalized family."""
    for field in ("id", "name", "family"):
        entry = _sample_lora_entry()
        del entry[field]
        errors = _schema_errors({"schemaVersion": 1, "loras": [entry]}, LORA_SCHEMA_PATH)
        assert any(
            error.validator == "required"
            and field in error.validator_value
            and list(error.absolute_path) == ["loras", 0]
            for error in errors
        ), f"a LoRA entry without `{field}` must be rejected by the entry identity contract"


def test_lora_schema_rejects_a_typod_source_key():
    """The sc-12288 field class: a typo'd `source.file` (or `repo`) key silently
    produced a failed download. The typed loraSource is additionalProperties:false,
    so the typo now fails at authoring time. Pin the keyword + path so a revert to
    an open source object goes red."""
    entry = _sample_lora_entry()
    entry["source"]["filez"] = entry["source"].pop("file")
    errors = _schema_errors({"schemaVersion": 1, "loras": [entry]}, LORA_SCHEMA_PATH)
    assert any(
        error.validator == "additionalProperties"
        and list(error.absolute_path) == ["loras", 0, "source"]
        and "'filez'" in error.message
        for error in errors
    ), "a typo'd key under `source` must be rejected by additionalProperties:false"


def test_lora_schema_requires_repo_on_source():
    """The typed source requires `provider`+`repo` (all builtin entries are HF
    hosted; the runtime errors without a repo). A `source` missing `repo` fails."""
    entry = _sample_lora_entry()
    del entry["source"]["repo"]
    errors = _schema_errors({"schemaVersion": 1, "loras": [entry]}, LORA_SCHEMA_PATH)
    assert any(
        error.validator == "required"
        and "repo" in error.validator_value
        and list(error.absolute_path) == ["loras", 0, "source"]
        for error in errors
    ), "a `source` without `repo` must be rejected by the typed source's required list"


def test_lora_schema_rejects_an_unknown_entry_key():
    """The entry object is additionalProperties:false, so a decorative/typo'd
    entry-level key (the model-catalog `recommendded` mutation, ported) fails."""
    entry = _sample_lora_entry()
    entry["recommendded"] = True
    errors = _schema_errors({"schemaVersion": 1, "loras": [entry]}, LORA_SCHEMA_PATH)
    assert any(
        error.validator == "additionalProperties"
        and list(error.absolute_path) == ["loras", 0]
        and "'recommendded'" in error.message
        for error in errors
    )


def test_lora_schema_rejects_a_non_40hex_source_revision():
    """`source.revision` reuses the model schema's 40-hex pin pattern, so a
    branch/tag value is rejected by the `pattern` keyword."""
    entry = _sample_lora_entry()
    entry["source"]["revision"] = "main"
    errors = _schema_errors({"schemaVersion": 1, "loras": [entry]}, LORA_SCHEMA_PATH)
    assert any(
        error.validator == "pattern"
        and list(error.absolute_path) == ["loras", 0, "source", "revision"]
        for error in errors
    ), "a non-40-hex source.revision must be rejected by the pattern"


def test_lora_source_guard_is_live_against_the_real_catalog():
    """Mutation guard: the typed-source rule is LIVE on the SHIPPED catalog, not
    decoration on a synthetic fixture. Typo the first real entry's `source.repo`
    and validation must fail (proving the guard exercises the real file)."""
    manifest = _load_jsonc(LORA_MANIFEST_PATH)
    manifest["loras"][0]["source"]["reppo"] = manifest["loras"][0]["source"].pop("repo")
    errors = _schema_errors(manifest, LORA_SCHEMA_PATH)
    assert any(
        error.validator == "additionalProperties"
        and list(error.absolute_path) == ["loras", 0, "source"]
        and "'reppo'" in error.message
        for error in errors
    )


def test_lora_schema_accepts_a_declared_model_id_list():
    """sc-19563: the entry is additionalProperties:false, so a per-model-id key is an
    explicit schema addition rather than a free-form one. Pin that it is accepted at
    all — reverting the property would turn every shipped `modelIds` into an
    authoring error."""
    entry = _sample_lora_entry()
    entry["modelIds"] = ["minimax_h3_ref"]
    errors = _schema_errors({"schemaVersion": 1, "loras": [entry]}, LORA_SCHEMA_PATH)
    assert not errors, "a declared modelIds list must be schema-valid:\n" + _format_errors(errors)


def test_lora_schema_rejects_a_malformed_model_id_list():
    """`modelIds` is typed, not free-form: a bare string, an empty list, a non-string
    element and an empty id are each rejected. Without the typing an author could
    write `"modelIds": "minimax_h3_ref"` and the gate would read nothing — the key
    present, the constraint absent, which is worse than declaring none at all."""
    for value, keyword in (
        ("minimax_h3_ref", "type"),
        ([], "minItems"),
        ([123], "type"),
        ([""], "minLength"),
    ):
        entry = _sample_lora_entry()
        entry["modelIds"] = value
        errors = _schema_errors({"schemaVersion": 1, "loras": [entry]}, LORA_SCHEMA_PATH)
        assert any(
            error.validator == keyword
            and list(error.absolute_path)[:3] == ["loras", 0, "modelIds"]
            for error in errors
        ), f"modelIds={value!r} must be rejected by `{keyword}`; got {_format_errors(errors)}"


def test_lora_schema_accepts_a_declared_sampling_recipe():
    """sc-18726: `sampling` is an explicit schema addition on an
    additionalProperties:false entry, so pin that a well-formed block is accepted at
    all — reverting the property would turn every shipped turbo entry into an
    authoring error."""
    entry = _sample_lora_entry()
    entry["role"] = "accelerator"
    entry["sampling"] = {
        "steps": 4,
        "schedulerShift": 6.0,
        "audioSchedulerShift": 3.0,
        "trainingShortEdge": 544,
    }
    errors = _schema_errors({"schemaVersion": 1, "loras": [entry]}, LORA_SCHEMA_PATH)
    assert not errors, "a declared sampling recipe must be schema-valid:\n" + _format_errors(errors)


def test_lora_schema_rejects_a_malformed_sampling_recipe():
    """The negative arm, and the one that carries the weight (sc-18726).

    `parse_turbo_recipes` DROPS a block it cannot read rather than failing — a
    silently recipe-less accelerator renders 50 steps at the base shift, which is the
    2 h 25 m render this whole feature exists to avoid, with no error anywhere. So
    every way of writing the block wrong has to be an authoring-time red: a partial
    block (each of the three keys is load-bearing and none has a safe default), an
    out-of-band step count, a zero shift, a string where a number belongs, a
    non-positive/non-integer/out-of-u32 training edge, a typo'd key, and a non-object.
    """
    good = {
        "steps": 4,
        "schedulerShift": 6.0,
        "audioSchedulerShift": 3.0,
        "trainingShortEdge": 544,
    }
    cases = [
        ({key: value for key, value in good.items() if key != missing}, "required")
        for missing in ("steps", "schedulerShift", "audioSchedulerShift")
    ]
    cases += [
        ({**good, "steps": 0}, "minimum"),
        ({**good, "steps": 4.5}, "type"),
        ({**good, "schedulerShift": 0}, "exclusiveMinimum"),
        ({**good, "audioSchedulerShift": "3.0"}, "type"),
        ({**good, "trainingShortEdge": 0}, "minimum"),
        ({**good, "trainingShortEdge": 544.5}, "type"),
        ({**good, "trainingShortEdge": 4294967296}, "maximum"),
        # The sc-12288 field class, one level in: a typo'd key is silently ignored by a
        # permissive object, and `required` alone would not catch a MISSPELLED extra.
        ({**good, "schedulerShifts": 6.0}, "additionalProperties"),
        (4, "type"),
    ]
    for value, keyword in cases:
        entry = _sample_lora_entry()
        entry["role"] = "accelerator"
        entry["sampling"] = value
        errors = _schema_errors({"schemaVersion": 1, "loras": [entry]}, LORA_SCHEMA_PATH)
        assert any(
            error.validator == keyword
            and list(error.absolute_path)[:3] == ["loras", 0, "sampling"]
            for error in errors
        ), f"sampling={value!r} must be rejected by `{keyword}`; got {_format_errors(errors)}"


def test_every_minimax_h3_lora_declares_its_partition_in_the_real_catalog():
    """sc-19563, against the SHIPPED manifest rather than a sample entry.

    Both H3 partitions are one architecture and declare one family, so family
    membership cannot express which of `minimax_h3` / `minimax_h3_ref` an adapter is
    distilled for; cross-selecting used to fold cleanly at the wrong quality.

    The final inequality is the load-bearing half: a catalog that gave every adapter the
    same `modelIds` would pass a presence check and enforce nothing."""
    manifest = _load_jsonc(LORA_MANIFEST_PATH)
    declared = {
        entry["id"]: entry.get("modelIds")
        for entry in manifest["loras"]
        if entry.get("family") == "minimax-h3"
    }
    assert declared, "no minimax-h3 LoRAs found; this guard would be vacuous"
    for lora_id, model_ids in declared.items():
        assert model_ids, f"{lora_id} declares no modelIds (sc-19563)"
    assert declared["minimax_h3_ref2v_turbo_4step"] == ["minimax_h3_ref"]
    assert declared["minimax_h3_ref2v_turbo_8step_768p"] == ["minimax_h3_ref"]
    fl2v = [
        ids for lora_id, ids in declared.items() if not lora_id.startswith("minimax_h3_ref2v_")
    ]
    assert all(
        ids == ["minimax_h3"] for ids in fl2v
    ), f"the fl2v adapters must name minimax_h3; got {fl2v}"
    assert declared["minimax_h3_ref2v_turbo_4step"] != fl2v[0], (
        "the ref2v and fl2v adapters must name DIFFERENT partitions, or the declaration "
        "enforces nothing"
    )


# --- Control-overlay catalog (builtin.control_overlays.jsonc) ---------------


def _sample_control_overlay_entry() -> dict:
    """A minimal schema-valid control-overlay entry (never shipped)."""
    return {
        "id": "sample_overlay",
        "name": "Sample Overlay",
        "baseModel": "krea_2_turbo",
        "controlType": "pose",
        "source": {
            "provider": "huggingface",
            "repo": "namespace/sample-overlay",
            "file": "control.safetensors",
        },
        "files": ["control.safetensors"],
    }


def test_builtin_control_overlays_manifest_satisfies_authoring_schema():
    """sc-13606: builtin.control_overlays.jsonc previously had NO schema at all; it
    now validates against control-overlays.schema.json in CI."""
    errors = _schema_errors(
        _load_jsonc(CONTROL_OVERLAYS_MANIFEST_PATH), CONTROL_OVERLAYS_SCHEMA_PATH
    )
    assert not errors, (
        "builtin.control_overlays.jsonc violates control-overlays.schema.json:\n"
        + _format_errors(errors)
    )


def test_control_overlay_schema_requires_its_core_fields():
    """Each of id/name/baseModel/controlType/source is load-bearing (the picker
    filters by baseModel + controlType; the registry keys on id; the runtime reads
    source). Dropping any one must produce a `required` error at the entry."""
    for field in ("id", "name", "baseModel", "controlType", "source"):
        entry = _sample_control_overlay_entry()
        del entry[field]
        errors = _schema_errors(
            {"schemaVersion": 1, "controlOverlays": [entry]}, CONTROL_OVERLAYS_SCHEMA_PATH
        )
        assert any(
            error.validator == "required"
            and field in error.validator_value
            and list(error.absolute_path) == ["controlOverlays", 0]
            for error in errors
        ), f"a control overlay without `{field}` must be rejected by the entry required list"


def test_control_overlay_schema_rejects_a_typod_source_key():
    """The sc-12288 field class on the overlay source (additionalProperties:false)."""
    entry = _sample_control_overlay_entry()
    entry["source"]["repoo"] = entry["source"].pop("repo")
    errors = _schema_errors(
        {"schemaVersion": 1, "controlOverlays": [entry]}, CONTROL_OVERLAYS_SCHEMA_PATH
    )
    assert any(
        error.validator == "additionalProperties"
        and list(error.absolute_path) == ["controlOverlays", 0, "source"]
        and "'repoo'" in error.message
        for error in errors
    )


def test_control_overlay_schema_rejects_an_unknown_entry_key():
    """The overlay entry is additionalProperties:false — a typo'd field name fails."""
    entry = _sample_control_overlay_entry()
    entry["controlTyp"] = "pose"
    errors = _schema_errors(
        {"schemaVersion": 1, "controlOverlays": [entry]}, CONTROL_OVERLAYS_SCHEMA_PATH
    )
    assert any(
        error.validator == "additionalProperties"
        and list(error.absolute_path) == ["controlOverlays", 0]
        and "'controlTyp'" in error.message
        for error in errors
    )


def test_control_overlay_guard_is_live_against_the_real_catalog():
    """Mutation guard: the overlay schema is LIVE on the shipped catalog. Typo the
    real entry's `source.file` and validation must fail."""
    manifest = _load_jsonc(CONTROL_OVERLAYS_MANIFEST_PATH)
    source = manifest["controlOverlays"][0]["source"]
    source["fil"] = source.pop("file")
    errors = _schema_errors(manifest, CONTROL_OVERLAYS_SCHEMA_PATH)
    assert any(
        error.validator == "additionalProperties"
        and list(error.absolute_path) == ["controlOverlays", 0, "source"]
        and "'fil'" in error.message
        for error in errors
    )


# --- Style catalog (builtin.styles.jsonc) ----------------------------------


def test_builtin_styles_manifest_satisfies_authoring_schema():
    """sc-13606: builtin.styles.jsonc declared a `$schema` that NO check validated
    (F-037). It is now an enforced CI contract like the model catalog. (The catalog
    is machine-generated from documents/style.txt and drift-guarded by
    styleCatalog.test.js; this only validates its shape, it does not hand-edit it.)"""
    errors = _schema_errors(_load_jsonc(STYLES_MANIFEST_PATH), STYLES_SCHEMA_PATH)
    assert not errors, "builtin.styles.jsonc violates styles.schema.json:\n" + _format_errors(errors)


def test_styles_schema_rejects_an_unknown_style_key_on_the_real_catalog():
    """Mutation guard: the styles schema pins additionalProperties:false on each
    style object. Injecting a decorative/typo'd key into the first real style must
    fail — proving the now-enforced schema is live, not merely declared."""
    manifest = _load_jsonc(STYLES_MANIFEST_PATH)
    manifest["groups"][0]["styles"][0]["prromt"] = "typo"
    errors = _schema_errors(manifest, STYLES_SCHEMA_PATH)
    assert any(
        error.validator == "additionalProperties"
        and list(error.absolute_path) == ["groups", 0, "styles", 0]
        and "'prromt'" in error.message
        for error in errors
    )


def test_styles_schema_requires_a_style_prompt():
    """A style object requires id/name/prompt; dropping `prompt` from the first
    real style must be rejected by the style object's required list."""
    manifest = _load_jsonc(STYLES_MANIFEST_PATH)
    del manifest["groups"][0]["styles"][0]["prompt"]
    errors = _schema_errors(manifest, STYLES_SCHEMA_PATH)
    assert any(
        error.validator == "required"
        and "prompt" in error.validator_value
        and list(error.absolute_path) == ["groups", 0, "styles", 0]
        for error in errors
    )


# --- Prompt Builder catalog (builtin.prompt-builder.json) ------------------
# SW-7472 (feature SW-F401, E21). The schema checks shape and step order; the web resolver
# (apps/web/src/screens/promptBuilder/catalog.test.js) checks id uniqueness and that every
# styles/appearance reference resolves.

PROMPT_BUILDER_MANIFEST_PATH = ROOT / "config" / "manifests" / "builtin.prompt-builder.json"
PROMPT_BUILDER_SCHEMA_PATH = ROOT / "packages" / "schemas" / "prompt-builder.schema.json"


def _load_prompt_builder_manifest() -> dict:
    return copy.deepcopy(_cached_json(PROMPT_BUILDER_MANIFEST_PATH))


def test_builtin_prompt_builder_manifest_satisfies_its_schema():
    errors = _schema_errors(_load_prompt_builder_manifest(), PROMPT_BUILDER_SCHEMA_PATH)
    assert not errors, "builtin.prompt-builder.json violates prompt-builder.schema.json:\n" + _format_errors(errors)


def test_prompt_builder_schema_rejects_an_unknown_option_key():
    manifest = _load_prompt_builder_manifest()
    manifest["steps"][0]["categories"][0]["options"][0]["phrse"] = "typo"
    errors = _schema_errors(manifest, PROMPT_BUILDER_SCHEMA_PATH)
    assert any(
        error.validator == "additionalProperties"
        and list(error.absolute_path) == ["steps", 0, "categories", 0, "options", 0]
        for error in errors
    )


def test_prompt_builder_schema_pins_the_six_step_order():
    manifest = _load_prompt_builder_manifest()
    steps = manifest["steps"]
    steps[0], steps[1] = steps[1], steps[0]
    assert _schema_errors(manifest, PROMPT_BUILDER_SCHEMA_PATH)
    manifest = _load_prompt_builder_manifest()
    manifest["steps"].pop()
    assert _schema_errors(manifest, PROMPT_BUILDER_SCHEMA_PATH)


def test_prompt_builder_schema_rejects_a_category_with_both_options_and_a_reference():
    manifest = _load_prompt_builder_manifest()
    style_step = next(step for step in manifest["steps"] if step["id"] == "style")
    style_step["categories"][0]["options"] = [
        {"id": "copied-style", "title": "Copied", "phrase": "copied text", "tag": "copied"}
    ]
    assert _schema_errors(manifest, PROMPT_BUILDER_SCHEMA_PATH)


def test_prompt_builder_schema_requires_option_phrase_and_tag():
    manifest = _load_prompt_builder_manifest()
    category = _prompt_builder_category(manifest, "environment-time")
    del category["options"][0]["tag"]
    errors = _schema_errors(manifest, PROMPT_BUILDER_SCHEMA_PATH)
    assert any(error.validator == "required" and "tag" in error.validator_value for error in errors)


# SW-7475 (E7, E13): subject variants and exclusions.
PROMPT_BUILDER_VARIANT_STEPS = {"subject", "pose", "clothing"}
PROMPT_BUILDER_STYLES_PATH = ROOT / "apps" / "web" / "src" / "data" / "styles.json"
PROMPT_BUILDER_APPEARANCE_PATH = ROOT / "config" / "manifests" / "builtin.appearance.json"


def _prompt_builder_category(manifest: dict, category_id: str) -> dict:
    return next(
        category
        for step in manifest["steps"]
        for category in step["categories"]
        if category["id"] == category_id
    )


def _prompt_builder_ids(manifest: dict) -> tuple[dict, set]:
    """(option id -> category id, category ids) for the resolved catalog: authored options plus
    every styles.json / builtin.appearance.json entry a category references by its existing id."""
    styles = _cached_json(PROMPT_BUILDER_STYLES_PATH)
    appearance = _cached_json(PROMPT_BUILDER_APPEARANCE_PATH)
    option_category: dict = {}
    category_ids: set = set()
    for step in manifest["steps"]:
        for category in step["categories"]:
            category_ids.add(category["id"])
            ref = category.get("ref")
            if ref and ref["catalog"] == "styles":
                group = next(group for group in styles["groups"] if group["id"] == ref["group"])
                ids = [group["id"], *(style["id"] for style in group["styles"])]
            elif ref and ref["catalog"] == "appearance":
                ids = [entry["id"] for entry in appearance["entries"] if entry["axis"] == ref["axis"]]
            else:
                ids = [option["id"] for option in category["options"]]
            for option_id in ids:
                assert option_id not in option_category, f"option id {option_id} appears twice"
                option_category[option_id] = category["id"]
    return option_category, category_ids


def test_prompt_builder_variant_categories_live_only_in_subject_pose_and_clothing():
    manifest = _load_prompt_builder_manifest()
    variant_steps = {
        step["id"]
        for step in manifest["steps"]
        for category in step["categories"]
        if category.get("subjectVariants")
    }
    assert variant_steps == PROMPT_BUILDER_VARIANT_STEPS
    # SW-7482: every authored category of those steps depends on the variant, so each variant has
    # its own wording and preview tile and none falls back to a shared one.
    assert [
        category["id"]
        for step in manifest["steps"]
        if step["id"] in PROMPT_BUILDER_VARIANT_STEPS
        for category in step["categories"]
        if "options" in category and not category.get("subjectVariants")
    ] == []
    # Some option exists in only some variants (for example facial hair).
    assert any(
        set(option["variants"]) != {"man", "woman", "person"}
        for step in manifest["steps"]
        for category in step["categories"]
        if category.get("subjectVariants")
        for option in category["options"]
    )


def test_prompt_builder_schema_rejects_a_variant_category_outside_subject_pose_and_clothing():
    manifest = _load_prompt_builder_manifest()
    environment = next(step for step in manifest["steps"] if step["id"] == "environment")
    environment["categories"][0]["subjectVariants"] = True
    environment["categories"][0]["options"] = [
        {"id": "env-variant", "title": "Variant", "variants": {"man": {"phrase": "a place", "tag": "place"}}}
    ]
    errors = _schema_errors(manifest, PROMPT_BUILDER_SCHEMA_PATH)
    assert [(error.validator, list(error.absolute_path)) for error in errors] == [
        ("not", ["steps", 4, "categories", 0])
    ]


def test_prompt_builder_schema_rejects_a_variant_free_category_in_subject_pose_or_clothing():
    for category_id in ("subject-hair-colour", "pose-gaze", "clothing-jewelry"):
        manifest = _load_prompt_builder_manifest()
        category = _prompt_builder_category(manifest, category_id)
        del category["subjectVariants"]
        category["options"] = [{"id": "shared", "title": "Shared", "phrase": "a shared phrase", "tag": "shared"}]
        errors = _schema_errors(manifest, PROMPT_BUILDER_SCHEMA_PATH)
        assert any(
            error.validator == "required" and "subjectVariants" in error.validator_value for error in errors
        ), category_id


def test_prompt_builder_schema_rejects_subject_variants_on_a_reference_category():
    manifest = _load_prompt_builder_manifest()
    style_step = next(step for step in manifest["steps"] if step["id"] == "style")
    style_step["categories"][0]["subjectVariants"] = True
    assert _schema_errors(manifest, PROMPT_BUILDER_SCHEMA_PATH)


def test_prompt_builder_schema_checks_variant_option_shape():
    # A variant form needs a phrase and tag.
    manifest = _load_prompt_builder_manifest()
    age = _prompt_builder_category(manifest, "subject-age")
    del age["options"][0]["variants"]["woman"]["phrase"]
    errors = _schema_errors(manifest, PROMPT_BUILDER_SCHEMA_PATH)
    assert any(error.validator == "required" and "phrase" in error.validator_value for error in errors)
    # Only man, woman and person are variants, and an option must exist in at least one.
    manifest = _load_prompt_builder_manifest()
    _prompt_builder_category(manifest, "subject-age")["options"][0]["variants"]["child"] = {"phrase": "x", "tag": "x"}
    assert _schema_errors(manifest, PROMPT_BUILDER_SCHEMA_PATH)
    manifest = _load_prompt_builder_manifest()
    _prompt_builder_category(manifest, "subject-age")["options"][0]["variants"] = {}
    assert _schema_errors(manifest, PROMPT_BUILDER_SCHEMA_PATH)
    # A plain option cannot sit in a variant category, nor a variant option in a plain one.
    manifest = _load_prompt_builder_manifest()
    _prompt_builder_category(manifest, "subject-age")["options"][0] = {
        "id": "plain", "title": "Plain", "phrase": "plain", "tag": "plain"
    }
    assert _schema_errors(manifest, PROMPT_BUILDER_SCHEMA_PATH)
    manifest = _load_prompt_builder_manifest()
    _prompt_builder_category(manifest, "environment-time")["options"][0] = {
        "id": "variant", "title": "Variant", "variants": {"man": {"phrase": "v", "tag": "v"}}
    }
    assert _schema_errors(manifest, PROMPT_BUILDER_SCHEMA_PATH)


def test_prompt_builder_exclusions_resolve_and_are_declared_once():
    manifest = _load_prompt_builder_manifest()
    option_category, category_ids = _prompt_builder_ids(manifest)
    assert manifest["exclusions"], "the starter catalog exercises E13 with at least one exclusion"
    seen = set()
    for exclusion in manifest["exclusions"]:
        if "options" in exclusion:
            for option_id in exclusion["options"]:
                assert option_id in option_category, f"exclusion names unknown option {option_id}"
            key = ("options", *sorted(exclusion["options"]))
        else:
            assert exclusion["option"] in option_category, f"exclusion names unknown option {exclusion['option']}"
            assert exclusion["category"] in category_ids, f"exclusion names unknown category {exclusion['category']}"
            assert option_category[exclusion["option"]] != exclusion["category"], "an option cannot exclude its own category"
            key = ("category", exclusion["option"], exclusion["category"])
        assert key not in seen, f"exclusion {key} is declared twice; one declaration applies both ways"
        seen.add(key)
    kinds = {"options" if "options" in exclusion else "category" for exclusion in manifest["exclusions"]}
    assert kinds == {"options", "category"}


def test_prompt_builder_schema_rejects_a_malformed_exclusion():
    for bad in (
        {"options": ["subject-hair-shaved"]},
        {"options": ["subject-hair-shaved", "subject-hair-shaved"]},
        {"options": ["a", "b", "c"]},
        {"option": "subject-hair-shaved"},
        {"option": "subject-hair-shaved", "category": "subject-hair-colour", "options": ["a", "b"]},
    ):
        manifest = _load_prompt_builder_manifest()
        manifest["exclusions"] = [bad]
        assert _schema_errors(manifest, PROMPT_BUILDER_SCHEMA_PATH), bad


# SW-7480 (E6, E7, E13, E21, E22): the full catalog. These assert shape and content rules, never
# option counts.

# The E6 category list, step by step: every one must exist and offer options.
PROMPT_BUILDER_E6_CATEGORIES = {
    "subject": [
        "subject-age", "subject-build", "subject-skin", "subject-hair", "subject-facial-hair",
        "subject-eyes", "subject-lips", "subject-ethnicity",
    ],
    "pose": ["pose-body", "pose-expression", "pose-orientation", "pose-gaze", "pose-hands", "pose-legs"],
    "clothing": [
        "clothing-outfit", "clothing-footwear", "clothing-headwear", "clothing-eyewear", "clothing-jewelry",
        "clothing-bags", "clothing-gloves", "clothing-scarves", "clothing-belts", "clothing-watches",
    ],
    "environment": ["environment-setting", "environment-time", "environment-weather"],
    "camera-light": [
        "camera-shot-size", "camera-angle", "camera-body", "camera-film", "camera-look", "camera-lighting",
    ],
}
PROMPT_BUILDER_VARIANTS = {"man", "woman", "person"}
# E7's own example: facial hair is not offered for Woman. Every other variant category covers all three.
PROMPT_BUILDER_PARTIAL_VARIANT_CATEGORIES = {"subject-facial-hair": {"man", "person"}}
# The builder renders people, so the catalog is adults only and safe for work: no word that names or
# implies a minor, and no nudity, lingerie or fetish wording, in any title, phrase, tag or negative.
PROMPT_BUILDER_BANNED_WORDS = re.compile(
    r"\b(child|children|childlike|kid|kids|teen|teens|teenage|teenager|preteen|minor|minors|underage|"
    r"adolescent|juvenile|youngster|toddler|infant|baby|babies|boy|boys|girl|girls|schoolgirl|schoolboy|"
    r"school uniform|loli|lolita|shota|nude|nudity|naked|topless|nsfw|lingerie|underwear|erotic|sexy|"
    r"seductive|sensual|cleavage|fetish|bondage|see-through|bikini|thong)\b",
    re.IGNORECASE,
)
# Everyday compounds that share a word with the list above but name no person: matched first and
# removed, so "kid gloves" or "thong sandals" pass while "a kid" or "a thong" still fail.
PROMPT_BUILDER_ALLOWED_COMPOUNDS = re.compile(
    r"\b(kid gloves|kid leather|kidskin|baby blue|baby pink|baby's breath|baby grand|minor key|minor chord|"
    r"minor scale|thong sandals?)\b",
    re.IGNORECASE,
)


def _prompt_builder_breaks_content_rule(text: str) -> bool:
    return bool(PROMPT_BUILDER_BANNED_WORDS.search(PROMPT_BUILDER_ALLOWED_COMPOUNDS.sub(" ", text)))


def _prompt_builder_authored_texts(manifest: dict):
    """(where, text) for every title, phrase, tag and negative the manifest authors."""
    for step in manifest["steps"]:
        for category in step["categories"]:
            if "title" in category:
                yield category["id"], category["title"]
            for option in category.get("options", []):
                yield option["id"], option["title"]
                if "group" in option:
                    yield f"{option['id']} group", option["group"]
                forms = option["variants"].items() if "variants" in option else [("", option)]
                for variant, form in forms:
                    for key in ("phrase", "tag", "negative"):
                        if key in form:
                            yield f"{option['id']} {variant} {key}".replace("  ", " "), form[key]


def test_prompt_builder_catalog_covers_every_e6_category():
    manifest = _load_prompt_builder_manifest()
    for step in manifest["steps"]:
        category_ids = [category["id"] for category in step["categories"]]
        for category_id in PROMPT_BUILDER_E6_CATEGORIES.get(step["id"], []):
            assert category_id in category_ids, f"step {step['id']} lacks E6 category {category_id}"
        for category in step["categories"]:
            assert category.get("options") or category.get("ref"), f"category {category['id']} offers nothing"
    # Style references every styles.json group by its existing id; Camera and light every appearance axis.
    styles = _cached_json(PROMPT_BUILDER_STYLES_PATH)
    style_step = next(step for step in manifest["steps"] if step["id"] == "style")
    assert [category["ref"]["group"] for category in style_step["categories"]] == [group["id"] for group in styles["groups"]]
    appearance = _cached_json(PROMPT_BUILDER_APPEARANCE_PATH)
    camera_step = next(step for step in manifest["steps"] if step["id"] == "camera-light")
    referenced_axes = {category["ref"]["axis"] for category in camera_step["categories"] if "ref" in category}
    assert referenced_axes == {entry["axis"] for entry in appearance["entries"]}


def test_prompt_builder_variant_categories_cover_man_woman_and_person():
    manifest = _load_prompt_builder_manifest()
    for step in manifest["steps"]:
        for category in step["categories"]:
            if not category.get("subjectVariants"):
                continue
            covered = set().union(*(option["variants"].keys() for option in category["options"]))
            expected = PROMPT_BUILDER_PARTIAL_VARIANT_CATEGORIES.get(category["id"], PROMPT_BUILDER_VARIANTS)
            assert covered == expected, f"{category['id']} covers {sorted(covered)}, expected {sorted(expected)}"
    # Each variant step offers every variant something to pick.
    for step in manifest["steps"]:
        if step["id"] not in PROMPT_BUILDER_VARIANT_STEPS:
            continue
        for variant in PROMPT_BUILDER_VARIANTS:
            assert any(
                not category.get("subjectVariants")
                or any(variant in option["variants"] for option in category["options"])
                for category in step["categories"]
            ), f"step {step['id']} offers nothing for {variant}"


def test_prompt_builder_catalog_is_adults_only_and_safe_for_work():
    manifest = _load_prompt_builder_manifest()
    assert "adult" in manifest["description"], "the manifest description states the adults-only rule"
    texts = list(_prompt_builder_authored_texts(manifest))
    assert texts
    offenders = [(where, text) for where, text in texts if _prompt_builder_breaks_content_rule(text)]
    assert not offenders, f"catalog text breaks the adults-only, safe-for-work rule: {offenders}"
    # The check is live: it catches minor and nudity terms...
    for text in ("a teenage boy", "Nude", "a kid in kid gloves", "a baby", "a minor", "a thong"):
        assert _prompt_builder_breaks_content_rule(text), text
    # ...and passes compounds that name no person.
    for text in (
        "a young adult in a boyfriend cardigan", "a cowboy shot", "soft kid gloves", "a baby blue scarf",
        "a sprig of baby's breath", "a song in a minor key", "leather thong sandals",
    ):
        assert not _prompt_builder_breaks_content_rule(text), text


def test_prompt_builder_ages_are_adult_life_stages():
    manifest = _load_prompt_builder_manifest()
    age = _prompt_builder_category(manifest, "subject-age")
    for option in age["options"]:
        for variant, form in option["variants"].items():
            # Life stages in words, not formulaic numeric ages such as "a 25-year-old".
            assert not re.search(r"\d", form["phrase"]), f"{option['id']} {variant} states a numeric age"
            # The phrase opens with its subject noun ("a man ...", "a woman ...", "a person ..."): the
            # output step adds the variant noun itself only when no Age pick names the subject.
            assert form["phrase"].startswith(f"a {variant} "), f"{option['id']} {variant} must open with 'a {variant} '"


def test_prompt_builder_roll_max_is_only_on_multiple_select_categories():
    manifest = _load_prompt_builder_manifest()
    declared = [
        category
        for step in manifest["steps"]
        for category in step["categories"]
        if "rollMax" in category
    ]
    assert declared, "the catalog declares at least one Roulette maximum"
    for category in declared:
        assert category["selection"] == "multiple", f"{category['id']} sets rollMax on a single-select category"
    # The schema rejects rollMax on a single-select category, below 1, or not an integer.
    for value, selection in ((2, "single"), (0, "multiple"), (1.5, "multiple")):
        manifest = _load_prompt_builder_manifest()
        category = _prompt_builder_category(manifest, "clothing-jewelry")
        category["selection"] = selection
        category["rollMax"] = value
        assert _schema_errors(manifest, PROMPT_BUILDER_SCHEMA_PATH), (value, selection)


def test_prompt_builder_style_step_rolls_as_one_and_roll_as_is_an_enum():
    manifest = _load_prompt_builder_manifest()
    roll_as = {step["id"]: step.get("rollAs", "each") for step in manifest["steps"]}
    # One style per roll: the eight style groups are alternatives, never stacked.
    assert roll_as["style"] == "one"
    assert set(roll_as.values()) <= {"each", "one"}
    for value in ("each", "one"):
        manifest = _load_prompt_builder_manifest()
        manifest["steps"][4]["rollAs"] = value
        assert not _schema_errors(manifest, PROMPT_BUILDER_SCHEMA_PATH), value
    for value in ("two", "", 1, None):
        manifest = _load_prompt_builder_manifest()
        manifest["steps"][4]["rollAs"] = value
        errors = _schema_errors(manifest, PROMPT_BUILDER_SCHEMA_PATH)
        assert any(list(error.absolute_path) == ["steps", 4, "rollAs"] for error in errors), value


def _prompt_builder_exclusion_keys(manifest: dict) -> set:
    """Every declared exclusion as a frozenset of its two ids (option ids, or option id and category id)."""
    return {
        frozenset(exclusion["options"]) if "options" in exclusion else frozenset((exclusion["option"], exclusion["category"]))
        for exclusion in manifest["exclusions"]
    }


PROMPT_BUILDER_OUTFIT_GROUPS = ["Casual", "Formal", "Traditional", "Uniform", "Partywear", "Sleepwear", "Swimwear"]


def test_prompt_builder_outfits_and_settings_carry_display_groups():
    manifest = _load_prompt_builder_manifest()
    outfits = _prompt_builder_category(manifest, "clothing-outfit")["options"]
    assert all(option.get("group") in PROMPT_BUILDER_OUTFIT_GROUPS for option in outfits)
    # Every outfit type is offered, and each type's options sit together so its subheading shows once.
    order = [option["group"] for option in outfits]
    runs = [group for index, group in enumerate(order) if index == 0 or order[index - 1] != group]
    assert runs == PROMPT_BUILDER_OUTFIT_GROUPS
    settings = _prompt_builder_category(manifest, "environment-setting")["options"]
    order = [option.get("group") for option in settings]
    assert [group for index, group in enumerate(order) if index == 0 or order[index - 1] != group] == ["Indoor", "Outdoor"]
    # The schema takes `group` on plain and variant options and rejects an empty one.
    for category_id in ("environment-setting", "clothing-outfit"):
        manifest = _load_prompt_builder_manifest()
        _prompt_builder_category(manifest, category_id)["options"][0]["group"] = " "
        assert _schema_errors(manifest, PROMPT_BUILDER_SCHEMA_PATH), category_id


def test_prompt_builder_indoor_settings_exclude_weather():
    manifest = _load_prompt_builder_manifest()
    keys = _prompt_builder_exclusion_keys(manifest)
    for option in _prompt_builder_category(manifest, "environment-setting")["options"]:
        excluded = frozenset((option["id"], "environment-weather")) in keys
        assert excluded == (option["group"] == "Indoor"), option["id"]


# styles.json styles that draw childlike or toy-like figures: super-deformed or toy proportions,
# children's-book and picture-book traditions, kids' cartoons, and franchises whose leads are children.
# The one list of them; every one excludes every swimwear and sleepwear outfit.
PROMPT_BUILDER_CHILDLIKE_STYLES = [
    "chibi-anime", "sailor-moon-style",
    "nickelodeon-animation-style", "adventure-time-style", "steven-universe-style",
    "playful-hand-drawn-illustration", "beatrix-potter-style", "children-s-book-drawing",
    "vintage-children-s-book-drawing", "gris-grimly-style", "crayola-colored-book-style",
    "whimsical-illustration", "very-simplistic-doodle", "kay-nielsen-style", "stranger-things-inspired-art",
    "funko-pop-style", "lego-minifigure", "minecraft-style", "pixar-animation", "zelda-wind-waker-style",
]


def test_prompt_builder_childlike_styles_exclude_swimwear_and_sleepwear():
    manifest = _load_prompt_builder_manifest()
    styles = _cached_json(PROMPT_BUILDER_STYLES_PATH)
    style_ids = {style["id"] for group in styles["groups"] for style in group["styles"]}
    assert set(PROMPT_BUILDER_CHILDLIKE_STYLES) <= style_ids, set(PROMPT_BUILDER_CHILDLIKE_STYLES) - style_ids
    covered = [
        option["id"]
        for option in _prompt_builder_category(manifest, "clothing-outfit")["options"]
        if option["group"] in ("Swimwear", "Sleepwear")
    ]
    assert covered
    keys = _prompt_builder_exclusion_keys(manifest)
    missing = [
        (style_id, outfit_id)
        for style_id in PROMPT_BUILDER_CHILDLIKE_STYLES
        for outfit_id in covered
        if frozenset((style_id, outfit_id)) not in keys
    ]
    assert not missing, f"childlike styles must exclude swimwear and sleepwear: {missing}"


ARM_WORDS = re.compile(r"\b(arms?|hands?|elbows?|wrists?)\b", re.IGNORECASE)
LEG_WORDS = re.compile(r"\b(legs?|knees?|feet|foot|stride|cross-legged|crouched|kneeling)\b", re.IGNORECASE)


def test_prompt_builder_body_poses_that_set_arms_or_legs_exclude_hands_or_legs():
    manifest = _load_prompt_builder_manifest()
    keys = _prompt_builder_exclusion_keys(manifest)
    for option in _prompt_builder_category(manifest, "pose-body")["options"]:
        phrases = " ".join(form["phrase"] for form in option["variants"].values())
        if ARM_WORDS.search(phrases):
            assert frozenset((option["id"], "pose-hands")) in keys, f"{option['id']} sets the arms"
        if LEG_WORDS.search(phrases):
            assert frozenset((option["id"], "pose-legs")) in keys, f"{option['id']} sets the legs"


def test_prompt_builder_camera_and_light_exclusions_are_narrow():
    manifest = _load_prompt_builder_manifest()
    keys = _prompt_builder_exclusion_keys(manifest)
    # Monochrome media exclude colour-cast looks one by one, never the whole look axis.
    for medium in ("film-kodak-tri-x-400", "camera-glass-plate"):
        assert frozenset((medium, "camera-look")) not in keys
        assert frozenset((medium, "look-teal-and-orange")) in keys
        assert frozenset((medium, "look-sepia")) not in keys
    # Lighting that fixes a time of day never excludes its own time.
    times = [option["id"] for option in _prompt_builder_category(manifest, "environment-time")["options"]]
    for key in keys:
        lighting = next((item for item in key if item.startswith("lighting-")), None)
        time = next((item for item in key if item in times), None)
        if lighting and time:
            assert time.removeprefix("environment-time-") not in lighting, (lighting, time)
    assert frozenset(("lighting-golden-hour", "environment-time-midday")) in keys
    assert frozenset(("lighting-golden-hour", "environment-time-golden-hour")) not in keys


def test_prompt_builder_hijab_is_offered_for_woman_and_person_and_covers_the_hair():
    manifest = _load_prompt_builder_manifest()
    headwear = _prompt_builder_category(manifest, "clothing-headwear")
    hijab = next(option for option in headwear["options"] if option["id"] == "clothing-headwear-hijab")
    assert set(hijab["variants"]) == {"woman", "person"}
    keys = _prompt_builder_exclusion_keys(manifest)
    for covering in ("clothing-headwear-hijab", "clothing-headwear-turban"):
        for category in ("subject-hair", "subject-hair-colour"):
            assert frozenset((covering, category)) in keys, (covering, category)


# --- Recipe-preset catalog (builtin.recipe-presets.jsonc) -------------------


def test_builtin_recipe_presets_manifest_satisfies_authoring_schema():
    """sc-13606: the recipe-preset catalog now gets full jsonschema validation in
    the pytest lane (previously only the shallow check-scaffold root-key check).
    The shipped catalog is currently empty, so the discriminating guards below run
    against synthetic presets — the schema, not the catalog, carries the rules."""
    errors = _schema_errors(_load_jsonc(RECIPE_PRESETS_MANIFEST_PATH), RECIPE_PRESET_SCHEMA_PATH)
    assert not errors, (
        "builtin.recipe-presets.jsonc violates recipe-preset.schema.json:\n" + _format_errors(errors)
    )


def test_recipe_preset_schema_requires_id_and_name():
    """Every preset requires id + name. Dropping `name` from an otherwise-valid
    general preset must be rejected by the entry's required list."""
    preset = {"id": "sample_preset", "name": "Sample Preset", "kind": "general"}
    del preset["name"]
    errors = _schema_errors({"schemaVersion": 1, "presets": [preset]}, RECIPE_PRESET_SCHEMA_PATH)
    assert any(
        error.validator == "required"
        and "name" in error.validator_value
        and list(error.absolute_path) == ["presets", 0]
        for error in errors
    )


def test_recipe_preset_schema_requires_model_and_workflow_for_model_presets():
    """A preset with no `kind` is a MODEL preset; the schema's allOf conditional
    then requires model + workflow. A bare {id,name} model preset must fail — this
    only holds while that conditional exists (discriminates a revert)."""
    preset = {"id": "sample_model_preset", "name": "Sample"}
    errors = _schema_errors({"schemaVersion": 1, "presets": [preset]}, RECIPE_PRESET_SCHEMA_PATH)
    assert any(
        error.validator == "required" and set(error.validator_value) == {"model", "workflow"}
        for error in errors
    ), "a model (non-general) preset must require model + workflow via the allOf conditional"


def test_recipe_preset_schema_rejects_a_bad_id_pattern():
    """The preset `id` is pattern-constrained (lowercase slug); an id with spaces /
    capitals / punctuation is rejected by the `pattern` keyword."""
    preset = {"id": "Bad Id!", "name": "Sample", "kind": "general"}
    errors = _schema_errors({"schemaVersion": 1, "presets": [preset]}, RECIPE_PRESET_SCHEMA_PATH)
    assert any(
        error.validator == "pattern" and list(error.absolute_path) == ["presets", 0, "id"]
        for error in errors
    )


# --------------------------------------------------------------------------------------
# sc-15299 — the `image` capability sub-block (Guidance / Negative prompt axes).
#
# The image-lane sibling of the `video` block sc-8445 shipped for Krea Realtime. Image Studio
# reads `image.supportsGuidance` / `image.supportsNegativePrompt` with ABSENT-MEANS-TRUE polarity
# (the opposite of `audio`), so these audits pin BOTH directions: the declarations that must be
# present, and the entries that must stay silent so the change is behaviour-neutral for them.
#
# Ground truth is the engine descriptor each model resolves to through
# `crates/sceneworks-worker/src/engines.rs` MODEL_TABLE, which is exactly what the worker's
# `resolve_guidance` / `resolve_negative_prompt` / `resolve_true_cfg` gate on.
# --------------------------------------------------------------------------------------

# Both axes absent: the engine descriptor is supports_guidance=false AND
# supports_negative_prompt=false, so `resolve_guidance`, `resolve_true_cfg` and
# `resolve_negative_prompt` ALL return None. Every one is a guidance-distilled student.
IMAGE_MODELS_WITHOUT_EITHER_AXIS = frozenset(
    {
        "flux_schnell",
        "ideogram_4_turbo",
        "ideogram_4_6_dev",
        "flux3_klein",  # flow map: no CFG at all (sc-26234)
        # SW-7100: PDD-distilled six-step sampler; `gen_core::h3_image` refuses guidance != 1.0
        # and any negative prompt.
        "minimax_h3_image",
    }
)

# Guidance is real (embedded/distilled scale, or a bespoke lane that forwards one) but there is no
# unconditional branch for a negative prompt to steer, so `resolve_negative_prompt` returns None.
IMAGE_MODELS_WITHOUT_NEGATIVE_ONLY = frozenset(
    {
        "flux_dev",
        "ideogram_4",
        "flux2_dev",
        "sensenova_u1_8b_infographic_v3",
        "sensenova_u1_8b_infographic_v3_fast",
        "sana_sprint_1600m",
        "pulid_flux_dev",  # image_jobs/pulid.rs hard-sets negative_prompt: None
        # sc-24213: CFG runs against the checkpoint's stored unconditional embedding; the engine
        # refuses a negative prompt by name.
        "supra2_img",
    }
)


IMAGE_MODELS_WITH_EXPERIMENTAL_CFG = frozenset({
    "z_image_turbo",
    "z_image_edit",
    "krea_2_turbo",
    "sd3_5_large_turbo",
    "anima_turbo",
})


def _image_models_by_id() -> dict:
    return {
        model["id"]: model
        for model in _load_builtin_models_manifest()["models"]
        if model.get("type") == "image"
    }


def test_cfg_free_image_models_declare_both_axes_absent():
    """sc-15299: a guidance-distilled image engine declares BOTH axes false so Image Studio
    hides Guidance and Negative prompt instead of offering knobs the worker discards."""
    models = _image_models_by_id()
    missing = sorted(IMAGE_MODELS_WITHOUT_EITHER_AXIS - set(models))
    assert not missing, f"CFG-free ids no longer in the catalog: {missing}"
    for model_id in sorted(IMAGE_MODELS_WITHOUT_EITHER_AXIS):
        block = models[model_id].get("image")
        assert block is not None, f"{model_id} is CFG-free but declares no `image` block"
        assert block.get("supportsGuidance") is False, (
            f"{model_id} is CFG-free — its engine descriptor advertises supports_guidance=false "
            "and it is not a true-CFG family, so no guidance scale reaches the engine"
        )
        assert block.get("supportsNegativePrompt") is False, (
            f"{model_id} is CFG-free — resolve_negative_prompt returns None for it"
        )


def test_negative_only_image_models_keep_their_guidance_axis():
    """sc-15299: the two keys are INDEPENDENT. An embedded-guidance engine (FLUX dev, Ideogram 4,
    SenseNova, SANA-Sprint, …) takes a real guidance scale and no negative prompt, so it must
    declare ONLY `supportsNegativePrompt: false` — declaring guidance false too would hide a live
    control."""
    models = _image_models_by_id()
    missing = sorted(IMAGE_MODELS_WITHOUT_NEGATIVE_ONLY - set(models))
    assert not missing, f"negative-free ids no longer in the catalog: {missing}"
    for model_id in sorted(IMAGE_MODELS_WITHOUT_NEGATIVE_ONLY):
        block = models[model_id].get("image")
        assert block is not None, f"{model_id} takes no negative prompt but declares no `image` block"
        assert block.get("supportsNegativePrompt") is False, f"{model_id} must declare the negative axis absent"
        assert "supportsGuidance" not in block, (
            f"{model_id} DOES take a guidance scale — declaring supportsGuidance would hide a live control"
        )


def test_guidance_taking_image_models_keep_both_axes():
    """Absent axis flags mean supported. Positive capability declarations and independent
    Shift metadata must not hide either axis, including experimental Turbo CFG."""
    models = _image_models_by_id()
    # Only the two AXIS keys hide a control; `negativePromptRequiresGuidance` (sc-25679) keeps both
    # axes live and is policed by its own guard below.
    axis_keys = {"supportsGuidance", "supportsNegativePrompt"}
    declared = {
        model_id
        for model_id, model in models.items()
        if axis_keys & set(model.get("image") or {})
    }
    expected = IMAGE_MODELS_WITHOUT_EITHER_AXIS | IMAGE_MODELS_WITHOUT_NEGATIVE_ONLY | IMAGE_MODELS_WITH_EXPERIMENTAL_CFG
    assert declared == expected, (
        "unexpected `image` declarations — every other image entry must stay silent so it keeps "
        f"both controls: unexpected={sorted(declared - expected)}, missing={sorted(expected - declared)}"
    )
    for model_id in ("sana_1600m", "krea_2_raw", "sdxl"):
        block = models[model_id].get("image") or {}
        assert block.get("supportsGuidance") is not False, model_id
        assert block.get("supportsNegativePrompt") is not False, model_id
    for model_id in IMAGE_MODELS_WITH_EXPERIMENTAL_CFG:
        block = models[model_id]["image"]
        assert block.get("supportsGuidance") is not False, model_id
        assert block.get("supportsNegativePrompt") is True, model_id
        assert block.get("negativePromptRequiresGuidance") is True, model_id


def test_iris_all_native_tiers_share_the_dense_snapshot_and_encoder():
    """Iris loads bf16/q8/q4 from one upstream install on every native platform."""
    model = _image_models_by_id()["iris_3b"]
    assert model.get("macOnly") is False
    assert model["mlx"]["quantize"] == 0
    primaries = [row for row in model["downloads"] if not row.get("coRequisite")]
    assert sorted(row["variant"] for row in primaries) == ["bf16", "q4", "q8"]
    assert [row["variant"] for row in primaries if row.get("default")] == ["bf16"]
    for row in primaries:
        assert not row.get("platforms"), row
        assert row["repo"] == "speridlabs/iris-3b"
        assert row["revision"] == "7445443349bc9abe3c96f01ff793e2098ca012b3"
        assert row["files"] == ["config.yaml", "model.safetensors"]
        assert row["estimatedSizeBytes"] == primaries[0]["estimatedSizeBytes"]
    components = [row for row in model["downloads"] if row.get("coRequisite")]
    assert len(components) == 1
    encoder = components[0]
    assert encoder["componentId"] == "text_encoder"
    assert encoder["repo"] == "Qwen/Qwen3-VL-4B-Instruct"
    assert encoder["revision"] == "ebb281ec70b05090aa6165b016eac8ec08e71b17"
    assert not encoder.get("platforms")
    assert "model-*.safetensors" in encoder["files"]


def test_negative_prompt_requires_guidance_keeps_both_axes_live():
    """sc-25679: `image.negativePromptRequiresGuidance` says the negative prompt IS the CFG
    unconditional (the engine refuses one at guidance 1.0). It only makes sense on an engine that
    has BOTH axes, so a declaring entry must not also declare either axis absent; Iris-3B declares
    it because `mlx-gen-iris` refuses a negative prompt with CFG off."""
    models = _image_models_by_id()
    declaring = {
        model_id
        for model_id, model in models.items()
        if (model.get("image") or {}).get("negativePromptRequiresGuidance") is True
    }
    assert "iris_3b" in declaring
    for model_id in sorted(declaring):
        block = models[model_id]["image"]
        assert block.get("supportsGuidance") is not False, model_id
        assert block.get("supportsNegativePrompt") is not False, model_id


def test_cfg_free_image_models_carry_no_default_negative_prompt():
    """sc-15299: a model with no negative axis must not seed one — the box is hidden and the value
    is never sent, so `ui.defaultNegativePrompt` would plant a ghost. Mirrors the krea_2_turbo rule
    already pinned in crates/sceneworks-core/src/builtin_manifests.rs."""
    models = _image_models_by_id()
    for model_id in sorted(IMAGE_MODELS_WITHOUT_EITHER_AXIS | IMAGE_MODELS_WITHOUT_NEGATIVE_ONLY):
        assert not models[model_id].get("ui", {}).get("defaultNegativePrompt"), (
            f"{model_id} declares no negative-prompt axis, so it must not declare a default negative"
        )


def test_schema_rejects_an_unknown_key_inside_the_image_block():
    """The `image` object is additionalProperties:false like its `video` sibling."""
    manifest = _load_builtin_models_manifest()
    target = next(model for model in manifest["models"] if model["id"] == "z_image_turbo")
    target["image"]["supportsGuidnce"] = False
    schema = _load_schema(SCHEMA_PATH)
    errors = list(jsonschema.Draft202012Validator(schema).iter_errors(manifest))
    assert any("supportsGuidnce" in error.message for error in errors)


# --------------------------------------------------------------------------------------
# sc-15299 audio half — `audio.supportsGuidance` / `audio.supportsNegativePrompt` were READ by
# AudioStudio.jsx but never PRODUCIBLE: the `audio` object is additionalProperties:false and the
# schema listed neither key, so the Music tab's Guidance/Negative controls were hidden by accident
# rather than by declaration. The schema now lists them and ACE-Step declares them.
# --------------------------------------------------------------------------------------


def test_audio_block_can_declare_the_guidance_axes():
    """Mutation guard: drop either property from the schema and the shipped manifest stops
    validating — which is exactly the state this story fixed."""
    schema = _load_schema(SCHEMA_PATH)
    audio_properties = schema["properties"]["models"]["items"]["properties"]["audio"]["properties"]
    for key in ("supportsGuidance", "supportsNegativePrompt"):
        assert audio_properties[key]["type"] == "boolean", f"audio.{key} must be declarable"


def test_acestep_declares_its_distilled_guidance_axes_explicitly():
    """ACE-Step v1.5 Turbo is guidance-distilled (candle-audio-acestep's descriptor is
    supports_guidance=false / supports_negative_prompt=false, and its generate path never reads
    either). AUDIO polarity is absent-means-FALSE, so this is UI-neutral — it makes the hiding
    intentional and lets a future non-distilled music model turn the controls on."""
    models = {model["id"]: model for model in _load_builtin_models_manifest()["models"]}
    audio_block = models["acestep_v15_turbo"]["audio"]
    assert audio_block["supportsGuidance"] is False
    assert audio_block["supportsNegativePrompt"] is False


# --------------------------------------------------------------------------------------
# sc-17227 — MiniMax-H3 downstream-user licensing. The MiniMax H3 Community License grants a
# NON-TRANSFERABLE licence (§II) and defines "Licensee" as whoever uses the Works (§I.9), so a
# SceneWorks user is a Licensee in their own right; §V.2 obliges us to notify each user that the
# §V / Exhibit A restrictions apply BEFORE providing access. `MiniMaxAI/MiniMax-H3` is a PUBLIC
# repo, so the pre-existing acknowledgment gate — which keyed off `gated`, i.e. off "needs a
# Hugging Face credential" — could not express that: declaring `gated` would demand a token that
# does not exist, and not declaring it left no gate at all.
# --------------------------------------------------------------------------------------

def _huggingface_repo_key(repo):
    """Canonicalize one repo string the way the API's `huggingface_repo_key` does: lower-cased,
    trailing slash and `.git` stripped. `None` for anything that is not a non-empty string."""
    if not isinstance(repo, str):
        return None
    repo = repo.strip().rstrip("/").strip()
    if repo.lower().endswith(".git"):
        repo = repo[: -len(".git")].rstrip("/").strip()
    return repo.lower() or None


def _declared_download_repos(model):
    """Every Hugging Face repo `model`'s `downloads` rows name in their `repo` field, canonicalized.

    Mirrors the MANIFEST-row read `license_acknowledgment_repo_index` performs — which is
    `download.get("repo")` and nothing else (apps/rust-api/src/models.rs). It is deliberately NOT
    `LICENSE_GATED_REPO_PAYLOAD_KEYS`: that constant is a JOB-PAYLOAD key list, applied by
    `ensure_job_payload_license_acknowledged` to the object a client POSTs, and a manifest download
    row has no `baseRepo`/`sourceRepo` for the index to read. Applying the payload list here
    described an operation the Rust index never performs.
    """
    repos = set()
    for download in model.get("downloads", []):
        key = _huggingface_repo_key(download.get("repo"))
        if key:
            repos.add(key)
    return repos


def _license_acknowledgment_repo_index(models):
    """`owner/name` -> the id of the entry that declares it, for every repo a
    `requiresLicenseAcknowledgment` entry names. Mirrors `license_acknowledgment_repo_index` in
    apps/rust-api/src/models.rs, which is the predicate the running gate uses."""
    index = {}
    for model in models:
        if model.get("requiresLicenseAcknowledgment") is not True:
            continue
        # A row that declares its own `license` is a component under different terms (SW-7203), so
        # the entry's acknowledgment does not govern its repo.
        governed = {**model, "downloads": [d for d in model.get("downloads", []) if not str(d.get("license") or "").strip()]}
        for repo in _declared_download_repos(governed):
            index.setdefault(repo, model["id"])
    return index


# SW-7203: a download row that declares its own `license` on a `requiresLicenseAcknowledgment` entry is
# EXEMPT from that entry's repo-keyed acknowledgment (the Apache-2.0 block drafts shipped with the gated
# MiniMax prompt expander). `license` used to be display-only, so a new display-only license on a gated
# row would otherwise silently drop that repo from the gate. Extend the allow-list only when the shipped
# manifest needs another permissive SPDX id.
PERMISSIVE_OWN_LICENSE_ALLOW_LIST = frozenset({"Apache-2.0", "MIT", "BSD-3-Clause"})


def _own_license_exempt_rows_of_gated_entries():
    """`(entry id, repo key, license)` for every download row carrying its own `license` on a gated entry."""
    rows = []
    for model_id, model in _license_acknowledgment_models().items():
        for download in model.get("downloads", []):
            license_id = str(download.get("license") or "").strip()
            key = _huggingface_repo_key(download.get("repo"))
            if license_id and key:
                rows.append((model_id, key, license_id))
    return rows


def test_gated_entry_rows_with_their_own_license_are_permissive_and_not_shared_with_gated_rows():
    models = _load_builtin_models_manifest()["models"]
    # The repos the gate really covers: unlicensed download rows of every gated entry (what the Rust index
    # reads) plus every conditional component, which keeps its own `license` and stays gated.
    gated = set(_license_acknowledgment_repo_index(models))
    for model in _license_acknowledgment_models().values():
        for component in model.get("conditionalComponents", []):
            key = _huggingface_repo_key(component.get("repo"))
            if key:
                gated.add(key)
    exempt = _own_license_exempt_rows_of_gated_entries()
    assert exempt, "no gated entry carries a row with its own license; the exemption (and this audit) is vacuous"
    for model_id, repo, license_id in exempt:
        assert license_id in PERMISSIVE_OWN_LICENSE_ALLOW_LIST, (
            f"{model_id}: row {repo} declares license {license_id!r}, which exempts it from the entry's "
            f"license acknowledgment but is not in {sorted(PERMISSIVE_OWN_LICENSE_ALLOW_LIST)}. A display-only "
            "license on a gated row silently drops the repo from the gate."
        )
        assert repo not in gated, (
            f"{model_id}: repo {repo} is exempted by its own license here but is also named by an un-licensed "
            "row or conditional component of a gated entry, so the exemption would not hold consistently"
        )


def _license_acknowledgment_models():
    """Every catalog entry that must carry the acknowledgment contract, DERIVED from the flag
    rather than listed.

    This replaced a hard-coded `MINIMAX_H3_IDS = ("minimax_h3", "minimax_h3_ref")`. A tuple of ids
    inside an audit whose job is to catch entries nobody remembered to list is self-defeating: a
    new entry simply is not in the tuple, every loop below skips it, and CI stays green. No entry
    ids are maintained here — add a flagged entry to the manifest and it is audited on the next run.

    What this set may be asserted on is the FAMILY-AGNOSTIC half of the contract, and only that.
    The MiniMax-specific copy assertions live under `_minimax_h3_license_models()` below: a review
    (sc-17227) caught them being made against every flagged entry, which would have turned three
    audits red for the first non-MiniMax entry to carry the flag, for reasons having nothing to do
    with it. Deriving the SET from the flag and then asserting one family's prose over it trades
    maintained ids for maintained copy; it does not remove the coupling.
    """
    models = _load_builtin_models_manifest()["models"]
    flagged = {
        model["id"]: model
        for model in models
        if model.get("requiresLicenseAcknowledgment") is True
    }
    # Without this the loops below iterate an empty dict and pass vacuously — the failure mode a
    # derived set has and a literal tuple does not.
    assert flagged, "no catalog entry declares requiresLicenseAcknowledgment"
    return flagged


# The one token that scopes the MiniMax-specific copy audits. It is a FAMILY, not a list of entry
# ids: a new MiniMax-H3 partition inherits the copy contract automatically, and an entry of any
# other family is out of scope by construction rather than by being forgotten.
MINIMAX_H3_FAMILY = "minimax-h3"


def _minimax_h3_license_models():
    """The flagged entries of the MiniMax-H3 family — the scope for assertions about MiniMax's own
    licence text, attribution string and licence URL."""
    minimax = {
        model_id: entry
        for model_id, entry in _license_acknowledgment_models().items()
        if entry.get("family") == MINIMAX_H3_FAMILY
    }
    assert minimax, f"no flagged entry is in the {MINIMAX_H3_FAMILY} family"
    return minimax


def _builtin_lora_source_repos():
    """`lora id` -> the canonicalized Hugging Face repo its download resolves to.

    Mirrors what `create_lora_download_job` reads (apps/rust-api/src/loras.rs): `source.repo`, or a
    top-level `repo` when the entry is written flat.
    """
    repos = {}
    for lora in _load_jsonc(LORA_MANIFEST_PATH)["loras"]:
        source = lora.get("source") or {}
        key = _huggingface_repo_key(source.get("repo") or lora.get("repo"))
        if key:
            repos[lora["id"]] = key
    return repos


def test_every_entry_naming_a_license_gated_repo_carries_the_flag_itself():
    """An entry that names a restricted repo in its `downloads` but does not itself declare
    `requiresLicenseAcknowledgment` is a second door onto the same weights.

    `POST /api/v1/models/:id/download` gated on the entry the PATH id names, so such an entry
    downloaded those weights ungated while `POST /api/v1/jobs` naming the same repo answered 403.
    The route now also consults the repo index (sc-17227), so this is no longer the only thing
    standing between that shape and the weights — but the manifest is where the shape is authored,
    and a shared restricted repo across two entries is one authoring decision away: the manifest
    already uses co-requisite rows naming a shared repo for several families.
    """
    models = _load_builtin_models_manifest()["models"]
    index = _license_acknowledgment_repo_index(models)
    assert index, "no repo is licence-gated; this guard would pass vacuously"

    offenders = {}
    for model in models:
        if model.get("requiresLicenseAcknowledgment") is True:
            continue
        shared = sorted(_declared_download_repos(model) & index.keys())
        if shared:
            offenders[model["id"]] = [(repo, index[repo]) for repo in shared]

    assert not offenders, (
        "these entries name a licence-gated repo without declaring "
        f"requiresLicenseAcknowledgment themselves: {offenders}"
    )


def _lora_license_remedy_offenders(lora_repos, models):
    """LoRA ids whose download is licence-gated but whose gate has no way to be CLEARED.

    A catalog LoRA naming a licence-gated repo is refused by `create_lora_download_job` until the
    caller asserts the acknowledgment. The only surface that can make that assertion is the MODEL
    card of the entry the repo index maps the repo to — a LoRA row carries no licence copy and no
    checkbox — so the remedy exists only if that entry can actually render the acceptance, i.e. it
    is in this catalog and carries the licence text and link the card shows. Where it cannot, the
    LoRA is un-downloadable through every shipped surface, which is the regression this guard
    exists to catch.
    """
    index = _license_acknowledgment_repo_index(models)
    by_id = {model["id"]: model for model in models}
    offenders = {}
    for lora_id, repo in sorted(lora_repos.items()):
        model_id = index.get(repo)
        if model_id is None:
            continue
        entry = by_id.get(model_id)
        missing = [
            field
            for field in ("licenseUrl", "licenseNotice")
            if not isinstance((entry or {}).get(field), str) or not (entry or {})[field].strip()
        ]
        if entry is None or missing:
            offenders[lora_id] = (repo, model_id, missing or ["<entry absent>"])
    return offenders


def test_every_builtin_lora_naming_a_license_gated_repo_has_a_reachable_remedy():
    """The LoRA half of the gate, which nothing scanned before (sc-17227 review MAJOR 1).

    `POST /api/v1/loras/:id/download` is repo-keyed like every other door, so a catalog LoRA whose
    `source.repo` is a repo a `requiresLicenseAcknowledgment` model declares is refused 403 without
    the assertion. `builtin.loras.jsonc` was outside every audit here — the model-side guard above
    iterates `_load_builtin_models_manifest()["models"]` only — so nothing checked that such a LoRA
    is still downloadable by a user who accepts the licence.
    """
    models = _load_builtin_models_manifest()["models"]
    index = _license_acknowledgment_repo_index(models)
    assert index, "no repo is licence-gated; this guard would pass vacuously"

    offenders = _lora_license_remedy_offenders(_builtin_lora_source_repos(), models)
    assert not offenders, (
        "these built-in LoRAs fetch a licence-gated repo with no model card able to take the "
        f"acknowledgment that clears the refusal: {offenders}"
    )

    # POSITIVE CONTROL, in the same test: the shipped LoRA catalog names no gated repo today, so
    # the assertion above passes vacuously on its own. Drive the same predicate over a SYNTHETIC
    # catalog to prove it intersects `source.repo` against the index at all, and that it reports the
    # unclearable case rather than only the clearable one.
    gated_repo, gating_model_id = sorted(index.items())[0]
    synthetic = {"synthetic_gated_lora": gated_repo, "synthetic_plain_lora": "owner/not-gated"}
    assert not _lora_license_remedy_offenders(synthetic, models), (
        "a LoRA naming a gated repo whose model carries the licence copy has a remedy and must "
        "not be reported"
    )

    stripped = [
        {key: value for key, value in model.items() if key != "licenseNotice"}
        if model["id"] == gating_model_id
        else model
        for model in models
    ]
    assert _lora_license_remedy_offenders(synthetic, stripped) == {
        "synthetic_gated_lora": (gated_repo, gating_model_id, ["licenseNotice"])
    }, "the guard must catch a gated LoRA whose gating model cannot render the acceptance"


def test_every_license_acknowledgment_entry_declares_license_and_credential_requirements():
    """The Models screen reads license acknowledgment and publisher access independently."""
    for model_id, entry in _license_acknowledgment_models().items():
        assert entry["requiresLicenseAcknowledgment"] is True, model_id
        if entry.get("gated") is True:
            assert entry.get("credentialHost") == "huggingface.co", model_id
        else:
            assert "credentialHost" not in entry, model_id
        for field in ("licenseUrl", "licenseNotice"):
            value = entry.get(field)
            assert isinstance(value, str) and value.strip(), f"{model_id}: empty {field}"


def test_minimax_h3_requires_license_acknowledgment_without_a_credential():
    """MiniMax-H3 has family-specific terms and its weights require no publisher credential."""
    for model_id, entry in _minimax_h3_license_models().items():
        assert entry["licenseUrl"] == "https://huggingface.co/MiniMaxAI/MiniMax-H3", model_id
        assert entry.get("gated") is not True, model_id


def test_minimax_h3_license_notice_names_the_restrictions_it_notifies_of():
    """§V.2 requires notifying the user that the use restrictions apply — a bare "accept the
    license" checkbox does not. The notice must name the FOUR terms that decide whether the user
    may use the model at all, so assert on the SUBSTANCE, not on the field being non-empty.

    Scoped to the MiniMax-H3 family: every string below is MiniMax's own copy, and asserting it
    over the derived flag set made the flag mean "carries MiniMax's licence text" rather than
    "requires an acknowledgment" (sc-17227 review MAJOR 3)."""
    for model_id, entry in _minimax_h3_license_models().items():
        notice = entry["licenseNotice"]
        # §II / §I.9 — the licence binds the user, not only SceneWorks.
        assert "NON-TRANSFERABLE" in notice, model_id
        # §I.5 / §V.4 — the agreement's DEFAULT Applicable Territory, every excluded region named.
        # A partial list would mislead. Named as the agreement's own default scope, and nothing
        # here says how the written authorization below relates to it: which provision that
        # confirmation is given under is not something this repository has established
        # (sc-17227 records it as unresolved), so neither the copy nor this audit asserts it.
        for territory in (
            "European Union",
            "United Kingdom",
            "Republic of Korea",
            "United States of America",
        ):
            assert territory in notice, f"{model_id}: {territory} missing from licenseNotice"
        # The written authorization MiniMax gave SceneWorks, recorded verbatim on sc-17227. Pinned
        # as a FACT the notice must state — the copy it replaced pointed the reader at MiniMax to
        # ask about obtaining a licence, which stopped being the useful thing to say once the reply
        # arrived.
        assert "authorizes SceneWorks to use MiniMax H3 and MiniMax H3 Works" in notice, model_id
        assert "welcome to contact MiniMax about obtaining a licence" not in notice, model_id
        # Deliberately NOT pinned: any phrasing about which clause that authorization lands under,
        # in either direction (sc-17227 review MAJOR 4). A negative pin on the superseded
        # "the licence does not authorize use of the model" made restoring that reading a test
        # failure, which is a test asserting a clause attribution this repository has not
        # established. sc-17227's own analysis records the §II question as open; whether the reply
        # is a §II territorial extension is Michael's to determine, not this audit's to lock in.
        # The contact address survives the rewrite: it is the agreement's own, and a reader's
        # question about their OWN use still goes there.
        assert "api@minimax.io" in notice, model_id
        # §V.1 + Exhibit A item 12 — the disclosure obligation SceneWorks does NOT discharge for
        # the user (nothing in the app marks output as machine-generated), so it must be stated.
        assert "machine-generated" in notice, model_id
        # §IV.1 — the ceiling above which a separate authorization is required. The licence's own
        # measure is REVENUE ("generate more than 20 million US dollars ... in yearly revenue"),
        # not earnings; "earn" would read as profit and understate who is covered.
        assert "20 million US dollars in yearly revenue" in notice, model_id
        # §V.3 — the restriction SceneWorks' own feature set is most likely to reach: the product
        # ships a LoRA trainer, dataset captioning and a training studio. Named because the notice
        # claims to list the terms that decide whether the user may use the model at all, and a
        # reader who did not see it would reasonably conclude training on H3 output is
        # unrestricted. This assertion is what stops the set silently shrinking back to three.
        #
        # Bound to the ITEM HEADING, not to a bare "§V.3" (sc-17227 review LOW): the notice's
        # closing sentence "…is what §V.3 forbids" satisfied the loose form, so deleting the whole
        # fourth item still passed. The heading appears once, in the item itself.
        assert "(4) NO IMPROVING OTHER AI MODELS (§V.3)" in notice, model_id
        assert "improve any other artificial intelligence model" in notice, model_id
        assert "Four of its terms" in notice, model_id


def test_minimax_h3_shipped_notice_names_the_same_restrictions():
    """The §III.4 NOTICE that ships in the app (About → Licenses) is the copy a user has when
    they have only the built application and no repository checkout, so it must name the same set
    the manifest gate names — including §V.3. Pinned here for the same reason: so the bullet list
    cannot quietly lose a term."""
    notice = (ROOT / "apps" / "desktop" / "licenses" / "minimax-h3" / "NOTICE.txt").read_text(
        encoding="utf-8"
    )
    assert "Four of its terms bind every user directly" in notice
    for fragment in (
        "Applicable Territory (Sections I and V.4)",
        "Acceptable Use Policy (Section V.1 and Exhibit A)",
        "Additional Commercial Terms (Section IV.1)",
        "No improving other AI models (Section V.3)",
        "improve any other\n    artificial intelligence model",
        "20 million US dollars in\n    yearly revenue",
    ):
        assert fragment in notice, fragment
    # SW-5633: the positive claim names the exact verified public revision.
    evidence = json.loads((ROOT / "config/minimax-h3-rehost-notice-evidence.json").read_text())
    assert "The re-hosted repository serves that notice" in notice
    assert f"https://huggingface.co/{evidence['repo']}/blob/{evidence['published']}/NOTICE" in notice


def test_minimax_h3_declares_the_section_iv_2_ui_attribution():
    """§IV.2: "You shall prominently display 'MiniMax H3' on the user interface". The exact string
    with a SPACE — the hyphenated `MiniMax-H3` product name does not contain it.

    Scoped to the MiniMax-H3 family: §IV.2 is MiniMax's clause, and this attribution string is not
    something a flagged entry of another family could satisfy (sc-17227 review MAJOR 3)."""
    for model_id, entry in _minimax_h3_license_models().items():
        attribution = entry["ui"]["attribution"]
        assert "MiniMax H3" in attribution, model_id
        assert attribution == "Powered by MiniMax H3", model_id


# ---------------------------------------------------------------------------------------------
# SW-7100 — MiniMax-H3-Image (feature SW-F363).
# ---------------------------------------------------------------------------------------------


def _models_by_id() -> dict:
    return {model["id"]: model for model in _load_builtin_models_manifest()["models"]}


def _text_encoder_rows(entry: dict) -> list:
    return [
        download
        for download in entry["downloads"]
        if download.get("coRequisite") is True and download.get("componentId") == "text_encoder"
    ]


def test_minimax_h3_image_text_encoder_rows_are_minimax_h3s():
    """E22: H3-Image reads H3's text encoder, so its text-encoder rows are H3's rows verbatim —
    same repos, revisions, files (the macOS bf16 shard-13 omission included) and platforms. A
    cache holding H3's tier therefore downloads no text-encoder byte for H3-Image.

    Six rows: q4/q8 from the MLX rehost (macOS) and from the Candle-native GGML rehost
    (Windows/Linux), plus the upstream bf16 encoder for each platform group."""
    models = _models_by_id()
    image_rows = _text_encoder_rows(models["minimax_h3_image"])
    h3_rows = _text_encoder_rows(models["minimax_h3"])
    assert len(image_rows) == 6
    assert image_rows == h3_rows
    shard_13 = "text_encoder/model-00013-of-00014.safetensors"
    macos_bf16 = [
        row for row in image_rows if row["variant"] == "bf16" and row["platforms"] == ["macos"]
    ]
    assert len(macos_bf16) == 1 and shard_13 not in macos_bf16[0]["files"]


def test_minimax_h3_image_downloads_only_the_diffusers_components():
    """E22: the tiers fetch `transformer_diffusers/` + the heads file; the root fetches
    `vae_diffusers/`, `tokenizer/` and `processor/`. Never the native `transformer/` / `vae/` copies
    or the H3-Image repository's own `text_encoder/`."""
    entry = _models_by_id()["minimax_h3_image"]
    assert entry["family"] == "minimax-h3-image"
    image_repo_files = [
        pattern
        for download in entry["downloads"]
        if download["repo"] in ("MiniMaxAI/MiniMax-H3-Image", "SceneWorks/minimax-h3-image-mlx")
        for pattern in download["files"]
    ]
    for pattern in image_repo_files:
        top = pattern.split("/")[1] if pattern.startswith(("q4/", "q8/")) else pattern.split("/")[0]
        assert top in {
            "transformer_diffusers",
            "pdd_fused_heads.safetensors",
            "vae_diffusers",
            "tokenizer",
            "processor",
        }, pattern
    primaries = {
        download["variant"]: download
        for download in entry["downloads"]
        if download.get("coRequisite") is not True
    }
    assert sorted(primaries) == ["bf16", "q4", "q8"]
    assert primaries["bf16"]["default"] is True
    assert primaries["bf16"].get("pendingArtifact") is None
    for tier in ("q8", "q4"):
        assert primaries[tier].get("pendingArtifact") is None
        assert primaries[tier]["revision"] == "6f62669b919bccdbf51b08c696fbb84542000a87"
        # The output heads are inside the quantized shards; only bf16 fetches the heads file.
        assert primaries[tier]["files"] == [f"{tier}/transformer_diffusers/*"]


def test_minimax_h3_image_size_envelope_is_its_own():
    """E25: the published 16 MP presets, a 24 MP area ceiling (maxPixels = 24 x 1024^2) inside a
    9408 px edge, the 2048x2048 default, and fixed six steps."""
    models = _models_by_id()
    entry = models["minimax_h3_image"]
    limits = entry["limits"]
    assert limits["maxDimension"] == 9408
    assert limits["maxPixels"] == 24 * 1024 * 1024
    assert entry["defaults"]["resolution"] == "2048x2048"
    for preset in (
        "4096x4096",
        "4736x3552",
        "5024x3360",
        "5472x3072",
        "6272x2688",
    ):
        assert preset in limits["resolutions"], preset
    # No preset above the area ceiling: the former ~36 MP rows are gone, and nothing larger.
    for preset in limits["resolutions"]:
        width, height = (int(side) for side in preset.split("x"))
        assert width * height <= limits["maxPixels"], preset
    for preset in ("6144x6144", "9408x4032", "8192x8192", "12544x5376"):
        assert preset not in limits["resolutions"], preset
    assert "requiresDimensionsMultipleOf" not in limits
    assert limits["hardMinSteps"] == limits["hardMaxSteps"] == entry["defaults"]["steps"] == 6


def test_extended_image_size_limits_are_model_specific():
    models = _models_by_id()
    dev = models["ideogram_4_6_dev"]["limits"]
    assert dev["maxDimension"] == 8192
    assert dev["maxPixels"] == 4096 * 4096
    assert dev["requiresDimensionsMultipleOf"] == 16
    above = [
        model_id
        for model_id, model in models.items()
        if model.get("type") == "image"
        and (model.get("limits") or {}).get("maxDimension", 0) > 4096
    ]
    assert set(above) == {"minimax_h3_image", "ideogram_4_6_dev"}


def test_minimax_h3_image_license_notice_names_its_own_terms():
    """E23 / S2: the H3-Image agreement's own terms — including §IV.1's 1 million USD / Hosted
    Service trigger, which is NOT H3's 20 million — and none of the H3-only authorization copy."""
    entry = _models_by_id()["minimax_h3_image"]
    assert entry["requiresLicenseAcknowledgment"] is True
    assert entry["licenseUrl"].startswith("https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/")
    notice = entry["licenseNotice"]
    assert "MiniMax-H3-Image Community License Agreement" in notice
    assert "NON-TRANSFERABLE" in notice
    for territory in (
        "European Union",
        "United Kingdom",
        "Republic of Korea",
        "United States of America",
    ):
        assert territory in notice, territory
    assert "machine-generated" in notice
    assert "1 million US dollars" in notice
    assert "Hosted Service" in notice
    assert "https://platform.minimax.io/license" in notice
    assert "20 million" not in notice
    assert "(5) NO IMPROVING OTHER AI MODELS (§V.3)" in notice
    assert "authorizes SceneWorks" not in notice
    assert entry["ui"]["attribution"] == "Powered by MiniMax-H3-Image"


def test_minimax_h3_image_shipped_license_is_the_upstream_text():
    """S3: the verbatim agreement and the §III.4 NOTICE ship under About → Licenses."""
    folder = ROOT / "apps" / "desktop" / "licenses" / "minimax-h3-image"
    license_text = (folder / "MiniMax-H3-Image-Community-License.txt").read_bytes()
    assert (
        hashlib.sha256(license_text).hexdigest()
        == "edfab8ece9d0ccd39106c4fe44105ce599b27ca7dd22601b736a8e9219cb4d26"
    )
    notice = (folder / "NOTICE.txt").read_text(encoding="utf-8")
    assert notice.startswith(
        "MiniMax-H3-Image is licensed under the MiniMax-H3-Image Community License Agreement,"
    )
    for fragment in (
        "Applicable Territory (Sections I and V.4)",
        "Acceptable Use Policy (Section V.1 and Exhibit A)",
        "Additional Commercial Terms (Section IV.1)",
        "1 million US dollars",
        "No improving other AI models (Section V.3)",
    ):
        assert fragment in notice, fragment


# ---------------------------------------------------------------------------------------------
# SW-7102 — MiniMax-H3-Image-PE, the prompt expander (feature SW-F363).
# ---------------------------------------------------------------------------------------------

_PE_REPO = "MiniMaxAI/MiniMax-H3-Image-PE"
_PE_REVISION = "35603d4b63949afa12cb098227fffefedf081afa"
_PE_PROMPT_FILES = [
    "prompt/manifest.json",
    "prompt/t2i/system_prompt.txt",
    "prompt/t2i/task_prompt.txt",
    "prompt/t2i/request_params.json",
    "prompt/edit/task_prompt.txt",
]


def test_minimax_h3_image_pe_declares_its_tiers_and_the_upstream_prompt_files():
    """E17: its own entry — the published NVFP4 tier (Blackwell CUDA, so Windows/Linux only), the
    published bf16 conversion (one backend-neutral row), the published q8/q4 (an MLX row for macOS
    and a Candle row for Windows/Linux each), and a `prompt` co-requisite that fetches the five
    prompt files from the UPSTREAM snapshot for every tier."""
    entry = _models_by_id()["minimax_h3_image_pe"]
    assert entry["type"] == "utility"
    assert entry["adapter"] == "prompt-refine"
    assert entry["family"] == "minimax-h3-image-pe"
    assert entry["autoDownload"] is False
    primaries = {
        download["variant"]: download
        for download in entry["downloads"]
        if download.get("coRequisite") is not True
    }
    assert sorted(primaries) == ["bf16", "nvfp4", "q4", "q8"]
    nvfp4 = primaries["nvfp4"]
    assert (nvfp4["repo"], nvfp4["revision"]) == (_PE_REPO, _PE_REVISION)
    assert nvfp4["default"] is True and nvfp4.get("pendingArtifact") is None
    assert nvfp4["platforms"] == ["windows", "linux"]
    assert not any(pattern.startswith("prompt") for pattern in nvfp4["files"])
    bf16 = primaries["bf16"]
    assert bf16.get("pendingArtifact") is None
    assert bf16["repo"] == "SceneWorks/minimax-h3-image-pe"
    assert bf16["revision"] == "7c0e818cc31e72839227237cc8c1cf18c4de5dbb"
    assert bf16["files"] == ["bf16/*"]
    # Both backends load the one dense snapshot, so the row is not narrowed to a platform.
    assert "platforms" not in bf16
    for tier in ("q8", "q4"):
        rows = [
            download
            for download in entry["downloads"]
            if download.get("variant") == tier and download.get("coRequisite") is not True
        ]
        by_platforms = {tuple(row["platforms"]): row for row in rows}
        assert len(rows) == len(by_platforms) == 2, tier
        # SW-7202: the fully quantized tiers (`prepare_snapshot` q8-full / q4-full), each backend's
        # folders at its own publication commit. The exact commits come from the qwen38-full-tiers.yml
        # publication reports; this test asserts only a full commit SHA, and the single gate
        # `test_no_placeholder_pins_in_the_shipped_manifest` refuses placeholder values.
        for platforms, directory in (
            (("macos",), f"{tier}-full"),
            (("windows", "linux"), f"candle-{tier}-full"),
        ):
            row = by_platforms[platforms]
            assert row.get("pendingArtifact") is None, (tier, platforms)
            assert _FULL_SHA_RE.fullmatch(row["revision"]), (tier, platforms)
            assert row["files"] == [f"{directory}/*"], (tier, platforms)
    prompt_rows = [
        download
        for download in entry["downloads"]
        if download.get("coRequisite") is True and download.get("componentId") == "prompt"
    ]
    assert len(prompt_rows) == 1
    prompt_row = prompt_rows[0]
    assert (prompt_row["repo"], prompt_row["revision"]) == (_PE_REPO, _PE_REVISION)
    assert prompt_row["files"] == _PE_PROMPT_FILES
    assert set(entry["candle"]["minMemoryGbByTier"]) == {"bf16", "q8", "q4", "nvfp4"}
    assert set(entry["mlx"]["minMemoryGbByTier"]) == {"bf16", "q8", "q4"}
    assert entry["candle"]["measured"] is False


def test_minimax_h3_image_pe_license_notice_names_its_own_terms():
    """E23 / S2: the expander is under the MiniMax-H3-Image agreement and its gate names the same
    terms — §IV.1's 1 million USD / Hosted Service trigger, the territory, Exhibit A item 12, §IV.2
    and §V.3 — and says the prompts are read, never copied."""
    entry = _models_by_id()["minimax_h3_image_pe"]
    assert entry["requiresLicenseAcknowledgment"] is True
    assert entry["licenseUrl"].startswith("https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/")
    notice = entry["licenseNotice"]
    assert "MiniMax-H3-Image Community License Agreement" in notice
    assert "NON-TRANSFERABLE" in notice
    for territory in (
        "European Union",
        "United Kingdom",
        "Republic of Korea",
        "United States of America",
    ):
        assert territory in notice, territory
    assert "machine-generated" in notice
    assert "1 million US dollars" in notice
    assert "Hosted Service" in notice
    assert "https://platform.minimax.io/license" in notice
    assert "20 million" not in notice
    assert "(5) NO IMPROVING OTHER AI MODELS (§V.3)" in notice
    assert "never copies them" in notice
    assert entry["ui"]["attribution"] == "Powered by MiniMax-H3-Image"


def test_minimax_h3_image_pe_has_its_own_license_entry_and_notice():
    """S3: its own About → Licenses entry and §III.4 NOTICE, pointing at the verbatim agreement
    shipped with MiniMax-H3-Image (the expander's repository has no LICENSE file of its own)."""
    licenses = json.loads(
        (ROOT / "apps" / "desktop" / "licenses" / "manifest.json").read_text(encoding="utf-8")
    )
    components = licenses["components"] if isinstance(licenses, dict) else licenses
    entries = [component for component in components if component.get("id") == "minimax-h3-image-pe"]
    assert len(entries) == 1
    assert entries[0]["models"] == ["minimax_h3_image_pe"]
    keys = [document["key"] for document in entries[0]["documents"]]
    assert keys == ["minimax-h3-image-pe-notice", "minimax-h3-image-community-license"]
    notice = (
        ROOT / "apps" / "desktop" / "licenses" / "minimax-h3-image-pe" / "NOTICE.txt"
    ).read_text(encoding="utf-8")
    assert notice.startswith(
        "MiniMax-H3-Image is licensed under the MiniMax-H3-Image Community License Agreement,"
    )
    assert "MiniMax-H3-Image-PE" in notice


def test_minimax_h3_image_pe_prompt_text_is_not_in_the_repository():
    """E16: no MiniMax prompt file is vendored anywhere in the repository, fixtures included —
    nothing named like one of the expander's prompt files lives outside dependency trees."""
    import os

    names = {path.split("/")[-1] for path in _PE_PROMPT_FILES} - {"manifest.json"}
    skip = {"node_modules", "target", ".git", "dist", ".venv"}
    offenders = []
    for directory, subdirectories, files in os.walk(ROOT):
        subdirectories[:] = [name for name in subdirectories if name not in skip]
        parts = Path(directory).parts
        for name in files:
            if name in names and "prompt" in parts:
                offenders.append(str((Path(directory) / name).relative_to(ROOT)))
    assert not offenders, offenders


def test_schema_accepts_license_acknowledgment_without_gated():
    """The authoring contract must permit the decoupled shape. Guard the SCHEMA, not just the
    shipped entries: without these keys the catalog stops validating (additionalProperties: false),
    which is the parity-lane failure sc-17227 had to clear."""
    schema = _load_schema(SCHEMA_PATH)
    validator = jsonschema.Draft202012Validator(schema)
    entry = _model_entry_with_download(
        {"provider": "huggingface", "repo": "namespace/model", "files": []}
    )
    entry["requiresLicenseAcknowledgment"] = True
    entry["licenseNotice"] = "Restrictions apply."
    entry.setdefault("ui", {})["attribution"] = "Powered by MiniMax H3"

    errors = list(validator.iter_errors({"schemaVersion": 1, "models": [entry]}))

    assert not errors, [
        (error.validator, list(error.absolute_path), error.message) for error in errors
    ]


def test_license_acknowledgment_schema_guard_has_teeth():
    """Mutation check: the three keys are only accepted because the schema declares them. Remove
    each one INDIVIDUALLY and the shape must be rejected — proving the test above is not passing
    on some catch-all."""
    base = _load_schema(SCHEMA_PATH)
    entry = _model_entry_with_download(
        {"provider": "huggingface", "repo": "namespace/model", "files": []}
    )
    entry["requiresLicenseAcknowledgment"] = True
    entry["licenseNotice"] = "Restrictions apply."
    entry.setdefault("ui", {})["attribution"] = "Powered by MiniMax H3"
    document = {"schemaVersion": 1, "models": [entry]}

    for holder, key in (
        (("properties", "models", "items", "properties"), "requiresLicenseAcknowledgment"),
        (("properties", "models", "items", "properties"), "licenseNotice"),
        (("properties", "models", "items", "properties", "ui", "properties"), "attribution"),
    ):
        schema = copy.deepcopy(base)
        node = schema
        for step in holder:
            node = node[step]
        assert key in node, f"{key} is not declared where this guard looks"
        del node[key]
        errors = list(jsonschema.Draft202012Validator(schema).iter_errors(document))
        assert any(
            error.validator == "additionalProperties" and key in error.message
            for error in errors
        ), f"removing {key} from the schema did not reject the entry"


# ---------------------------------------------------------------------------------------------
# sc-24112 — Qwen-Image 2.1 installable tiers.
# ---------------------------------------------------------------------------------------------

#: The null SHA a DECLARED-but-unpublished download row carries (sc-24112). Schema-valid 40-hex, so
#: the manifest still type-checks, and unmistakably not a commit — the same trick git uses for "no
#: object". Mirrors `sceneworks_core::model_artifacts::artifact_selection::PENDING_ARTIFACT_REVISION`.
_PENDING_ARTIFACT_REVISION = "0" * 40

#: Tier fidelity, lightest first. `default` must sit on the lightest INSTALLABLE tier, which is the
#: catalog convention `qwen_image` and `qwen_image_edit_2511` already follow.
_TIER_ORDER = ["q4", "q8", "bf16"]


def _pending_artifact_rows(manifest: dict) -> set[tuple[str, str, str]]:
    """`(model_id, repo, variant)` for every row flagged `pendingArtifact: true`."""
    return {
        (model["id"], download.get("repo", ""), download.get("variant", ""))
        for model in manifest["models"]
        for download in model.get("downloads", [])
        if download.get("pendingArtifact") is True
    }


def _null_sha_rows(manifest: dict) -> set[tuple[str, str, str]]:
    """`(model_id, repo, variant)` for every row carrying the null-SHA placeholder revision."""
    return {
        (model["id"], download.get("repo", ""), download.get("variant", ""))
        for model in manifest["models"]
        for download in model.get("downloads", [])
        if download.get("revision") == _PENDING_ARTIFACT_REVISION
    }


def test_pending_artifact_rows_and_placeholder_revisions_are_the_same_set():
    """The placeholder pairing is RIGID in both directions, which is what makes publishing an
    artifact a single edit that cannot be half-done.

    * a null SHA with no `pendingArtifact` flag is a placeholder shipped as if it were offerable —
      the download would be queued and fail to resolve, and the user would see an opaque error;
    * a `pendingArtifact` flag with a real SHA is the flag outliving the upload — the artifact
      exists and nothing will offer it.

    So the terminal story pins the revision and drops the flag together, and this test is what says
    so. It is not decoration: `test_the_pending_pairing_guard_catches_each_half` mutates each half
    and asserts this rule catches it.
    """
    manifest = _load_builtin_models_manifest()
    pending = _pending_artifact_rows(manifest)
    placeholder = _null_sha_rows(manifest)
    assert pending == placeholder, (
        "every `pendingArtifact` row must carry the null-SHA placeholder and vice versa; "
        f"flagged-but-pinned: {sorted(pending - placeholder)}; "
        f"placeholder-but-not-flagged: {sorted(placeholder - pending)}"
    )


def test_a_pending_artifact_is_never_the_default_download():
    """Installing the model must never queue a fetch of an artifact that does not exist.

    `model_download` picks the `default: true` row (else the first), so a pending default would be
    what a plain "Install" queues.
    """
    offenders = [
        (model["id"], download.get("variant"))
        for model in _load_builtin_models_manifest()["models"]
        for download in model.get("downloads", [])
        if download.get("pendingArtifact") is True and download.get("default") is True
    ]
    assert not offenders, (
        f"a pending artifact may never be the default download: {offenders}"
    )


#: The host OSes a download row's `platforms` key names.
_OSES = ("macos", "windows", "linux")


def _downloads_for_os(model: dict, os_name: str) -> list[dict]:
    """The rows the API installs on `os_name` (`retain_downloads_for_os`): unscoped rows apply
    everywhere."""
    return [
        row
        for row in model.get("downloads", [])
        if row.get("platforms") is None or os_name in row["platforms"]
    ]


def _unnarrowed(model_id: str) -> dict:
    """The shipped entry with every OS's rows, which a twin lookup needs to see the twin."""
    return next(m for m in _load_builtin_models_manifest()["models"] if m["id"] == model_id)


def _narrowed_for_os(model: dict, os_name: str) -> dict:
    return {**model, "downloads": _downloads_for_os(model, os_name)}


def _packed_tier_repo_for_os(model: dict, mlx_repo: str, os_name: str) -> str:
    """Where a family's packed q4/q8 tier comes from on `os_name` (SW-7285): the MLX re-host on
    macOS; off-Mac its `<stem>-candle` twin when the entry declares one (the platform-split shape the
    Rust guard `every_candle_twin_family_platform_splits_its_packed_tiers` enforces), else the MLX
    re-host. Lets a family-specific audit keep stating its re-host once while a twin is added purely
    in the catalog."""
    if os_name == "macos" or not mlx_repo.endswith("-mlx"):
        return mlx_repo
    stem = mlx_repo[: -len("-mlx")]
    for suffix in _CANDLE_TWIN_SUFFIXES:
        twin = stem + suffix
        if any(
            row.get("repo") == twin and row.get("variant") in ("q4", "q8")
            for row in model.get("downloads", [])
        ):
            return twin
    return mlx_repo


#: `platform_tiers::CANDLE_TWIN_SUFFIXES`: a twin of `<stem>-mlx` is `<stem>-candle`, or the GGML
#: successor `<stem>-candle-ggml` where an MLX-affine `<stem>-candle` already existed (Wan 2.2).
_CANDLE_TWIN_SUFFIXES = ("-candle-ggml", "-candle")


def _twin_stem(repo: object) -> str | None:
    if not isinstance(repo, str):
        return None
    for suffix in _CANDLE_TWIN_SUFFIXES:
        if repo.endswith(suffix):
            return repo[: -len(suffix)]
    return None


def _candle_twin_violations(model: dict) -> list[str]:
    """Python mirror of `platform_tiers::candle_twin_violations` (SW-7285): for every
    `<stem>-mlx` / `<stem>-candle` packed-tier pair, macOS sees only MLX rows, Windows/Linux only
    Candle rows, one row per tier/component pattern per OS, and every MLX row has a twin sharing
    variant/subdir/componentId/coRequisite/default and its files (exactly, for a mirrored glob
    tree; by tier directory for a re-sharded LLM file list). Optional co-requisites can use the
    same pinned file on all platforms and are separate from the packs and their required components.
    """
    rows = [
        row for row in model.get("downloads", [])
        if row.get("variant") in ("q4", "q8")
        and not (row.get("coRequisite") is True and row.get("required") == "soft")
    ]
    repos = {row.get("repo") for row in rows}
    pairs = sorted(
        (_twin_stem(repo) + "-mlx", repo)
        for repo in repos
        if _twin_stem(repo) is not None and _twin_stem(repo) + "-mlx" in repos
    )

    def pattern(row: dict) -> str:
        files = row.get("files") or []
        if len(files) == 1:
            return files[0]
        directories = [file.split("/")[:-1] for file in files]
        common: list[str] = []
        for parts in zip(*directories):
            if len(set(parts)) != 1:
                break
            common.append(parts[0])
        return "/".join(common)

    def shape(row: dict) -> tuple:
        files = row.get("files") or []
        mirrored = bool(files) and all(file.endswith("/*") for file in files)
        return (
            row.get("variant"),
            pattern(row),
            row.get("subdir"),
            row.get("componentId"),
            row.get("coRequisite") is True,
            row.get("default") is True,
            tuple(files) if mirrored else None,
        )

    violations = []
    for mlx, candle in pairs:
        pair_rows = [row for row in rows if row.get("repo") in (mlx, candle)]
        for os_name in _OSES:
            expected = mlx if os_name == "macos" else candle
            for tier in ("q4", "q8"):
                visible = [
                    row
                    for row in pair_rows
                    if row.get("variant") == tier
                    and (row.get("platforms") is None or os_name in row["platforms"])
                ]
                violations += [
                    f"{model['id']} {tier} on {os_name} must come from {expected}: {row}"
                    for row in visible
                    if row.get("repo") != expected
                ]
                keys = [pattern(row) for row in visible]
                violations += [
                    f"{model['id']} {tier} on {os_name}: more than one `{key}` row"
                    for key in sorted(set(keys))
                    if keys.count(key) > 1
                ]
        mlx_shapes = [shape(row) for row in pair_rows if row.get("repo") == mlx]
        candle_shapes = [shape(row) for row in pair_rows if row.get("repo") == candle]
        violations += [
            f"{model['id']}: {mlx} row {item} has no {candle} twin" for item in mlx_shapes
            if item not in candle_shapes
        ]
        violations += [
            f"{model['id']}: {candle} row {item} has no {mlx} twin" for item in candle_shapes
            if item not in mlx_shapes
        ]
    return violations


def test_every_candle_twin_family_platform_splits_its_packed_tiers():
    """SW-7285: the catalog-driven twin contract holds for every entry that declares one, and the
    shipped twins (MiniMax-H3, Wan 2.2) are among those checked so the audit cannot pass vacuously."""
    models = _load_builtin_models_manifest()["models"]
    twinned = {model["id"] for model in models if _candle_twin_violations(model) == []
               and any(_twin_stem(row.get("repo")) for row in model.get("downloads", []))}
    for model_id in (
        "minimax_h3", "minimax_h3_ref", "minimax_h3_image", "wan_2_2",
        # SW-7285: the twelve Candle-native GGML image/video re-hosts.
        "flux2_dev", "qwen_image", "qwen_image_edit_2511", "qwen_image_edit_2511_lightning",
        "flux_dev", "pulid_flux_dev", "flux_schnell", "flux2_klein_9b_kv", "krea_2_turbo",
        "krea_2_raw", "scail2_14b", "sd3_5_large", "sd3_5_large_turbo",
        "sd3_5_medium",
        # SW-7285 wave 2, including Wan 2.2's GGML successors of its MLX-affine `-candle` re-hosts.
        "qwen_image_2_1", "qwen_image_2_1_turbo", "ltx_2_5", "ltx_2_3", "ideogram_4",
        "ideogram_4_turbo", "wan_2_2_t2v_14b", "wan_2_2_i2v_14b",
        # SW-7285 wave 3.
        "flux2_klein_9b", "sensenova_u1_8b_infographic_v3", "sensenova_u1_8b_infographic_v3_fast",
    ):
        assert model_id in twinned, model_id
    violations = [violation for model in models for violation in _candle_twin_violations(model)]
    assert violations == []


def test_the_candle_twin_audit_catches_an_mlx_tier_left_visible_off_mac():
    models = {model["id"]: model for model in _load_builtin_models_manifest()["models"]}
    broken = copy.deepcopy(models["wan_2_2"])
    mlx_q4 = next(
        row for row in broken["downloads"]
        if row.get("repo") == "SceneWorks/wan2.2-ti2v-5b-mlx" and row.get("variant") == "q4"
    )
    del mlx_q4["platforms"]
    violations = _candle_twin_violations(broken)
    assert any("q4 on windows must come from SceneWorks/wan2.2-ti2v-5b-candle-ggml" in v for v in violations)
    assert any("more than one `q4/*` row" in v for v in violations)
    drifted = copy.deepcopy(models["wan_2_2"])
    next(
        row for row in drifted["downloads"]
        if row.get("repo") == "SceneWorks/wan2.2-ti2v-5b-candle-ggml" and row.get("variant") == "q8"
    )["files"] = ["q8/transformer/*"]
    assert _candle_twin_violations(drifted) != []


def test_qwen_image_2_1_defaults_to_its_lightest_installable_tier():
    """`qwen_image_2_1` installs its LIGHTEST INSTALLABLE tier by default, so a first install is
    the smallest download that works.

    Scoped to this id rather than made a catalog-wide rule, because the catalog-wide rule is FALSE:
    `krea_2_turbo`/`krea_2_raw` default to q8 and `instantid_realvisxl` to bf16, each deliberately.
    Asserting it over every model would have made those three pass or fail on this story's opinion,
    which is not this story's business.

    "Installable" is the operative word. While the packed tiers are pending the default must sit on
    bf16 — the only tier that can actually be fetched — and the moment the terminal story pins
    their revisions and drops the flags, this test REQUIRES the default to move to q4. That is the
    point: the rule is encoded now, so publishing the artifacts cannot quietly leave 2.1 defaulting
    to a 30.86 GiB download forever.
    """
    downloads = _qwen_image_2_1_entry()["downloads"]
    installable = [
        download
        for download in downloads
        if download.get("pendingArtifact") is not True
        and download.get("variant") in _TIER_ORDER
    ]
    assert installable, "at least one tier must be installable"
    lightest = min(installable, key=lambda download: _TIER_ORDER.index(download["variant"]))
    chosen = next((d for d in installable if d.get("default") is True), None)
    assert chosen is not None, "some installable tier must be the default"
    assert chosen["variant"] == lightest["variant"], (
        f"default is {chosen['variant']}, lightest installable is {lightest['variant']}"
    )
    assert all(d.get("default") is not True for d in downloads if d not in installable), (
        "a pending tier may never be the default"
    )


def test_the_pending_pairing_guard_catches_each_half():
    """Mutation guard: the pairing rule is LIVE, not decoration. Each half is broken in turn and
    the rule must catch it — otherwise the terminal story could pin a revision, forget the flag,
    and ship a tier nothing offers."""
    manifest = _load_builtin_models_manifest()
    qwen = next(m for m in manifest["models"] if m["id"] == "qwen_image_2_1")
    q8 = next(d for d in qwen["downloads"] if d.get("variant") == "q8")
    assert _pending_artifact_rows(manifest) == _null_sha_rows(manifest), "precondition"

    # Half one: the flag rides on a real revision (the flag outliving the upload).
    q8["pendingArtifact"] = True
    assert _pending_artifact_rows(manifest) != _null_sha_rows(manifest)

    # Half two: the placeholder returns without the flag.
    del q8["pendingArtifact"]
    q8["revision"] = _PENDING_ARTIFACT_REVISION
    assert _pending_artifact_rows(manifest) != _null_sha_rows(manifest)


def test_qwen_image_2_1_ships_three_tiers_on_both_backends_from_pinned_bundles():
    """sc-24112 — the tier surface, stated where a reviewer looks for it.

    Three tiers, each from a reproducible bundle, installable on EVERY host: the same three are
    offered on macOS/MLX and on Windows/Linux/Candle, which is what "both backends" means for a
    catalog whose `platforms` key strips a row per host. Checked per OS on the rows the API keeps
    there, so a Candle-native q8/q4 twin (SW-7285: MLX rows narrowed to macOS, `-candle` rows for
    windows/linux) satisfies it without an edit here.
    """
    qwen = _qwen_image_2_1_entry()
    for os_name in _OSES:
        downloads = _qwen_image_2_1_entry(os_name)["downloads"]
        assert [d.get("variant") for d in downloads] == ["bf16", "q8", "q4"], (
            f"{os_name}: three tiers, densest first — a tier missing on a host would leave a "
            "picker entry it cannot obtain"
        )
        assert all(d.get("provider") == "huggingface" for d in downloads)

        # bf16 is the released upstream snapshot; the packed pair is the SceneWorks re-host (its
        # Candle twin off-Mac, once declared), one complete standalone snapshot per subdir. The
        # converter refuses to emit a bf16 tier, which is why the dense tier alone stays upstream.
        by_variant = {d["variant"]: d for d in downloads}
        assert by_variant["bf16"]["repo"] == "Qwen/Qwen-Image-2.1"
        assert by_variant["bf16"]["revision"] == "790c92633540aa0cb11d9abf19eb46d861714758"
        assert by_variant["bf16"]["files"] == [], "the whole-repo snapshot convention"
        for tier in ("q8", "q4"):
            assert by_variant[tier]["repo"] == _packed_tier_repo_for_os(
                _unnarrowed("qwen_image_2_1"), "SceneWorks/qwen-image-2-1-mlx", os_name
            ), (os_name, tier)
            assert by_variant[tier]["files"] == [f"{tier}/*"], (
                "the per-tier file scope is what makes the per-tier DELETE able to reclaim this "
                "tier on its own"
            )

    # The licence travels with EVERY tier: one model-level acknowledgment gate, one notice, one
    # URL, and the non-commercial flag that keeps the packaging guard fatal.
    assert qwen["requiresLicenseAcknowledgment"] is True
    assert qwen["nonCommercial"] is True
    assert "Qwen RESEARCH LICENSE AGREEMENT" in qwen["licenseNotice"]
    assert qwen["licenseUrl"].startswith("https://huggingface.co/Qwen/Qwen-Image-2.1/blob/")
    # …and the notice must no longer claim SceneWorks re-hosts nothing, because it now does.
    assert "never redistributes these weights" not in qwen["licenseNotice"], (
        "the q8/q4 re-host IS a §3 redistribution; the notice must say what is true of each tier"
    )
    assert "re-hosted by SceneWorks" in qwen["licenseNotice"]


#: The q8/q4 re-host as PUBLISHED (sc-24114 at 1691de01…, republished by sc-25909 with each tier's
#: 148 B `NOTICE` added): the revision and each tier's EXACT byte total, summed over every file
#: under the tier's subdir from `HfApi().model_info(repo, revision=..., files_metadata=True)`.
_QWEN_IMAGE_2_1_REHOST_REVISION = "ef03535eac756dd21feb7ac47c4f2df3e9b5b3c0"
_QWEN_IMAGE_2_1_PUBLISHED_TIER_BYTES = {"q8": 19_949_564_155, "q4": 12_919_123_359}
#: The base tier totals at the pre-NOTICE revision, which the Turbo derivation below was built on.
_QWEN_IMAGE_2_1_PRE_NOTICE_TIER_BYTES = {"q8": 19_949_564_007, "q4": 12_919_123_211}


def test_qwen_image_2_1_tier_download_sizes_are_measured_from_the_published_blobs():
    """The packed tiers' `estimatedSizeBytes`/`diskSizeBytes` are the EXACT published totals at the
    pinned revision — measured, not derived.

    They are also cross-checked against the sc-24112 derivation (the bf16 tree's exact total with
    the DiT's and tower's group-64 Linears swapped from bf16 to packed width — the engine's own
    `packed_bytes` arithmetic): both tiers sit the SAME constant below it, so the packed-weight
    arithmetic is exact and only the non-weight files differ. A per-tier residue that disagreed
    would mean one tier's number is wrong.

    *Mutation that reds this:* restoring the derived 19_952_874_332 / 12_922_434_396, or rounding a
    tier's size.
    """
    group_size = 64
    bf16_width = 2
    dit_linear_params = 7_115_112_448
    lm_linear_params = 6_945_767_424

    def packed(params: int, bits: int) -> int:
        return params * bits // 8 + (params // group_size) * 4

    by_variant = {d["variant"]: d for d in _qwen_image_2_1_entry()["downloads"]}
    bf16_total = by_variant["bf16"]["estimatedSizeBytes"]
    assert bf16_total == 33_134_949_212
    residues = set()
    for tier, bits in (("q8", 8), ("q4", 4)):
        measured = _QWEN_IMAGE_2_1_PUBLISHED_TIER_BYTES[tier]
        assert by_variant[tier]["estimatedSizeBytes"] == measured, tier
        assert by_variant[tier]["footprint"]["diskSizeBytes"] == measured, tier
        # Nothing has been measured on either backend, so no tier may claim a memory footprint.
        assert by_variant[tier]["footprint"]["residentMemoryBytes"] is None
        assert by_variant[tier]["footprint"]["peakMemoryBytes"] is None
        derived = (
            bf16_total
            + (packed(dit_linear_params, bits) - dit_linear_params * bf16_width)
            + (packed(lm_linear_params, bits) - lm_linear_params * bf16_width)
        )
        residues.add(derived - measured)
    # q8 3_310_177 B, q4 3_311_037 B: the weight arithmetic is exact to within the few KB of
    # per-tier text files, and the rest is the non-weight files the re-host carries instead of
    # upstream's. A residue outside this band means a weight file is not what the tier claims.
    assert all(3_300_000 < residue < 3_320_000 for residue in residues), residues

    # Monotone in fidelity, which a copied or hand-typed number is the easiest way to break.
    sizes = [by_variant[t]["estimatedSizeBytes"] for t in ("q4", "q8", "bf16")]
    assert sizes == sorted(sizes), f"a denser tier must be larger: {sizes}"


def test_qwen_image_2_1_declares_derived_per_tier_memory_floors_on_both_lanes():
    """The per-tier floors the fit gates admit against, and the rule that produced them.

    `ceil(max over the presets of (resident + transient), in GiB, x 1.25)` — one rule on both lanes,
    in GiB because every consumer budget is GiB (`VramBudget.free_gb` divides nvidia-smi MiB by
    1024). x1.25 rather than the `+ HEADROOM_GB` a MEASURED row gets, because the engine's peak is
    a structural derivation that omits allocator slack. The largest-area preset, 2400x1792, binds
    on both lanes; the TRANSIENT differs (inference #1029):

    * MLX: bounded decode by default above 512^2, so the peak is the decode head's attention plus
      the RGBA canvas — `derived::default_path_peak_max_bytes` = resident + 6.37 GiB.
    * Candle: synchronous and untiled, so the decode tail's 3 structural full-res maps,
      3 x 144 x 2400 x 1792 x 4 B = 6.92 GiB.

    *Mutation that reds this:* restating a floor in decimal GB (the pre-fix 48/31/23), dropping
    the margin to `peak + 2`, or pricing either lane at the 2048-square default.
    """
    qwen = _qwen_image_2_1_entry()
    # Derived peaks (GiB) at 2400x1792, stated here as the INPUT to the rule, so the rule is
    # checked and not just its outputs. Resident weights: bf16 28.61, q8 16.33, q4 9.78 (the MLX
    # crate's parameter-count table; the Rust test pins the MLX side to the accessor itself).
    mlx_transient = 34.98 - 28.61  # default_path_peak_max_bytes(bf16) - resident(bf16)
    peaks_gib = {
        "mlx": {"bf16": 28.61 + mlx_transient, "q8": 16.33 + mlx_transient, "q4": 9.78 + mlx_transient},
        "candle": {"bf16": 28.61 + 6.92, "q8": 16.33 + 6.92, "q4": 9.78 + 6.92},
    }
    for backend in ("mlx", "candle"):
        block = qwen[backend]
        by_tier = block["minMemoryGbByTier"]
        assert set(by_tier) == {"bf16", "q8", "q4"}
        for tier, peak in peaks_gib[backend].items():
            derived = math.ceil(peak * 1.25)
            assert by_tier[tier] == derived, (
                f"{backend}/{tier}: {by_tier[tier]} must be ceil({peak:.2f} GiB x 1.25) = {derived}"
            )
        assert block["minMemoryGb"] == by_tier["bf16"] == max(by_tier.values()), (
            f"{backend}: the scalar is the densest tier's floor — the conservative fallback for an "
            "unlisted tier (nvfp4); an under-prediction there admits a load that OOMs"
        )
    # The product outcome, against REAL card reports (GiB free): a 5090 reports 31.84 total and an
    # A100-40GB 39.5, so a desktop's held memory must not refuse q8 on either.
    candle = qwen["candle"]["minMemoryGbByTier"]
    for card, free_gib, admitted in (
        ("24 GB card", 22.5, {"q4"}),
        ("RTX 5090", 30.5, {"q4", "q8"}),
        ("A100-40GB", 38.5, {"q4", "q8"}),
        ("48 GB card", 46.5, {"q4", "q8", "bf16"}),
    ):
        fits = {tier for tier, floor in candle.items() if floor <= free_gib}
        assert fits == admitted, f"{card} with {free_gib} GiB free admits {sorted(fits)}"
    # No MEASURED ladder on either lane — these floors carry no evidence class, which is exactly
    # why they do not ride `vramGbByTier`.
    for key in ("vramGbByTier", "sequentialPeakGb", "measured", "calibrations"):
        assert key not in qwen["candle"], f"candle.{key} is a measured-evidence key"
        assert key not in qwen["mlx"], f"mlx.{key} is a measured-evidence key"


def test_qwen_image_2_1_advertises_no_staged_floor():
    """sc-24114: no worker path applies a declared staged floor (the MLX contract declares no staged
    row), so the catalog advertises none on either lane — a floor the UI quotes must be one some
    consumer stands behind.
    """
    qwen = _qwen_image_2_1_entry()
    for backend in ("mlx", "candle"):
        assert "stagedMinMemoryGbByTier" not in qwen[backend], backend


def test_qwen_image_2_1_packed_tiers_pin_the_published_revision():
    """FAIL-CLOSED against a placeholder coming back (sc-24114). The q8/q4 tiers are PUBLISHED: both
    rows pin the real re-host revision, carry no `pendingArtifact`, and q4 — not bf16 — is the
    default. Re-introducing the null SHA, the flag, or the bf16 default reds here.
    """
    downloads = {d.get("variant"): d for d in _qwen_image_2_1_entry()["downloads"]}
    for tier in ("q8", "q4"):
        row = downloads[tier]
        assert row["revision"] == _QWEN_IMAGE_2_1_REHOST_REVISION, tier
        assert row["revision"] != _PENDING_ARTIFACT_REVISION, tier
        assert "pendingArtifact" not in row, f"{tier}: the flag left with the placeholder"
    assert downloads["q4"].get("default") is True
    assert downloads["q8"].get("default") is not True
    assert downloads["bf16"].get("default") is not True


#: The published `SHA256SUMS` of each re-host tier at `_QWEN_IMAGE_2_1_REHOST_REVISION`, vendored
#: verbatim as `<tier>/SHA256SUMS.txt` (fetched once with `hf_hub_download`; the `.txt` suffix is only
#: so the source-control byte scanner classifies it) so E7 is checked without the network. Each value
#: is the Hub's git blob id for that file at the revision, so a hand edit of the fixture reds. The
#: sc-25909 NOTICE republish left both blobs unchanged (SHA256SUMS does not list NOTICE).
_QWEN_IMAGE_2_1_SHA256SUMS_BLOB_IDS = {
    "q8": "0eb8019c89740398a363e7c8f74db20d9aeb438c",
    "q4": "4b0494d9db0efa7096c304b5612df56085d3675e",
}


def test_qwen_image_2_1_published_tiers_carry_the_licence_record():
    """E7 (§3), pinned against the PUBLISHED artefacts: each re-host tier's `SHA256SUMS` lists the
    Agreement (`LICENSE`), the attribution `README.md`, the §3(b) change record `CHANGES.md`, and
    the three safetensors the tier ships — so "the licence travels in the bundle" is a fact about
    the uploaded bytes, not about the converter's intent. `SHA256SUMS` does not list the verbatim
    attribution `NOTICE` (sc-25909 added it later), so its presence is pinned against the recorded
    download evidence for the revision instead: the licence component and `licenseNotice` both
    promise it.

    *Mutation that reds this:* deleting any of those lines from a vendored `SHA256SUMS` (the blob id
    moves too), vendoring a file that is not the one published at the revision, or dropping
    `q8/NOTICE` / `q4/NOTICE` from the revision's download evidence.
    """
    import hashlib

    evidence = json.loads((ROOT / "config/download-pattern-evidence.json").read_text())
    rehost = next(
        entry
        for entry in evidence["repos"]
        if entry["key"] == f"SceneWorks/qwen-image-2-1-mlx@{_QWEN_IMAGE_2_1_REHOST_REVISION}"
    )
    for tier in ("q8", "q4"):
        assert f"{tier}/NOTICE" in rehost["files"], f"{tier}: the published tier ships no NOTICE"

    required = {
        "LICENSE",
        "README.md",
        "CHANGES.md",
        "transformer/model.safetensors",
        "text_encoder/model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
    }
    for tier, blob_id in _QWEN_IMAGE_2_1_SHA256SUMS_BLOB_IDS.items():
        raw = (ROOT / "tests/fixtures/qwen_image_2_1_rehost" / tier / "SHA256SUMS.txt").read_bytes()
        git_blob = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
        assert git_blob == blob_id, f"{tier}: fixture is not the SHA256SUMS published at the pin"
        listed = {}
        for line in raw.decode().splitlines():
            digest, name = line.split(maxsplit=1)
            assert re.fullmatch(r"[0-9a-f]{64}", digest), line
            listed[name] = digest
        missing = required - listed.keys()
        assert not missing, f"{tier}: SHA256SUMS does not list {sorted(missing)}"


#: The published `SHA256SUMS` of each Turbo re-host tier at `_QWEN_IMAGE_2_1_TURBO_REHOST_REVISION`,
#: vendored verbatim as `tests/fixtures/qwen_image_2_1_turbo_rehost/<tier>/SHA256SUMS.txt`, keyed by
#: the Hub's git blob id for that file at the revision (so a hand edit of the fixture reds).
_QWEN_IMAGE_2_1_TURBO_SHA256SUMS_BLOB_IDS = {
    "q8": "e076416a739c593c6c201223888a28a04d63a34b",
    "q4": "3353ebc6330479e7807a74abc6d9780cfc862807",
}


def test_qwen_image_2_1_turbo_published_tiers_carry_the_licence_record():
    """E7 (§3) for the Turbo re-host, pinned against the PUBLISHED artefacts: each tier's
    `SHA256SUMS` lists the Agreement, the attribution README and NOTICE, the §3(b) change record
    and the three safetensors the tier ships.

    *Mutation that reds this:* deleting any of those lines from a vendored `SHA256SUMS`, or
    vendoring a file that is not the one published at the revision.
    """
    import hashlib

    required = {
        "LICENSE",
        "NOTICE",
        "README.md",
        "CHANGES.md",
        "transformer/model.safetensors",
        "text_encoder/model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
    }
    for tier, blob_id in _QWEN_IMAGE_2_1_TURBO_SHA256SUMS_BLOB_IDS.items():
        raw = (
            ROOT / "tests/fixtures/qwen_image_2_1_turbo_rehost" / tier / "SHA256SUMS.txt"
        ).read_bytes()
        git_blob = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
        assert git_blob == blob_id, f"{tier}: fixture is not the SHA256SUMS published at the pin"
        listed = {}
        for line in raw.decode().splitlines():
            digest, name = line.split(maxsplit=1)
            assert re.fullmatch(r"[0-9a-f]{64}", digest), line
            listed[name] = digest
        missing = required - listed.keys()
        assert not missing, f"{tier}: SHA256SUMS does not list {sorted(missing)}"


def test_qwen_image_2_1_description_states_its_own_parameter_counts():
    """2.1 is a ~7.1B DiT + ~7.6B Qwen3-VL tower; "20B" is Qwen-Image-2512's figure.

    *Mutation that reds this:* restoring "A 20B single-stream flow-matching transformer".
    """
    description = _qwen_image_2_1_entry()["ui"]["description"]
    assert "20B" not in description
    assert "~7.1B single-stream flow-matching transformer" in description
    assert "~7.6B Qwen3-VL language tower" in description


def test_qwen_image_2_1_licence_component_names_the_change_record_and_checksums():
    """E7 (§3): the shipped licence component says each derived bundle carries the §3(b) change
    record `CHANGES.md` AND the `SHA256SUMS` manifest, at the published re-host revision.

    *Mutation that reds this:* dropping either file name from the component's `usage`.
    """
    licenses = json.loads((ROOT / "apps/desktop/licenses/manifest.json").read_text())
    component = next(c for c in licenses["components"] if c["id"] == "qwen-image-2-1")
    usage = component["usage"]
    assert "CHANGES.md" in usage
    assert "SHA256SUMS" in usage
    assert "§3(b)" in usage
    assert _QWEN_IMAGE_2_1_REHOST_REVISION in usage
    assert "SHA256SUMS" in _qwen_image_2_1_entry()["licenseNotice"]


def test_qwen_image_2_1_declares_the_admission_geometry_its_gate_consumes():
    """The request-admission envelope, mirrored from the provider's `admission_geometry()`.

    The gate (`crates/sceneworks-core/src/admission_geometry.rs`, run at enqueue and in the
    worker) is declaration-driven, so a missing or wrong block makes it silently inert or silently
    wrong rather than loud.
    """
    geometry = _qwen_image_2_1_entry()["admissionGeometry"]
    assert geometry == {
        "maxSide": 2752,
        "maxPresetArea": 2400 * 1792,
        "maxTargetImageTokens": 150 * 112,
        "maxReferenceImages": 10,
        "tokensPerMaxReference": 64 * 64,
        "maxJointTokens": 58_016,
        "pixelsPerToken": 16,
        "maxBatch": 8,
    }
    # The total is the sum of its parts, so no field can be edited in isolation.
    assert geometry["maxJointTokens"] == (
        256
        + geometry["maxTargetImageTokens"]
        + geometry["maxReferenceImages"] * geometry["tokensPerMaxReference"]
    )
    # The largest-AREA preset is NEITHER the widest nor the square default — the mistake the field
    # exists to prevent.
    assert geometry["maxPresetArea"] > 2752 * 1536
    assert geometry["maxPresetArea"] > 2048 * 2048
    # A legal ten-reference request at the default preset fits; refusing it would be the
    # over-pricing failure the engine's own fix pass withdrew.
    assert 256 + (2048 // 16) ** 2 + 10 * geometry["tokensPerMaxReference"] <= geometry[
        "maxJointTokens"
    ]


def _qwen_image_2_1_entry(os_name: str = "macos") -> dict:
    """The entry as the API installs it on `os_name`. The default (macOS) is the MLX re-host view,
    which is what the published-blob facts below describe; a Candle twin added for Windows/Linux
    (SW-7285) therefore needs no edit to them."""
    return _narrowed_for_os(
        next(
            model
            for model in _load_builtin_models_manifest()["models"]
            if model["id"] == "qwen_image_2_1"
        ),
        os_name,
    )


def test_flux3_prompt_upsampler_is_a_pinned_optional_whole_repository_component():
    models = {model["id"]: model for model in _load_builtin_models_manifest()["models"]}
    image = models["flux3_klein"]
    utility = models["flux3_image_klein_pup"]
    assert image["ui"]["promptEnhance"] is True
    assert utility["type"] == "utility" and utility["componentOnly"] is True
    assert utility["capabilities"] == [] and utility["ui"]["recommendedFor"] == []
    assert utility["gated"] is False and utility["license"] == "Apache-2.0"
    optional = [row for row in image["downloads"] if row.get("componentId") == "prompt_upsampler"]
    assert len(optional) == 1
    row = optional[0]
    assert row["coRequisite"] is True and row["required"] == "soft"
    assert not row.get("default", False)
    for download in [row, utility["downloads"][0]]:
        assert download["repo"] == "black-forest-labs/flux-3-image-klein-pup"
        assert download["revision"] == "8b069751eb5dcab23829d9c5eccb470eb8b8a4ed"
        assert download["files"] == []
        assert download["estimatedSizeBytes"] == 18_839_746_673
    assert any(download.get("default") and not download.get("coRequisite") for download in image["downloads"])

# ── Qwen-Image 2.1 Turbo (sc-25907, epic 25899) ────────────────────────────────────────────────


def _qwen_image_2_1_turbo_entry(os_name: str = "macos") -> dict:
    """See [`_qwen_image_2_1_entry`]: narrowed to `os_name`, the MLX re-host view by default."""
    return _narrowed_for_os(
        next(
            model
            for model in _load_builtin_models_manifest()["models"]
            if model["id"] == "qwen_image_2_1_turbo"
        ),
        os_name,
    )


#: The Turbo snapshot the bf16 tier pins, and its EXACT byte total summed from the Hub API's
#: resolved blob sizes at that revision (`/api/models/Qwen/Qwen-Image-2.1-Turbo/revision/<sha>
#: ?blobs=true`, 32 files) — the same method that reproduces base's 33_134_949_212.
_QWEN_IMAGE_2_1_TURBO_REVISION = "fc13ba1986fcb905854dc8de2f52eee395f49b5b"
_QWEN_IMAGE_2_1_TURBO_BF16_BYTES = 32_493_327_348


def test_qwen_image_2_1_turbo_is_its_own_id_on_the_base_family_and_lora_pool():
    """E3/E9: a separate catalog id and recipe stamp, on base's family and LoRA family.

    *Mutation that reds this:* re-using base's `adapter`, or giving Turbo its own LoRA family.
    """
    turbo = _qwen_image_2_1_turbo_entry()
    base = _qwen_image_2_1_entry()
    assert turbo["family"] == base["family"] == "qwen-image-2-1"
    assert turbo["adapter"] == "qwen_image_2_1_turbo" != base["adapter"]
    assert turbo["loraCompatibility"] == base["loraCompatibility"]
    assert turbo["capabilities"] == base["capabilities"]
    assert turbo["supportsAlphaOutput"] is True


def test_qwen_image_2_1_turbo_defaults_are_the_distilled_operating_point():
    """8 steps, guidance 1.0, one 2048-square image, the `default` solver (which keeps the saved
    distilled sigmas) — and the 4-step floor the terminal step sweep (4/6/8/12/16, all coherent)
    measured as the lowest count that holds up.

    *Mutation that reds this:* copying base's 40-step default, base's `hardMinSteps: 2`, or
    restoring the pre-sweep engine floor of 1.
    """
    turbo = _qwen_image_2_1_turbo_entry()
    assert turbo["defaults"] == {
        "resolution": "2048x2048",
        "steps": 8,
        "guidanceScale": 1.0,
        "count": 1,
        "sampler": "default",
        "scheduler": "default",
    }
    assert turbo["limits"]["hardMinSteps"] == 4


def test_qwen_image_2_1_turbo_serves_base_request_envelope_verbatim():
    """E3: Turbo serves everything base serves — the same presets, count, free-size envelope,
    reference cap, solver menus and admission geometry (one descriptor under a second id).

    *Mutation that reds this:* dropping a preset, the reference cap or a scheduler from Turbo.
    """
    turbo = _qwen_image_2_1_turbo_entry()
    base = _qwen_image_2_1_entry()
    for key in (
        "resolutions",
        "count",
        "minDimension",
        "maxDimension",
        "requiresDimensionsMultipleOf",
        "maxReferenceAssets",
        "samplers",
        "schedulers",
    ):
        assert turbo["limits"][key] == base["limits"][key], key
    assert turbo["admissionGeometry"] == base["admissionGeometry"]
    assert turbo["ui"]["multiReference"] is True


#: The Turbo q8/q4 re-host as PUBLISHED (sc-25909): the revision and each tier's EXACT byte total,
#: summed over the 17 files under the tier's subdir from the Hub API at that revision.
_QWEN_IMAGE_2_1_TURBO_REHOST_REVISION = "9095dfbbb7e3edc753fbeb6bde8b92e0cf803912"
_QWEN_IMAGE_2_1_TURBO_PUBLISHED_TIER_BYTES = {"q8": 19_269_638_211, "q4": 12_239_197_415}


def test_qwen_image_2_1_turbo_ships_three_tiers_bf16_upstream_and_the_published_rehost():
    """E7: bf16 is the upstream Turbo snapshot at its pinned revision with its exact Hub byte
    total; q8/q4 are the SceneWorks re-host, PUBLISHED (sc-25909) at a real revision with no
    `pendingArtifact` flag, and q4 — the lightest installable tier, base's rule — is the default.

    *Mutation that reds this:* pointing bf16 at base's repo/revision, rounding its size, restoring
    the 40-zero placeholder or the flag, or leaving the default on bf16.
    """
    turbo = _qwen_image_2_1_turbo_entry()
    for os_name in _OSES:
        rows = _qwen_image_2_1_turbo_entry(os_name)["downloads"]
        assert [d.get("variant") for d in rows] == ["bf16", "q8", "q4"], os_name
        for row in rows:
            if row["variant"] in ("q8", "q4"):
                assert row["repo"] == _packed_tier_repo_for_os(
                    _unnarrowed("qwen_image_2_1_turbo"), "SceneWorks/qwen-image-2-1-turbo-mlx", os_name
                ), (os_name, row["variant"])
    # The published re-host facts below are the MLX re-host's (the macOS view).
    downloads = turbo["downloads"]
    by_variant = {d["variant"]: d for d in downloads}
    bf16 = by_variant["bf16"]
    assert bf16["repo"] == "Qwen/Qwen-Image-2.1-Turbo"
    assert bf16["revision"] == _QWEN_IMAGE_2_1_TURBO_REVISION
    assert bf16["files"] == []
    assert bf16["estimatedSizeBytes"] == _QWEN_IMAGE_2_1_TURBO_BF16_BYTES
    assert bf16["footprint"]["diskSizeBytes"] == _QWEN_IMAGE_2_1_TURBO_BF16_BYTES
    assert "pendingArtifact" not in bf16
    for tier in ("q8", "q4"):
        row = by_variant[tier]
        assert row["repo"] == "SceneWorks/qwen-image-2-1-turbo-mlx", tier
        assert row["files"] == [f"{tier}/*"], tier
        assert "pendingArtifact" not in row, f"{tier}: the flag left with the placeholder"
        assert row["revision"] == _QWEN_IMAGE_2_1_TURBO_REHOST_REVISION, tier
    # Nothing has been measured for Turbo on any backend: no tier claims a memory footprint.
    for row in downloads:
        assert row["footprint"]["residentMemoryBytes"] is None
        assert row["footprint"]["peakMemoryBytes"] is None
    assert by_variant["q4"].get("default") is True
    assert by_variant["q8"].get("default") is not True
    assert bf16.get("default") is not True


def test_qwen_image_2_1_turbo_defaults_to_its_lightest_installable_tier():
    """Base's rule, applied to Turbo: the default is the lightest tier that can actually be
    fetched — q4, now that the re-host is published."""
    downloads = _qwen_image_2_1_turbo_entry()["downloads"]
    installable = [
        d
        for d in downloads
        if d.get("pendingArtifact") is not True and d.get("variant") in _TIER_ORDER
    ]
    assert installable
    lightest = min(installable, key=lambda d: _TIER_ORDER.index(d["variant"]))
    chosen = next((d for d in installable if d.get("default") is True), None)
    assert chosen is not None and chosen["variant"] == lightest["variant"]


def test_qwen_image_2_1_turbo_tier_download_sizes_are_measured_from_the_published_blobs():
    """The q8/q4 sizes are the EXACT published totals at the pinned revision — measured, not
    derived — and they are cross-checked against the derivation the rows carried while pending:
    `derived::tier_tree_bytes(Variant::Turbo, tier)`'s weight files (the engine's packed-weight
    arithmetic over the Turbo release's file sizes) plus the non-weight files base's published
    tiers carried above their own derived weights. Both tiers sit the SAME distance below that
    derivation, so the packed-weight arithmetic is exact and only the non-weight files differ.

    *Mutation that reds this:* restoring the derived 19_274_084_247 / 12_243_643_451, copying
    base's published q8/q4 totals onto Turbo (E10), or rounding a tier's size.
    """
    group_size = 64
    dit_linear = 7_115_112_448
    lm_linear = 6_945_767_424

    def packed(params: int, bits: int) -> int:
        return params * bits // 8 + (params // group_size) * 4

    def tree(text_encoder: int, vae: int, bits: int) -> int:
        transformer = 9_968_332_504 + 4_261_951_904
        return (
            transformer
            - dit_linear * 2
            + packed(dit_linear, bits)
            + text_encoder
            - lm_linear * 2
            + packed(lm_linear, bits)
            + vae
        )

    base_text_encoder = 4_998_056_552 + 4_915_962_464 + 4_915_962_496 + 2_704_357_976
    by_variant = {d["variant"]: d for d in _qwen_image_2_1_turbo_entry()["downloads"]}
    residues = set()
    for tier, bits in (("q8", 8), ("q4", 4)):
        measured = _QWEN_IMAGE_2_1_TURBO_PUBLISHED_TIER_BYTES[tier]
        assert by_variant[tier]["estimatedSizeBytes"] == measured, tier
        assert by_variant[tier]["footprint"]["diskSizeBytes"] == measured, tier
        assert measured != _QWEN_IMAGE_2_1_PUBLISHED_TIER_BYTES[tier], tier
        base_non_weight = _QWEN_IMAGE_2_1_PRE_NOTICE_TIER_BYTES[tier] - tree(
            base_text_encoder, 1_350_989_512, bits
        )
        derived = tree(17_534_340_584, 675_508_656, bits) + base_non_weight
        residues.add(derived - measured)
    # 4_446_036 B on BOTH tiers: one constant, so no weight file is other than its tier claims.
    assert residues == {4_446_036}, residues

    sizes = [by_variant[t]["estimatedSizeBytes"] for t in ("q4", "q8", "bf16")]
    assert sizes == sorted(sizes), f"a denser tier must be larger: {sizes}"


def test_qwen_image_2_1_turbo_floors_are_turbos_own_derivation():
    """E10: the MLX floors follow Turbo's derived default-path peak — base's less the halved bf16
    VAE (0.63 GiB) — under the same ceil(GiB x 1.25) rule; the Candle floors are the same
    arithmetic as base's because Candle holds both VAEs at its compute width. No measured key.
    (The Rust test `qwen_image_2_1_turbo_every_floor_key_the_ui_reads_has_a_worker_source` pins
    the MLX side to the linked accessor itself.)

    *Mutation that reds this:* copying base's MLX floors (44/29/21) onto Turbo.
    """
    turbo = _qwen_image_2_1_turbo_entry()
    base_peaks = {"bf16": 34.98, "q8": 22.71, "q4": 16.16}
    vae_saving_gib = (1_350_961_616 - 675_480_808) / 2**30
    for tier, base_peak in base_peaks.items():
        derived = math.ceil((base_peak - vae_saving_gib) * 1.25)
        assert turbo["mlx"]["minMemoryGbByTier"][tier] == derived, tier
    assert (
        turbo["mlx"]["minMemoryGbByTier"] != _qwen_image_2_1_entry()["mlx"]["minMemoryGbByTier"]
    )
    assert turbo["candle"]["minMemoryGbByTier"] == {"bf16": 45, "q8": 30, "q4": 21}
    for backend in ("mlx", "candle"):
        block = turbo[backend]
        assert block["minMemoryGb"] == block["minMemoryGbByTier"]["bf16"]
        for key in (
            "vramGbByTier",
            "sequentialPeakGb",
            "measured",
            "calibrations",
            "stagedMinMemoryGbByTier",
        ):
            assert key not in block, f"{backend}.{key}"


def test_qwen_image_2_1_turbo_contracts_carry_turbos_own_fingerprints():
    """E10: each lane's request-owned contract names the Turbo provider id and Turbo's own
    calibration fingerprint — a record built for base can never satisfy Turbo's handshake.

    *Mutation that reds this:* leaving a base fingerprint on a Turbo contract row.
    """
    turbo = _qwen_image_2_1_turbo_entry()
    expected = {
        "mlx": "qwen-image-2-1-turbo-mlx-derived-2026-10-13-v1",
        "candle": "qwen-image-2-1-turbo-candle-derived-2026-10-13-v1",
    }
    base = _qwen_image_2_1_entry()
    for backend, fingerprint in expected.items():
        contract = turbo[backend]["memoryStrategyContract"]
        assert contract["provider"] == "qwen_image_2_1_turbo"
        rows = contract["implementations"]
        assert rows and all(row["fingerprint"] == fingerprint for row in rows), backend
        base_rows = base[backend]["memoryStrategyContract"]["implementations"]
        assert [row["rung"] for row in rows] == [row["rung"] for row in base_rows], backend


def test_qwen_image_2_1_turbo_carries_the_same_licence_gate_pinned_to_turbo():
    """E8: the same credential-free acknowledgment gate as base, the non-commercial flag, a notice
    that names Turbo (the LICENSE is byte-identical to base's), and a URL pinned to Turbo's
    revision.

    *Mutation that reds this:* dropping `requiresLicenseAcknowledgment`, or pointing the URL at
    base's repo.
    """
    turbo = _qwen_image_2_1_turbo_entry()
    assert turbo["gated"] is False
    assert turbo["requiresLicenseAcknowledgment"] is True
    assert turbo["nonCommercial"] is True
    assert turbo["licenseUrl"] == (
        "https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/"
        f"{_QWEN_IMAGE_2_1_TURBO_REVISION}/LICENSE"
    )
    notice = turbo["licenseNotice"]
    assert "Qwen-Image 2.1 Turbo" in notice
    assert "Qwen RESEARCH LICENSE AGREEMENT" in notice
    assert "NOTICE" in notice and "SHA256SUMS" in notice and "CHANGES.md" in notice


def test_qwen_image_2_1_turbo_ui_states_the_schedule_semantics():
    """The UI-facing text says what an off-8 step count and a curated scheduler do to the
    distilled schedule, because both are legal and neither is the distilled curve."""
    description = _qwen_image_2_1_turbo_entry()["ui"]["description"]
    assert "8 steps" in description
    assert "resample" in description
    assert "scheduler other than Default replaces it" in description


def test_qwen_image_2_1_turbo_description_claims_only_the_evidenced_backends():
    """Turbo's CUDA evidence is bf16-only; q8/q4 have been run on MLX alone. The description must
    not claim every tier runs on both backends.

    *Mutation that reds this:* restoring "install and run on both backends".
    """
    description = _qwen_image_2_1_turbo_entry()["ui"]["description"]
    assert "run on both backends" not in description
    assert "bf16 runs on both backends" in description
    assert "Q8 and Q4 tiers are verified on Apple Silicon (MLX)" in description


def test_minimax_h3_managed_veda_predictor_exact_identity_and_soft_policy():
    models = {model["id"]: model for model in _load_builtin_models_manifest()["models"]}
    for model_id in ("minimax_h3", "minimax_h3_ref"):
        rows = [row for row in models[model_id]["downloads"] if row.get("componentId") == "veda_predictor"]
        assert len(rows) == 1
        row = rows[0]
        assert row["repo"] == "Veda-Sparse/Minimax-H3-T2VA-Veda-8NFE-600Step-Preview"
        assert row["revision"] == "9a1fd3a41b4a754a7886e64e82edbddf599fd1bd"
        assert row["files"] == ["minimax_h3_t2va_veda_8nfe_600step_preview_fp8.safetensors"]
        assert row["expectedSizeBytes"] == 275415648
        assert row["expectedSha256"] == "2a8d8845c5342756a2781e8e69563940e4bb573c9a40ebb534915ff8fd76573a"
        assert row["coRequisite"] is True and row["required"] == "soft"
        assert set(row["platforms"]) == {"macos", "windows", "linux"}


def test_managed_file_schema_rejects_partial_or_unpinned_identity():
    schema = _load_schema(SCHEMA_PATH)
    manifest = _load_builtin_models_manifest()
    model = next(model for model in manifest["models"] if model["id"] == "minimax_h3")
    index = next(index for index, row in enumerate(model["downloads"]) if row.get("componentId") == "veda_predictor")
    for key, value in (("expectedSha256", "wrong"), ("expectedSizeBytes", 0), ("revision", "main"), ("files", ["*.safetensors"])):
        invalid = copy.deepcopy(manifest)
        next(model for model in invalid["models"] if model["id"] == "minimax_h3")["downloads"][index][key] = value
        assert list(jsonschema.Draft202012Validator(schema).iter_errors(invalid)), key
    for key in ("expectedSha256", "expectedSizeBytes", "revision"):
        invalid = copy.deepcopy(manifest)
        del next(model for model in invalid["models"] if model["id"] == "minimax_h3")["downloads"][index][key]
        assert list(jsonschema.Draft202012Validator(schema).iter_errors(invalid)), key


def test_managed_file_schema_reader_is_utf8_under_a_windows_default(tmp_path, monkeypatch):
    schema = _load_schema(SCHEMA_PATH)
    schema["title"] = "许可"
    fixture = tmp_path / "non-ascii-schema.json"
    fixture.write_text(json.dumps(schema, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setitem(globals(), "SCHEMA_PATH", fixture)
    native_read_text = Path.read_text

    def windows_default(path, *args, **kwargs):
        if path == fixture and not args and kwargs.get("encoding") is None:
            kwargs["encoding"] = "cp1252"
        return native_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", windows_default)
    # Execute the real identity audit, not only the already-correct generic loader.
    test_managed_file_schema_rejects_partial_or_unpinned_identity()


def test_flux3_base_and_distilled_have_separate_defaults_and_adapter_identity():
    models = {row["id"]: row for row in _load_builtin_models_manifest()["models"]}
    base = models["flux3_klein_base"]
    distilled = models["flux3_klein"]
    assert base["family"] == distilled["family"] == "flux3"
    assert base["defaults"]["steps"] == 50
    assert base["defaults"]["guidanceScale"] == 3.5
    assert distilled["defaults"]["steps"] == 16
    assert distilled["defaults"]["guidanceScale"] == 0
    # The product's established polarity: absence means both controls are supported.
    assert base["image"].get("supportsGuidance", True) is True
    assert base["image"].get("supportsNegativePrompt", True) is True
    assert distilled["image"]["supportsGuidance"] is False
    assert distilled["image"]["supportsNegativePrompt"] is False
    for model, repo, revision in [
        (base, "black-forest-labs/flux-3-image-klein-base", "1469d27cfb9bb1bd81d3a93f5a023b39dbf136e4"),
        (distilled, "black-forest-labs/flux-3-image-klein", "8454017f9ebaada30c998fccd9f67a80c7580f68"),
    ]:
        primary = next(row for row in model["downloads"] if row.get("default"))
        assert primary["repo"] == repo
        assert primary["revision"] == revision
        assert model["paths"]["model"] == "${HF_CACHE}/" + repo
        assert model["loraCompatibility"]["families"] == ["flux3"]
        assert model["loraCompatibility"]["baseModel"] == repo
        assert model["loraCompatibility"]["baseRevision"] == revision
        assert model["loraCompatibility"]["adapterKinds"] == ["lora"]
        assert model["gated"] is True
        assert model["credentialHost"] == "huggingface.co"
    assert base["downloads"][0]["files"] == []
    proof = json.loads((ROOT / "tests/fixtures/flux3-base-hub-metadata.json").read_text(encoding="utf-8"))
    assert proof["repository"] == base["downloads"][0]["repo"]
    assert proof["revision"] == base["downloads"][0]["revision"]
    assert len(proof["files"]) == proof["repository_file_count"] == 39
    assert any(row["rfilename"].startswith("variants/") for row in proof["files"])
    size = sum(row["size"] for row in proof["files"])
    assert size == proof["repository_size_bytes"] == 43229093855
    assert base["downloads"][0]["estimatedSizeBytes"] == size
    assert base["downloads"][0]["footprint"]["diskSizeBytes"] == size
    rows = [row for row in base["downloads"] if not row.get("coRequisite")]
    primary = [row for row in rows if "localDerivation" not in row]
    assert [row["variant"] for row in primary] == ["bf16", "fp8r", "nvfp4"]
    # Public metadata proves paths and claimed sizes, NOT downloaded weight bytes. The converted
    # q4/q8 rows exist only because genuine local base conversions (sc-26243) supplied their own
    # size/hash pins, recorded in the artifact-prerequisite inventory's `activated` evidence.
    derived = [row for row in rows if "localDerivation" in row]
    assert sorted((row["variant"], tuple(row["platforms"]), row["localDerivation"]["conversion"]) for row in derived) == sorted([
        ("q8", ("windows", "linux"), "flux3-candle-ggml-q8_0-v1"),
        ("q4", ("windows", "linux"), "flux3-candle-ggml-q4_1-v1"),
        ("q8", ("macos",), "flux3-mlx-affine-q8-g64-v1"),
        ("q4", ("macos",), "flux3-mlx-affine-q4-g64-v1"),
    ])
    activated = {
        record["conversion"]: record
        for record in json.loads(
            (ROOT / "docs/testing/sc-26243-terminal-artifact-prerequisites.json").read_text(encoding="utf-8")
        )["activated"]
    }
    for row in derived:
        conversion = row["localDerivation"]
        record = activated[conversion["conversion"]]
        assert conversion["fromVariant"] == "bf16" and conversion["weightsFile"] == "model.safetensors"
        assert conversion["weightsBytes"] == record["weightsBytes"]
        assert conversion["weightsSha256"] == record["weightsSha256"]
        assert row["repo"] == proof["repository"] and row["revision"] == proof["revision"]
        assert row["files"] == [] and row["estimatedSizeBytes"] == size
        assert row["footprint"]["diskSizeBytes"] > size + conversion["weightsBytes"]
    metadata_paths = {row["rfilename"] for row in proof["files"]}
    for row in primary:
        assert row["repo"] == proof["repository"] and row["revision"] == proof["revision"]
        assert row["files"] == [] and row["estimatedSizeBytes"] == size
        assert row["footprint"]["residentMemoryBytes"] is None
        assert row["footprint"]["peakMemoryBytes"] is None
        if row["variant"] != "bf16":
            assert row["platforms"] == ["windows", "linux"]
            for name in ["config.json", "hf_quant_config.json", "manifest.json", "model.safetensors"]:
                assert f"variants/{row['variant']}/{name}" in metadata_paths
    assert all("localDerivation" not in row for row in primary)


def test_flux3_both_checkpoints_declare_the_owned_reference_editing_surface():
    models = {row["id"]: row for row in _load_builtin_models_manifest()["models"]}
    for model_id in ["flux3_klein", "flux3_klein_base"]:
        model = models[model_id]
        assert set(model["capabilities"]) >= {"text_to_image", "edit_image", "image_to_image", "character_image"}
        assert model["limits"]["maxReferenceAssets"] == 10
        assert model["limits"]["minDimension"] == 64  # plain T2I; references use the family parser's 16px floor
        assert model["limits"]["maxDimension"] == 4096
        assert model["limits"]["requiresDimensionsMultipleOf"] == 16
        assert model["ui"]["hideReferenceStrength"] is True
        assert model["ui"]["promptEnhance"] is True


# ---------------------------------------------------------------------------------------------
# SW-7202 — NO PLACEHOLDER PINS gate. While the fully quantized tiers await publication, the
# manifest carries placeholder revisions (`7202` + zeros + a digit) and `PENDING-SW-7202` markers.
# Both are valid-looking to every other check, so this test fails until each one is replaced by the
# real publication commit: nothing merges to main with a placeholder pin.
# ---------------------------------------------------------------------------------------------

_PLACEHOLDER_REVISION_RE = re.compile(r"^72020+[0-9a-f]?$")
_PENDING_MARKER = "PENDING-SW-7202"
_PENDING_MARKER_SCAN_PATHS = (
    ROOT / "config" / "manifests",
    ROOT / "scripts" / "ci" / "qwen38_describer_provision.py",
)


def _placeholder_revisions(node, path="$"):
    if isinstance(node, dict):
        for key, value in node.items():
            child = f"{path}.{key}"
            if key == "revision" and isinstance(value, str) and _PLACEHOLDER_REVISION_RE.fullmatch(value):
                yield child, value
            yield from _placeholder_revisions(value, child)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _placeholder_revisions(value, f"{path}[{index}]")


def _pending_marker_hits():
    files = []
    for root in _PENDING_MARKER_SCAN_PATHS:
        files.extend(sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else [root])
    for file in files:
        for line_number, line in enumerate(file.read_text(errors="ignore").splitlines(), 1):
            if _PENDING_MARKER in line:
                yield f"{file.relative_to(ROOT)}:{line_number}"


def test_placeholder_revision_pattern_matches_only_placeholders():
    assert _PLACEHOLDER_REVISION_RE.fullmatch("7202000000000000000000000000000000000003")
    assert not _PLACEHOLDER_REVISION_RE.fullmatch(_PE_REVISION)
    assert not _PLACEHOLDER_REVISION_RE.fullmatch("7202abc000000000000000000000000000000003")


def test_no_placeholder_pins_in_the_shipped_manifest():
    """NO PLACEHOLDER PINS gate (SW-7202): fails while any manifest revision is a `7202000…000N`
    placeholder or any `PENDING-SW-7202` marker remains in config/manifests or the describer
    provisioning script. Replace them with the publication commits; never relax this test."""
    revisions = [
        f"{model['id']}{path}={value}"
        for model in _load_builtin_models_manifest()["models"]
        for path, value in _placeholder_revisions(model)
    ]
    markers = list(_pending_marker_hits())
    assert not revisions and not markers, (
        "placeholder pins must be replaced by real publication commits before merging to main:\n"
        + "\n".join(["placeholder revisions:", *revisions, f"{_PENDING_MARKER} markers:", *markers])
    )
