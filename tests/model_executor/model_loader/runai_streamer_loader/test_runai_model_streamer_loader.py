# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
import shutil
import types
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from huggingface_hub.utils import filter_repo_objects
from safetensors.torch import load_file, save_file
from transformers import GPT2Config

from tests.utils import create_new_process_for_each_test
from vllm import SamplingParams
from vllm.config import ModelConfig
from vllm.config.load import LoadConfig
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.model_loader import runai_streamer_loader as rsl
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.transformers_utils.repo_utils import hf_api
from vllm.utils.mem_constants import GiB_bytes

load_format = "runai_streamer"
test_model = "openai-community/gpt2"
# TODO(amacaskill): Replace with a GKE owned GCS bucket.
test_gcs_model = "gs://vertex-model-garden-public-us/codegemma/codegemma-2b/"

prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]
# Create a sampling params object.
sampling_params = SamplingParams(temperature=0.8, top_p=0.95, seed=0)


def get_runai_model_loader():
    load_config = LoadConfig(load_format=load_format)
    return get_model_loader(load_config)


def test_get_model_loader_with_runai_flag():
    model_loader = get_runai_model_loader()
    assert model_loader.__class__.__name__ == "RunaiModelStreamerLoader"


def test_checkpoint_selection_hook_is_optional_for_model_detection():
    from vllm.model_executor.models.interfaces import SupportsMultiModal
    from vllm.model_executor.models.interfaces_base import (
        VllmModel,
        is_text_generation_model,
    )

    class ModelWithoutHook(torch.nn.Module):
        def __init__(self, vllm_config, prefix=""):
            super().__init__()

        def embed_input_ids(self, input_ids):
            return input_ids

        def forward(self, input_ids, positions):
            return input_ids

        def compute_logits(self, hidden_states):
            return hidden_states

    assert is_text_generation_model(ModelWithoutHook)
    assert is_text_generation_model(ModelWithoutHook(None))

    class ModelWithDefaultRule(ModelWithoutHook, VllmModel):
        pass

    assert not ModelWithDefaultRule(None).is_unused_checkpoint_weight("any.weight")

    # Structural models do not inherit the protocol's optional default hook.
    for names in ([], ["language_model"]):
        model = torch.nn.Module()
        model.language_model = ModelWithoutHook(None)
        model._language_model_names = names
        assert SupportsMultiModal.get_language_model(model) is model.language_model


def test_runai_model_loader_download_files(vllm_runner):
    with vllm_runner(test_model, load_format=load_format) as llm:
        deserialized_outputs = llm.generate(prompts, sampling_params)
        assert deserialized_outputs


def test_runai_loads_d3_decision_readout(vllm_runner):
    """The 255 code logits depend on the separate, prefixed readout weights."""
    logits = []
    for fmt in ("safetensors", "runai_streamer"):
        with vllm_runner(
            "vllm-sr/d3-edge",
            revision="bee5e872f75b9c5d1405767bf244a6948b95c0af",
            runner="pooling",
            load_format=fmt,
            dtype="bfloat16",
            max_model_len=512,
            max_num_seqs=2,
            enforce_eager=True,
            limit_mm_per_prompt={"image": 0, "video": 0},
        ) as runner:
            logits.append(torch.tensor(runner.classify(["The order arrived damaged."])))
    assert logits[0].shape == (1, 255)
    torch.testing.assert_close(logits[1], logits[0], atol=1e-3, rtol=1e-3)


# In-process MTP compilation must not retain GPU resources in the pytest worker.
@create_new_process_for_each_test("spawn")
def test_runai_mtp_real_checkpoint(vllm_runner, tmp_path, monkeypatch):
    """Skip main-only shards without changing a real MTP model's generation."""
    from vllm.models.qwen3_5 import Qwen3_5MTP
    from vllm.platforms import current_platform
    from vllm.transformers_utils.repo_utils import hf_api
    from vllm.v1.metrics.reader import Counter

    if not current_platform.is_cuda_alike():
        pytest.skip("MTP serving requires CUDA or ROCm")

    checkpoint = tmp_path / "checkpoint"
    hf_api().snapshot_download(
        repo_id="Qwen/Qwen3.5-0.8B-Base", local_dir=str(checkpoint)
    )
    original_files = list(checkpoint.glob("*.safetensors"))
    tensors = {}
    for path in original_files:
        tensors.update(load_file(path))
    # Reshard real, unmodified weights so selection cannot pass vacuously on
    # the published single mixed file. This predicate needs no model state.
    selector = Qwen3_5MTP.__new__(Qwen3_5MTP)  # type: ignore[type-abstract]
    main: dict[str, torch.Tensor] = {}
    draft: dict[str, torch.Tensor] = {}
    for name, tensor in tensors.items():
        (main if selector.is_unused_checkpoint_weight(name) else draft)[name] = tensor
    assert main and draft
    files = [checkpoint / "main.safetensors", checkpoint / "draft.safetensors"]
    for path, contents in zip(files, (main, draft)):
        save_file(contents, path, metadata={"format": "pt"})
    for path in original_files:
        path.unlink()
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    name: path.name
                    for path, data in zip(files, (main, draft))
                    for name in data
                }
            }
        )
    )
    del tensors, main, draft

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    opened = []
    real_stream = rsl.runai_safetensors_weights_iterator

    def stream(paths, *args):
        opened.append(list(paths))
        yield from real_stream(paths, *args)

    monkeypatch.setattr(rsl, "runai_safetensors_weights_iterator", stream)
    results = []
    for load_format in ("auto", "runai_streamer"):
        with vllm_runner(
            str(checkpoint),
            load_format=load_format,
            block_size=None,
            enable_chunked_prefill=True,
            disable_log_stats=False,
            limit_mm_per_prompt={"image": 0, "video": 0},
            speculative_config={"method": "mtp", "num_speculative_tokens": 1},
        ) as runner:
            outputs = runner.generate_greedy(prompts, max_tokens=32)
            results.append(outputs)
            accepted = next(
                m.value
                for m in runner.llm.get_metrics()
                if isinstance(m, Counter)
                and m.name == "vllm:spec_decode_num_accepted_tokens"
            )
            assert accepted > 0
    assert len(opened) == 2
    assert set(opened[0]) == {str(path) for path in files}
    assert opened[1] == [str(files[1])]
    matches = sum(a == b for a, b in zip(*results))
    assert matches >= 3, "RunAI MTP generation diverged from the Default loader"


@pytest.mark.skip(
    reason="Temporarily disabled due to GCS access issues. "
    "TODO: Re-enable this test once the underlying issue is resolved."
)
def test_runai_model_loader_download_files_gcs(
    vllm_runner, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "fake-project")
    monkeypatch.setenv("RUNAI_STREAMER_GCS_USE_ANONYMOUS_CREDENTIALS", "true")
    monkeypatch.setenv(
        "CLOUD_STORAGE_EMULATOR_ENDPOINT", "https://storage.googleapis.com"
    )
    with vllm_runner(test_gcs_model, load_format=load_format) as llm:
        deserialized_outputs = llm.generate(prompts, sampling_params)
        assert deserialized_outputs


@pytest.fixture
def model_config(tmp_path):
    GPT2Config(n_layer=1, n_head=2, n_embd=8).save_pretrained(tmp_path)
    return ModelConfig(model=str(tmp_path), dtype="float32", skip_tokenizer_init=True)


def _runai_loader(extra):
    return rsl.RunaiModelStreamerLoader(
        LoadConfig(load_format="runai_streamer", model_loader_extra_config=extra)
    )


@pytest.mark.parametrize(
    "extra, match",
    [
        ({"typo_key": 1}, "Unexpected extra config"),
        ({"distributed": "yes"}, "distributed must be a bool"),
        ({"concurrency": "16"}, "concurrency must be a positive integer"),
        ({"concurrency": -1}, "concurrency must be a positive integer"),
    ],
)
def test_runai_rejects_invalid_extra_config(extra, match):
    # The loader used to silently drop unknown keys / wrong types / negatives.
    with pytest.raises(ValueError, match=match):
        _runai_loader(extra)


def test_runai_accepts_valid_extra_config():
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("RUNAI_STREAMER_CONCURRENCY", None)
        os.environ.pop("RUNAI_STREAMER_MEMORY_LIMIT", None)
        loader = _runai_loader(
            {"distributed": True, "concurrency": 16, "memory_limit": 1024}
        )
        assert loader._is_distributed is True
        assert os.environ["RUNAI_STREAMER_CONCURRENCY"] == "16"
        assert os.environ["RUNAI_STREAMER_MEMORY_LIMIT"] == "1024"


def test_runai_invalid_extra_config_leaves_environ_untouched():
    # A later invalid key must not leave an earlier valid key applied to
    # os.environ (all values are validated before any global mutation).
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("RUNAI_STREAMER_CONCURRENCY", None)
        with pytest.raises(ValueError, match="memory_limit must be an integer >= -1"):
            _runai_loader({"concurrency": 16, "memory_limit": -5})
        assert "RUNAI_STREAMER_CONCURRENCY" not in os.environ


def test_runai_sidecar_in_same_checkpoint_has_one_owner(tmp_path, model_config):
    model = torch.nn.Module()
    model.secondary_weights = [
        DefaultModelLoader.Source(
            model_config.model,
            None,
            prefix="head.",
            allow_patterns_overrides=["readout.safetensors"],
        )
    ]
    checkpoint = tmp_path / "weights"
    checkpoint.mkdir()
    model_config.model_weights = str(checkpoint)
    save_file({"backbone": torch.tensor([1])}, checkpoint / "model.safetensors")
    save_file({"weight": torch.tensor([2])}, checkpoint / "readout.safetensors")
    weights = _runai_loader({}).get_all_weights(model_config, model)
    assert [(n, t.item()) for n, t in weights] == [("backbone", 1), ("head.weight", 2)]


@pytest.mark.parametrize("selection", ["draft", "unadapted", "reject_all"])
def test_runai_selects_shards_before_streaming(tmp_path, monkeypatch, selection):
    """Unused shards must not reach RunAI; mixed shards retain their tensors."""
    contents = [
        {"main.weight": torch.tensor([1.0])},
        {"main.bias": torch.tensor([2.0]), "draft.weight": torch.tensor([3.0])},
        {"draft.bias": torch.tensor([4.0])},
    ]
    files = []
    for i, tensors in enumerate(contents):
        path = str(tmp_path / f"part-{i}.safetensors")
        save_file(tensors, path)
        files.append(path)

    opened = []
    real_stream = rsl.runai_safetensors_weights_iterator

    def stream(paths, *args):
        opened.extend(paths)
        yield from real_stream(paths, *args)

    monkeypatch.setattr(rsl, "runai_safetensors_weights_iterator", stream)
    model = torch.nn.Module()
    if selection == "draft":
        model.is_unused_checkpoint_weight = lambda name: not name.startswith("draft.")
    elif selection == "reject_all":
        model.is_unused_checkpoint_weight = lambda name: True
    config = types.SimpleNamespace(model=str(tmp_path), model_weights="", revision=None)
    loaded = dict(_runai_loader({}).get_all_weights(config, model))

    expected = files[1:] if selection == "draft" else files
    assert sorted(opened) == expected
    assert set(loaded) == {
        name
        for tensors in (contents[1:] if selection == "draft" else contents)
        for name in tensors
    }
    for name, tensor in {**contents[1], **contents[2]}.items():
        torch.testing.assert_close(loaded[name], tensor)


@pytest.mark.parametrize(
    "patterns,expected",
    [(["model*.safetensors"], "target"), (["mtp.safetensors"], "draft")],
    ids=["target", "draft"],
)
def test_runai_reads_only_the_files_the_model_names(tmp_path, patterns, expected):
    contents = {
        "target": {"layers.0.weight": torch.tensor([1.0])},
        "draft": {"layers.1.post_attention_layernorm.weight": torch.tensor([2.0])},
    }
    names = {"target": "model-00001-of-00001.safetensors", "draft": "mtp.safetensors"}
    for kind, name in names.items():
        save_file(contents[kind], str(tmp_path / name))
    model = torch.nn.Module()
    model.allow_patterns_overrides = patterns
    config = types.SimpleNamespace(model=str(tmp_path), model_weights="", revision=None)

    loaded = dict(_runai_loader({}).get_all_weights(config, model))

    assert set(loaded) == set(contents[expected])


def test_runai_refuses_allow_patterns_that_match_no_file(tmp_path):
    save_file({"w": torch.tensor([1.0])}, str(tmp_path / "model.safetensors"))
    model = torch.nn.Module()
    model.allow_patterns_overrides = ["mtp.safetensors"]
    config = types.SimpleNamespace(model=str(tmp_path), model_weights="", revision=None)

    with pytest.raises(RuntimeError, match="allow_patterns_overrides"):
        list(_runai_loader({}).get_all_weights(config, model))


@pytest.mark.parametrize(
    "storage", ["local", "cold_hub", "warm_hub", "indexed_hub", "object"]
)
def test_runai_nested_source_patterns(tmp_path, model_config, monkeypatch, storage):
    repo = tmp_path / "repo"
    snapshot = tmp_path / "snapshot"
    files = {
        "tower/transformer/part.safetensors": "q",
        "tower/vision_encoder/part.safetensors": "v",
        "tower/mtp.safetensors": "draft",
        "tower/ignored/part.safetensors": "wrong",
        "tower/transformer/deeper/part.safetensors": "wrong_depth",
        "transformer/part.safetensors": "wrong_root",
    }
    for i, (name, key) in enumerate(files.items()):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        save_file({key: torch.tensor([i])}, repo / name)
    source = str(repo)
    patterns = ["[tv]*er/*.safetensors", "**/mtp.safetensors"]
    if storage.endswith("hub"):
        source = f"org/{storage}"
        api = hf_api()
        if storage == "warm_hub":
            shutil.copytree(repo, snapshot)
        if storage == "indexed_hub":
            patterns = None

            def fetch_index(repo_id, filename, *, revision, subfolder, **kwargs):
                assert (repo_id, revision, subfolder) == (source, "pinned", "tower")
                index = repo / subfolder / filename
                index.write_text(
                    json.dumps(
                        {
                            "weight_map": {
                                "q": "transformer/part.safetensors",
                                "v": "vision_encoder/part.safetensors",
                            }
                        }
                    )
                )
                return str(index)

            monkeypatch.setattr(api, "hf_hub_download", fetch_index)

        def resolve(repo_id, *, revision, **kwargs):
            assert (repo_id, revision) == (source, "branch")
            return "pinned"

        def list_files(repo_id, *, revision, repo_type, token):
            assert (repo_id, revision, repo_type) == (source, "pinned", "model")
            return list(files)

        def download(repo_id, *, allow_patterns, revision, **kwargs):
            assert (repo_id, revision) == (source, "pinned")
            fetched = list(filter_repo_objects(files, allow_patterns=allow_patterns))
            assert {files[f] for f in fetched} == {"q", "v", "draft"}
            for name in fetched:
                (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(repo / name, snapshot / name)
            return str(snapshot)

        monkeypatch.setattr(api, "resolve_revision", resolve)
        monkeypatch.setattr(api, "list_repo_files", list_files)
        monkeypatch.setattr(api, "snapshot_download", download)
    elif storage == "object":
        from runai_model_streamer import FileStreamer

        source = "s3://bucket/model"
        monkeypatch.setattr(
            FileStreamer,
            "list_files",
            lambda fs, prefix, **kw: [
                (f"{source}/{f}", 8)
                for f in files
                if f"{source}/{f}".startswith(prefix)
            ],
        )
        stream = rsl.runai_safetensors_weights_iterator

        def from_object(paths, *args):
            return stream([p.replace(source, str(repo), 1) for p in paths], *args)

        monkeypatch.setattr(rsl, "runai_safetensors_weights_iterator", from_object)
    (tmp_path / "primary").mkdir()
    save_file({"main": torch.tensor([4])}, tmp_path / "primary" / "model.safetensors")
    model = torch.nn.Module()
    model.allow_patterns_overrides = ["primary/*.safetensors"]
    model.secondary_weights = [
        DefaultModelLoader.Source(
            source,
            "branch",
            subfolder="tower",
            prefix="encoder.",
            allow_patterns_overrides=patterns,
        )
    ]
    loaded = _runai_loader({}).get_all_weights(model_config, model)
    assert sorted((n, t.item()) for n, t in loaded) == [
        ("encoder.draft", 2),
        ("encoder.q", 0),
        ("encoder.v", 1),
        ("main", 4),
    ]


@pytest.mark.parametrize("index_kind", ["valid", "missing_shard", "stale", "shape"])
def test_runai_verifies_alternate_and_keeps_unindexed_weights(
    tmp_path, model_config, index_kind
):
    nested = "tensors/part.safetensors"
    (tmp_path / "tensors").mkdir()
    save_file({"a": torch.tensor([1]), "b": torch.tensor([3])}, tmp_path / nested)
    save_file({"extra": torch.tensor([2])}, tmp_path / "extra.safetensors")
    duplicate = torch.tensor([1, 1]) if index_kind == "shape" else torch.tensor([1])
    save_file({"a": duplicate}, tmp_path / "model.safetensors")
    index = {"a": nested, "b": nested}
    if index_kind == "missing_shard":
        index["c"] = "missing.safetensors"
    elif index_kind == "stale":
        index["c"] = nested
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )
    loaded = _runai_loader({}).get_all_weights(model_config, torch.nn.Module())
    weights = sorted((name, tensor.tolist()) for name, tensor in loaded)
    expected = [("a", [1]), ("b", [3]), ("extra", [2])]
    if index_kind != "valid":
        expected.append(("a", duplicate.tolist()))
    assert weights == sorted(expected)


def _check_distributed_selection(rank, directory, scenario):
    torch.distributed.init_process_group(
        "gloo",
        init_method=(directory / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    root = "s3://bucket/weights"
    if scenario == "different_roots":
        mount = directory / str(rank)
        mount.mkdir()
        for name in ("main.safetensors", "draft.safetensors"):
            (mount / name).hardlink_to(directory / name)
        root = str(mount)
    files = [root + "/main.safetensors", root + "/draft.safetensors"]

    def pull_files(source, destination, **kwargs):
        if scenario == "metadata_failure" and rank == 1:
            raise OSError("Index temporarily unavailable")
        (Path(destination) / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "main.weight": "main.safetensors",
                        "draft.weight": "draft.safetensors",
                    }
                }
            )
        )

    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            listing = files[::-1] if rank and scenario == "different_order" else files
            monkeypatch.setattr(rsl, "list_safetensors", lambda path: listing)
            monkeypatch.setattr(rsl, "runai_pull_files", pull_files)
            read_headers = rsl._get_checkpoint_headers
            monkeypatch.setattr(
                rsl,
                "_get_checkpoint_headers",
                lambda paths: read_headers(
                    [str(directory / Path(p).name) for p in paths]
                ),
            )
            monkeypatch.setattr(
                rsl,
                "get_world_group",
                lambda: types.SimpleNamespace(
                    world_size=2, cpu_group=torch.distributed.group.WORLD
                ),
                raising=False,
            )
            # The last PP rank builds the draft as the only pipeline stage.
            monkeypatch.setattr(
                rsl, "in_single_pp_stage", lambda: scenario == "pipeline_draft"
            )
            if scenario == "pipeline_draft" and rank == 0:
                # Earlier PP stages never invoke the draft loader.
                torch.distributed.barrier()
                return

            # Exercise real selection and Gloo; observe the distributed stream input.
            def stream(paths, use_tqdm_on_load, is_distributed):
                assert is_distributed == (
                    scenario
                    not in ("different_roots", "different_sources", "pipeline_draft")
                )
                return iter((path, None) for path in paths)

            monkeypatch.setattr(rsl, "runai_safetensors_weights_iterator", stream)
            model = torch.nn.Module()
            if not (scenario in ("missing_hook", "different_order") and rank == 1):
                needed = (
                    "main." if scenario == "different_roles" and rank == 1 else "draft."
                )
                model.is_unused_checkpoint_weight = lambda name: (
                    not name.startswith(needed)
                )
            config = types.SimpleNamespace(model=root, model_weights="", revision=None)
            if scenario == "different_roots":
                monkeypatch.chdir(root)
                config.model = "."
            if rank == 1 and scenario in ("different_sources", "selection_error"):
                pattern = (
                    "main.safetensors"
                    if scenario == "different_sources"
                    else "absent.safetensors"
                )
                model.secondary_weights = [
                    DefaultModelLoader.Source(
                        root, None, prefix="head.", allow_patterns_overrides=[pattern]
                    )
                ]
            if scenario == "selection_error":
                with pytest.raises(RuntimeError, match="rank 1:.*absent.safetensors"):
                    list(
                        _runai_loader({"distributed": True}).get_all_weights(
                            config, model
                        )
                    )
                return
            selected = [
                path
                for path, _ in _runai_loader({"distributed": True}).get_all_weights(
                    config, model
                )
            ]
            selects = scenario in (
                "healthy",
                "pipeline_draft",
                "different_roots",
                "different_sources",
            )
            expected = files[1:] if selects else files
            if rank == 1 and scenario == "different_sources":
                expected = [*expected, "head." + files[0]]
            assert selected == expected
            if scenario == "pipeline_draft":
                torch.distributed.barrier()
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize(
    "scenario",
    [
        "healthy",
        "metadata_failure",
        "different_roles",
        "missing_hook",
        "different_roots",
        "different_sources",
        "different_order",
        "selection_error",
        "pipeline_draft",
    ],
)
def test_distributed_runai_preserves_every_ranks_required_shards(tmp_path, scenario):
    """All ranks must stream the same union even if one cannot filter safely."""
    for name in ("main", "draft"):
        save_file({f"{name}.weight": torch.ones(1)}, tmp_path / f"{name}.safetensors")
    torch.multiprocessing.spawn(
        _check_distributed_selection,
        args=(tmp_path, scenario),
        nprocs=2,
    )


@pytest.mark.parametrize("scheme", ["s3", "gs", "az"])
@pytest.mark.parametrize(
    "index_kind",
    [
        "valid",
        "missing",
        "malformed",
        "unavailable",
        "unadapted",
        "missing_shard",
        "stale",
        "header_unavailable",
    ],
)
def test_runai_remote_selection_uses_actual_weight_source(
    tmp_path, monkeypatch, scheme, index_kind
):
    root = f"{scheme}://bucket/weights"
    files = [
        root + "/main/part.safetensors",
        root + "/draft/part.safetensors",
        root + "/mixed.safetensors",
        root + "/extra.safetensors",
    ]

    def list_weights(path):
        if index_kind == "valid":
            return [p for p in files if p.rsplit("/", 1)[0] == path]
        return files

    monkeypatch.setattr(rsl, "list_safetensors", list_weights)
    pulled = []

    def pull_files(source, destination, allow_pattern, ignore_pattern=None):
        pulled.append((source.rstrip("/"), allow_pattern))
        if index_kind == "unavailable":
            # Storage SDKs do not necessarily derive errors from OSError.
            raise Exception("Object metadata unavailable")
        index = Path(destination) / "model.safetensors.index.json"
        if index_kind in ("valid", "missing_shard", "stale", "header_unavailable"):
            index.write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "main.weight": "main/part.safetensors",
                            "draft.weight": (
                                "absent.safetensors"
                                if index_kind == "missing_shard"
                                else "draft/part.safetensors"
                            ),
                            "main.bias": "mixed.safetensors",
                            "draft.bias": "mixed.safetensors",
                        }
                    }
                )
            )
        elif index_kind == "malformed":
            index.write_text("not JSON")

    monkeypatch.setattr(rsl, "runai_pull_files", pull_files, raising=False)
    headers_checked = []

    def checkpoint_keys(paths):
        headers_checked.extend(paths)
        if index_kind == "header_unavailable":
            raise OSError("Header temporarily unavailable")
        return [
            ["main.weight", "draft.unindexed_weight"]
            if index_kind == "stale"
            else ["main.weight"]
            for _ in paths
        ]

    monkeypatch.setattr(rsl, "_get_checkpoint_headers", checkpoint_keys)
    opened = []

    def stream(paths, *args):
        opened.extend(paths)
        return iter(())

    monkeypatch.setattr(rsl, "runai_safetensors_weights_iterator", stream)
    model = torch.nn.Module()
    if index_kind != "unadapted":
        model.is_unused_checkpoint_weight = lambda name: not name.startswith("draft.")
    # The config directory is not the checkpoint: using its index could drop
    # tensors from an independent model_weights source.
    (tmp_path / "model.safetensors.index.json").write_text("not the weights index")
    config = types.SimpleNamespace(
        model=str(tmp_path), model_weights=root, revision=None
    )
    list(_runai_loader({}).get_all_weights(config, model))

    assert sorted(opened) == sorted(files[1:] if index_kind == "valid" else files)
    assert headers_checked == (
        files[:1] if index_kind in ("valid", "stale", "header_unavailable") else []
    )
    assert pulled == [
        (
            root,
            [
                "weights/model.safetensors.index.json",
                "model.safetensors.index.json",
            ],
        )
    ]


@pytest.mark.parametrize(
    "weight_map",
    [None, {}, [], {"draft.weight": None}, {"draft.weight": "../part.safetensors"}],
)
def test_runai_invalid_weight_map_keeps_original_files(monkeypatch, weight_map):
    files = ["s3://bucket/model/part.safetensors"]
    monkeypatch.setattr(rsl, "list_safetensors", lambda path: files)

    def pull_files(source, directory, **kwargs):
        (Path(directory) / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map})
        )

    monkeypatch.setattr(rsl, "runai_pull_files", pull_files)
    monkeypatch.setattr(
        rsl,
        "runai_safetensors_weights_iterator",
        lambda paths, *args: ((p, None) for p in paths),
    )
    model = torch.nn.Module()
    model.is_unused_checkpoint_weight = lambda name: True
    config = types.SimpleNamespace(
        model="s3://bucket/model", model_weights="", revision=None
    )
    assert [p for p, _ in _runai_loader({}).get_all_weights(config, model)] == files


def test_runai_model_rule_error_is_not_hidden_by_metadata_fallback(monkeypatch):
    files = ["s3://bucket/model/part.safetensors"]
    monkeypatch.setattr(rsl, "list_safetensors", lambda path: files)

    def pull_files(source, directory, **kwargs):
        (Path(directory) / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"draft.weight": "part.safetensors"}})
        )

    monkeypatch.setattr(rsl, "runai_pull_files", pull_files)
    model = torch.nn.Module()

    def invalid_rule(name):
        raise ValueError("Invalid model rule")

    model.is_unused_checkpoint_weight = invalid_rule
    config = types.SimpleNamespace(
        model="s3://bucket/model", model_weights="", revision=None
    )
    with pytest.raises(ValueError, match="Invalid model rule"):
        list(_runai_loader({}).get_all_weights(config, model))


def test_runai_header_reader_uses_actual_tensor_names(tmp_path):
    """The RunAI header reader sees names even when an index omits them."""
    path = tmp_path / "mixed.safetensors"
    save_file(
        {
            "main.weight": torch.tensor([1.0]),
            "draft.unindexed_weight": torch.tensor([2.0]),
        },
        path,
        metadata={"format": "pt"},
    )
    (names,) = rsl._get_checkpoint_headers([str(path)])
    assert set(names) == {"main.weight", "draft.unindexed_weight"}


@pytest.mark.parametrize("stale", [False, True])
def test_runai_stale_index_keeps_actual_draft_weights(tmp_path, monkeypatch, stale):
    """Verify excluded headers before dropping a shard with real draft weights."""
    root = "s3://bucket/checkpoint"
    main_path = tmp_path / "main.safetensors"
    draft_path = tmp_path / "draft.safetensors"
    main_tensors = {"main.weight": torch.tensor([1.0])}
    if stale:
        main_tensors["draft.unindexed_weight"] = torch.tensor([2.0])
    save_file(main_tensors, main_path)
    save_file({"draft.weight": torch.tensor([3.0])}, draft_path)
    paths = {
        root + "/main.safetensors": str(main_path),
        root + "/draft.safetensors": str(draft_path),
    }
    monkeypatch.setattr(rsl, "list_safetensors", lambda path: list(paths))

    def pull_files(source, directory, **kwargs):
        (Path(directory) / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "main.weight": "main.safetensors",
                        "draft.weight": "draft.safetensors",
                    }
                }
            )
        )

    monkeypatch.setattr(rsl, "runai_pull_files", pull_files)
    read_headers = rsl._get_checkpoint_headers
    monkeypatch.setattr(
        rsl,
        "_get_checkpoint_headers",
        lambda files: read_headers([paths[path] for path in files]),
    )
    stream = rsl.runai_safetensors_weights_iterator

    def stream_local(files, *args):
        for name, tensor in stream([paths[path] for path in files], *args):
            yield name, tensor.clone()

    monkeypatch.setattr(rsl, "runai_safetensors_weights_iterator", stream_local)
    model = torch.nn.Module()
    model.is_unused_checkpoint_weight = lambda name: not name.startswith("draft.")
    config = types.SimpleNamespace(model=root, model_weights="", revision=None)
    loaded = dict(_runai_loader({}).get_all_weights(config, model))
    assert set(loaded) == (
        {"main.weight", "draft.unindexed_weight", "draft.weight"}
        if stale
        else {"draft.weight"}
    )
    torch.testing.assert_close(loaded["draft.weight"], torch.tensor([3.0]))
    if stale:
        torch.testing.assert_close(
            loaded["draft.unindexed_weight"], torch.tensor([2.0])
        )


@pytest.mark.parametrize(
    "base_model,mul_model,add_model",
    [
        (
            "Qwen/Qwen3-0.6B",
            "inference-optimization/Qwen3-0.6B-debug-multiply",
            "inference-optimization/Qwen3-0.6B-debug-add",
        ),
    ],
)
def test_runai_deep_sleep_reload_weights(base_model, mul_model, add_model, vllm_runner):
    free, total = torch.accelerator.get_memory_info()
    used_bytes_baseline = total - free

    def sleep_and_reload(llm, path):
        # Level 2 discards the parameter memory, so after wake_up the weights
        # can only come from the reload: a tensor the streamer fails to
        # deliver changes the output instead of keeping a stale valid value.
        llm.get_llm().sleep(level=2)
        free, total = torch.accelerator.get_memory_info()
        assert total - free - used_bytes_baseline < 3 * GiB_bytes
        llm.get_llm().wake_up(tags=["weights"])
        llm.collective_rpc("reload_weights", kwargs={"weights_path": path})
        free, total = torch.accelerator.get_memory_info()
        assert total - free - used_bytes_baseline < 4 * GiB_bytes
        llm.get_llm().wake_up(tags=["kv_cache"])

    with vllm_runner(
        model_name=base_model,
        load_format=load_format,
        enable_sleep_mode=True,
        enable_prefix_caching=False,
        max_model_len=16,
        max_num_seqs=1,
    ) as llm:
        base_output = llm.generate_greedy(["3 4 ="], max_tokens=4)

        sleep_and_reload(llm, mul_model)
        mul_perp = llm.generate_prompt_perplexity(["3 4 = 12"], mask=["3 4 ="])[0]
        add_perp = llm.generate_prompt_perplexity(["3 4 = 7"], mask=["3 4 ="])[0]
        assert mul_perp < add_perp

        sleep_and_reload(llm, add_model)
        mul_perp = llm.generate_prompt_perplexity(["3 4 = 12"], mask=["3 4 ="])[0]
        add_perp = llm.generate_prompt_perplexity(["3 4 = 7"], mask=["3 4 ="])[0]
        assert add_perp < mul_perp

        # Round trip to the original weights over discarded memory must
        # reproduce the pre-sleep output.
        sleep_and_reload(llm, base_model)
        assert llm.generate_greedy(["3 4 ="], max_tokens=4) == base_output
