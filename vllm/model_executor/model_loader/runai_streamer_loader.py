# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import fnmatch
import glob
import os
import posixpath
import tempfile
from collections.abc import Callable, Generator
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlsplit

import regex as re
import torch
from huggingface_hub.utils import filter_repo_objects
from torch import nn
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME

from vllm.config import ModelConfig
from vllm.config.load import LoadConfig
from vllm.distributed import get_world_group, in_single_pp_stage
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.utils import get_model_cls
from vllm.model_executor.model_loader.weight_utils import (
    download_safetensors_index_file_from_hf,
    download_weights_from_hf,
    filter_safetensors_files_by_weight_name,
    get_safetensors_weight_map,
    runai_safetensors_weights_iterator,
)
from vllm.transformers_utils.repo_utils import list_repo_files, resolve_revision
from vllm.transformers_utils.runai_utils import (
    is_runai_obj_uri,
    list_safetensors,
    runai_pull_files,
)

logger = init_logger(__name__)


def _get_checkpoint_headers(
    files: list[str],
) -> list[dict[str, tuple[str, tuple[int, ...]]]]:
    from runai_model_streamer import DistributedStreamer
    from runai_model_streamer.safetensors_streamer.safetensors_pytorch import (
        prepare_request,
    )

    # RunAI's metadata reader uses header ranges and the streamer's backend.
    with DistributedStreamer() as streamer:
        # Optional header reads may run on just one rank (including under PP).
        metadata = prepare_request(streamer, files, None, discover_ranks=False)
    return [
        {t.name: (t.dtype, tuple(t.shape)) for t in tensors}
        for _, tensors, _ in metadata
    ]


def _read_index(
    root: str,
    hub_source: DefaultModelLoader.Source | None = None,
    cache_dir: str | None = None,
) -> dict[str, str]:
    try:
        if hub_source is not None:
            index = download_safetensors_index_file_from_hf(
                hub_source.model_or_path,
                SAFE_WEIGHTS_INDEX_NAME,
                cache_dir=cache_dir,
                revision=hub_source.revision,
                subfolder=hub_source.subfolder,
            )
            if index is None:
                return {}
            root = os.path.dirname(index)
        if is_runai_obj_uri(root):
            with tempfile.TemporaryDirectory() as directory:
                # Backends may match the full object key, not its basename.
                index_key = posixpath.join(
                    urlsplit(root).path.strip("/"), SAFE_WEIGHTS_INDEX_NAME
                )
                runai_pull_files(
                    root.rstrip("/") + "/",
                    directory,
                    allow_pattern=[index_key, SAFE_WEIGHTS_INDEX_NAME],
                )
                weight_map = get_safetensors_weight_map(
                    directory, SAFE_WEIGHTS_INDEX_NAME
                )
        else:
            weight_map = get_safetensors_weight_map(root, SAFE_WEIGHTS_INDEX_NAME)
        if not weight_map:
            return {}
        if any(
            not isinstance(name, str)
            or not isinstance(shard, str)
            or not shard.endswith(".safetensors")
            or posixpath.isabs(shard)
            or posixpath.normpath(shard) != shard
            or shard.startswith("../")
            for name, shard in weight_map.items()
        ):
            raise ValueError("Invalid checkpoint index entry")
        return weight_map
    except Exception as exc:
        logger.warning("Cannot use RunAI checkpoint index for %s: %s", root, exc)
        return {}


def _filter_remote_weights(
    files: list[str],
    source: str,
    weight_map: dict[str, str],
    is_unused_weight: Callable[[str], bool],
) -> list[str]:
    # Unindexed files cannot be excluded using this metadata.
    root = source.rstrip("/") + "/"
    indexed = {root + shard for shard in weight_map.values()}
    needed = {
        root + shard for name, shard in weight_map.items() if not is_unused_weight(name)
    }
    if not indexed.issubset(files):
        logger.warning(
            "Checkpoint index references missing required RunAI shards; "
            "keeping the original file list"
        )
        return files
    kept = [path for path in files if path not in indexed or path in needed]
    excluded = [path for path in files if path in indexed and path not in needed]
    if excluded and kept:
        try:
            headers = _get_checkpoint_headers(excluded)
            if len(headers) != len(excluded):
                raise ValueError("Incomplete checkpoint headers")
        except Exception:
            logger.warning(
                "Cannot verify excluded RunAI shard headers; "
                "keeping the original file list"
            )
            return files
        # A stale index can omit wanted tensors inside an indexed shard.
        if any(not is_unused_weight(name) for names in headers for name in names):
            logger.warning(
                "Checkpoint index disagrees with RunAI shard headers; "
                "keeping the original file list"
            )
            return files
    return kept or files


def _filter_duplicates(
    files: list[str], root: str, weight_map: dict[str, str]
) -> list[str]:
    indexed = {os.path.join(root, shard) for shard in weight_map.values()}
    if not indexed or not indexed.issubset(files):
        return files
    # Only consider conventional alternate checkpoints. An unindexed file may
    # instead hold extra weights (including one the model loads separately).
    candidates = [
        path
        for path in files
        if path not in indexed
        and (
            path == os.path.join(root, SAFE_WEIGHTS_NAME)
            or re.fullmatch(
                r"consolidated(?:\.\d+)?\.safetensors", os.path.relpath(path, root)
            )
        )
    ]
    if not candidates:
        return files
    paths = sorted(indexed) + candidates
    try:
        headers = dict(zip(paths, _get_checkpoint_headers(paths), strict=True))
    except Exception as exc:
        logger.warning("Cannot verify duplicate RunAI checkpoint headers: %s", exc)
        return files
    # The index alone does not prove a second, readable copy exists.
    confirmed = {
        name: metadata
        for path in indexed
        for name, metadata in headers[path].items()
        if weight_map.get(name) == os.path.relpath(path, root)
    }
    if confirmed.keys() != weight_map.keys():
        return files
    duplicates = {
        p for p in candidates if headers[p] and headers[p].items() <= confirmed.items()
    }
    return [p for p in files if p not in duplicates]


@dataclass
class _SourceFiles:
    prefix: str
    files: list[str]
    selected: list[str]


def _matches_glob(parts: list[str], pattern: list[str]) -> bool:
    """Match a source-relative glob; only a whole `**` component crosses `/`."""
    for i, part in enumerate(pattern):
        if part == "**":
            for end in range(i, len(parts) + 1):
                if _matches_glob(parts[end:], pattern[i + 1 :]):
                    return True
                if end < len(parts) and parts[end].startswith("."):
                    break
            return False
        if i >= len(parts) or (parts[i].startswith(".") and not part.startswith(".")):
            return False
        if not fnmatch.fnmatchcase(parts[i], part):
            return False
    return len(parts) == len(pattern)


def _matching_files(
    paths: list[str], prefix: str, patterns: list[str], indexed: set[str]
) -> list[str]:
    globs = [pattern.split("/") for pattern in patterns]
    files = []
    for path in paths:
        if path.startswith(prefix) and path.endswith(".safetensors"):
            name = path[len(prefix) :]
            if name in indexed or any(_matches_glob(name.split("/"), p) for p in globs):
                files.append(path)
    return files


def _list_objects(
    root: str, patterns: list[str] | None, indexed: set[str]
) -> list[str]:
    prefix = root.rstrip("/") + "/"
    if patterns is not None:
        listed = (
            list_safetensors(root, recursive=True)
            if any("/" in p or p == "**" for p in patterns)
            else list_safetensors(root)
        )
        return _matching_files(listed, prefix, patterns, set())

    files = list_safetensors(root)
    # Probe only the other directories actually named by the index.
    missing = {prefix + p for p in indexed} - set(files)
    dirs = {posixpath.dirname(p) for p in missing if "/" in p[len(prefix) :]}
    for directory in sorted(dirs):
        try:
            nested = list_safetensors(directory)
        except Exception as exc:
            logger.warning("Cannot list indexed directory %s: %s", directory, exc)
            continue
        files.extend(p for p in nested if p in missing)
    return files


class RunaiModelStreamerLoader(BaseModelLoader):
    """Model loader that can load safetensors
    files from local FS, S3, GCS, or Azure Blob Storage.
    """

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)

        self._is_distributed: bool = False
        if load_config.model_loader_extra_config:
            extra_config = load_config.model_loader_extra_config

            allowed_keys = {"distributed", "concurrency", "memory_limit"}
            if unexpected_keys := set(extra_config) - allowed_keys:
                raise ValueError(
                    "Unexpected extra config keys for runai_streamer: "
                    f"{unexpected_keys}"
                )

            if "distributed" in extra_config:
                distributed = extra_config["distributed"]
                if not isinstance(distributed, bool):
                    raise ValueError(f"distributed must be a bool, got {distributed!r}")
                self._is_distributed = distributed

            # Validate every value before mutating os.environ, so a later
            # invalid key cannot leave an earlier one partially applied.
            env_updates: dict[str, str] = {}
            if "concurrency" in extra_config:
                concurrency = extra_config["concurrency"]
                if (
                    isinstance(concurrency, bool)
                    or not isinstance(concurrency, int)
                    or concurrency <= 0
                ):
                    raise ValueError(
                        f"concurrency must be a positive integer, got {concurrency!r}"
                    )
                env_updates["RUNAI_STREAMER_CONCURRENCY"] = str(concurrency)

            if "memory_limit" in extra_config:
                memory_limit = extra_config["memory_limit"]
                if (
                    isinstance(memory_limit, bool)
                    or not isinstance(memory_limit, int)
                    or memory_limit < -1
                ):
                    raise ValueError(
                        f"memory_limit must be an integer >= -1, got {memory_limit!r}"
                    )
                env_updates["RUNAI_STREAMER_MEMORY_LIMIT"] = str(memory_limit)
            os.environ.update(env_updates)

            runai_streamer_s3_endpoint = os.getenv("RUNAI_STREAMER_S3_ENDPOINT")
            aws_endpoint_url = os.getenv("AWS_ENDPOINT_URL")
            if runai_streamer_s3_endpoint is None and aws_endpoint_url is not None:
                os.environ["RUNAI_STREAMER_S3_ENDPOINT"] = aws_endpoint_url

    def _prepare_weights(
        self, source: DefaultModelLoader.Source, claimed: set[str] | None = None
    ) -> _SourceFiles:
        model = source.model_or_path
        remote = is_runai_obj_uri(model)
        hub = not remote and not os.path.isdir(model)
        folder = source.subfolder or ""
        patterns = source.allow_patterns_overrides
        for path in [folder, *(patterns or [])]:
            if posixpath.isabs(path) or ".." in path.split("/"):
                raise ValueError(f"Expected a source-relative checkpoint path: {path}")
        root = os.path.join(model, folder) if folder else model
        if hub:
            source = replace(source, revision=resolve_revision(model, source.revision))
        elif not remote:
            # The same relative path or symlink can name a different mount on
            # each rank. Keep Hub shard-to-blob symlinks inside the source intact.
            root = os.path.realpath(root)
        weight_map = {}
        if patterns is None or (remote and source.is_unused_weight is not None):
            weight_map = _read_index(
                root, source if hub else None, self.load_config.download_dir
            )
        indexed = set(weight_map.values()) if patterns is None else set()
        globs = (
            ["*.safetensors"]
            if patterns is None
            else [posixpath.normpath(p) for p in patterns]
        )
        if hub and globs:
            # Hub globs can cross '/' and a warm snapshot may already contain
            # other files. Use the same source-relative rules for fetch and load.
            prefix = folder.rstrip("/") + "/" if folder else ""
            requested = [prefix + p for p in [*globs, *sorted(indexed)]]
            try:
                listing = list_repo_files(
                    model, revision=source.revision, repo_type="model"
                )
            except Exception:
                listing = []
            if listing:
                requested = [
                    glob.escape(name)
                    for name in _matching_files(listing, prefix, globs, indexed)
                ]
            if requested:
                snapshot = download_weights_from_hf(
                    model,
                    self.load_config.download_dir,
                    requested,
                    source.revision,
                    ignore_patterns=self.load_config.ignore_patterns,
                    all_patterns=True,
                )
                root = os.path.realpath(os.path.join(snapshot, folder))
                if patterns is None and not weight_map:
                    weight_map = _read_index(root)
                    indexed = set(weight_map.values())

        if remote:
            files = _list_objects(root, None if patterns is None else globs, indexed)
        else:
            files = [
                os.path.join(root, name)
                for pattern in globs
                for name in glob.iglob(pattern, root_dir=root, recursive=True)
                if name.endswith(".safetensors")
                and os.path.isfile(os.path.join(root, name))
            ]
            files.extend(
                os.path.join(root, shard)
                for shard in sorted(indexed)
                if os.path.isfile(os.path.join(root, shard))
            )
            if hub and self.load_config.ignore_patterns:
                # Cached files may predate this download's ignore patterns.
                files = list(
                    filter_repo_objects(
                        files,
                        ignore_patterns=self.load_config.ignore_patterns,
                        key=lambda p: os.path.join(folder, os.path.relpath(p, root)),
                    )
                )
        files = list(dict.fromkeys(files))
        if not files:
            raise RuntimeError(
                f"No safetensors file in `{root}` matches allow_patterns_overrides "
                f"{patterns}"
                if patterns is not None
                else f"Cannot find any safetensors model weights with `{root}`"
            )
        if claimed and patterns is None:
            files = [
                p
                for p in files
                if p not in claimed or os.path.relpath(p, root) in indexed
            ]
        selected = (
            _filter_duplicates(files, root, weight_map) if patterns is None else files
        )
        if source.is_unused_weight is not None:
            if remote:
                selected = _filter_remote_weights(
                    selected, root, weight_map, source.is_unused_weight
                )
            else:
                selected = filter_safetensors_files_by_weight_name(
                    selected, source.is_unused_weight
                )
        return _SourceFiles(source.prefix, files, selected)

    def download_model(self, model_config: ModelConfig) -> None:
        """Download model if necessary."""
        self._prepare_weights(
            DefaultModelLoader.Source(
                model_config.model_weights or model_config.model,
                model_config.revision,
                allow_patterns_overrides=getattr(
                    get_model_cls(model_config), "allow_patterns_overrides", None
                ),
            )
        )

    def _prepare_sources(
        self, model_config: ModelConfig, model: nn.Module
    ) -> list[_SourceFiles]:
        primary, *secondary = DefaultModelLoader.get_sources(model_config, model)

        def resolve_source(source: DefaultModelLoader.Source):
            if (
                model_config.model_weights
                and source.model_or_path == model_config.model
            ):
                return replace(source, model_or_path=model_config.model_weights)
            return source

        extra = [self._prepare_weights(resolve_source(s)) for s in secondary]
        # An explicitly claimed sidecar does not also belong to the implicit
        # primary wildcard, unless the primary index actually references it.
        claimed = {
            path
            for s, entry in zip(secondary, extra)
            if s.allow_patterns_overrides is not None or s.subfolder
            for path in entry.files
        }
        return [self._prepare_weights(resolve_source(primary), claimed), *extra]

    def get_all_weights(
        self,
        model_config: ModelConfig,
        model: nn.Module,
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        # A single-stage draft may be loaded on just the last pipeline stage.
        distributed = (
            self._is_distributed
            and not in_single_pp_stage()
            and torch.distributed.is_initialized()
        )
        if distributed:
            group = get_world_group()
            # Gather once before *any* stream, even on a local planning error.
            # Source counts, filters and checkpoint mounts may differ by rank.
            error = None
            try:
                plan = self._prepare_sources(model_config, model)
            except Exception as exc:
                plan, error = [], f"{type(exc).__name__}: {exc}"
            selections: list[Any] = [None] * group.world_size
            torch.distributed.all_gather_object(
                selections, (plan, error), group=group.cpu_group
            )
            for rank, (_, error) in enumerate(selections):
                if error:
                    raise RuntimeError(
                        f"RunAI checkpoint selection failed on rank {rank}: {error}"
                    )
            plans = [p for p, _ in selections]

            def layout(entries: list[_SourceFiles]):
                return [(s.prefix, set(s.files)) for s in entries]

            local_layout = layout(plan)
            if all(layout(p) == local_layout for p in plans):
                for source, peers in zip(plan, zip(*plans)):
                    needed = {path for peer in peers for path in peer.selected}
                    source.selected = [
                        path for path in peers[0].files if path in needed
                    ]
            else:
                logger.warning(
                    "RunAI sources differ across ranks; streaming each rank's "
                    "checkpoint independently"
                )
                distributed = False
        else:
            plan = self._prepare_sources(model_config, model)

        for source in plan:
            if source.selected:
                for name, tensor in runai_safetensors_weights_iterator(
                    source.selected, self.load_config.use_tqdm_on_load, distributed
                ):
                    yield source.prefix + name, tensor

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        """Load weights into a model."""
        model.load_weights(self.get_all_weights(model_config, model))
