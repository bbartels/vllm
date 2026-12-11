# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lend vLLM's tensor-parallel communicator to a weight-loading library.

A library that distributes checkpoint reads across ranks exchanges the data with
collectives over the ranks it groups. One that creates an NCCL communicator for each
load pays NCCL's setup and first collective again for every load: the target model
and the draft each pay seconds across nodes. vLLM already holds a connected,
warmed-up PyNccl communicator over the tensor-parallel ranks. When those are exactly
the ranks the library would group, `LoadCollectives` lends it, so lending changes who
owns the communicator, never which ranks exchange data.

What the library may do with it:
- issue collectives only from the thread consuming the load, between the start and
  the end of that load, and never destroy the communicator;
- `ranks()` are the members' global ranks in group order; `rank()` and every `src`
  are indices into them;
- `broadcast(tensor, src)` is ordered after the work already queued on the current
  stream; `wait()` on the returned handle makes the current stream wait for it;
- `all_reduce(tensor, op)` works in place and is complete for the current stream on
  return.

What vLLM guarantees in return: nothing else issues collectives on the communicator
while the load runs. The model weight loaders that consume it use none.

PyNccl collectives have no timeout. A rank that dies mid-load leaves its peers
waiting, as it would in any other vLLM collective.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from torch.distributed import ReduceOp

from vllm.distributed import get_tp_group, model_parallel_is_initialized

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.distributed.parallel_state import GroupCoordinator


def tp_collective_ranks() -> list[int] | None:
    """The global ranks this rank can lend a communicator over, or None.

    A local offer. Lend only when every rank's offer is exactly the ranks its library
    would group it with: see `every_rank_can_lend`."""
    if not (torch.distributed.is_initialized() and model_parallel_is_initialized()):
        return None
    tp_group = get_tp_group()
    if tp_group.world_size == 1 or _usable_pynccl(tp_group) is None:
        return None
    return list(tp_group.ranks)


def every_rank_can_lend(
    offers: Sequence[list[int] | None], grouped: Sequence[list[int]]
) -> bool:
    """Whether rank r's `tp_collective_ranks()`, `offers[r]`, is exactly `grouped[r]`,
    the ranks its library would group it with, for every rank r.

    Every rank or none: a rank that lends while a peer's library creates its own
    group waits for peers that never join the creation."""
    return len(offers) == len(grouped) and all(
        offer == ranks for offer, ranks in zip(offers, grouped)
    )


def _usable_pynccl(group: "GroupCoordinator") -> "PyNcclCommunicator | None":
    communicator = getattr(group.device_communicator, "pynccl_comm", None)
    if communicator is None or communicator.disabled:
        return None
    return communicator


class _StreamCompletion:
    """A collective's completion, as an event recorded on the lender's stream."""

    def __init__(self, event: torch.cuda.Event):
        self._event = event

    def wait(self, timeout: object = None) -> bool:
        torch.cuda.current_stream(self._event.device).wait_event(self._event)
        return True

    def is_completed(self) -> bool:
        return self._event.query()


class LoadCollectives:
    """A loading library's collectives on the tensor-parallel PyNccl communicator.

    They run on one stream of their own, in the order the library issues them. A
    broadcast then overlaps the local work queued after it on the current stream, as
    an asynchronous broadcast on a torch process group would."""

    def __init__(self, group: "GroupCoordinator"):
        communicator = _usable_pynccl(group)
        if communicator is None:
            raise ValueError(
                f"group {group.unique_name} has no usable PyNccl communicator"
            )
        self._communicator = communicator
        self._ranks = list(group.ranks)
        self._rank = group.rank_in_group
        self._cpu_group = group.cpu_group
        self._stream: torch.cuda.Stream | None = None

    @classmethod
    def for_tp_group(cls) -> "LoadCollectives":
        return cls(get_tp_group())

    def ranks(self) -> list[int]:
        return list(self._ranks)

    def rank(self) -> int:
        return self._rank

    def broadcast(self, tensor: torch.Tensor, src: int) -> _StreamCompletion:
        stream = self._after_current_stream()
        self._communicator.broadcast(tensor, src, stream=stream)
        # The broadcast may still be writing when the library drops the buffer on an
        # error.
        tensor.record_stream(stream)
        return self._completion(stream)

    def all_reduce(self, tensor: torch.Tensor, op: ReduceOp) -> None:
        stream = self._after_current_stream()
        self._communicator.all_reduce(tensor, out_tensor=tensor, op=op, stream=stream)
        self._completion(stream).wait()

    def barrier(self) -> None:
        torch.distributed.barrier(group=self._cpu_group)

    def _after_current_stream(self) -> torch.cuda.Stream:
        if self._stream is None:
            self._stream = torch.cuda.Stream(device=self._communicator.device)
        self._stream.wait_stream(torch.cuda.current_stream(self._communicator.device))
        return self._stream

    @staticmethod
    def _completion(stream: torch.cuda.Stream) -> _StreamCompletion:
        event = torch.cuda.Event()
        event.record(stream)
        return _StreamCompletion(event)
