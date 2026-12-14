# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import types

import pytest
import torch
from torch.cuda import _gpu_trace
from torch.distributed import ReduceOp

from tests.utils import ensure_current_vllm_config, multi_gpu_test
from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce
from vllm.distributed.parallel_state import (
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.model_executor.model_loader import load_collectives
from vllm.model_executor.model_loader.load_collectives import (
    LoadCollectives,
    every_rank_can_lend,
    tp_collective_ranks,
)
from vllm.utils.network_utils import get_open_port


def _group(world_size=8, pynccl="usable", ranks=None, rank_in_group=0):
    communicator = {
        "usable": types.SimpleNamespace(
            pynccl_comm=types.SimpleNamespace(can_lend=True)
        ),
        "disabled": types.SimpleNamespace(
            pynccl_comm=types.SimpleNamespace(can_lend=False)
        ),
        "missing": types.SimpleNamespace(pynccl_comm=None),
        "other platform": types.SimpleNamespace(),
        "no device communicator": None,
    }[pynccl]
    return types.SimpleNamespace(
        world_size=world_size,
        device_communicator=communicator,
        ranks=list(range(world_size)) if ranks is None else ranks,
        rank_in_group=rank_in_group,
        cpu_group=object(),
        unique_name="tp:0",
    )


@pytest.mark.parametrize(
    ("group", "offer"),
    [
        (_group(8), list(range(8))),
        # A TP group of the second pipeline stage offers its own global ranks.
        (_group(4, ranks=[4, 5, 6, 7], rank_in_group=1), [4, 5, 6, 7]),
        # Nothing to distribute.
        (_group(1), None),
        # No communicator to lend.
        (_group(8, "disabled"), None),
        (_group(8, "missing"), None),
        (_group(8, "other platform"), None),
        (_group(8, "no device communicator"), None),
    ],
)
def test_offers_the_tp_ranks_of_a_usable_communicator(monkeypatch, group, offer):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(load_collectives, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(load_collectives, "get_tp_group", lambda: group)

    assert tp_collective_ranks() == offer


@pytest.mark.parametrize("initialized", [(False, True), (True, False)])
def test_offers_nothing_outside_an_initialized_engine(monkeypatch, initialized):
    torch_initialized, model_parallel_initialized = initialized
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: torch_initialized)
    monkeypatch.setattr(
        load_collectives,
        "model_parallel_is_initialized",
        lambda: model_parallel_initialized,
    )

    assert tp_collective_ranks() is None


ONE_NODE = [[0, 1, 2, 3]] * 4
PER_NODE = [[0, 1], [0, 1], [2, 3], [2, 3]]


@pytest.mark.parametrize(
    ("offers", "grouped", "lends"),
    [
        # TP is every rank, and the library groups every rank.
        (ONE_NODE, ONE_NODE, True),
        # TP is each node, and the library groups per node.
        (PER_NODE, PER_NODE, True),
        # TP spans nodes while the library groups per node, and the reverse:
        # lending would change which ranks exchange data.
        (ONE_NODE, PER_NODE, False),
        (PER_NODE, ONE_NODE, False),
        # One rank cannot lend, so no rank may.
        ([[0, 1, 2, 3]] * 3 + [None], ONE_NODE, False),
        ([None] + [[0, 1, 2, 3]] * 3, ONE_NODE, False),
        # Group indices would map to different global ranks.
        ([[0, 1, 2, 3], [1, 0, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]], ONE_NODE, False),
        # Not one entry per rank.
        (ONE_NODE[:3], ONE_NODE, False),
    ],
)
def test_every_rank_lends_exactly_the_ranks_its_library_groups(offers, grouped, lends):
    assert every_rank_can_lend(offers, grouped) is lends


def test_lender_reports_the_groups_ranks():
    lender = LoadCollectives(_group(4, ranks=[4, 5, 6, 7], rank_in_group=2))

    assert lender.ranks() == [4, 5, 6, 7]
    assert lender.rank() == 2


def test_lender_requires_a_usable_communicator():
    with pytest.raises(ValueError, match="no usable PyNccl communicator"):
        LoadCollectives(_group(8, "disabled"))


def _lend_and_stream(rank, port):
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE="2",
        LOCAL_WORLD_SIZE="2",
        MASTER_ADDR="localhost",
        MASTER_PORT=str(port),
    )
    device = torch.device(f"cuda:{rank}")
    torch.accelerator.set_device_index(device)
    with ensure_current_vllm_config():
        init_distributed_environment()
        ensure_model_parallel_initialized(2, 1)
    assert tp_collective_ranks() == [0, 1]
    lender = LoadCollectives.for_tp_group()
    assert lender.ranks() == [0, 1]
    assert lender.rank() == rank

    # Loaders agree on free memory and buffer sizes with in-place MIN and MAX.
    for op, expected in ((ReduceOp.MIN, [10, -11]), (ReduceOp.MAX, [11, -10])):
        agreed = torch.tensor([10 + rank, -10 - rank], dtype=torch.int64, device=device)
        lender.all_reduce(agreed, op)
        assert agreed.tolist() == expected

    # Trace the real CUDA event dependencies in this worker: a fast broadcast
    # could otherwise yield the right bytes even if a stream wait were missing.
    event_streams: dict[int, int] = {}
    waited_for: dict[int, int] = {}

    def track_wait(event: int, stream: int) -> None:
        if event in event_streams:
            waited_for[stream] = event_streams[event]

    torch._C._activate_gpu_trace()
    _gpu_trace.register_callback_for_event_record(event_streams.__setitem__)
    _gpu_trace.register_callback_for_event_wait(track_wait)

    original = torch.cuda.current_stream(device)
    producer = torch.cuda.Stream(device=device)
    consumer = torch.cuda.Stream(device=device)
    size = 32 << 20
    buffers = [torch.zeros(size, dtype=torch.uint8, device=device) for _ in range(2)]
    producer.wait_stream(original)
    for turn in range(1, 17):
        src = turn % 2
        buffer = buffers[turn % 2]
        torch.accelerator.set_stream(producer)
        if rank == src:
            buffer.fill_(turn)
        waited_for.clear()
        work = lender.broadcast(buffer, src)
        torch.accelerator.set_stream(consumer)
        work.wait()
        assert consumer.cuda_stream in waited_for
        collective_stream = waited_for[consumer.cuda_stream]
        assert waited_for[collective_stream] == producer.cuda_stream
        assert torch.equal(buffer, torch.full_like(buffer, turn)), turn
    torch.accelerator.set_stream(original)

    lender.barrier()
    # The communicator is lent, not given away: vLLM's own collectives still
    # run on it afterwards.
    total = tensor_model_parallel_all_reduce(torch.ones(1024, device=device))
    assert torch.equal(total, torch.full_like(total, 2))

    # A stream-specific binding can select a different NCCL communicator on
    # different workers when the loader obtains its stream from CUDA's pool.
    pynccl = getattr(get_tp_group().device_communicator, "pynccl_comm", None)
    assert pynccl is not None
    pynccl.bind_stream(producer)
    assert tp_collective_ranks() is None


@multi_gpu_test(num_gpus=2)
def test_lent_communicator_orders_load_collectives_on_gpus():
    torch.multiprocessing.spawn(_lend_and_stream, args=(get_open_port(),), nprocs=2)
