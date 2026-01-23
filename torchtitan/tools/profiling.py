# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import json
import os
import pickle
import time
import uuid

import torch

from torchtitan.config import Profiling as ProfilingConfig
from torchtitan.tools.logging import logger

# how much memory allocation/free ops to record in memory snapshots
MEMORY_SNAPSHOT_MAX_ENTRIES = 100000
GPU_MERGE_PID_STRIDE = 1000
GPU_LABEL_HINTS = ("GPU", "XPU")


def _normalize_merge_ranks(merge_ranks: list[int] | None, world_size: int) -> list[int]:
    if merge_ranks is None:
        return list(range(world_size))
    if isinstance(merge_ranks, int):
        ranks = [merge_ranks]
    else:
        ranks = list(merge_ranks)
    ranks = sorted(set(ranks))
    invalid = [rank for rank in ranks if rank < 0 or rank >= world_size]
    if invalid:
        logger.warning(
            "Ignoring invalid profile merge ranks %s for world size %s.",
            invalid,
            world_size,
        )
        ranks = [rank for rank in ranks if 0 <= rank < world_size]
    return ranks


def _gpu_pids_from_trace(trace_events: list[dict]) -> set[int]:
    gpu_pids: set[int] = set()
    for event in trace_events:
        if event.get("ph") != "M" or event.get("name") != "process_labels":
            continue
        labels = event.get("args", {}).get("labels")
        if isinstance(labels, str) and any(hint in labels for hint in GPU_LABEL_HINTS):
            pid = event.get("pid")
            if isinstance(pid, int):
                gpu_pids.add(pid)
    if gpu_pids:
        return gpu_pids
    for event in trace_events:
        args = event.get("args") or {}
        if "device" in args or "stream" in args:
            pid = event.get("pid")
            if isinstance(pid, int):
                gpu_pids.add(pid)
    return gpu_pids


def _is_gpu_op_event(event: dict) -> bool:
    if event.get("ph") == "M":
        return False
    args = event.get("args") or {}
    if "device" in args or "stream" in args:
        return True
    return (event.get("cat") or "") in {
        "kernel",
        "gpu_memcpy",
        "gpu_memset",
        "gpu_memcpy_async",
        "memcpy",
        "memset",
        "nccl",
        "nccl_kernel",
    }


def _rewrite_gpu_metadata(event: dict, rank: int) -> None:
    args = event.get("args")
    if not isinstance(args, dict):
        return
    name = event.get("name")
    if name == "process_labels" and "labels" in args:
        event["args"] = dict(args)
        event["args"]["labels"] = f"rank{rank} {args['labels']}"
    elif name == "process_name" and "name" in args:
        event["args"] = dict(args)
        event["args"]["name"] = f"rank{rank} {args['name']}"
    elif name == "thread_name" and "name" in args:
        event["args"] = dict(args)
        event["args"]["name"] = f"rank{rank} {args['name']}"
    elif name == "process_sort_index" and "sort_index" in args:
        event["args"] = dict(args)
        event["args"]["sort_index"] = args["sort_index"] + rank * GPU_MERGE_PID_STRIDE


def _merge_gpu_traces(trace_paths: dict[int, str], output_path: str) -> None:
    merged_events: list[dict] = []
    global_min_ns: int | None = None
    base_payload: dict = {}

    for rank, path in trace_paths.items():
        if not os.path.exists(path):
            logger.warning("Missing trace file for rank %s: %s", rank, path)
            continue
        with open(path, "r") as handle:
            data = json.load(handle)
        if not base_payload:
            base_payload = {
                key: value
                for key, value in data.items()
                if key
                not in {
                    "traceEvents",
                    "baseTimeNanoseconds",
                    "trace_id",
                    "traceName",
                    "stackFrames",
                }
            }
        base_time_ns = data.get("baseTimeNanoseconds", 0)
        trace_events = data.get("traceEvents", [])
        gpu_pids = _gpu_pids_from_trace(trace_events)
        if not gpu_pids:
            logger.warning("No GPU events found in trace for rank %s.", rank)
            continue
        pid_map = {pid: pid + rank * GPU_MERGE_PID_STRIDE for pid in gpu_pids}

        for event in trace_events:
            pid = event.get("pid")
            if pid not in gpu_pids:
                continue
            if event.get("ph") != "M" and not _is_gpu_op_event(event):
                continue
            new_event = event.copy()
            new_event["pid"] = pid_map[pid]
            if "stack" in new_event:
                del new_event["stack"]
            if "sf" in new_event:
                del new_event["sf"]
            if new_event.get("ph") == "M":
                _rewrite_gpu_metadata(new_event, rank)
            if "ts" in new_event:
                abs_ns = int(base_time_ns + new_event["ts"] * 1000)
                new_event["_abs_ts_ns"] = abs_ns
                if global_min_ns is None or abs_ns < global_min_ns:
                    global_min_ns = abs_ns
            merged_events.append(new_event)

    if not merged_events:
        return
    if global_min_ns is None:
        global_min_ns = 0
    for event in merged_events:
        abs_ts_ns = event.pop("_abs_ts_ns", None)
        if abs_ts_ns is not None:
            event["ts"] = (abs_ts_ns - global_min_ns) / 1000.0

    merged_events.sort(key=lambda e: e.get("ts", 0))
    merged_payload = dict(base_payload)
    merged_payload["traceEvents"] = merged_events
    merged_payload["baseTimeNanoseconds"] = global_min_ns
    merged_payload["trace_id"] = uuid.uuid4().hex.upper()
    merged_payload["traceName"] = "merged_gpu_trace"

    with open(output_path, "w") as handle:
        json.dump(merged_payload, handle)


@contextlib.contextmanager
def maybe_enable_profiling(
    profiling_config: ProfilingConfig,
    *,
    global_step: int = 0,
    base_folder: str = "",
    leaf_folder: str = "",
):
    # get user defined profiler settings
    enable_profiling = profiling_config.enable_profiling

    if enable_profiling:
        trace_dir = os.path.join(base_folder, profiling_config.save_traces_folder)
        profile_freq, warmup, active = (
            profiling_config.profile_freq,
            profiling_config.profiler_warmup,
            profiling_config.profiler_active,
        )

        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
        merge_ranks = _normalize_merge_ranks(
            profiling_config.profile_merge_ranks, world_size
        )
        merge_owner = merge_ranks[0] if merge_ranks else None

        def trace_handler(prof):
            curr_trace_dir_name = "iteration_" + str(prof.step_num)
            curr_trace_dir = os.path.join(trace_dir, curr_trace_dir_name, leaf_folder)
            if not os.path.exists(curr_trace_dir):
                os.makedirs(curr_trace_dir, exist_ok=True)

            logger.info(f"Dumping profiler traces at step {prof.step_num}")
            begin = time.monotonic()

            output_file = os.path.join(curr_trace_dir, f"rank{rank}_trace.json")
            prof.export_chrome_trace(output_file)
            logger.info(
                f"Finished dumping profiler traces in {time.monotonic() - begin:.2f} seconds"
            )
            if torch.distributed.is_initialized() and world_size > 1:
                torch.distributed.barrier()
            if merge_owner is not None and rank == merge_owner:
                merged_output = os.path.join(curr_trace_dir, "merged_gpu_trace.json")
                trace_paths = {
                    merge_rank: os.path.join(
                        curr_trace_dir, f"rank{merge_rank}_trace.json"
                    )
                    for merge_rank in merge_ranks
                }
                _merge_gpu_traces(trace_paths, merged_output)

        logger.info(f"Profiling active. Traces will be saved at {trace_dir}")

        if not os.path.exists(trace_dir):
            os.makedirs(trace_dir, exist_ok=True)

        wait = profile_freq - (active + warmup)
        assert (
            wait >= 0
        ), "profile_freq must be greater than or equal to warmup + active"
        gpu_device_profiled = None
        if torch.cuda.is_available():
            gpu_device_profiled = torch.profiler.ProfilerActivity.CUDA
        elif torch.xpu.is_available():
            gpu_device_profiled = torch.profiler.ProfilerActivity.XPU
        with torch.profiler.profile(
            # pyrefly: ignore [bad-argument-type]
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                gpu_device_profiled,
            ],
            schedule=torch.profiler.schedule(wait=wait, warmup=warmup, active=active),
            on_trace_ready=trace_handler,
            record_shapes=True,
        ) as torch_profiler:
            torch_profiler.step_num = global_step
            yield torch_profiler
    else:
        torch_profiler = contextlib.nullcontext()
        yield None


@contextlib.contextmanager
def maybe_enable_memory_snapshot(
    profiling_config: ProfilingConfig,
    *,
    global_step: int = 0,
    base_folder: str = "",
    leaf_folder: str = "",
):
    enable_snapshot = profiling_config.enable_memory_snapshot
    if enable_snapshot:
        snapshot_dir = os.path.join(
            base_folder, profiling_config.save_memory_snapshot_folder
        )
        if not os.path.exists(snapshot_dir):
            os.makedirs(snapshot_dir, exist_ok=True)
        rank = torch.distributed.get_rank()

        class MemoryProfiler:
            def __init__(self, step_num: int, freq: int):
                torch.cuda.memory._record_memory_history(
                    max_entries=MEMORY_SNAPSHOT_MAX_ENTRIES
                )
                # when resume training, we start from the last step
                self.step_num = step_num
                self.freq = freq

            def step(self, exit_ctx: bool = False):
                self.step_num += 1
                if not exit_ctx and self.step_num % self.freq != 0:
                    return
                if not exit_ctx:
                    curr_step = self.step_num
                    dir_name = f"iteration_{curr_step}"
                else:
                    # dump as iteration_0_exit if OOM at iter 1
                    curr_step = self.step_num - 1
                    dir_name = f"iteration_{curr_step}_exit"
                curr_snapshot_dir = os.path.join(snapshot_dir, dir_name, leaf_folder)
                if not os.path.exists(curr_snapshot_dir):
                    os.makedirs(curr_snapshot_dir, exist_ok=True)
                logger.info(f"Dumping memory snapshot at step {curr_step}")
                begin = time.monotonic()
                output_file = os.path.join(
                    curr_snapshot_dir, f"rank{rank}_memory_snapshot.pickle"
                )
                with open(output_file, "wb") as output:
                    pickle.dump(torch.cuda.memory._snapshot(), output)
                logger.info(
                    f"Finished dumping memory snapshot in {time.monotonic() - begin:.2f} seconds"
                )

        logger.info(f"Memory profiler active. Snapshot will be saved at {snapshot_dir}")
        profiler = MemoryProfiler(global_step, profiling_config.profile_freq)
        try:
            yield profiler
        except torch.OutOfMemoryError as e:
            profiler.step(exit_ctx=True)
    else:
        yield None
