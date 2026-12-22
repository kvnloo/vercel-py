"""When the local world's embedded queue opens and closes.

The embedded queue service holds an AnyIO task group open for as long as the
world is in use, and a task group has to be exited by the task that entered it.
A world is opened by whichever task sends first and closed by whichever task
calls `aclose()` -- or by no task at all when a script lets `asyncio.run()`
return. None of those may depend on which task did what.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import textwrap
import threading

import anyio
import pytest

import vercel.queue as vqs
from vercel.workflow._internal import world as w
from vercel.workflow._internal.worlds import local as local_mod

# @lat: [[vercel-workflow#Worlds#Local embedded queue lifecycle]]

HOST_THREAD = "vercel-workflow-local-queue"
QUEUE_NAME = w.get_queue_name("lifecycle")


@pytest.fixture(autouse=True)
def local_data_dir(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("WORKFLOW_LOCAL_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("VERCEL_QUEUE_BASE_URL", raising=False)


_THREADS_BEFORE: set[threading.Thread] = set()


@pytest.fixture(autouse=True)
def threads_before_test() -> None:
    # Other tests open worlds and never close them, so only count the queue
    # threads this test started.
    _THREADS_BEFORE.clear()
    _THREADS_BEFORE.update(thread for thread in threading.enumerate() if thread.name == HOST_THREAD)


def _host_threads() -> list[threading.Thread]:
    return [
        thread
        for thread in threading.enumerate()
        if thread.name == HOST_THREAD and thread not in _THREADS_BEFORE
    ]


def test_exiting_asyncio_run_without_aclose_is_silent(tmp_path) -> None:
    script = textwrap.dedent(
        """
        import asyncio

        from vercel.workflow._internal.worlds import local

        world = local.LocalWorld()


        async def main() -> None:
            await world._get_queue_client()


        asyncio.run(main())
        """
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "WORKFLOW_LOCAL_DATA_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.stderr == ""
    assert result.returncode == 0


async def test_a_world_opened_in_one_task_closes_in_another() -> None:
    world = local_mod.LocalWorld()

    await asyncio.create_task(world._get_queue_client())
    await asyncio.create_task(world.aclose())

    assert _host_threads() == []


async def test_aclose_stops_the_queue_and_is_idempotent() -> None:
    world = local_mod.LocalWorld()
    await world._get_queue_client()
    assert len(_host_threads()) == 1

    await world.aclose()
    await world.aclose()

    assert _host_threads() == []


async def test_a_closed_world_reopens_its_queue() -> None:
    world = local_mod.LocalWorld()
    await world._get_queue_client()
    await world.aclose()

    try:
        await world._get_queue_client()
        assert len(_host_threads()) == 1
    finally:
        await world.aclose()


async def test_a_world_that_is_never_opened_closes_quietly() -> None:
    await local_mod.LocalWorld().aclose()


async def test_deliveries_run_on_the_queue_loop(isolated_subscriptions) -> None:
    delivered = threading.Event()
    delivering_threads: list[str] = []

    async def handler(message: vqs.Message) -> None:
        delivering_threads.append(threading.current_thread().name)
        delivered.set()

    topic = str(w.get_physical_topic(QUEUE_NAME))
    vqs.subscribe(topic=topic, consumer_group=w.QUEUE_CONSUMER_GROUP)(handler)
    world = local_mod.LocalWorld()
    try:
        await world.queue(QUEUE_NAME, w.WorkflowInvokePayload(run_id="wrun_lifecycle"))
        assert await anyio.to_thread.run_sync(delivered.wait, 30)
    finally:
        await world.aclose()

    assert delivering_threads == [HOST_THREAD]


def test_the_embedded_queue_works_under_trio(isolated_subscriptions) -> None:
    pytest.importorskip("trio")
    delivered = threading.Event()

    async def handler(message: vqs.Message) -> None:
        delivered.set()

    topic = str(w.get_physical_topic(QUEUE_NAME))
    vqs.subscribe(topic=topic, consumer_group=w.QUEUE_CONSUMER_GROUP)(handler)

    async def main() -> None:
        world = local_mod.LocalWorld()
        try:
            await world.queue(QUEUE_NAME, w.WorkflowInvokePayload(run_id="wrun_lifecycle"))
            assert await anyio.to_thread.run_sync(delivered.wait, 30)
        finally:
            await world.aclose()

    anyio.run(main, backend="trio")

    assert _host_threads() == []
