"""Bounded execution of short batches. The HTTP caller never owns the model slot."""

import asyncio
from collections import deque
from dataclasses import dataclass

from app.backends.protocol import Backend, BackendError, BusyError, Clip, Hypothesis


@dataclass(eq=False)
class _Job:
    clips: list[Clip]
    result: asyncio.Future[list[Hypothesis]]


class Scheduler:
    def __init__(
        self, backend: Backend, *, workers: int = 1, capacity: int = 32, interruptible: bool = False
    ):
        self.backend = backend
        self.interruptible = interruptible
        self.workers = workers
        self.capacity = capacity
        self._queues = {key: deque() for key in ("final", "preview", "offline")}
        self._wake = asyncio.Event()
        self._tasks: list[asyncio.Task] = []
        self._offline_sem: asyncio.Semaphore | None = None
        self.active = 0

    def start(self):
        if self.workers < 1 or self._tasks:
            raise RuntimeError("Invalid worker configuration")
        self._offline_sem = asyncio.Semaphore(self.offline_workers)
        self._tasks = [
            asyncio.create_task(self._worker(reserved=i > 0 and i == self.workers - 1))
            for i in range(self.workers)
        ]

    @property
    def offline_workers(self) -> int:
        return self.workers - 1 if self.workers > 1 else 1

    @property
    def offline_semaphore(self) -> asyncio.Semaphore:
        if self._offline_sem is None:
            self._offline_sem = asyncio.Semaphore(self.offline_workers)
        return self._offline_sem

    @property
    def pending(self) -> int:
        return sum(map(len, self._queues.values()))

    async def decode(self, clips: list[Clip], priority: str = "offline") -> list[Hypothesis]:
        if not clips:
            return []
        if len({c.id for c in clips}) != len(clips) or len(clips) > 8:
            raise ValueError("A batch needs unique clip IDs and at most 8 items")
        if not self._tasks or self.pending >= self.capacity:
            raise BusyError("Inference queue full or unavailable")
        queue = self._queues[priority]
        job = _Job(clips, asyncio.get_running_loop().create_future())
        queue.append(job)
        self._wake.set()
        try:
            return await job.result
        finally:
            # A cancelled waiter discards its *queued* audio immediately. For in-flight
            # Metal calls the worker must stay occupied until actual completion.
            if job in queue:
                queue.remove(job)

    async def _run(self, job: _Job) -> list[Hypothesis]:
        if not self.interruptible:
            return await self.backend.decode_batch(job.clips)
        # Cancelling an HTTP waiter should also close its upstream request. In
        # particular, stale previews must not hog the reserved realtime slot.
        request = asyncio.create_task(self.backend.decode_batch(job.clips))

        def on_done(waiter: asyncio.Future):
            if waiter.cancelled():
                request.cancel()

        job.result.add_done_callback(on_done)
        try:
            return await request
        finally:
            job.result.remove_done_callback(on_done)

    async def _worker(self, reserved: bool):
        streak = 0
        while True:
            order = (
                ("final", "preview")
                if reserved
                else (
                    ("offline", "final", "preview")
                    if streak >= 6
                    else ("final", "preview", "offline")
                )
            )
            key = next((k for k in order if self._queues[k]), None)
            if key is None:
                self._wake.clear()
                await self._wake.wait()
                continue
            job = self._queues[key].popleft()
            if job.result.cancelled():
                continue
            streak = 0 if key == "offline" else streak + 1
            self.active += 1
            try:
                values = await self._run(job)
                by_id = {h.id: h for h in values}
                if (
                    len(values) != len(job.clips)
                    or len(by_id) != len(values)
                    or any(
                        not isinstance(h.text, str)
                        or h.finish_reason not in ("eos", "length", "unknown")
                        or ("\ufffd" in h.text and h.finish_reason != "length")
                        for h in values
                    )
                ):
                    raise BackendError("Invalid inference result")
                if key == "final" and any(h.finish_reason == "length" for h in values):
                    raise BackendError("Streaming decode was truncated")
                ordered = [by_id[c.id] for c in job.clips]
                if not job.result.done():
                    job.result.set_result(ordered)
            except asyncio.CancelledError:
                job.result.cancel()
                # A cancelled child request does not shut down the scheduler.
                if asyncio.current_task().cancelling():
                    raise
            except Exception as exc:
                if not job.result.done():
                    # Backend errors can contain the upstream HTTP body. Never reflect it to a client.
                    if isinstance(exc, BusyError):
                        job.result.set_exception(BusyError("Inference queue full"))
                    else:
                        job.result.set_exception(BackendError("Inference failed or was truncated"))
            finally:
                self.active -= 1
                # No reference to the last file should survive an idle worker.
                del job

    async def close(self):
        tasks, self._tasks = self._tasks, []
        for queue in self._queues.values():
            while queue:
                queue.popleft().result.cancel()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
