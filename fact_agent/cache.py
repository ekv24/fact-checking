import asyncio
from collections import OrderedDict
from functools import partial


class AsyncLRU:
    """LRU одного клиента. Одновременные обращения к ключу делят одну задачу."""

    def __init__(self, max_size):
        if max_size < 0:
            raise ValueError("cache size must be non-negative")
        self._max_size = max_size
        self._results = OrderedDict()
        self._pending = {}

    async def get(self, key, load, *args):
        if key in self._results:
            self._results.move_to_end(key)
            return self._results[key], "hit"

        task = self._pending.get(key)
        if task is None:
            task = asyncio.create_task(load(*args))
            self._pending[key] = task
            task.add_done_callback(partial(self._finish, key))
            source = "miss"
        else:
            source = "shared"
        return await asyncio.shield(task), source

    def _finish(self, key, task):
        del self._pending[key]
        if task.cancelled() or task.exception() is not None or not self._max_size:
            return
        self._results[key] = task.result()
        if len(self._results) > self._max_size:
            self._results.popitem(last=False)
