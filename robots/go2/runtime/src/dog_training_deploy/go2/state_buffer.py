"""Thread-safe latest LowState handoff from DDS callbacks to control loops."""
from __future__ import annotations

import time
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_


class LatestLowState:
    def __init__(self) -> None:
        self._lock = Lock()
        self._msg: LowState_ | None = None
        self._updates = 0
        self._received_at = 0.0

    def handle(self, msg: LowState_) -> None:
        with self._lock:
            self._msg = msg
            self._updates += 1
            self._received_at = time.perf_counter()

    def snapshot(self) -> tuple[LowState_ | None, int, float]:
        """Return the latest message, total update count, and receive timestamp."""
        with self._lock:
            return self._msg, self._updates, self._received_at
