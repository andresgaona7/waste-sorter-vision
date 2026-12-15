"""Register links between vision and motion.

``RegisterLink`` is the small interface both sides use. ``InMemoryRegisters``
stands in for the motion PC's Modbus server so everything runs on one machine;
``ModbusTcpLink`` talks to a real Modbus TCP server through pymodbus.
"""

from __future__ import annotations

import inspect
import threading
from typing import Protocol, Sequence


class RegisterLink(Protocol):
    def write(self, address: int, values: Sequence[int]) -> None: ...

    def read(self, address: int, count: int) -> list[int]: ...


class InMemoryRegisters:
    """A thread-safe bank of 16-bit holding registers. Each call is atomic,
    like a single Modbus request."""

    def __init__(self, size: int = 128) -> None:
        self._regs = [0] * size
        self._lock = threading.Lock()

    def write(self, address: int, values: Sequence[int]) -> None:
        values = [int(v) for v in values]
        if any(not 0 <= v <= 0xFFFF for v in values):
            raise ValueError("register values must be 0..65535")
        with self._lock:
            self._regs[address: address + len(values)] = values

    def read(self, address: int, count: int) -> list[int]:
        with self._lock:
            return list(self._regs[address: address + count])


class ModbusTcpLink:
    """Client for a real Modbus TCP server (requires ``pip install pymodbus``)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 502, unit: int = 1) -> None:
        from pymodbus.client import ModbusTcpClient  # optional dependency

        self._client = ModbusTcpClient(host, port=port)
        if not self._client.connect():
            raise ConnectionError(f"cannot connect to Modbus server at {host}:{port}")
        # The keyword for the unit id changed across pymodbus versions.
        params = inspect.signature(self._client.write_registers).parameters
        key = next((k for k in ("device_id", "slave", "unit") if k in params), None)
        self._unit = {key: unit} if key else {}

    def write(self, address: int, values: Sequence[int]) -> None:
        result = self._client.write_registers(address, list(values), **self._unit)
        if result.isError():
            raise IOError(f"Modbus write at {address} failed: {result}")

    def read(self, address: int, count: int) -> list[int]:
        result = self._client.read_holding_registers(address, count=count, **self._unit)
        if result.isError():
            raise IOError(f"Modbus read at {address} failed: {result}")
        return list(result.registers)

    def close(self) -> None:
        self._client.close()
