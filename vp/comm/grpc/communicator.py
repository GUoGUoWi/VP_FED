from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from concurrent import futures
from typing import Any

try:
    import grpc
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "gRPC is required for GRPCCommunicator. "
        "Install it with:  pip install grpcio grpcio-tools"
    ) from exc

from vp.comm.base import Communicator
from vp.utils.serialization import deserialize_parameters, serialize_parameters

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default limits
# ---------------------------------------------------------------------------
_DEFAULT_MAX_MESSAGE_SIZE: int = 256 * 1024 * 1024  # 256 MiB

# ---------------------------------------------------------------------------
# Raw-proto helpers (no generated *_pb2* code required)
#
# We encode / decode the three-field messages manually using the minimal
# ``grpc`` utilities so that the module works even when the .proto file
# has not been compiled with ``grpc_tools.protoc``.
# ---------------------------------------------------------------------------

_FL_SERVICE_NAME = "vp.comm.grpc.FLService"
_SEND_PAYLOAD_METHOD = f"/{_FL_SERVICE_NAME}/SendPayload"
_STREAM_PAYLOADS_METHOD = f"/{_FL_SERVICE_NAME}/StreamPayloads"


def _encode_payload_request(from_id: str, to_id: str, data: bytes) -> bytes:
    """Encode a ``PayloadRequest`` message into raw protobuf bytes.

    Field layout (proto3 wire format):
        field 1 (from_id) : tag 0x0a, length-delimited string
        field 2 (to_id)   : tag 0x12, length-delimited string
        field 3 (data)    : tag 0x1a, length-delimited bytes
    """
    parts: list[bytes] = []

    if from_id:
        encoded = from_id.encode("utf-8")
        parts.append(b"\x0a" + _encode_varint(len(encoded)) + encoded)
    if to_id:
        encoded = to_id.encode("utf-8")
        parts.append(b"\x12" + _encode_varint(len(encoded)) + encoded)
    if data:
        parts.append(b"\x1a" + _encode_varint(len(data)) + data)

    return b"".join(parts)


def _decode_payload_request(raw: bytes) -> tuple[str, str, bytes]:
    """Decode raw protobuf bytes into ``(from_id, to_id, data)``."""
    from_id = ""
    to_id = ""
    data = b""
    pos = 0
    length = len(raw)

    while pos < length:
        field_tag = raw[pos]
        pos += 1
        value_len, pos = _decode_varint(raw, pos)
        value = raw[pos : pos + value_len]
        pos += value_len

        if field_tag == 0x0A:
            from_id = value.decode("utf-8")
        elif field_tag == 0x12:
            to_id = value.decode("utf-8")
        elif field_tag == 0x1A:
            data = value

    return from_id, to_id, data


def _encode_payload_response(
    success: bool,
    message: str = "",
    data: bytes = b"",
) -> bytes:
    """Encode a ``PayloadResponse`` message into raw protobuf bytes.

    Field layout:
        field 1 (success) : tag 0x08, varint bool
        field 2 (message) : tag 0x12, length-delimited string
        field 3 (data)    : tag 0x1a, length-delimited bytes
    """
    parts: list[bytes] = []

    if success:
        parts.append(b"\x08\x01")
    if message:
        encoded = message.encode("utf-8")
        parts.append(b"\x12" + _encode_varint(len(encoded)) + encoded)
    if data:
        parts.append(b"\x1a" + _encode_varint(len(data)) + data)

    return b"".join(parts)


def _decode_payload_response(raw: bytes) -> tuple[bool, str, bytes]:
    """Decode raw bytes into ``(success, message, data)``."""
    success = False
    message = ""
    data = b""
    pos = 0
    length = len(raw)

    while pos < length:
        field_tag = raw[pos]
        pos += 1

        if field_tag == 0x08:
            # varint-encoded bool
            val, pos = _decode_varint(raw, pos)
            success = val != 0
        elif field_tag == 0x12:
            value_len, pos = _decode_varint(raw, pos)
            message = raw[pos : pos + value_len].decode("utf-8")
            pos += value_len
        elif field_tag == 0x1A:
            value_len, pos = _decode_varint(raw, pos)
            data = raw[pos : pos + value_len]
            pos += value_len
        else:
            # Unknown field -- skip (best effort for forward compat)
            break

    return success, message, data


# --- tiny varint helpers ---------------------------------------------------

def _encode_varint(value: int) -> bytes:
    """Encode an unsigned integer as a protobuf varint."""
    result = bytearray()
    while value > 0x7F:
        result.append((value & 0x7F) | 0x80)
        value >>= 7
    result.append(value & 0x7F)
    return bytes(result)


def _decode_varint(buf: bytes, pos: int) -> tuple[int, int]:
    """Decode a varint starting at *pos*, returning ``(value, new_pos)``."""
    result = 0
    shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            break
        shift += 7
    return result, pos


# ---------------------------------------------------------------------------
# gRPC servicer (server-side handler)
# ---------------------------------------------------------------------------

class _FLServiceServicer(grpc.GenericRpcHandler):
    """Server-side handler that implements ``FLService/SendPayload``.

    Incoming messages are deposited into the per-node *inbox* which is a
    ``defaultdict(list)`` shared with the owning :class:`GRPCCommunicator`.
    """

    def __init__(
        self,
        inbox: dict[str, list[dict[str, Any]]],
        inbox_lock: threading.Lock,
        inbox_event: dict[str, threading.Event],
    ) -> None:
        self._inbox = inbox
        self._lock = inbox_lock
        self._events = inbox_event

    # -- grpc.GenericRpcHandler interface -----------------------------------

    def service(
        self,
        handler_call_details: grpc.HandlerCallDetails,
    ) -> grpc.RpcMethodHandler | None:
        method = handler_call_details.method

        if method == _SEND_PAYLOAD_METHOD:
            return grpc.unary_unary_rpc_method_handler(
                self._handle_send_payload,
                request_deserializer=None,
                response_serializer=None,
            )
        if method == _STREAM_PAYLOADS_METHOD:
            return grpc.stream_stream_rpc_method_handler(
                self._handle_stream_payloads,
                request_deserializer=None,
                response_serializer=None,
            )
        return None

    # -- RPC implementations ------------------------------------------------

    def _handle_send_payload(
        self,
        request: bytes,
        context: grpc.ServicerContext,
    ) -> bytes:
        from_id, to_id, data = _decode_payload_request(request)
        logger.debug("Received payload from '%s' for '%s' (%d bytes)", from_id, to_id, len(data))

        try:
            payload = deserialize_parameters(data)
        except Exception:
            logger.exception("Failed to deserialize payload from '%s'", from_id)
            return _encode_payload_response(
                success=False,
                message="Deserialization failed on receiver side.",
            )

        message_envelope: dict[str, Any] = {"from": from_id, "payload": payload}

        with self._lock:
            self._inbox[to_id].append(message_envelope)
            # Wake up any thread blocked in receive()
            event = self._events.setdefault(to_id, threading.Event())
            event.set()

        return _encode_payload_response(success=True, message="OK")

    def _handle_stream_payloads(
        self,
        request_iterator: Any,
        context: grpc.ServicerContext,
    ) -> Any:
        """Bidirectional streaming: accept a stream of requests and yield
        responses one-for-one."""
        for request in request_iterator:
            response = self._handle_send_payload(request, context)
            yield response


# ---------------------------------------------------------------------------
# GRPCCommunicator
# ---------------------------------------------------------------------------

class GRPCCommunicator(Communicator):
    """Distributed communicator that transports payloads over gRPC.

    Parameters
    ----------
    addresses:
        Mapping of ``node_id`` to ``"host:port"`` strings.  Every node that
        will participate must be listed here.  The communicator uses this map
        to look up the target address when :meth:`send` is called.
    max_message_size:
        Maximum gRPC message size in bytes.  Defaults to 256 MiB.
    """

    def __init__(
        self,
        addresses: dict[str, str],
        max_message_size: int = _DEFAULT_MAX_MESSAGE_SIZE,
    ) -> None:
        self._addresses = dict(addresses)
        self._max_message_size = max_message_size

        # Inbox: thread-safe storage for received messages.
        self._inbox: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._inbox_lock = threading.Lock()
        self._inbox_events: dict[str, threading.Event] = {}

        # Server state
        self._server: grpc.Server | None = None
        self._server_node_id: str | None = None

        # Channel cache (lazily created)
        self._channels: dict[str, grpc.Channel] = {}
        self._channels_lock = threading.Lock()

    # -- Channel management -------------------------------------------------

    def _channel_options(self) -> list[tuple[str, int]]:
        return [
            ("grpc.max_send_message_length", self._max_message_size),
            ("grpc.max_receive_message_length", self._max_message_size),
        ]

    def _get_channel(self, node_id: str) -> grpc.Channel:
        """Return a (cached) insecure channel to *node_id*."""
        with self._channels_lock:
            if node_id not in self._channels:
                address = self._addresses.get(node_id)
                if address is None:
                    raise ValueError(
                        f"No address configured for node '{node_id}'. "
                        f"Known nodes: {list(self._addresses)}"
                    )
                self._channels[node_id] = grpc.insecure_channel(
                    address, options=self._channel_options()
                )
            return self._channels[node_id]

    # -- Communicator interface ---------------------------------------------

    def send(self, from_id: str, to_id: str, payload: dict[str, Any]) -> None:
        """Send *payload* from *from_id* to *to_id* via gRPC unary call."""
        data = serialize_parameters(payload)
        request = _encode_payload_request(from_id, to_id, data)

        channel = self._get_channel(to_id)
        response_bytes: bytes = channel.unary_unary(
            _SEND_PAYLOAD_METHOD,
            request_serializer=None,
            response_deserializer=None,
        )(request)

        success, message, _ = _decode_payload_response(response_bytes)
        if not success:
            raise RuntimeError(
                f"gRPC send from '{from_id}' to '{to_id}' failed: {message}"
            )

        logger.debug("Sent payload from '%s' to '%s' (%d bytes)", from_id, to_id, len(data))

    def receive(
        self,
        node_id: str,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Block until a message for *node_id* arrives and return it.

        Parameters
        ----------
        timeout:
            Maximum seconds to wait.  ``None`` means wait forever.

        Raises
        ------
        TimeoutError
            If *timeout* elapses with no message arriving.
        RuntimeError
            If the local gRPC server has not been started.
        """
        if self._server is None:
            raise RuntimeError(
                "Cannot receive messages: the gRPC server has not been started. "
                "Call start_server() first."
            )

        deadline = None if timeout is None else time.monotonic() + timeout

        while True:
            with self._inbox_lock:
                queue = self._inbox[node_id]
                if queue:
                    return queue.pop(0)
                # Prepare event for waiting
                event = self._inbox_events.setdefault(
                    node_id, threading.Event()
                )
                event.clear()

            # Wait outside the lock so senders are not blocked.
            remaining = (
                None
                if deadline is None
                else max(0.0, deadline - time.monotonic())
            )
            signalled = event.wait(timeout=remaining)

            if not signalled:
                # Timed out -- one last check before raising.
                with self._inbox_lock:
                    queue = self._inbox[node_id]
                    if queue:
                        return queue.pop(0)
                raise TimeoutError(
                    f"Timed out waiting for a message for node '{node_id}' "
                    f"after {timeout}s."
                )

    def broadcast(
        self,
        from_id: str,
        to_ids: list[str],
        payload: dict[str, Any],
    ) -> None:
        """Send *payload* from *from_id* to every node in *to_ids*."""
        # Serialize once, then fan out to all recipients.
        data = serialize_parameters(payload)

        errors: list[str] = []
        for to_id in to_ids:
            try:
                request = _encode_payload_request(from_id, to_id, data)
                channel = self._get_channel(to_id)
                response_bytes: bytes = channel.unary_unary(
                    _SEND_PAYLOAD_METHOD,
                    request_serializer=None,
                    response_deserializer=None,
                )(request)
                success, message, _ = _decode_payload_response(response_bytes)
                if not success:
                    errors.append(f"{to_id}: {message}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{to_id}: {exc}")

        if errors:
            detail = "; ".join(errors)
            raise RuntimeError(
                f"Broadcast from '{from_id}' failed for some targets: {detail}"
            )

        logger.debug(
            "Broadcast payload from '%s' to %d nodes (%d bytes each)",
            from_id,
            len(to_ids),
            len(data),
        )

    # -- Server lifecycle ---------------------------------------------------

    def start_server(self, node_id: str, port: int) -> None:
        """Start a gRPC server that listens on *port* for *node_id*.

        Parameters
        ----------
        node_id:
            The logical node identifier whose messages this server accepts.
        port:
            TCP port to bind to (on all interfaces, ``[::]:<port>``).

        Raises
        ------
        RuntimeError
            If a server is already running.
        """
        if self._server is not None:
            raise RuntimeError(
                f"A gRPC server is already running for node "
                f"'{self._server_node_id}'. Call stop_server() first."
            )

        servicer = _FLServiceServicer(
            inbox=self._inbox,
            inbox_lock=self._inbox_lock,
            inbox_event=self._inbox_events,
        )

        server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=10),
            handlers=[servicer],
            options=self._channel_options(),
        )
        server.add_insecure_port(f"[::]:{port}")
        server.start()

        self._server = server
        self._server_node_id = node_id

        logger.info(
            "gRPC server started for node '%s' on port %d", node_id, port
        )

    def stop_server(self, grace: float = 5.0) -> None:
        """Gracefully stop the running gRPC server.

        Parameters
        ----------
        grace:
            Grace period in seconds for in-flight RPCs to complete.
        """
        if self._server is None:
            return

        logger.info(
            "Stopping gRPC server for node '%s' ...", self._server_node_id
        )
        self._server.stop(grace=grace)
        self._server = None
        self._server_node_id = None

    # -- Cleanup ------------------------------------------------------------

    def close(self) -> None:
        """Stop the server and close all cached channels."""
        self.stop_server()
        with self._channels_lock:
            for channel in self._channels.values():
                channel.close()
            self._channels.clear()
        logger.info("GRPCCommunicator closed.")

    def __del__(self) -> None:  # pragma: no cover
        # Best-effort cleanup on garbage collection.
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass
