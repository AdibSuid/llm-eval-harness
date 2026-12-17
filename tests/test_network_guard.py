"""The test suite must never touch the network (CI runs without API keys)."""

import socket

import httpx
import pytest


def test_tcp_connect_is_blocked() -> None:
    with (
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock,
        pytest.raises(RuntimeError, match="network access attempted"),
    ):
        sock.connect(("203.0.113.1", 443))  # TEST-NET-3, never routable


def test_dns_lookup_is_blocked() -> None:
    with pytest.raises(RuntimeError, match="DNS lookup attempted"):
        socket.getaddrinfo("generativelanguage.googleapis.com", 443)


@pytest.mark.anyio
async def test_real_http_client_cannot_reach_the_internet() -> None:
    async with httpx.AsyncClient() as client:
        with pytest.raises(RuntimeError, match="DNS lookup attempted"):
            await client.get("https://generativelanguage.googleapis.com/")
