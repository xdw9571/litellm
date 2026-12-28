"""Gets a server that was just installed or moved its OAuth client, so any app can start sign-in on it."""

import asyncio
from collections.abc import Sequence
from typing import Final

from fastapi import HTTPException, Request

from litellm._logging import verbose_proxy_logger
from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy.management_endpoints.mcp_connector_import import MCPConnectorImportResult
from litellm.proxy.mcp_server.db import get_mcp_server
from litellm.proxy.mcp_server.discoverable_endpoints import register_client_with_server
from litellm.proxy.mcp_server.mcp_catalog import (
    load_mcp_catalog,
    registers_its_own_client,
    takes_an_admins_client,
)
from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
from litellm.proxy.mcp_server.oauth_utils import configured_proxy_base_url, get_cimd_client_id
from litellm.proxy.utils import get_prisma_client_or_throw
from litellm.types.mcp import MCPAuth

_DEADLINE_SECONDS: Final = 20

_NO_PUBLIC_URL: Final = "PROXY_BASE_URL isn't set. Once it's set to this gateway's public URL, you can register."
_TOO_SLOW: Final = "The vendor took too long to answer. Retry in a moment."
_FAILED: Final = "Could not register with the vendor. Retry in a moment."
_NO_CLIENT: Final = "The vendor did not give LiteLLM an OAuth client. Retry, or add a client ID with the server form."


async def register_installed_clients(
    request: Request, imported: Sequence[MCPConnectorImportResult]
) -> tuple[tuple[str, str], ...]:
    """Register an OAuth client for each installed server whose vendor registers clients.

    They run side by side under one deadline and never replace a stored client. Never raises for a vendor or save
    failure: the name and reason of each server left without a usable client are returned."""
    self_registering: Final = frozenset(
        preset["name"] for preset in load_mcp_catalog()["servers"] if registers_its_own_client(preset)
    )
    waiting: Final = tuple(entry for entry in imported if entry.name in self_registering)
    reasons: Final = await asyncio.gather(*(_why_unregistered(request, entry.server_id) for entry in waiting))
    return tuple((entry.name, why) for entry, why in zip(waiting, reasons) if why is not None)


async def register_moved_client(
    request: Request,
    before: LiteLLM_MCPServerTable | None,
    after: LiteLLM_MCPServerTable,
) -> None:
    """After a URL change, register at the new address if nothing saved says where the server signs in.

    An admin's own client is never replaced. Never raises for a vendor or save failure."""
    if before is None or before.url == after.url:
        return
    stored: Final = before.credentials or {}
    if stored.get("client_id") and not stored.get("redirect_uris"):  # only registration records redirect_uris
        return
    if _signs_in_through_the_gateway(after) and not takes_an_admins_client(after.url):
        await _attempt(request, after.server_id, replace_stale_client=True)


def _signs_in_through_the_gateway(server: LiteLLM_MCPServerTable) -> bool:
    """False for another kind of sign-in, or once any sign-in address is saved."""
    return (
        server.auth_type == MCPAuth.oauth2
        and not server.delegate_auth_to_upstream
        and server.oauth2_flow != "client_credentials"
        and not (server.issuer or server.authorization_url or server.token_url or server.registration_url)
    )


async def _why_unregistered(request: Request, server_id: str) -> str | None:
    """Decided by what is stored, since a call can fail after saving and can succeed without saving."""
    try:
        reason: Final = await _attempt(request, server_id, replace_stale_client=False)
        return None if await _has_usable_client(server_id) else reason
    except Exception as e:  # noqa: BLE001  # the server is installed; a failed read is reported, not a 500
        verbose_proxy_logger.warning("MCP client check failed for server_id=%s: %s", server_id, type(e).__name__)
        return _FAILED


async def _attempt(request: Request, server_id: str, *, replace_stale_client: bool) -> str:
    """The reason to give if the server turns out to have no client after trying to register one."""
    try:
        if configured_proxy_base_url() is None:
            return _NO_PUBLIC_URL
        await asyncio.wait_for(
            _register_through_a_change(request, server_id, replace_stale_client), timeout=_DEADLINE_SECONDS
        )
    except asyncio.TimeoutError:
        return _TOO_SLOW
    except HTTPException as e:
        return str(e.detail)
    except Exception as e:  # noqa: BLE001  # any vendor failure is reported, not a 500
        verbose_proxy_logger.warning("MCP client registration failed for server_id=%s: %s", server_id, type(e).__name__)
        return _FAILED
    else:
        return _NO_CLIENT
    finally:
        # A vendor that was only briefly down must not keep the next sign-in waiting out the cooldown
        global_mcp_server_manager.end_oauth_discovery_cooldown(server_id)


async def _register_through_a_change(request: Request, server_id: str, replace_stale_client: bool) -> None:
    """A save or reload mid-registration answers 503, so try once more with the server as it is now."""
    try:
        await _register(request, server_id, replace_stale_client)
    except HTTPException as e:
        if e.status_code != 503:
            raise
        await _register(request, server_id, replace_stale_client)


async def _register(request: Request, server_id: str, replace_stale_client: bool) -> None:
    async with global_mcp_server_manager.catalog.operation():
        server: Final = global_mcp_server_manager.get_mcp_server_by_id(server_id)
        if server is None:
            return
        await register_client_with_server(
            request=request,
            mcp_server=server,
            client_name="LiteLLM Proxy",
            grant_types=("authorization_code", "refresh_token"),
            response_types=("code",),
            token_endpoint_auth_method="none",
            fallback_client_id=server_id,
            replace_stale_client=replace_stale_client,
        )


async def _has_usable_client(server_id: str) -> bool:
    prisma_client: Final = get_prisma_client_or_throw("Database not connected. Cannot read MCP OAuth client.")
    stored: Final = await get_mcp_server(prisma_client, server_id, use_writer=True)
    if stored is not None and stored.credentials and stored.credentials.get("client_id"):
        return True
    server: Final = global_mcp_server_manager.get_mcp_server_by_id(server_id)
    return server is not None and get_cimd_client_id(server) is not None
