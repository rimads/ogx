# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import ipaddress
import socket
from collections.abc import Iterable
from urllib.parse import unquote, urlparse

_IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


def _is_non_public_ip(addr: _IPAddress) -> bool:
    """Return True when an address is not publicly routable."""
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return _is_non_public_ip(addr.ipv4_mapped)
    return not addr.is_global


def _raise_blocked_ip_error(hostname: str) -> None:
    raise ValueError(f"Failed to fetch URL: requests to private IP addresses are not allowed ({hostname})")


def resolve_public_ips(hostname: str) -> list[str]:
    """Resolve a hostname and return the public IP addresses it maps to.

    Raises:
        ValueError: If the hostname is unresolvable or any resolved address is
            not publicly routable (private, loopback, link-local, reserved, ...).
    """
    try:
        addr = ipaddress.ip_address(hostname)
    except ValueError:
        try:
            infos = socket.getaddrinfo(hostname, None, socket.AF_UNSPEC, socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise ValueError(f"Failed to resolve hostname: {hostname}") from exc
        ips = [str(info[4][0]) for info in infos]
    else:
        ips = [str(addr)]

    for ip in ips:
        if _is_non_public_ip(ipaddress.ip_address(ip)):
            _raise_blocked_ip_error(hostname)
    return list(dict.fromkeys(ips))


def validate_url_not_private(url: str) -> None:
    """Reject URLs that resolve to private or loopback IP addresses.

    Raises:
        ValueError: If the URL hostname resolves to a blocked IP range or cannot be resolved.
    """
    parsed = urlparse(url)
    hostname = parsed.hostname
    if not hostname:
        raise ValueError(f"Failed to parse hostname from URL: {url}")

    resolve_public_ips(hostname)


def http_origin_and_path(url: str) -> tuple[tuple[str, str, int], str] | None:
    """Split an http(s) URL into ((scheme, host, port), path); None for anything a trusted prefix must not match.

    User info, an invalid port and dot segments (also percent-encoded) give None.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return None
    path = parsed.path or "/"
    if any(segment in (".", "..") for segment in unquote(path).replace("\\", "/").split("/")):
        return None
    return (parsed.scheme, parsed.hostname, port), path


def parse_trusted_url_prefix(prefix: str) -> tuple[tuple[str, str, int], str]:
    """Parse a configured trusted URL prefix, raising ValueError for one that could not match as written."""
    parts = http_origin_and_path(prefix)
    if parts is None:
        raise ValueError(
            f"Failed to parse trusted URL prefix '{prefix}': need an http(s) URL with a host and a valid port, "
            "without user info or dot segments"
        )
    parsed = urlparse(prefix)
    if parsed.query or parsed.fragment or parsed.params:
        raise ValueError(f"Failed to parse trusted URL prefix '{prefix}': query, params and fragment are not allowed")
    if parts[1] == "/":
        raise ValueError(f"Failed to parse trusted URL prefix '{prefix}': the path must not be empty or '/'")
    if "//" in parts[1]:
        raise ValueError(f"Failed to parse trusted URL prefix '{prefix}': the path must not contain '//'")
    return parts


def matches_trusted_url_prefix(url: str, prefixes: Iterable[str]) -> bool:
    """Whether url has the scheme, host and port of a prefix and a path equal to or under the prefix path."""
    target = http_origin_and_path(url)
    if target is None:
        return False
    origin, path = target
    for prefix in prefixes:
        trusted = http_origin_and_path(prefix)
        if trusted is None or trusted[0] != origin:
            continue
        base = trusted[1]
        if path == base or path.startswith(base if base.endswith("/") else base + "/"):
            return True
    return False
