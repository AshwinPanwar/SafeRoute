"""Password hashing, signed session tokens and the `CurrentUser` dependency. Stdlib crypto only."""

import asyncio
import base64
import binascii
import hashlib
import hmac
import json
import re
import secrets
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Annotated
from uuid import UUID

import asyncpg
from fastapi import Depends, HTTPException, Request

from app.api.deps import get_pool, get_settings_dep
from app.config import Settings

MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 1024

# OWASP's 16 MiB scrypt profile, which suits a small instance.
_N, _R, _P = 2**14, 8, 5
_MAX_MEMORY = 64 * 1024 * 1024
# Two threads cap hashing at 32 MiB and two cores however many logins arrive. hashlib.scrypt
# releases the GIL, so the event loop keeps running.
_hash_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="scrypt")

_EMAIL = re.compile(r"[^@\s]+@[^@\s.]+(\.[^@\s.]+)+")


@dataclass(frozen=True, slots=True)
class AuthUser:
    id: UUID
    email: str | None
    is_guest: bool


# ---- Passwords ----


def _derive(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    # JSON can carry unpaired surrogates, which plain UTF-8 encoding rejects.
    normalised = unicodedata.normalize("NFKC", password).encode("utf-8", "surrogatepass")
    return hashlib.scrypt(normalised, salt=salt, n=n, r=r, p=p, maxmem=_MAX_MEMORY, dklen=32)


def _hash(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = _derive(password, salt, _N, _R, _P)
    return f"scrypt${_N}${_R}${_P}${salt.hex()}${digest.hex()}"


def _matches(password: str, stored: str) -> bool:
    _, n, r, p, salt, digest = stored.split("$")
    derived = _derive(password, bytes.fromhex(salt), int(n), int(r), int(p))
    return hmac.compare_digest(derived, bytes.fromhex(digest))


# Same cost as a real hash and matches nothing, so an unknown email takes as long to reject.
_DUMMY_HASH = f"scrypt${_N}${_R}${_P}${secrets.token_hex(16)}${secrets.token_hex(32)}"


async def hash_password(password: str) -> str:
    return await asyncio.get_running_loop().run_in_executor(_hash_pool, _hash, password)


async def check_password(password: str, stored: str | None) -> bool:
    """Always does the full hash. `stored` is None for an unknown email."""
    return await asyncio.get_running_loop().run_in_executor(
        _hash_pool, _matches, password, stored or _DUMMY_HASH
    )


def normalise_email(email: str) -> str:
    """Raises ValueError when it does not look like an address."""
    email = unicodedata.normalize("NFKC", email).strip().lower()
    if len(email) > 254 or not email.isprintable() or not _EMAIL.fullmatch(email):
        raise ValueError("Enter a valid email address.")
    return email


# ---- Tokens: v1.<base64url payload>.<base64url HMAC-SHA256> ----


def _encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _sign(signed_part: str, settings: Settings) -> str:
    key = settings.auth_secret.get_secret_value().encode()
    return _encode(hmac.new(key, signed_part.encode(), hashlib.sha256).digest())


def create_token(user_id: UUID, settings: Settings, *, now: float | None = None) -> str:
    issued = int(time.time() if now is None else now)
    payload = {"sub": str(user_id), "iat": issued, "exp": issued + settings.auth_token_ttl_seconds}
    signed_part = "v1." + _encode(json.dumps(payload, separators=(",", ":")).encode())
    return f"{signed_part}.{_sign(signed_part, settings)}"


def verify_token(token: str, settings: Settings, *, now: float | None = None) -> UUID | None:
    """The user ID, or None if the token is malformed, forged or expired.

    This checks the token alone. `CurrentUser` also confirms the user still exists.
    """
    signed_part, _, signature = token.rpartition(".")
    # Compared as bytes because compare_digest rejects non-ASCII text.
    if not hmac.compare_digest(signature.encode(), _sign(signed_part, settings).encode()):
        return None
    version, _, body = signed_part.partition(".")
    if version != "v1":
        return None
    try:
        payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        user_id, expires = UUID(payload["sub"]), float(payload["exp"])
    except (binascii.Error, ValueError, KeyError, TypeError):
        return None
    return user_id if (time.time() if now is None else now) < expires else None


# ---- Dependencies ----


async def optional_user(
    request: Request,
    pool: Annotated[asyncpg.Pool, Depends(get_pool)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> AuthUser | None:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer":
        return None
    user_id = verify_token(token.strip(), settings)
    if user_id is None:
        return None
    row = await pool.fetchrow("SELECT id, email, is_guest FROM users WHERE id = $1", user_id)
    return AuthUser(**row) if row else None


async def current_user(user: Annotated[AuthUser | None, Depends(optional_user)]) -> AuthUser:
    if user is None:
        raise HTTPException(
            401, "Sign in or continue as a guest.", headers={"WWW-Authenticate": "Bearer"}
        )
    return user


OptionalUser = Annotated[AuthUser | None, Depends(optional_user)]
CurrentUser = Annotated[AuthUser, Depends(current_user)]
