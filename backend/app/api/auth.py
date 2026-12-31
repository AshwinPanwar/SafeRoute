"""Guest sessions, registration and login."""

from typing import Annotated
from uuid import UUID

import asyncpg
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import AfterValidator, BaseModel, Field, SecretStr

from app.api.deps import get_pool, get_settings_dep
from app.auth import (
    MAX_PASSWORD_LENGTH,
    MIN_PASSWORD_LENGTH,
    CurrentUser,
    OptionalUser,
    check_password,
    create_token,
    hash_password,
    normalise_email,
)
from app.config import Settings
from app.limits import auth_limit

router = APIRouter(prefix="/api/auth", tags=["auth"])

Pool = Annotated[asyncpg.Pool, Depends(get_pool)]
AppSettings = Annotated[Settings, Depends(get_settings_dep)]


class UserOut(BaseModel):
    id: UUID
    email: str | None
    is_guest: bool


class SessionOut(BaseModel):
    token: str
    user: UserOut


class RegisterIn(BaseModel):
    email: Annotated[str, AfterValidator(normalise_email)]
    password: SecretStr = Field(min_length=MIN_PASSWORD_LENGTH, max_length=MAX_PASSWORD_LENGTH)


class LoginIn(BaseModel):
    email: str = Field(max_length=320)
    password: SecretStr = Field(max_length=MAX_PASSWORD_LENGTH)


def _session(row: asyncpg.Record, settings: Settings) -> SessionOut:
    user = UserOut(id=row["id"], email=row["email"], is_guest=row["is_guest"])
    return SessionOut(token=create_token(user.id, settings), user=user)


@router.post("/guest", dependencies=[Depends(auth_limit)])
async def guest(pool: Pool, settings: AppSettings) -> SessionOut:
    row = await pool.fetchrow(
        "INSERT INTO users (is_guest) VALUES (true) RETURNING id, email, is_guest"
    )
    return _session(row, settings)


@router.post("/register", dependencies=[Depends(auth_limit)])
async def register(
    body: RegisterIn, request: Request, current: OptionalUser, pool: Pool, settings: AppSettings
) -> SessionOut:
    """Create an account, or turn the caller's guest user into one so it keeps its documents.

    Unlike login, this has to reveal that an email is taken: hiding it would need email
    verification, which the project does not have.
    """
    # The caller asked to keep a guest's work. A new, empty account would silently lose it.
    if current is None and "authorization" in request.headers:
        raise HTTPException(401, "This guest session has ended, so its work cannot be kept.")
    password_hash = await hash_password(body.password.get_secret_value())
    try:
        if current and current.is_guest:
            # `AND is_guest` makes the upgrade happen once, even for simultaneous requests.
            row = await pool.fetchrow(
                "UPDATE users SET email = $2, password_hash = $3, is_guest = false "
                "WHERE id = $1 AND is_guest RETURNING id, email, is_guest",
                current.id,
                body.email,
                password_hash,
            )
            if row is None:
                raise HTTPException(409, "This guest session already has an account. Sign in.")
        else:
            row = await pool.fetchrow(
                "INSERT INTO users (email, password_hash) VALUES ($1, $2) "
                "RETURNING id, email, is_guest",
                body.email,
                password_hash,
            )
    except asyncpg.UniqueViolationError:
        raise HTTPException(409, "An account with this email already exists.") from None
    return _session(row, settings)


@router.post("/login", dependencies=[Depends(auth_limit)])
async def login(body: LoginIn, pool: Pool, settings: AppSettings) -> SessionOut:
    try:
        email = normalise_email(body.email)
    except ValueError:
        email = None  # matches no row, so every failure looks and costs the same
    row = await pool.fetchrow(
        "SELECT id, email, is_guest, password_hash FROM users WHERE email = $1", email
    )
    valid = await check_password(
        body.password.get_secret_value(), row["password_hash"] if row else None
    )
    if not row or not valid:
        raise HTTPException(401, "Incorrect email or password.")
    return _session(row, settings)


@router.get("/me")
async def me(user: CurrentUser) -> UserOut:
    return UserOut(id=user.id, email=user.email, is_guest=user.is_guest)
