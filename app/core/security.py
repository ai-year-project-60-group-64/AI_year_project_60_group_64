from datetime import UTC, datetime, timedelta
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import OAuth2PasswordBearer
from pwdlib import PasswordHash

from app.core.config import Settings
from app.db.models import User
from app.db.session import DB

password_hash = PasswordHash.recommended()
# Dummy hash avoids a quick response for unknown usernames.
DUMMY_HASH = password_hash.hash("dummy-not-a-real-account")
oauth2 = OAuth2PasswordBearer(tokenUrl="auth/token")


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


Config = Annotated[Settings, Depends(get_settings)]


def unauthorized() -> HTTPException:
    return HTTPException(401, "Invalid credentials or token", headers={"WWW-Authenticate": "Bearer"})


def issue_token(user_id: int, config: Settings) -> str:
    now = datetime.now(UTC)
    return jwt.encode(
        {"sub": str(user_id), "iat": now, "exp": now + timedelta(minutes=config.jwt_expire_minutes)},
        config.jwt_secret.get_secret_value(), algorithm="HS256",
    )


def current_user(token: Annotated[str, Depends(oauth2)], db: DB, config: Config) -> User:
    try:
        payload = jwt.decode(token, config.jwt_secret.get_secret_value(), algorithms=["HS256"],
                             options={"require": ["sub", "iat", "exp"]})
        user_id = int(payload["sub"])
    except (jwt.InvalidTokenError, ValueError, TypeError) as exc:
        raise unauthorized() from exc
    user = db.get(User, user_id)
    if user is None:
        raise unauthorized()
    return user


CurrentUser = Annotated[User, Depends(current_user)]
