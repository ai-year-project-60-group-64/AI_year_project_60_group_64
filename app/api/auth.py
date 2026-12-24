from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.core.security import (
    DUMMY_HASH,
    Config,
    CurrentUser,
    issue_token,
    password_hash,
    unauthorized,
)
from app.db.models import User
from app.db.session import DB
from app.schemas import ErrorResponse, RegisterRequest, TokenResponse, UserResponse

router = APIRouter(prefix="/auth", tags=["Authorization"])


@router.post("/register", response_model=UserResponse, status_code=201,
             responses={400: {"model": ErrorResponse}})
def register(body: RegisterRequest, db: DB) -> User:
    user = User(username=body.username, password_hash=password_hash.hash(body.password))
    db.add(user)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(400, "Username already exists") from exc
    db.refresh(user)
    return user


@router.post("/token", response_model=TokenResponse, responses={401: {"model": ErrorResponse}})
def login(form: Annotated[OAuth2PasswordRequestForm, Depends()], db: DB, config: Config) -> TokenResponse:
    user = db.scalar(select(User).where(User.username == form.username))
    valid = password_hash.verify(form.password, user.password_hash if user else DUMMY_HASH)
    if user is None or not valid:
        raise unauthorized()
    return TokenResponse(access_token=issue_token(user.id, config))


@router.get("/me", response_model=UserResponse, responses={401: {"model": ErrorResponse}})
def me(user: CurrentUser) -> UserResponse:
    """Return the ID and username associated with the current access token."""
    return UserResponse.model_validate(user)
