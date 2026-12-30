from datetime import date

import httpx
from app.schemas import (
    DoctorReviewRequest,
    HistoryDetail,
    HistoryResponse,
    Label,
    TokenResponse,
    UserResponse,
)


class ApiError(Exception):
    """An API failure with a user-facing message and optional HTTP status."""

    def __init__(self, message: str, status: int | None = None):
        """Create an API error that can be displayed to the user.

        Args:
            message: Human-readable error description.
            status: HTTP status code, or None for a connection failure.

        Returns:
            None.
        """
        super().__init__(message)
        self.status = status


class ApiClient:
    """A JWT-aware HTTP client for the shared FastAPI service."""

    def __init__(self, base_url: str, token: str | None = None):
        """Configure a client for the shared FastAPI service.

        Args:
            base_url: API URL including its scheme and optional port.
            token: Bearer JWT, or None for an unauthenticated request.

        Returns:
            None.
        """
        self.base_url = base_url.rstrip("/")
        self.token = token

    def request(self, method: str, path: str, *, data: dict[str, str] | None = None,
                params: dict[str, str | int] | None = None,
                json_body: DoctorReviewRequest | None = None) -> httpx.Response:
        """Send an HTTP request and translate failed responses into API errors.

        Args:
            method: HTTP method such as GET, POST or PUT.
            path: API path beginning with a slash.
            data: Optional form fields used by the token endpoint.
            params: Optional query parameters.
            json_body: Optional validated review to serialize as JSON.

        Returns:
            httpx.Response: Successful HTTP response.

        Raises:
            ApiError: The connection fails or the server returns a non-success status.
        """
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        try:
            response = httpx.request(method, self.base_url + path, headers=headers,
                                     data=data, params=params, json=json_body.model_dump() if json_body else None,
                                     timeout=15, follow_redirects=False)
        except httpx.RequestError as exc:
            raise ApiError("API недоступен. Проверьте адрес и запуск сервера.") from exc
        if response.status_code == 401:
            message = "Сессия истекла. Войдите снова." if self.token else "Неверный логин или пароль."
            raise ApiError(message, 401)
        if response.status_code == 404:
            raise ApiError("Запись не найдена или недоступна.", 404)
        if not response.is_success:
            raise ApiError(f"API вернул ошибку {response.status_code}. Попробуйте ещё раз.",
                           response.status_code)
        return response

    def login(self, username: str, password: str) -> str:
        """Exchange account credentials for a JWT using the existing token endpoint.

        Args:
            username: Account login.
            password: Account password; it is sent as a form field.

        Returns:
            str: Access token returned by the API.

        Raises:
            ApiError: Credentials are rejected or the API is unavailable.
            ValidationError: The token response does not match the expected schema.
        """
        response = self.request("POST", "/auth/token", data={"username": username, "password": password})
        return TokenResponse.model_validate(response.json()).access_token

    def me(self) -> UserResponse:
        """Load the account associated with this client token. No arguments are required.

        Returns:
            UserResponse: Authenticated account identifier and username.

        Raises:
            ApiError: The token is invalid or the request fails.
            ValidationError: The account response has an unexpected format.
        """
        return UserResponse.model_validate(self.request("GET", "/auth/me").json())

    def history(self, *, limit: int, offset: int, label: Label | None = None,
                date_from: date | None = None, date_to: date | None = None) -> HistoryResponse:
        """Load a filtered page of the authenticated account prediction history.

        Args:
            limit: Maximum number of records in the page.
            offset: Number of matching records to skip.
            label: Optional exact model category.
            date_from: Optional first included day in UTC.
            date_to: Optional last included day in UTC.

        Returns:
            HistoryResponse: Matching records, total count and pagination values.

        Raises:
            ApiError: Authorization, validation or connection fails.
            ValidationError: The response does not match the history schema.
        """
        params: dict[str, str | int] = {"limit": limit, "offset": offset}
        if label is not None:
            params["label"] = label
        if date_from is not None:
            params["date_from"] = date_from.isoformat()
        if date_to is not None:
            params["date_to"] = date_to.isoformat()
        return HistoryResponse.model_validate(self.request("GET", "/history", params=params).json())

    def detail(self, record_id: int) -> HistoryDetail:
        """Load one prediction owned by the authenticated account.

        Args:
            record_id: Identifier of the requested prediction.

        Returns:
            HistoryDetail: Metadata, optional source text, scores and review.

        Raises:
            ApiError: The record is unavailable or the request fails.
            ValidationError: The detail response has an unexpected format.
        """
        return HistoryDetail.model_validate(self.request("GET", f"/history/{record_id}").json())

    def save_review(self, record_id: int, decision: str) -> HistoryDetail:
        """Save or clear the authenticated account review for a prediction.

        Args:
            record_id: Identifier of the prediction being reviewed.
            decision: Review text; whitespace-only text clears the stored review.

        Returns:
            HistoryDetail: Updated prediction details.

        Raises:
            ApiError: The record is unavailable or the server rejects the request.
            ValidationError: The review or response does not match its schema.
        """
        response = self.request("PUT", f"/history/{record_id}/review",
                                json_body=DoctorReviewRequest(decision=decision))
        return HistoryDetail.model_validate(response.json())
