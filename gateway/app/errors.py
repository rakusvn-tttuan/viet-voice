"""Lỗi theo dạng OpenAI: {"error": {"message", "type", "code"}}."""
from __future__ import annotations


class GatewayError(Exception):
    def __init__(self, message: str, status: int = 400, code: str = "invalid_request_error",
                 type_: str | None = None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code
        self.type = type_ or ("server_error" if status >= 500 else "invalid_request_error")

    def body(self) -> dict:
        return {"error": {"message": self.message, "type": self.type, "code": self.code}}
