"""Minimal Bale Bot API client using only the Python standard library.

The ``check`` phase of the GitHub Actions workflow runs this module alone
(no torch/diffusers installed yet), so it must not depend on third-party
packages. API reference: https://docs.bale.ai/
Base URL format: https://tapi.bale.ai/bot<TOKEN>/<METHOD>
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid


class BaleError(RuntimeError):
    """Raised when the Bale API returns ``ok: false`` or is unreachable."""


class BaleClient:
    def __init__(
        self,
        token: str,
        base_url: str = "https://tapi.bale.ai/bot",
        http_timeout: float = 30,
        max_retries: int = 2,
    ) -> None:
        if not token:
            raise BaleError("Bale bot token is empty")
        self._base = f"{base_url}{token}/"
        self._http_timeout = http_timeout
        self._max_retries = max_retries

    # ------------------------------------------------------------- low level
    def _request(self, method: str, payload: dict | None = None, timeout: float | None = None):
        body = json.dumps(payload or {}, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self._base}{method}",
            data=body,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                with urllib.request.urlopen(
                    request, timeout=timeout or self._http_timeout
                ) as response:
                    data = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace") if exc.fp else ""
                last_error = BaleError(f"{method} failed: HTTP {exc.code} {detail[:300]}")
                if exc.code < 500 or attempt >= self._max_retries:
                    raise last_error from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = BaleError(f"{method} failed: {exc}")
                if attempt >= self._max_retries:
                    raise last_error from exc
            time.sleep(2**attempt)
        else:  # pragma: no cover - loop always breaks or raises
            raise last_error or BaleError(f"{method} failed")

        if not data.get("ok"):
            raise BaleError(f"{method} returned ok=false: {data.get('description', data)}")
        return data.get("result")

    @staticmethod
    def _encode_multipart(
        fields: dict[str, str],
        file_field: str,
        filename: str,
        file_bytes: bytes,
        content_type: str = "image/jpeg",
    ) -> tuple[bytes, str]:
        boundary = f"----balebot{uuid.uuid4().hex}"
        parts: list[bytes] = []
        for name, value in fields.items():
            parts.append(
                (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                    f"{value}\r\n"
                ).encode("utf-8")
            )
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{file_field}"; '
                f'filename="{filename}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode("utf-8")
        )
        parts.append(file_bytes)
        parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
        return b"".join(parts), f"multipart/form-data; boundary={boundary}"

    # ------------------------------------------------------------------ API
    def get_updates(self, offset: int | None = None, limit: int = 100, timeout: int = 0):
        payload: dict = {"limit": limit, "timeout": timeout}
        if offset is not None:
            payload["offset"] = offset
        # HTTP timeout must outlive the server-side long-poll window.
        return self._request("getUpdates", payload, timeout=timeout + self._http_timeout) or []

    def send_message(self, chat_id, text: str, reply_to_message_id: int | None = None):
        payload: dict = {"chat_id": chat_id, "text": text}
        if reply_to_message_id is not None:
            payload["reply_to_message_id"] = reply_to_message_id
        return self._request("sendMessage", payload)

    def send_chat_action(self, chat_id, action: str = "upload_photo"):
        return self._request("sendChatAction", {"chat_id": chat_id, "action": action})

    def _send_file(
        self,
        method: str,
        file_field: str,
        chat_id,
        data_bytes: bytes,
        filename: str,
        content_type: str,
        caption: str | None = None,
        reply_to_message_id: int | None = None,
    ):
        fields: dict[str, str] = {"chat_id": str(chat_id)}
        if caption:
            fields["caption"] = caption
        if reply_to_message_id is not None:
            fields["reply_to_message_id"] = str(reply_to_message_id)
        body, multipart_type = self._encode_multipart(
            fields, file_field, filename, data_bytes, content_type=content_type
        )
        request = urllib.request.Request(
            f"{self._base}{method}",
            data=body,
            headers={"Content-Type": multipart_type},
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self._http_timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace") if exc.fp else ""
                last_error = BaleError(f"{method} failed: HTTP {exc.code} {detail[:300]}")
                if exc.code < 500 or attempt >= self._max_retries:
                    raise last_error from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = BaleError(f"{method} failed: {exc}")
                if attempt >= self._max_retries:
                    raise last_error from exc
            time.sleep(2**attempt)
        else:  # pragma: no cover
            raise last_error or BaleError(f"{method} failed")
        if not data.get("ok"):
            raise BaleError(f"{method} returned ok=false: {data.get('description', data)}")
        return data.get("result")

    def send_photo(
        self,
        chat_id,
        photo_bytes: bytes,
        filename: str = "image.jpg",
        caption: str | None = None,
        reply_to_message_id: int | None = None,
    ):
        return self._send_file(
            "sendPhoto", "photo", chat_id, photo_bytes, filename, "image/jpeg",
            caption=caption, reply_to_message_id=reply_to_message_id,
        )

    def send_video(
        self,
        chat_id,
        video_bytes: bytes,
        filename: str = "cinema.mp4",
        caption: str | None = None,
        reply_to_message_id: int | None = None,
    ):
        return self._send_file(
            "sendVideo", "video", chat_id, video_bytes, filename, "video/mp4",
            caption=caption, reply_to_message_id=reply_to_message_id,
        )
