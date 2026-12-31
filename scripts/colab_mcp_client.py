#!/usr/bin/env python3
"""Stdlib-only client for Google's official Colab Remote MCP server.

Endpoint: https://colaboratory.googleapis.com/mcp
Reference: https://developers.google.com/colab/api/reference/mcp

Covers all 10 official MCP tools plus runtime proxy HTTP file upload/download
using short-lived credentials from `get_runtime`.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Iterable

DEFAULT_MCP_ENDPOINT = "https://colaboratory.googleapis.com/mcp"
DEFAULT_TIMEOUT_SEC = 120
DEFAULT_EXEC_TIMEOUT_SEC = 620
DEFAULT_CHUNK_BYTES = 20 * 1024 * 1024  # Safely below the 50 MB API limit.
MAX_REQUEST_CHUNK_BYTES = 45 * 1024 * 1024
_RETRYABLE_STATUS_HINTS = ("DEADLINE_EXCEEDED", "UNAVAILABLE")
_RETRYABLE_HTTP_CODES = {503, 504}
_SSE_PREFIX_RE = re.compile(r"^\s*(?:event|data|id|retry):", re.MULTILINE)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-~+/=]+", re.IGNORECASE)
_PROXY_HEADER_RE = re.compile(
    r"(X-Colab-Runtime-Proxy-Token\s*[:=]\s*)[A-Za-z0-9._\-~+/=]+",
    re.IGNORECASE,
)


def redact_secret(text: str, secrets: Iterable[str | None] = ()) -> str:
    """Redact known secret values and auth header tokens from text."""
    out = text
    for secret in secrets:
        if secret:
            out = out.replace(secret, "<REDACTED>")
    out = _BEARER_RE.sub(r"\1<REDACTED>", out)
    out = _PROXY_HEADER_RE.sub(r"\1<REDACTED>", out)
    return out


class ColabMCPError(RuntimeError):
    """Sanitized error raised on MCP, RPC, or runtime HTTP failures."""

    def __init__(
        self,
        message: str,
        *,
        code: int | str | None = None,
        status_hint: str | None = None,
        http_status: int | None = None,
        secrets: Iterable[str | None] = (),
    ) -> None:
        safe_message = redact_secret(message, secrets)
        super().__init__(safe_message)
        self.code = code
        self.status_hint = status_hint
        self.http_status = http_status

    @property
    def is_retryable(self) -> bool:
        if self.http_status in _RETRYABLE_HTTP_CODES:
            return True
        if self.status_hint and any(h in self.status_hint.upper() for h in _RETRYABLE_STATUS_HINTS):
            return True
        msg_upper = str(self).upper()
        return any(h in msg_upper for h in _RETRYABLE_STATUS_HINTS)


def resolve_quota_project(explicit_project: str | None = None) -> str | None:
    """Resolve the GCP quota project for `x-goog-user-project`."""
    for candidate in (
        explicit_project,
        os.environ.get("COLAB_QUOTA_PROJECT"),
        os.environ.get("GOOGLE_CLOUD_PROJECT"),
    ):
        if candidate and candidate.strip():
            return candidate.strip()
    return None


def resolve_access_token(use_gcloud_adc: bool = False) -> str | None:
    """Resolve a Bearer access token without ever printing it.

    Priority:
    1. `COLAB_ACCESS_TOKEN` environment variable.
    2. `gcloud auth application-default print-access-token` when explicitly
       requested or when the standard ADC file exists.
    """
    env_token = os.environ.get("COLAB_ACCESS_TOKEN", "").strip()
    if env_token:
        return env_token

    adc_path = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
    if not use_gcloud_adc and not adc_path.is_file():
        return None

    try:
        proc = subprocess.run(
            ["gcloud", "auth", "application-default", "print-access-token"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None

    if proc.returncode != 0:
        return None
    token = proc.stdout.strip()
    return token or None


def parse_mcp_http_response(body: str, content_type: str, expected_id: int) -> dict[str, Any]:
    """Parse an MCP Streamable HTTP response (`application/json` or SSE)."""
    ctype = (content_type or "").lower()
    is_sse = "text/event-stream" in ctype or (
        "application/json" not in ctype and bool(_SSE_PREFIX_RE.match(body))
    )
    if not is_sse:
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ColabMCPError(f"Invalid JSON response from MCP server: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ColabMCPError("Expected JSON object in MCP response")
        return parsed

    events: list[dict[str, Any]] = []
    # Split on SSE blank-line event boundaries supporting LF and CRLF.
    for block in re.split(r"\r?\n\r?\n", body):
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("data:"):
                value = line[5:]
                if value.startswith(" "):
                    value = value[1:]
                data_lines.append(value)
        if not data_lines:
            continue
        payload_text = "\n".join(data_lines).strip()
        if not payload_text or payload_text == "[DONE]":
            continue
        try:
            obj = json.loads(payload_text)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            events.append(obj)

    if not events:
        raise ColabMCPError("SSE response contained no valid JSON-RPC events")

    for obj in events:
        if obj.get("id") == expected_id and ("result" in obj or "error" in obj):
            return obj

    for obj in reversed(events):
        if "result" in obj or "error" in obj:
            return obj

    raise ColabMCPError("SSE response contained no JSON-RPC result or error")


def _detect_status_hint(obj: Any) -> str | None:
    if isinstance(obj, dict):
        for key in ("status", "reason", "errorCode", "code"):
            val = obj.get(key)
            if isinstance(val, str):
                for hint in _RETRYABLE_STATUS_HINTS:
                    if hint in val.upper():
                        return hint
        for val in obj.values():
            found = _detect_status_hint(val)
            if found:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _detect_status_hint(item)
            if found:
                return found
    elif isinstance(obj, str):
        upper = obj.upper()
        for hint in _RETRYABLE_STATUS_HINTS:
            if hint in upper:
                return hint
    return None


def extract_tool_payload(
    rpc_response: dict[str, Any],
    *,
    secrets: Iterable[str | None] = (),
) -> dict[str, Any]:
    """Extract the structured payload from a JSON-RPC `tools/call` response."""
    if "error" in rpc_response and rpc_response["error"] is not None:
        err = rpc_response["error"]
        if isinstance(err, dict):
            code = err.get("code")
            msg = str(err.get("message") or err)
            hint = _detect_status_hint(err)
        else:
            code = None
            msg = str(err)
            hint = _detect_status_hint(msg)
        raise ColabMCPError(
            f"MCP RPC error ({code}): {msg}",
            code=code,
            status_hint=hint,
            secrets=secrets,
        )

    result = rpc_response.get("result")
    if result is None:
        return {}
    if not isinstance(result, dict):
        return {"value": result}

    if result.get("isError") is True:
        content = result.get("content") or []
        parts = [
            str(block.get("text", ""))
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        err_text = "\n".join(p for p in parts if p).strip() or json.dumps(result, ensure_ascii=False)
        raise ColabMCPError(
            f"MCP tool error: {err_text}",
            status_hint=_detect_status_hint(result) or _detect_status_hint(err_text),
            secrets=secrets,
        )

    for key in ("structuredContent", "structured_content"):
        if key in result and result[key] is not None:
            sc = result[key]
            if isinstance(sc, dict):
                return sc
            return {"value": sc}

    content = result.get("content") or []
    text_parts = [
        str(block.get("text", ""))
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    if text_parts:
        joined = "\n".join(text_parts).strip()
        if len(text_parts) == 1:
            try:
                parsed = json.loads(joined)
                if isinstance(parsed, dict):
                    return parsed
                if isinstance(parsed, list):
                    return {"items": parsed}
            except json.JSONDecodeError:
                pass
        return {"text": joined}

    return result


def normalize_runtime_path(remote_path: str) -> str:
    """Normalize a Colab runtime path by removing leading slashes and rejecting traversal."""
    cleaned = remote_path.strip().lstrip("/")
    if not cleaned:
        raise ValueError("Remote path must not be empty")
    parts = cleaned.split("/")
    safe_parts: list[str] = []
    for part in parts:
        if part in ("", "."):
            continue
        if part == "..":
            raise ValueError(f"Path traversal ('..') is not allowed in remote path: {remote_path!r}")
        safe_parts.append(part)
    if not safe_parts:
        raise ValueError(f"Remote path resolved to empty path: {remote_path!r}")
    return "/".join(safe_parts)


def _is_timeout_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return True
        if isinstance(reason, str) and "timed out" in reason.lower():
            return True
    return False


class ColabMCPClient:
    """HTTP client for Google's Colab Remote MCP endpoint and runtime proxy."""

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        access_token: str | None = None,
        quota_project: str | None = None,
        use_gcloud_adc: bool = False,
        timeout: int = DEFAULT_TIMEOUT_SEC,
        retry_backoff: float = 1.0,
    ) -> None:
        self.endpoint = (
            endpoint or os.environ.get("COLAB_MCP_ENDPOINT") or DEFAULT_MCP_ENDPOINT
        ).strip()
        self._explicit_token = access_token.strip() if access_token else None
        self.quota_project = resolve_quota_project(quota_project)
        self.use_gcloud_adc = use_gcloud_adc
        self.timeout = timeout
        self.retry_backoff = retry_backoff
        self._mcp_session_id: str | None = None
        self._next_id = 1

    def _get_token(self, *, required: bool) -> str | None:
        token = self._explicit_token or resolve_access_token(use_gcloud_adc=self.use_gcloud_adc)
        if required and not token:
            raise ColabMCPError(
                "No Colab API access token found. Set COLAB_ACCESS_TOKEN or authenticate with "
                "gcloud ADC (`gcloud auth application-default login "
                "--scopes=openid,https://www.googleapis.com/auth/cloud-platform,"
                "https://www.googleapis.com/auth/userinfo.email,"
                "https://www.googleapis.com/auth/colaboratory`)."
            )
        return token

    def _rpc(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        require_auth: bool = True,
        timeout: int | None = None,
    ) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        token = self._get_token(required=require_auth)
        secrets = (token,)

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if self.quota_project:
            headers["x-goog-user-project"] = self.quota_project
        if self._mcp_session_id:
            headers["Mcp-Session-Id"] = self._mcp_session_id

        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params or {},
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        eff_timeout = self.timeout if timeout is None else timeout
        try:
            with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                sid = resp.headers.get("Mcp-Session-Id")
                if sid:
                    self._mcp_session_id = sid
                content_type = resp.headers.get("Content-Type", "")
                body = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            raise ColabMCPError(
                f"HTTP {exc.code} from Colab MCP ({method}): {err_body.strip() or exc.reason}",
                http_status=exc.code,
                status_hint=_detect_status_hint(err_body),
                secrets=secrets,
            ) from exc
        except urllib.error.URLError as exc:
            if _is_timeout_error(exc):
                raise ColabMCPError(
                    f"Request timed out calling Colab MCP ({method}): {exc}",
                    status_hint="DEADLINE_EXCEEDED",
                    secrets=secrets,
                ) from exc
            raise ColabMCPError(
                f"Network error calling Colab MCP ({method}): {exc}",
                status_hint="UNAVAILABLE",
                secrets=secrets,
            ) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise ColabMCPError(
                f"Request timed out calling Colab MCP ({method}): {exc}",
                status_hint="DEADLINE_EXCEEDED",
                secrets=secrets,
            ) from exc

        return parse_mcp_http_response(body, content_type, expected_id=req_id)

    def _call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: int | None = None,
    ) -> dict[str, Any]:
        token = self._get_token(required=True)
        rpc_resp = self._rpc(
            "tools/call",
            {"name": name, "arguments": arguments or {}},
            require_auth=True,
            timeout=timeout,
        )
        return extract_tool_payload(rpc_resp, secrets=(token,))

    # ------------------------------------------------------------------
    # All 10 official Colab Remote MCP tools
    # ------------------------------------------------------------------

    def list_tools(self) -> dict[str, Any]:
        rpc_resp = self._rpc("tools/list", {}, require_auth=False)
        if "error" in rpc_resp and rpc_resp["error"] is not None:
            raise ColabMCPError(f"tools/list failed: {rpc_resp['error']}")
        result = rpc_resp.get("result")
        return result if isinstance(result, dict) else {"tools": []}

    def get_subscription(self) -> dict[str, Any]:
        return self._call_tool("get_subscription", {})

    def list_runtime_specs(self) -> dict[str, Any]:
        return self._call_tool("list_runtime_specs", {})

    def list_runtimes(self) -> dict[str, Any]:
        return self._call_tool("list_runtimes", {})

    def get_runtime(self, name: str) -> dict[str, Any]:
        return self._call_tool("get_runtime", {"name": name})

    def create_runtime(
        self,
        variant: str,
        accelerator: str,
        shape: str = "SHAPE_STANDARD",
        *,
        runtime_id: str | None = None,
        version: str | None = None,
        request_id: str | None = None,
        max_retries: int = 3,
    ) -> dict[str, Any]:
        req_id = request_id or str(uuid.uuid4())
        runtime_obj: dict[str, Any] = {
            "runtimeSpec": {
                "variant": variant,
                "accelerator": accelerator,
                "shape": shape,
            }
        }
        if version:
            runtime_obj["version"] = version
        args: dict[str, Any] = {
            "requestId": req_id,
            "runtime": runtime_obj,
        }
        if runtime_id:
            args["runtimeId"] = runtime_id

        attempt = 0
        while True:
            try:
                return self._call_tool("create_runtime", args)
            except ColabMCPError as exc:
                if not exc.is_retryable or attempt >= max_retries:
                    raise
                attempt += 1
                if self.retry_backoff > 0:
                    time.sleep(min(self.retry_backoff * attempt, 5.0))

    def delete_runtime(self, name: str, *, allow_missing: bool = False) -> dict[str, Any]:
        return self._call_tool(
            "delete_runtime",
            {"name": name, "allowMissing": allow_missing},
        )

    def list_sessions(self, parent: str) -> dict[str, Any]:
        return self._call_tool("list_sessions", {"parent": parent})

    def create_session(self, parent: str, *, session_id: str | None = None) -> dict[str, Any]:
        args: dict[str, Any] = {"parent": parent}
        if session_id:
            args["sessionId"] = session_id
        return self._call_tool("create_session", args)

    def delete_session(self, name: str) -> dict[str, Any]:
        return self._call_tool("delete_session", {"name": name})

    def execute_code(
        self,
        code: str,
        *,
        session: str | None = None,
        runtime: str | None = None,
        execution_id: str | None = None,
        max_reattach: int = 12,
        timeout: int = DEFAULT_EXEC_TIMEOUT_SEC,
    ) -> dict[str, Any]:
        has_session = bool(session and session.strip())
        has_runtime = bool(runtime and runtime.strip())
        if has_session == has_runtime:
            raise ValueError("Specify exactly one of `session` or `runtime` (not both, not neither).")

        args: dict[str, Any] = {"code": code}
        can_reattach = False
        if has_session:
            exec_id = execution_id or str(uuid.uuid4())
            args["session"] = session.strip()  # type: ignore[union-attr]
            args["executionId"] = exec_id
            can_reattach = True
        else:
            args["runtime"] = runtime.strip()  # type: ignore[union-attr]

        attempt = 0
        while True:
            try:
                return self._call_tool("execute_code", args, timeout=timeout)
            except ColabMCPError as exc:
                # Never retry runtime-only executions (no executionId/session reattach guarantee).
                if not can_reattach or not exc.is_retryable or attempt >= max_reattach:
                    raise
                attempt += 1
                if self.retry_backoff > 0:
                    time.sleep(min(self.retry_backoff * attempt, 5.0))

    # ------------------------------------------------------------------
    # Runtime proxy HTTP file transfer (via `get_runtime` connectionInfo)
    # ------------------------------------------------------------------

    def _get_connection_info(self, runtime_name: str) -> tuple[str, str]:
        info = self.get_runtime(runtime_name)
        conn = info.get("connectionInfo") or info.get("connection_info") or {}
        url = str(conn.get("url") or "").rstrip("/")
        token = str(conn.get("token") or "")
        if not url or not token:
            raise ColabMCPError(
                f"Runtime {runtime_name} did not return valid connectionInfo (url/token)."
            )
        return url, token

    def _proxy_request(
        self,
        method: str,
        url: str,
        proxy_token: str,
        *,
        data: bytes | None = None,
        content_type: str | None = None,
        ignore_statuses: set[int] | None = None,
        timeout: int | None = None,
    ) -> urllib.response.addinfourl | None:  # type: ignore[name-defined]
        headers = {"X-Colab-Runtime-Proxy-Token": proxy_token}
        if content_type:
            headers["Content-Type"] = content_type
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        eff_timeout = self.timeout if timeout is None else timeout
        try:
            return urllib.request.urlopen(req, timeout=eff_timeout)
        except urllib.error.HTTPError as exc:
            if ignore_statuses and exc.code in ignore_statuses:
                return None
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            raise ColabMCPError(
                f"Runtime proxy HTTP {exc.code} ({method}): {err_body.strip() or exc.reason}",
                http_status=exc.code,
                secrets=(proxy_token,),
            ) from exc
        except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
            raise ColabMCPError(
                f"Runtime proxy request failed ({method}): {exc}",
                secrets=(proxy_token,),
            ) from exc

    def download_file(self, runtime_name: str, remote_path: str, local_path: Path | str) -> Path:
        norm_path = normalize_runtime_path(remote_path)
        url, proxy_token = self._get_connection_info(runtime_name)
        quoted = urllib.parse.quote(norm_path, safe="/")
        target_url = f"{url}/files/{quoted}"
        dest = Path(local_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        resp = self._proxy_request("GET", target_url, proxy_token)
        assert resp is not None
        try:
            with resp, dest.open("wb") as fh:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
        except OSError as exc:
            raise ColabMCPError(f"Failed writing downloaded file {dest}: {exc}") from exc
        return dest

    def upload_file(
        self,
        runtime_name: str,
        local_path: Path | str,
        remote_path: str,
        *,
        mkdirs: bool = True,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    ) -> dict[str, Any]:
        if chunk_bytes <= 0 or chunk_bytes > MAX_REQUEST_CHUNK_BYTES:
            raise ValueError(
                f"chunk_bytes must be between 1 and {MAX_REQUEST_CHUNK_BYTES}, got {chunk_bytes}"
            )
        src = Path(local_path)
        if not src.is_file():
            raise FileNotFoundError(f"Local file does not exist: {src}")

        norm_path = normalize_runtime_path(remote_path)
        url, proxy_token = self._get_connection_info(runtime_name)

        if mkdirs:
            parts = norm_path.split("/")[:-1]
            prefix: list[str] = []
            for part in parts:
                prefix.append(part)
                dir_quoted = urllib.parse.quote("/".join(prefix), safe="/")
                dir_url = f"{url}/api/contents/{dir_quoted}"
                body = json.dumps({"type": "directory"}).encode("utf-8")
                resp = self._proxy_request(
                    "PUT",
                    dir_url,
                    proxy_token,
                    data=body,
                    content_type="application/json",
                    ignore_statuses={409},
                )
                if resp is not None:
                    resp.close()

        raw = src.read_bytes()
        quoted_file = urllib.parse.quote(norm_path, safe="/")
        file_url = f"{url}/api/contents/{quoted_file}"

        if len(raw) <= chunk_bytes:
            payload = {
                "type": "file",
                "format": "base64",
                "content": base64.b64encode(raw).decode("ascii"),
            }
            resp = self._proxy_request(
                "PUT",
                file_url,
                proxy_token,
                data=json.dumps(payload).encode("utf-8"),
                content_type="application/json",
            )
            assert resp is not None
            with resp:
                resp_body = resp.read().decode("utf-8", errors="replace")
            return {"remote_path": norm_path, "bytes": len(raw), "chunks": 1, "response": resp_body}

        total_chunks = (len(raw) + chunk_bytes - 1) // chunk_bytes
        last_body = ""
        for idx in range(total_chunks):
            start = idx * chunk_bytes
            piece = raw[start : start + chunk_bytes]
            chunk_num = -1 if idx == total_chunks - 1 else idx + 1
            payload = {
                "type": "file",
                "format": "base64",
                "content": base64.b64encode(piece).decode("ascii"),
                "chunk": chunk_num,
            }
            resp = self._proxy_request(
                "PUT",
                file_url,
                proxy_token,
                data=json.dumps(payload).encode("utf-8"),
                content_type="application/json",
            )
            assert resp is not None
            with resp:
                last_body = resp.read().decode("utf-8", errors="replace")
        return {
            "remote_path": norm_path,
            "bytes": len(raw),
            "chunks": total_chunks,
            "response": last_body,
        }


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Client for Google Colab Remote MCP (https://colaboratory.googleapis.com/mcp)"
    )
    parser.add_argument("--endpoint", default=None, help="Override MCP endpoint URL")
    parser.add_argument("--project", default=None, help="GCP quota project (x-goog-user-project)")
    parser.add_argument(
        "--use-gcloud-adc",
        action="store_true",
        help="Allow falling back to `gcloud auth application-default print-access-token`",
    )
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SEC, help="HTTP timeout (s)")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("tools-list", help="List available MCP tools (no auth required)")
    sub.add_parser("subscription", help="Get user Colab subscription tier")
    sub.add_parser("specs", help="List eligible runtime specs")
    sub.add_parser("runtimes", help="List active Colab runtimes")

    p_get = sub.add_parser("get-runtime", help="Get runtime details and proxy connectionInfo")
    p_get.add_argument("name", help="Resource name, e.g. runtimes/<id>")

    p_create = sub.add_parser("create-runtime", help="Create a Colab runtime")
    p_create.add_argument(
        "--variant",
        required=True,
        choices=["VARIANT_CPU", "VARIANT_GPU", "VARIANT_TPU"],
    )
    p_create.add_argument("--accelerator", required=True, help="e.g. NONE, T4, L4, A100")
    p_create.add_argument(
        "--shape",
        default="SHAPE_STANDARD",
        choices=["SHAPE_STANDARD", "SHAPE_HIGHMEM"],
    )
    p_create.add_argument("--runtime-id", default=None)
    p_create.add_argument("--version", default=None)
    p_create.add_argument("--request-id", default=None)

    p_del = sub.add_parser("delete-runtime", help="Delete a Colab runtime")
    p_del.add_argument("name", help="Resource name, e.g. runtimes/<id>")
    p_del.add_argument("--allow-missing", action="store_true")

    p_sess = sub.add_parser("sessions", help="List sessions on a runtime")
    p_sess.add_argument("parent", help="Runtime resource name, e.g. runtimes/<id>")

    p_csess = sub.add_parser("create-session", help="Create a Jupyter kernel session")
    p_csess.add_argument("parent", help="Runtime resource name, e.g. runtimes/<id>")
    p_csess.add_argument("--session-id", default=None)

    p_dsess = sub.add_parser("delete-session", help="Delete a Jupyter kernel session")
    p_dsess.add_argument("name", help="Session name, e.g. runtimes/<id>/sessions/<sid>")

    p_exec = sub.add_parser("exec", help="Execute Python code on a session or runtime")
    target = p_exec.add_mutually_exclusive_group(required=True)
    target.add_argument("--session", help="Target session (runtimes/<id>/sessions/<sid>)")
    target.add_argument("--runtime", help="Target runtime (creates a new session)")
    source = p_exec.add_mutually_exclusive_group(required=True)
    source.add_argument("--code", help="Inline Python code")
    source.add_argument("--file", help="Local Python file to execute")
    p_exec.add_argument("--execution-id", default=None, help="UUID for resumable execution")
    p_exec.add_argument("--max-reattach", type=int, default=12)
    p_exec.add_argument("--exec-timeout", type=int, default=DEFAULT_EXEC_TIMEOUT_SEC)

    p_dl = sub.add_parser("download", help="Download a file from a runtime via HTTP proxy")
    p_dl.add_argument("--runtime", required=True, help="Runtime resource name")
    p_dl.add_argument("--remote", required=True, help="Remote path, e.g. /content/out.json")
    p_dl.add_argument("--local", required=True, help="Local destination path")

    p_ul = sub.add_parser("upload", help="Upload a file to a runtime via HTTP proxy")
    p_ul.add_argument("--runtime", required=True, help="Runtime resource name")
    p_ul.add_argument("--local", required=True, help="Local source file")
    p_ul.add_argument("--remote", required=True, help="Remote path, e.g. /content/in.bin")
    p_ul.add_argument("--no-mkdirs", action="store_true")
    p_ul.add_argument("--chunk-bytes", type=int, default=DEFAULT_CHUNK_BYTES)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    client = ColabMCPClient(
        endpoint=args.endpoint,
        quota_project=args.project,
        use_gcloud_adc=args.use_gcloud_adc,
        timeout=args.timeout,
    )

    try:
        if args.command == "tools-list":
            res = client.list_tools()
            if args.json:
                _print_json(res)
            else:
                tools = res.get("tools", [])
                for tool in tools:
                    print(tool.get("name", ""))
            return 0

        if args.command == "subscription":
            _print_json(client.get_subscription())
            return 0
        if args.command == "specs":
            _print_json(client.list_runtime_specs())
            return 0
        if args.command == "runtimes":
            _print_json(client.list_runtimes())
            return 0
        if args.command == "get-runtime":
            _print_json(client.get_runtime(args.name))
            return 0
        if args.command == "create-runtime":
            _print_json(
                client.create_runtime(
                    args.variant,
                    args.accelerator,
                    args.shape,
                    runtime_id=args.runtime_id,
                    version=args.version,
                    request_id=args.request_id,
                )
            )
            return 0
        if args.command == "delete-runtime":
            _print_json(client.delete_runtime(args.name, allow_missing=args.allow_missing))
            return 0
        if args.command == "sessions":
            _print_json(client.list_sessions(args.parent))
            return 0
        if args.command == "create-session":
            _print_json(client.create_session(args.parent, session_id=args.session_id))
            return 0
        if args.command == "delete-session":
            _print_json(client.delete_session(args.name))
            return 0
        if args.command == "exec":
            code = args.code if args.code is not None else Path(args.file).read_text(encoding="utf-8")
            res = client.execute_code(
                code,
                session=args.session,
                runtime=args.runtime,
                execution_id=args.execution_id,
                max_reattach=args.max_reattach,
                timeout=args.exec_timeout,
            )
            if args.json:
                _print_json(res)
            else:
                if res.get("stdout"):
                    sys.stdout.write(str(res["stdout"]))
                    if not str(res["stdout"]).endswith("\n"):
                        sys.stdout.write("\n")
                if res.get("stderr"):
                    sys.stderr.write(str(res["stderr"]))
                    if not str(res["stderr"]).endswith("\n"):
                        sys.stderr.write("\n")
                if res.get("result") is not None and res.get("result") != "":
                    print(f"[result] {res['result']}")
                if res.get("outputTruncated"):
                    print("[warning] outputTruncated=true", file=sys.stderr)
                err = res.get("executionError")
                if err:
                    print(
                        f"[executionError] {err.get('name')}: {err.get('value')}",
                        file=sys.stderr,
                    )
                    for frame in err.get("traceback") or []:
                        sys.stderr.write(str(frame) + "\n")
            return 1 if res.get("executionError") else 0
        if args.command == "download":
            dest = client.download_file(args.runtime, args.remote, args.local)
            if args.json:
                _print_json({"local_path": str(dest), "bytes": dest.stat().st_size})
            else:
                print(f"Downloaded {args.remote} -> {dest} ({dest.stat().st_size} bytes)")
            return 0
        if args.command == "upload":
            res = client.upload_file(
                args.runtime,
                args.local,
                args.remote,
                mkdirs=not args.no_mkdirs,
                chunk_bytes=args.chunk_bytes,
            )
            _print_json(res)
            return 0
    except (ColabMCPError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
