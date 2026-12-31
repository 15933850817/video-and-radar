"""Offline unit tests for scripts/colab_mcp_client.py."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import sys
import urllib.error
import uuid
from pathlib import Path
from unittest import mock

import pytest


def _load_client_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "colab_mcp_client.py"
    spec = importlib.util.spec_from_file_location("colab_mcp_client", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["colab_mcp_client"] = mod
    spec.loader.exec_module(mod)
    return mod


mcp = _load_client_module()


class _FakeResponse:
    def __init__(self, body: bytes | str, headers: dict[str, str] | None = None, status: int = 200) -> None:
        self._buf = io.BytesIO(body.encode("utf-8") if isinstance(body, str) else body)
        self.headers = headers or {"Content-Type": "application/json"}
        self.status = status

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def close(self) -> None:
        self._buf.close()

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def test_parse_mcp_json_and_sse_responses() -> None:
    raw_json = json.dumps({"jsonrpc": "2.0", "id": 7, "result": {"ok": True}})
    parsed = mcp.parse_mcp_http_response(raw_json, "application/json; charset=UTF-8", expected_id=7)
    assert parsed["result"] == {"ok": True}

    sse_body = (
        "event: message\r\n"
        'data: {"jsonrpc":"2.0","method":"notifications/progress","params":{"progress":1}}\r\n\r\n'
        "event: message\n"
        'data: {"jsonrpc":"2.0","id":99,"result":{"structuredContent":{"tier":"PRO"}}}\n\n'
        "event: done\n"
        "data: [DONE]\n\n"
    )
    parsed_sse = mcp.parse_mcp_http_response(sse_body, "text/event-stream", expected_id=99)
    assert parsed_sse["id"] == 99
    assert mcp.extract_tool_payload(parsed_sse) == {"tier": "PRO"}


def test_execute_code_mutual_exclusion_and_reattach() -> None:
    client = mcp.ColabMCPClient(access_token="tok-secret-123", retry_backoff=0.0)

    with pytest.raises(ValueError):
        client.execute_code("print(1)")
    with pytest.raises(ValueError):
        client.execute_code("print(1)", session="runtimes/r1/sessions/s1", runtime="runtimes/r1")

    recorded_args: list[dict] = []
    calls = {"n": 0}

    def fake_urlopen(req, timeout=0):
        body = json.loads(req.data.decode("utf-8"))
        recorded_args.append(body["params"]["arguments"])
        calls["n"] += 1
        if calls["n"] == 1:
            return _FakeResponse(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": body["id"],
                        "error": {"code": -32000, "message": "DEADLINE_EXCEEDED: stream cut"},
                    }
                )
            )
        return _FakeResponse(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "structuredContent": {
                            "stdout": "done\n",
                            "executionId": body["params"]["arguments"]["executionId"],
                        }
                    },
                }
            )
        )

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        out = client.execute_code("print('done')", session="runtimes/r1/sessions/s1")

    assert out["stdout"] == "done\n"
    assert len(recorded_args) == 2
    assert "runtime" not in recorded_args[0]
    assert "runtime" not in recorded_args[1]
    assert recorded_args[0]["executionId"] == recorded_args[1]["executionId"]
    # Confirm auto-generated executionId is a valid UUID4.
    assert uuid.UUID(recorded_args[0]["executionId"]).version == 4

    # Runtime-only target must NOT auto-retry on DEADLINE_EXCEEDED.
    runtime_calls = {"n": 0}

    def fake_runtime_timeout(req, timeout=0):
        runtime_calls["n"] += 1
        body = json.loads(req.data.decode("utf-8"))
        return _FakeResponse(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "error": {"code": -32000, "message": "DEADLINE_EXCEEDED"},
                }
            )
        )

    with mock.patch("urllib.request.urlopen", side_effect=fake_runtime_timeout):
        with pytest.raises(mcp.ColabMCPError):
            client.execute_code("print('once')", runtime="runtimes/r1")
    assert runtime_calls["n"] == 1


def test_create_runtime_payload_and_idempotent_retry() -> None:
    client = mcp.ColabMCPClient(
        access_token="tok-abc",
        quota_project="demo-proj",
        retry_backoff=0.0,
    )
    seen_payloads: list[dict] = []
    seen_headers: list[dict] = []

    def fake_urlopen(req, timeout=0):
        payload = json.loads(req.data.decode("utf-8"))
        seen_payloads.append(payload)
        seen_headers.append({k.lower(): v for k, v in req.header_items()})
        if len(seen_payloads) == 1:
            return _FakeResponse(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": payload["id"],
                        "error": {"code": 4, "message": "DEADLINE_EXCEEDED: still provisioning"},
                    }
                )
            )
        return _FakeResponse(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"structuredContent": {"name": "runtimes/rt-l4"}},
                }
            )
        )

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        rt = client.create_runtime("VARIANT_GPU", "L4", "SHAPE_STANDARD", runtime_id="rt-l4")

    assert rt["name"] == "runtimes/rt-l4"
    assert len(seen_payloads) == 2
    a0 = seen_payloads[0]["params"]["arguments"]
    a1 = seen_payloads[1]["params"]["arguments"]
    assert a0["requestId"] == a1["requestId"]
    assert uuid.UUID(a0["requestId"]).version == 4
    assert a0["runtime"]["runtimeSpec"] == {
        "variant": "VARIANT_GPU",
        "accelerator": "L4",
        "shape": "SHAPE_STANDARD",
    }
    assert a0["runtimeId"] == "rt-l4"
    assert seen_headers[0]["x-goog-user-project"] == "demo-proj"
    assert seen_headers[0]["authorization"] == "Bearer tok-abc"


def test_normalize_runtime_path_and_chunked_upload(tmp_path: Path) -> None:
    assert mcp.normalize_runtime_path("/content/dir/file.bin") == "content/dir/file.bin"
    assert mcp.normalize_runtime_path("content//sub/./a.txt") == "content/sub/a.txt"
    with pytest.raises(ValueError):
        mcp.normalize_runtime_path("/content/../secret")
    with pytest.raises(ValueError):
        mcp.normalize_runtime_path("/")

    src = tmp_path / "payload.bin"
    data = b"0123456789ABCDEF" * 2  # 32 bytes -> 3 chunks with chunk_bytes=12
    src.write_bytes(data)

    client = mcp.ColabMCPClient(access_token="tok-xyz", retry_backoff=0.0)
    requests_log: list[tuple[str, str, dict[str, str], dict]] = []

    def fake_urlopen(req, timeout=0):
        headers = {k.lower(): v for k, v in req.header_items()}
        body = json.loads(req.data.decode("utf-8"))
        if req.full_url == mcp.DEFAULT_MCP_ENDPOINT:
            return _FakeResponse(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": body["id"],
                        "result": {
                            "structuredContent": {
                                "name": "runtimes/r9",
                                "connectionInfo": {
                                    "url": "https://proxy.example.com",
                                    "token": "proxy-tok-secret",
                                    "expireTime": "2030-01-01T00:00:00Z",
                                },
                            }
                        },
                    }
                )
            )
        requests_log.append((req.get_method(), req.full_url, headers, body))
        return _FakeResponse("{}")

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        res = client.upload_file("runtimes/r9", src, "/content/dir/payload.bin", chunk_bytes=12)

    assert res["chunks"] == 3
    assert res["bytes"] == len(data)
    # First 2 PUTs create parent directories one level at a time.
    assert requests_log[0][1] == "https://proxy.example.com/api/contents/content"
    assert requests_log[0][3] == {"type": "directory"}
    assert requests_log[1][1] == "https://proxy.example.com/api/contents/content/dir"
    assert requests_log[1][3] == {"type": "directory"}
    # Next 3 PUTs upload chunks [1, 2, -1].
    chunk_reqs = requests_log[2:]
    assert [r[3]["chunk"] for r in chunk_reqs] == [1, 2, -1]
    assert all(r[2]["x-colab-runtime-proxy-token"] == "proxy-tok-secret" for r in requests_log)
    reassembled = b"".join(base64.b64decode(r[3]["content"]) for r in chunk_reqs)
    assert reassembled == data


def test_download_file_and_secret_redaction(tmp_path: Path) -> None:
    bearer_secret = "ya29.super-secret-bearer-token"
    proxy_secret = "proxy-ultra-secret-token"
    client = mcp.ColabMCPClient(access_token=bearer_secret, retry_backoff=0.0)
    expected_bytes = b"radar-tensor-payload-v1"
    dest = tmp_path / "nested" / "out.bin"

    def fake_urlopen(req, timeout=0):
        if req.full_url == mcp.DEFAULT_MCP_ENDPOINT:
            body = json.loads(req.data.decode("utf-8"))
            return _FakeResponse(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": body["id"],
                        "result": {
                            "structuredContent": {
                                "name": "runtimes/r2",
                                "connectionInfo": {
                                    "url": "https://proxy.example.com/",
                                    "token": proxy_secret,
                                },
                            }
                        },
                    }
                )
            )
        assert req.get_method() == "GET"
        assert req.full_url == "https://proxy.example.com/files/content/out.bin"
        headers = {k.lower(): v for k, v in req.header_items()}
        assert headers["x-colab-runtime-proxy-token"] == proxy_secret
        return _FakeResponse(expected_bytes)

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        out_path = client.download_file("runtimes/r2", "/content/out.bin", dest)
    assert out_path == dest
    assert dest.read_bytes() == expected_bytes

    # Verify HTTP errors redact Bearer tokens and proxy auth headers.
    def fake_mcp_http_error(req, timeout=0):
        err_stream = io.BytesIO(
            f"denied for Bearer {bearer_secret} (X-Colab-Runtime-Proxy-Token: {proxy_secret})".encode(
                "utf-8"
            )
        )
        raise urllib.error.HTTPError(
            req.full_url, 403, "Forbidden", hdrs=None, fp=err_stream  # type: ignore[arg-type]
        )

    with mock.patch("urllib.request.urlopen", side_effect=fake_mcp_http_error):
        with pytest.raises(mcp.ColabMCPError) as exc_info:
            client.get_subscription()
    err_msg = str(exc_info.value)
    assert bearer_secret not in err_msg
    assert proxy_secret not in err_msg
    assert "<REDACTED>" in err_msg

    # Verify raw proxy token redaction directly on _proxy_request.
    def fake_proxy_http_error(req, timeout=0):
        err_stream = io.BytesIO(f"proxy rejected token {proxy_secret}".encode("utf-8"))
        raise urllib.error.HTTPError(
            req.full_url, 403, "Forbidden", hdrs=None, fp=err_stream  # type: ignore[arg-type]
        )

    with mock.patch("urllib.request.urlopen", side_effect=fake_proxy_http_error):
        with pytest.raises(mcp.ColabMCPError) as proxy_exc:
            client._proxy_request("GET", "https://proxy.example.com/files/a", proxy_secret)
    proxy_msg = str(proxy_exc.value)
    assert proxy_secret not in proxy_msg
    assert "<REDACTED>" in proxy_msg
