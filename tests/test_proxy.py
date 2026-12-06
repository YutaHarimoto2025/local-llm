from __future__ import annotations

from local_llm.proxy import upstream_url


def test_v1_prefix_is_not_doubled() -> None:
    base = "http://127.0.0.1:1234/v1"
    assert upstream_url(base, "/v1/chat/completions") == "http://127.0.0.1:1234/v1/chat/completions"
    assert upstream_url(base, "/v1/models") == "http://127.0.0.1:1234/v1/models"
    assert upstream_url(base, "/v1") == "http://127.0.0.1:1234/v1"


def test_root_paths_keep_the_backend_root() -> None:
    base = "http://127.0.0.1:1234/v1"
    assert upstream_url(base, "/health") == "http://127.0.0.1:1234/health"
    assert upstream_url(base, "/api/v0/models") == "http://127.0.0.1:1234/api/v0/models"
