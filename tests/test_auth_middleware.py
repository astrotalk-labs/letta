import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from letta.server.rest_api.app import CheckPasswordMiddleware, HostHeaderMiddleware, random_password

MALFORMED_HOSTS = ["x/v1/health?", "x/v1/health#", "x/v1/health/status?q=", "user@host", "a b", ""]


def build_client(*middleware):
    app = FastAPI()

    @app.get("/v1/agents/")
    def agents():
        return []

    @app.get("/v1/health/")
    def health():
        return {}

    # the last one added is outermost
    for middleware_class in middleware:
        app.add_middleware(middleware_class)
    return TestClient(app)


@pytest.mark.parametrize("host", MALFORMED_HOSTS)
def test_password_check_does_not_depend_on_host_header(host):
    client = build_client(CheckPasswordMiddleware)

    assert client.get("/v1/agents/", headers={"Host": host}).status_code == 401


@pytest.mark.parametrize("host", MALFORMED_HOSTS)
def test_malformed_host_header_is_rejected(host):
    client = build_client(CheckPasswordMiddleware, HostHeaderMiddleware)

    assert client.get("/v1/agents/", headers={"Host": host}).status_code == 400


@pytest.mark.parametrize("host", ["localhost", "letta-server:8283", "letta_server", "10.0.0.1:80", "[::1]:8283", "memgpt.astrotalk.in"])
def test_valid_hosts_keep_health_open_and_api_protected(host):
    client = build_client(CheckPasswordMiddleware, HostHeaderMiddleware)

    assert client.get("/v1/health/", headers={"Host": host}).status_code == 200
    assert client.get("/v1/agents/", headers={"Host": host}).status_code == 401
    assert client.get("/v1/agents/", headers={"Host": host, "Authorization": f"Bearer {random_password}"}).status_code == 200
