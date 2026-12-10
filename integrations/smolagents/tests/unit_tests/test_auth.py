import copy
from types import SimpleNamespace

import pytest

from databricks_smolagents import DatabricksAuth, DatabricksAuthError
from databricks_smolagents.auth import normalize_host
from databricks_smolagents.telemetry import USER_AGENT_PRODUCT, user_agent, with_user_agent


class FakeConfig:
    """Stands in for databricks.sdk.config.Config: records kwargs, never touches the network."""

    instances: list["FakeConfig"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.host = kwargs.get("host", "https://env-host.cloud.databricks.com")
        self.auth_type = kwargs.get("auth_type")
        self.profile = kwargs.get("profile")
        self.calls = 0
        FakeConfig.instances.append(self)

    def authenticate(self):
        self.calls += 1
        return {"Authorization": f"Bearer token-{self.calls}"}


@pytest.fixture
def fake_config(monkeypatch):
    import databricks.sdk.config

    FakeConfig.instances = []
    monkeypatch.setattr(databricks.sdk.config, "Config", FakeConfig)
    return FakeConfig


class TestNormalizeHost:
    @pytest.mark.parametrize(
        "value, expected",
        [
            ("dbc-1.cloud.databricks.com", "https://dbc-1.cloud.databricks.com"),
            ("https://dbc-1.cloud.databricks.com/", "https://dbc-1.cloud.databricks.com"),
            (
                "https://dbc-1.cloud.databricks.com/serving-endpoints",
                "https://dbc-1.cloud.databricks.com",
            ),
            (
                "https://dbc-1.cloud.databricks.com/ai-gateway/mlflow/v1",
                "https://dbc-1.cloud.databricks.com",
            ),
            ("http://localhost:8080", "http://localhost:8080"),
        ],
    )
    def test_normalizes(self, value, expected):
        assert normalize_host(value) == expected

    def test_rejects_cleartext(self):
        with pytest.raises(DatabricksAuthError, match="https"):
            normalize_host("http://dbc-1.cloud.databricks.com")


class TestBrowserLogin:
    def test_no_io_at_construction(self, fake_config):
        auth = DatabricksAuth(profile="dev")
        assert fake_config.instances == [] and auth.describe() == "unresolved"

    def test_pins_builtin_app_over_ambient_sp(self, fake_config, monkeypatch):
        monkeypatch.setenv("DATABRICKS_CLIENT_ID", "service-principal-id")
        DatabricksAuth(host="h.cloud.databricks.com").config()
        kwargs = fake_config.instances[0].kwargs
        assert kwargs["credentials_strategy"].auth_type() == "external-browser"
        assert kwargs["client_id"] == "databricks-cli" and "client_secret" not in kwargs
        assert kwargs["product"] == USER_AGENT_PRODUCT and kwargs["product_version"]

    def test_custom_app(self, fake_config):
        DatabricksAuth(host="h.cloud.databricks.com", client_id="app", client_secret="x").config()
        kwargs = fake_config.instances[0].kwargs
        assert kwargs["credentials_strategy"].auth_type() == "external-browser"
        assert (kwargs["client_id"], kwargs["client_secret"]) == ("app", "x")

    def test_profile_supplies_the_host(self, fake_config):
        DatabricksAuth(profile="isv").config()
        assert fake_config.instances[0].kwargs["profile"] == "isv"

    def test_sdk_errors_are_sanitized(self, monkeypatch):
        import databricks.sdk.config

        def broken(**kwargs):
            raise ValueError("no credentials. Config: host=h, client_id=id, client_secret=***")

        monkeypatch.setattr(databricks.sdk.config, "Config", broken)
        with pytest.raises(DatabricksAuthError) as info:
            DatabricksAuth(profile="x").config()
        assert "Config:" not in str(info.value)

    def test_copy_is_shared_and_repr_is_safe(self, fake_config):
        auth = DatabricksAuth(
            host="h.cloud.databricks.com", client_id="app", client_secret="secret-value"
        )
        auth.config()
        assert copy.copy(auth) is auth and copy.deepcopy(auth) is auth
        assert "secret-value" not in repr(auth)


class TestUserAgent:
    def test_supplied_client_sends_it_on_rest_calls(self):
        from databricks.sdk import WorkspaceClient

        # A real SDK client (the REST client copies the User-Agent when it is built); retry_timeout_seconds keeps
        # its host-metadata probe against the unreachable host short.
        from databricks.sdk.config import Config

        from databricks_smolagents.telemetry import tag_workspace_client

        config = Config(
            host="http://localhost:9", token="t", auth_type="pat", retry_timeout_seconds=1
        )
        w = WorkspaceClient(config=config)
        tag_workspace_client(w)
        tag_workspace_client(w)
        rest = w.api_client._api_client._user_agent_base
        assert f"{USER_AGENT_PRODUCT}/" in rest and rest.count(f"{USER_AGENT_PRODUCT}/") == 1

    def test_format(self):
        product, _, version = user_agent().partition("/")
        assert product == "databricks-smolagents" and version

    def test_prefix_once(self):
        assert with_user_agent("OpenAI/Python 2.0") == f"{user_agent()} OpenAI/Python 2.0"
        assert (
            with_user_agent(with_user_agent("OpenAI/Python 2.0"))
            == f"{user_agent()} OpenAI/Python 2.0"
        )


class TestRedirectUrl:
    def test_browser_on_a_custom_redirect_uses_our_strategy(self, fake_config):
        DatabricksAuth(
            host="h.cloud.databricks.com",
            client_id="app",
            redirect_url="http://localhost:8080/callback",
        ).config()
        kwargs = fake_config.instances[0].kwargs
        assert kwargs["auth_type"] == "external-browser" and kwargs["client_id"] == "app"
        assert kwargs["credentials_strategy"].auth_type() == "external-browser"

    @pytest.mark.parametrize(
        "url", ["https://localhost:8080/cb", "http://example.com:8080/cb", "http://localhost/cb"]
    )
    def test_rejects_non_local_redirects(self, url):
        with pytest.raises(DatabricksAuthError, match="localhost"):
            DatabricksAuth(client_id="app", redirect_url=url)


def test_a_secret_without_its_app_is_rejected():
    with pytest.raises(DatabricksAuthError, match="client_id"):
        DatabricksAuth(client_secret="s")


class _Recorded:
    """Stands in for the SDK's TokenCache and OAuthClient and records how they were built."""

    seen: list = []

    def __init__(self, **kwargs):
        _Recorded.seen.append(kwargs)

    def load(self):
        return None

    def save(self, credentials):
        pass

    def initiate_consent(self):
        return SimpleNamespace(
            launch_external_browser=lambda: (lambda cfg: {"Authorization": "Bearer t"})
        )


def _run_browser_strategy(monkeypatch, *, cfg_secret=None, group_id=None, **auth_kwargs):
    from databricks.sdk import oauth

    _Recorded.seen = []
    monkeypatch.setattr(oauth, "TokenCache", _Recorded)
    monkeypatch.setattr(oauth, "OAuthClient", _Recorded)
    captured = {}

    class Config:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    import databricks.sdk.config

    monkeypatch.setattr(databricks.sdk.config, "Config", Config)
    DatabricksAuth(host="h.cloud.databricks.com", **auth_kwargs).config()
    cfg = SimpleNamespace(
        host="https://h.cloud.databricks.com",
        databricks_oidc_endpoints=object(),
        get_scopes=lambda: ["all-apis"],
        disable_oauth_refresh_token=False,
        profile=None,
        group_id=group_id,
        client_secret=cfg_secret,  # what the SDK may load from the environment
    )
    captured["credentials_strategy"](cfg)
    return _Recorded.seen


def test_browser_login_keeps_a_configured_group(monkeypatch):
    seen = _run_browser_strategy(
        monkeypatch, group_id="grp-1", redirect_url="http://localhost:8080/cb", client_id="app"
    )
    assert [kwargs.get("group_id") for kwargs in seen] == [
        "grp-1",
        "grp-1",
    ]  # token cache and consent


def test_default_browser_login_ignores_an_ambient_secret(monkeypatch):
    seen = _run_browser_strategy(monkeypatch, cfg_secret="service-principal-secret")
    assert all(
        kwargs["client_id"] == "databricks-cli" and kwargs["client_secret"] is None
        for kwargs in seen
    )
    assert seen[0]["redirect_url"] == "http://localhost:8020"


def test_browser_login_works_with_a_token_in_the_environment(monkeypatch):
    """A DATABRICKS_TOKEN in the environment must not count as a second, conflicting auth method."""
    import databricks.sdk.config
    from databricks.sdk.credentials_provider import credentials_strategy

    import databricks_smolagents.auth as auth_module

    @credentials_strategy("external-browser", ["host"], supports_group=True)
    def signed_in(cfg):
        return lambda: {"Authorization": "Bearer from-browser"}

    monkeypatch.setenv("DATABRICKS_TOKEN", "dapi-ambient")
    monkeypatch.delenv("DATABRICKS_CONFIG_PROFILE", raising=False)
    monkeypatch.setattr(databricks.sdk.config.Config, "_resolve_host_metadata", lambda self: None)
    monkeypatch.setattr(auth_module, "_browser_strategy", lambda *args: signed_in)
    config = DatabricksAuth(
        host="https://dbc-1.cloud.databricks.com"
    ).config()  # the real SDK Config
    assert config.authenticate()["Authorization"] == "Bearer from-browser"
