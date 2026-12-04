"""Tests of `pokerlm.llm.keys` — resolution of the 3 API keys by environment
variable NAME (token-maxing). No network.

The hard point to prove: a fake key injected by `monkeypatch`
**appears in no formatting output** — neither `describe_key`, nor
`format_key_status`, nor a `repr()`/`str()` of their objects. The fake value
is literally grepped for in every representation produced.
"""

from __future__ import annotations

from pathlib import Path

from pokerlm.llm.keys import (
    KEY_NAMES,
    describe_all_keys,
    describe_key,
    format_key_status,
    get_key,
    load_dotenv,
)

FAKE_KEY_VALUE = "FAKEKEY-abcdEFGH12345678-do-not-leak"


class TestGetKey:
    def test_absent_key_is_none(self, monkeypatch):
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        assert get_key("DEEPSEEK_API_KEY") is None

    def test_empty_string_counts_as_absent(self, monkeypatch):
        monkeypatch.setenv("DEEPSEEK_API_KEY", "")
        assert get_key("DEEPSEEK_API_KEY") is None

    def test_present_key_is_returned_verbatim_from_environ(self, monkeypatch):
        monkeypatch.setenv("DEEPSEEK_API_KEY", FAKE_KEY_VALUE)
        assert get_key("DEEPSEEK_API_KEY") == FAKE_KEY_VALUE

    def test_custom_env_mapping_is_used_when_provided(self):
        assert get_key("ANTHROPIC_API_KEY", env={}) is None
        assert get_key("ANTHROPIC_API_KEY", env={"ANTHROPIC_API_KEY": FAKE_KEY_VALUE}) == FAKE_KEY_VALUE


class TestDescribeKeyNeverLeaks:
    """The fake key must appear in NO representation returned
    by this module — it is searched for literally in every output."""

    def test_describe_key_masks_the_value(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY_VALUE)
        status = describe_key("ANTHROPIC_API_KEY")

        assert status.present is True
        assert status.length == len(FAKE_KEY_VALUE)
        assert status.masked == "****" + FAKE_KEY_VALUE[-4:]
        assert FAKE_KEY_VALUE not in str(status)
        assert FAKE_KEY_VALUE not in repr(status)

    def test_format_key_status_never_contains_the_value(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY_VALUE)
        status = describe_key("OPENROUTER_API_KEY")
        rendered = format_key_status(status)

        assert FAKE_KEY_VALUE not in rendered
        assert "present" in rendered
        assert rendered.endswith(FAKE_KEY_VALUE[-4:] + ")")

    def test_absent_key_formats_as_missing(self, monkeypatch):
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        status = describe_key("DEEPSEEK_API_KEY")
        assert format_key_status(status) == "MISSING"
        assert status.masked is None

    def test_describe_all_keys_never_leaks_any_of_the_three(self, monkeypatch):
        monkeypatch.setenv("DEEPSEEK_API_KEY", FAKE_KEY_VALUE)
        monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY_VALUE + "-2")
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

        statuses = describe_all_keys()
        assert set(statuses) == set(KEY_NAMES)

        rendered_report = "\n".join(f"{name}: {format_key_status(s)}" for name, s in statuses.items())
        assert FAKE_KEY_VALUE not in rendered_report
        assert (FAKE_KEY_VALUE + "-2") not in rendered_report
        assert "MISSING" in rendered_report  # ANTHROPIC_API_KEY.

    def test_very_short_value_is_fully_masked_not_partially_revealed(self, monkeypatch):
        monkeypatch.setenv("DEEPSEEK_API_KEY", "abc")
        status = describe_key("DEEPSEEK_API_KEY")
        assert status.masked == "***"
        assert "abc" not in format_key_status(status)


class TestLoadDotenv:
    def test_missing_file_returns_zero_and_does_not_raise(self, tmp_path):
        assert load_dotenv(tmp_path / "does-not-exist.env") == 0

    def test_parses_simple_key_value_lines(self, tmp_path, monkeypatch):
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        env_file = tmp_path / ".env"
        env_file.write_text(
            "DEEPSEEK_API_KEY=" + FAKE_KEY_VALUE + "\n"
            "# a comment\n"
            "\n"
            "OPENROUTER_API_KEY='" + FAKE_KEY_VALUE + "-quoted'\n"
        )
        applied = load_dotenv(env_file)
        assert applied == 2
        assert get_key("DEEPSEEK_API_KEY") == FAKE_KEY_VALUE
        assert get_key("OPENROUTER_API_KEY") == FAKE_KEY_VALUE + "-quoted"

    def test_does_not_override_a_value_already_in_the_environment(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DEEPSEEK_API_KEY", "already-set-by-shell")
        env_file = tmp_path / ".env"
        env_file.write_text("DEEPSEEK_API_KEY=" + FAKE_KEY_VALUE + "\n")

        applied = load_dotenv(env_file)
        assert applied == 0
        assert get_key("DEEPSEEK_API_KEY") == "already-set-by-shell"


class TestDefaultEnvPath:
    """`.env`: current directory first, then the repository root (clone)."""

    def test_cwd_env_wins_over_repo_root(self, tmp_path, monkeypatch):
        from pokerlm.llm import keys

        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "pyproject.toml").write_text("")
        (repo / ".env").write_text("DEEPSEEK_API_KEY=from-the-repo\n")
        cwd = tmp_path / "elsewhere"
        cwd.mkdir()
        (cwd / ".env").write_text("DEEPSEEK_API_KEY=from-the-cwd\n")
        monkeypatch.setattr(keys, "REPO_ROOT", repo)
        monkeypatch.chdir(cwd)
        monkeypatch.setenv("DEEPSEEK_API_KEY", "x")  # registers the restoration
        monkeypatch.delenv("DEEPSEEK_API_KEY")

        assert keys.default_env_path() == cwd / ".env"
        assert keys.load_dotenv() == 1
        assert get_key("DEEPSEEK_API_KEY") == "from-the-cwd"

    def test_falls_back_to_repo_root_from_a_clone(self, tmp_path, monkeypatch):
        from pokerlm.llm import keys

        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "pyproject.toml").write_text("")
        (repo / ".env").write_text("DEEPSEEK_API_KEY=from-the-repo\n")
        cwd = tmp_path / "elsewhere"
        cwd.mkdir()
        monkeypatch.setattr(keys, "REPO_ROOT", repo)
        monkeypatch.chdir(cwd)
        monkeypatch.setenv("DEEPSEEK_API_KEY", "x")  # registers the restoration
        monkeypatch.delenv("DEEPSEEK_API_KEY")

        assert keys.default_env_path() == repo / ".env"
        assert keys.load_dotenv() == 1
        assert get_key("DEEPSEEK_API_KEY") == "from-the-repo"

    def test_installed_package_ignores_the_neighbour_directory(self, tmp_path, monkeypatch):
        """Without a `pyproject.toml` next to the package (installed), a neighbouring
        `.env` is never read: the current directory alone is authoritative."""
        from pokerlm.llm import keys

        site = tmp_path / "site-packages"
        site.mkdir()
        (site / ".env").write_text("DEEPSEEK_API_KEY=neighbour\n")
        cwd = tmp_path / "elsewhere"
        cwd.mkdir()
        monkeypatch.setattr(keys, "REPO_ROOT", site)
        monkeypatch.chdir(cwd)
        monkeypatch.setenv("DEEPSEEK_API_KEY", "x")  # registers the restoration
        monkeypatch.delenv("DEEPSEEK_API_KEY")

        assert keys.default_env_path() == cwd / ".env"
        assert keys.load_dotenv() == 0
        assert get_key("DEEPSEEK_API_KEY") is None
