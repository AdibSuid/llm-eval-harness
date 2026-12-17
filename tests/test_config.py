"""Run configuration: TOML loading, validation, path resolution and provider construction."""

from pathlib import Path

import pytest

from evalharness.config import ConfigError, LoadedConfig, build_judge, build_target, load_config
from evalharness.dataset import load_dataset
from evalharness.providers.gemini import GeminiProvider
from evalharness.providers.mock import MockProvider
from evalharness.providers.openai_compat import OpenAICompatProvider

pytestmark = pytest.mark.anyio

REPO = Path(__file__).resolve().parents[1]
DATASET = load_dataset(REPO / "datasets" / "secondbrain")

MINIMAL = """
[run]
name = "unit"
dataset = "data/cases.jsonl"
prompts = "prompts/v1"

[target]
provider = "mock"
model = "mock-target"

[evaluators]
rubric_judge = false
"""

GEMINI = """
[run]
name = "live"
dataset = "data"
prompts = "prompts"
case_timeout_s = 300

[target]
provider = "gemini"
model = "gemini-4-hydrogen"
api_key_env = "GEMINI_API_KEY"

[judge]
provider = "gemini"
model = "gemini-4-neon"
api_key_env = "GEMINI_API_KEY"
thinking_level = "high"

[judge.retry]
max_attempts = 5
"""


def write(tmp_path: Path, text: str, name: str = "eval.toml") -> Path:
    path = tmp_path / "configs" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class TestLoad:
    def test_paths_resolve_relative_to_the_config_file(self, tmp_path: Path) -> None:
        loaded = load_config(write(tmp_path, MINIMAL))

        assert loaded.dataset_path == tmp_path / "configs" / "data" / "cases.jsonl"
        assert loaded.prompts_dir == tmp_path / "configs" / "prompts" / "v1"
        assert loaded.out_dir == tmp_path / "configs" / "runs"

    def test_defaults(self, tmp_path: Path) -> None:
        config = load_config(write(tmp_path, MINIMAL)).config

        assert (config.run.concurrency, config.run.case_timeout_s) == (4, 300.0)
        assert config.judge is None
        assert config.evaluators.schema_validity is True
        assert config.target.retry.max_attempts == 3

    def test_schema_mode_defaults_per_provider_and_is_recorded(self, tmp_path: Path) -> None:
        config = load_config(write(tmp_path, GEMINI)).config

        assert config.target.effective_schema_mode == "json_schema"
        assert config.target.params()["schema_mode"] == "json_schema"
        assert config.judge is not None
        assert config.judge.params() == {
            "schema_mode": "json_schema",
            "thinking_level": "high",
            "timeout_s": 120.0,
            "max_attempts": 5,
        }

    def test_openai_compat_defaults_to_json_mode(self, tmp_path: Path) -> None:
        text = MINIMAL.replace('provider = "mock"', 'provider = "openai-compat"')

        assert load_config(write(tmp_path, text)).config.target.effective_schema_mode == "json"

    def test_unset_sampling_params_are_not_recorded(self, tmp_path: Path) -> None:
        params = load_config(write(tmp_path, GEMINI)).config.target.params()

        assert "temperature" not in params
        assert "seed" not in params


class TestValidation:
    @pytest.mark.parametrize(
        ("old", "new", "message"),
        [
            ('model = "mock-target"', 'model = "m"\nmodle = "typo"', "target.modle"),
            ('name = "unit"', 'name = "Not A Slug"', "run.name"),
            ("rubric_judge = false", "rubric_judge = true", r"rubric_judge.*\[judge\]"),
            ('model = "mock-target"', 'model = "m"\nthinking_level = "high"', "thinking_level"),
            ('model = "mock-target"', 'model = "m"\napi_key_env = "KEY"', "api_key_env"),
            ('model = "mock-target"', 'model = "m"\nschema_mode = "xml"', "schema_mode"),
            ('name = "unit"', 'name = "unit"\nconcurrency = 0', "concurrency"),
            ('provider = "mock"', 'provider = "anthropic"', "target.provider"),
            (
                'provider = "mock"',
                'provider = "openai-compat"\nthinking_level = "high"',
                "thinking_level is only supported by the gemini provider",
            ),
        ],
        ids=[
            "typo",
            "bad-name",
            "judge-missing",
            "thinking-on-mock",
            "key-on-mock",
            "bad-schema-mode",
            "zero-concurrency",
            "unknown-provider",
            "thinking-on-openai",
        ],
    )
    def test_invalid_config_is_rejected_with_the_field_named(
        self, tmp_path: Path, old: str, new: str, message: str
    ) -> None:
        path = write(tmp_path, MINIMAL.replace(old, new))

        with pytest.raises(ConfigError, match=message) as info:
            load_config(path)
        assert str(path) in str(info.value)

    def test_gemini_requires_an_api_key_env(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="api_key_env"):
            load_config(write(tmp_path, GEMINI.replace('api_key_env = "GEMINI_API_KEY"\n', "", 1)))

    def test_mock_options_are_rejected_on_real_providers(self, tmp_path: Path) -> None:
        text = GEMINI.replace('model = "gemini-4-hydrogen"', 'model = "x"\nmock_mode = "degraded"')

        with pytest.raises(ConfigError, match="mock_mode"):
            load_config(write(tmp_path, text))

    def test_invalid_toml(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="invalid TOML"):
            load_config(write(tmp_path, "[run\nname = 1"))

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="cannot read"):
            load_config(tmp_path / "nope.toml")


class TestOverrides:
    def test_mock_mode_override_is_validated(self, tmp_path: Path) -> None:
        loaded = load_config(write(tmp_path, MINIMAL))

        degraded = loaded.with_target_overrides(mock_mode="degraded")

        assert degraded.config.target.mock_mode == "degraded"
        assert degraded.config.target.params()["mock_mode"] == "degraded"
        assert loaded.config.target.mock_mode == "reference"

    def test_override_that_breaks_validation_raises(self, tmp_path: Path) -> None:
        loaded = load_config(write(tmp_path, GEMINI))

        with pytest.raises(ConfigError, match="mock_mode"):
            loaded.with_target_overrides(mock_mode="degraded")


class TestBuildProviders:
    def loaded(self, tmp_path: Path, text: str) -> LoadedConfig:
        return load_config(write(tmp_path, text))

    async def test_mock_target_answers_with_references(self, tmp_path: Path) -> None:
        provider = build_target(
            self.loaded(tmp_path, MINIMAL).config.target, env={}, dataset=DATASET
        )

        assert isinstance(provider, MockProvider)
        assert provider.model == "mock-target"

    async def test_gemini_reads_the_key_from_the_named_env_var(self, tmp_path: Path) -> None:
        config = self.loaded(tmp_path, GEMINI).config

        target = build_target(config.target, env={"GEMINI_API_KEY": "k-123"}, dataset=DATASET)
        assert config.judge is not None
        judge = build_judge(config.judge, env={"GEMINI_API_KEY": "k-123"})

        assert isinstance(target, GeminiProvider)
        assert isinstance(judge, GeminiProvider)
        assert (target.model, judge.model) == ("gemini-4-hydrogen", "gemini-4-neon")
        await target.aclose()
        await judge.aclose()

    @pytest.mark.parametrize("env", [{}, {"GEMINI_API_KEY": ""}, {"GEMINI_API_KEY": "  "}])
    def test_missing_key_names_the_variable_not_the_value(
        self, tmp_path: Path, env: dict[str, str]
    ) -> None:
        config = self.loaded(tmp_path, GEMINI).config

        with pytest.raises(ConfigError, match=r"GEMINI_API_KEY is not set.*\.env"):
            build_target(config.target, env=env, dataset=DATASET)

    async def test_openai_compat_without_a_key_targets_a_local_server(self, tmp_path: Path) -> None:
        text = MINIMAL.replace(
            'provider = "mock"',
            'provider = "openai-compat"\nbase_url = "http://localhost:11434/v1"',
        )
        provider = build_target(self.loaded(tmp_path, text).config.target, env={}, dataset=DATASET)

        assert isinstance(provider, OpenAICompatProvider)
        await provider.aclose()

    async def test_openai_compat_with_a_key_env_requires_it(self, tmp_path: Path) -> None:
        text = MINIMAL.replace(
            'provider = "mock"', 'provider = "openai-compat"\napi_key_env = "OPENAI_API_KEY"'
        )
        target = self.loaded(tmp_path, text).config.target

        with pytest.raises(ConfigError, match="OPENAI_API_KEY is not set"):
            build_target(target, env={}, dataset=DATASET)
        provider = build_target(target, env={"OPENAI_API_KEY": "sk-x"}, dataset=DATASET)
        assert isinstance(provider, OpenAICompatProvider)
        await provider.aclose()

    def test_mock_judge(self, tmp_path: Path) -> None:
        text = MINIMAL.replace("rubric_judge = false", "rubric_judge = true") + (
            '\n[judge]\nprovider = "mock"\nmodel = "mock-judge"\n'
        )
        config = self.loaded(tmp_path, text).config
        assert config.judge is not None

        assert isinstance(build_judge(config.judge, env={}), MockProvider)
