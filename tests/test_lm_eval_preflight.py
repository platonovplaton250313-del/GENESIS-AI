import importlib.metadata
import sys
import types
import unittest
from abc import ABC, abstractmethod
from unittest.mock import patch

from genesis_model.lm_eval_preflight import (
    PLUGIN_ALIAS,
    PLUGIN_GROUP,
    PLUGIN_TARGET,
    _contract_issues,
    run_preflight,
)


class FakeEntryPoint:
    name = PLUGIN_ALIAS
    value = PLUGIN_TARGET


class FakeLM(ABC):
    @abstractmethod
    def loglikelihood(self, requests):
        raise NotImplementedError

    @abstractmethod
    def loglikelihood_rolling(self, requests):
        raise NotImplementedError

    @abstractmethod
    def generate_until(self, requests):
        raise NotImplementedError


class GoodGenesis(FakeLM):
    def loglikelihood(self, requests):
        return []

    def loglikelihood_rolling(self, requests):
        return []

    def generate_until(self, requests):
        return []


GoodGenesis.__module__ = "genesis_model.lm_eval_adapter"
GoodGenesis.__name__ = "GenesisLM"


class BadGenesis(FakeLM):
    def loglikelihood(self, requests):
        return []

    def loglikelihood_rolling(self, requests):
        return []


BadGenesis.__module__ = "genesis_model.lm_eval_adapter"
BadGenesis.__name__ = "GenesisLM"


class LMEvalPreflightTests(unittest.TestCase):
    def test_contract_accepts_complete_expected_class(self):
        self.assertEqual(_contract_issues(GoodGenesis, FakeLM), [])

    def test_contract_rejects_missing_abstract_generation_method(self):
        issues = _contract_issues(BadGenesis, FakeLM)
        self.assertTrue(any("generate_until" in issue for issue in issues))
        self.assertTrue(any("abstract methods" in issue for issue in issues))

    def test_missing_harness_is_reported_as_blocked_not_passed(self):
        with patch.object(importlib.metadata, "version", side_effect=importlib.metadata.PackageNotFoundError):
            report = run_preflight()
        self.assertEqual(report["status"], "blocked")
        self.assertIn("not installed", report["reason"])

    def test_wrong_entrypoint_target_fails_before_registry_import(self):
        wrong = types.SimpleNamespace(name=PLUGIN_ALIAS, value="wrong.module:WrongClass")
        with (
            patch.object(importlib.metadata, "version", return_value="0.4.14.dev0"),
            patch.object(importlib.metadata, "entry_points", return_value=[wrong]),
        ):
            report = run_preflight()
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["entry_point"]["target_matches"])
        self.assertFalse(report["runtime_discovery"]["attempted"])

    def test_registry_discovery_and_contract_pass_with_harness_shim(self):
        lm_eval = types.ModuleType("lm_eval")
        lm_eval.__path__ = []
        api = types.ModuleType("lm_eval.api")
        api.__path__ = []
        model = types.ModuleType("lm_eval.api.model")
        model.LM = FakeLM
        registry = types.ModuleType("lm_eval.api.registry")
        registry.get_model = lambda alias: GoodGenesis if alias == PLUGIN_ALIAS else None
        modules = {
            "lm_eval": lm_eval,
            "lm_eval.api": api,
            "lm_eval.api.model": model,
            "lm_eval.api.registry": registry,
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(importlib.metadata, "version", return_value="0.4.14.dev0"),
            patch.object(importlib.metadata, "entry_points", return_value=[FakeEntryPoint()]),
        ):
            report = run_preflight()
        self.assertEqual(report["status"], "passed")
        self.assertTrue(report["entry_point"]["target_matches"])
        self.assertTrue(report["runtime_discovery"]["passed"])
        self.assertTrue(report["model_contract"]["passed"])
        self.assertEqual(report["plugin_group"], PLUGIN_GROUP)

    def test_registry_failure_is_not_misreported_as_success(self):
        lm_eval = types.ModuleType("lm_eval")
        lm_eval.__path__ = []
        api = types.ModuleType("lm_eval.api")
        api.__path__ = []
        model = types.ModuleType("lm_eval.api.model")
        model.LM = FakeLM
        registry = types.ModuleType("lm_eval.api.registry")
        def fail(_alias):
            raise KeyError("not registered")
        registry.get_model = fail
        modules = {
            "lm_eval": lm_eval,
            "lm_eval.api": api,
            "lm_eval.api.model": model,
            "lm_eval.api.registry": registry,
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(importlib.metadata, "version", return_value="0.4.14.dev0"),
            patch.object(importlib.metadata, "entry_points", return_value=[FakeEntryPoint()]),
        ):
            report = run_preflight()
        self.assertEqual(report["status"], "failed")
        self.assertTrue(report["runtime_discovery"]["attempted"])
        self.assertFalse(report["runtime_discovery"]["passed"])


if __name__ == "__main__":
    unittest.main()
