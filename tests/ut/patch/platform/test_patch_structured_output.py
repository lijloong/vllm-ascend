# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import vllm.v1.structured_output as structured_output
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.structured_output.backend_types import StructuredOutputOptions

from vllm_ascend.patch.platform import patch_structured_output  # noqa: F401


class FakeBackend:
    def __init__(self, vllm_config, tokenizer, vocab_size):
        self.vllm_config = vllm_config
        self.tokenizer = tokenizer
        self.vocab_size = vocab_size

    def compile_grammar(self, request_type, grammar_spec, stop_token_ids=None):
        assert stop_token_ids == {2}
        return (type(self).__name__, request_type, grammar_spec)


class FakeXgrammarBackend(FakeBackend):
    pass


class FakeGuidanceBackend(FakeBackend):
    pass


def make_manager() -> StructuredOutputManager:
    manager = object.__new__(StructuredOutputManager)
    manager.backend = None
    manager.vllm_config = SimpleNamespace(model_config=SimpleNamespace(get_vocab_size=lambda: 128))
    manager.tokenizer = object()
    manager._use_async_grammar_compilation = False
    # vLLM main's ``StructuredOutputManager.grammar_init`` reads this; it is
    # set by ``__init__``, which this stub bypasses.
    manager.backend_name = None
    return manager


def make_request(backend: str):
    sampling_params = SimpleNamespace(
        structured_outputs=SimpleNamespace(
            _backend=backend,
            serialized_grammar_handle=None,
        ),
        all_stop_token_ids={2},
    )
    return SimpleNamespace(
        request_id="structured-output-test",
        sampling_params=sampling_params,
        structured_output_request=SimpleNamespace(
            structured_output_key=(StructuredOutputOptions.JSON, "{}"),
            grammar=None,
        ),
    )


def test_sampling_params_validation_has_no_shared_config_lock():
    assert not hasattr(
        SamplingParams,
        "_vllm_ascend_original_validate_structured_outputs",
    )


def test_manager_rejects_mixed_structured_output_backends(monkeypatch):
    monkeypatch.setattr(structured_output, "XgrammarBackend", FakeXgrammarBackend)
    monkeypatch.setattr(structured_output, "GuidanceBackend", FakeGuidanceBackend)

    manager = make_manager()
    xgrammar_request = make_request("xgrammar")
    manager.grammar_init(xgrammar_request)

    assert isinstance(manager.backend, FakeXgrammarBackend)
    assert manager.backend_name == "xgrammar"
    assert xgrammar_request.structured_output_request.grammar == (
        "FakeXgrammarBackend",
        StructuredOutputOptions.JSON,
        "{}",
    )

    guidance_request = make_request("guidance")
    with pytest.raises(VLLMValidationError, match="already using 'xgrammar'.*'guidance'"):
        manager.grammar_init(guidance_request)


def test_manager_allows_consistent_guidance_backend(monkeypatch):
    monkeypatch.setattr(structured_output, "GuidanceBackend", FakeGuidanceBackend)

    manager = make_manager()
    for _ in range(2):
        request = make_request("guidance")
        manager.grammar_init(request)

        assert isinstance(manager.backend, FakeGuidanceBackend)
        assert manager.backend_name == "guidance"
        assert request.structured_output_request.grammar == (
            "FakeGuidanceBackend",
            StructuredOutputOptions.JSON,
            "{}",
        )


def test_failed_first_backend_does_not_lock_manager(monkeypatch):
    monkeypatch.setattr(structured_output, "XgrammarBackend", FakeXgrammarBackend)

    manager = make_manager()
    with pytest.raises(ValueError, match="Unsupported structured output backend"):
        manager.grammar_init(make_request("unsupported"))

    assert manager.backend_name is None

    request = make_request("xgrammar")
    manager.grammar_init(request)

    assert isinstance(manager.backend, FakeXgrammarBackend)
    assert manager.backend_name == "xgrammar"
