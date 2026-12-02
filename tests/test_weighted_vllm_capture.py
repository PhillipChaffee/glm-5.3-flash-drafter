"""Driver contract and failure cases that do not require vLLM, PyTorch or a GPU."""

import hashlib
import json
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from gpu.modal_workers import weighted_vllm_capture as capture
from gpu.modal_workers import weighted_vllm_patch as patch


def _config(arm: str, weighted: bool) -> SimpleNamespace:
    text = SimpleNamespace(
        model_type="glm5_next_text", mhc=True, hc_mult=4, num_hidden_layers=45, hidden_size=4096
    )
    return SimpleNamespace(
        additional_config=capture.capture_engine_kwargs(arm, weighted=weighted)[
            "additional_config"
        ],
        model_config=SimpleNamespace(hf_text_config=text),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        speculative_config=SimpleNamespace(
            method="dspark",
            uses_aux_hidden_states=True,
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(**capture.drafter_capture_fields(arm, weighted=weighted))
            ),
        ),
    )


def test_six_checkpoints_have_six_graph_keys_and_raw_has_no_marker() -> None:
    keys = set()
    for arm, decoders in {"A": [42, 43, 44], "G": [41, 42, 43], "B": [8, 17, 26, 35, 44]}.items():
        for weighted in (False, True):
            fields = capture.drafter_capture_fields(arm, weighted=weighted)
            assert fields["target_layer_ids"] == decoders
            assert fields.get(capture.DECODER_FIELD) == (decoders if weighted else None)
            opts = capture.capture_engine_kwargs(arm, weighted=weighted)
            keys.add(json.dumps(opts["additional_config"], sort_keys=True))
            assert "enforce_eager" not in opts
            audit = capture.capture_engine_kwargs(arm, weighted=weighted, audit=True)
            assert audit == opts | {"enforce_eager": True, "enable_prefix_caching": False}
    assert len(keys) == 6
    with pytest.raises(ValueError, match="A, G, or B"):
        capture.capture_engine_kwargs("F", weighted=True)


def test_weighted_marker_and_declared_engine_mode_must_agree() -> None:
    config = _config("A", weighted=True)
    hf = config.speculative_config.draft_model_config.hf_config
    for malformed in ([43, 44, 45], [44, 43, 42], [42.0, 43.0, 44.0], [], None):
        setattr(hf, capture.DECODER_FIELD, malformed)
        with pytest.raises(ValueError, match=capture.DECODER_FIELD):
            capture.resolve_target_capture(config)
    delattr(hf, capture.DECODER_FIELD)
    with pytest.raises(ValueError, match="graph identity"):
        capture.resolve_target_capture(config)
    config.additional_config = {}
    assert capture.resolve_target_capture(config) == ((), ())
    setattr(hf, capture.DECODER_FIELD, [42, 43, 44])
    with pytest.raises(ValueError, match="capture_engine_kwargs"):
        capture.resolve_target_capture(config)
    config.speculative_config = None
    assert capture.resolve_target_capture(config) == ((), ())


def test_effective_aux_boundaries_and_active_target_are_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config("A", weighted=True)
    hf = config.speculative_config.draft_model_config.hf_config
    hf.target_layer_ids = [41, 42, 43]
    with pytest.raises(ValueError, match="target_layer_ids"):
        capture.resolve_target_capture(config)
    hf.target_layer_ids = [42, 43, 44]
    config.model_config.hf_text_config.hc_mult = 2
    with pytest.raises(ValueError, match="mHC text target"):
        capture.resolve_target_capture(config)
    config.model_config.hf_text_config.hc_mult = 4
    config.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(ValueError, match="pipeline"):
        capture.resolve_target_capture(config)
    config.parallel_config.pipeline_parallel_size = 1
    config.speculative_config.uses_aux_hidden_states = False
    with pytest.raises(ValueError, match="consume auxiliary"):
        capture.resolve_target_capture(config)
    config.speculative_config.uses_aux_hidden_states = True
    resolver = ModuleType("vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils")
    monkeypatch.setitem(sys.modules, resolver.__name__, resolver)
    monkeypatch.setattr(
        resolver, "get_eagle3_aux_layers_from_config", lambda _: (42, 43, 44), raising=False
    )
    with pytest.raises(ValueError, match="Effective vLLM aux boundaries"):
        capture.resolve_target_capture(config)


def test_verify_workers_refuses_wrong_rank_layer_and_reduction() -> None:
    row = {
        "rank": 0,
        "boundaries": [43, 44, 45],
        "weighted_decoders": [42, 43, 44],
        "patched_sha256": patch.PATCHED_SHA256,
    }
    engine = SimpleNamespace(collective_rpc=lambda _: [row])
    assert capture.verify_capture_workers(engine, "A", weighted=True, tensor_parallel_size=1) == [
        row
    ]
    with pytest.raises(RuntimeError, match="expected tensor-parallel"):
        capture.verify_capture_workers(engine, "A", weighted=True)
    with pytest.raises(RuntimeError, match="Wrong active"):
        capture.verify_capture_workers(engine, "A", weighted=False, tensor_parallel_size=1)
    row["boundaries"] = [42, 43, 44]
    with pytest.raises(RuntimeError, match="Wrong active"):
        capture.verify_capture_workers(engine, "A", weighted=True, tensor_parallel_size=1)


def test_audit_binds_one_generated_request_to_worker_prefill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vllm = ModuleType("vllm")
    monkeypatch.setattr(vllm, "SamplingParams", lambda **kwargs: kwargs, raising=False)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    calls: list[str] = []
    status = {
        "rank": 0,
        "boundaries": [42, 43, 44],
        "weighted_decoders": [41, 42, 43],
        "patched_sha256": patch.PATCHED_SHA256,
    }
    layer_evidence = {
        "slots": [{"decoder": i} for i in [41, 42, 43]],
        "target_norm_input_equals_raw": True,
    }
    prefill = layer_evidence | {"positions": [0, 1], "input_token_ids": [11, 12]}
    decode = layer_evidence | {
        "positions": [2],
        "prefill_length": 2,
        "num_computed_prefill_tokens": 2,
        "scheduled_draft_tokens": 1,
    }
    row = status | {"request_id": "0-123abcdf", "phases": {"prefill": prefill, "decode": decode}}

    def rpc(name: str) -> list[dict[str, Any]]:
        calls.append(name)
        return {"glm53_capture_status": [status], "glm53_capture_evidence": [row]}.get(name, [])

    output = SimpleNamespace(request_id="0", outputs=[SimpleNamespace(token_ids=[1, 2, 3])])
    engine = SimpleNamespace(collective_rpc=rpc, generate=lambda *_a, **_kw: [output])
    assert capture.audit_capture(engine, "G", [11, 12], weighted=True, tensor_parallel_size=1)[
        "workers"
    ] == [row]
    assert calls[-1] == "glm53_end_capture_audit"
    row["request_id"] = "1-123abcdf"
    with pytest.raises(RuntimeError, match="generated request"):
        capture.audit_capture(engine, "G", [11, 12], weighted=True, tensor_parallel_size=1)
    row["request_id"] = "0"
    with pytest.raises(RuntimeError, match="generated request"):
        capture.audit_capture(engine, "G", [10, 12], weighted=True, tensor_parallel_size=1)
    assert calls[-1] == "glm53_end_capture_audit"


def test_installer_rejects_other_versions_and_unrecognized_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(metadata, "distribution", lambda _: SimpleNamespace(version="0.34.1"))
    with pytest.raises(ValueError, match=r"0\.34\.0"):
        capture.install_weighted_capture()
    with pytest.raises(ValueError, match="SHA-256"):
        patch.patched_model_source(b"# other source")


def test_installer_is_visible_to_a_new_interpreter_and_rejects_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = os.getenv("GLM53_VLLM_SOURCE")
    if not root:
        pytest.skip("Set GLM53_VLLM_SOURCE to the pristine v0.34.0 source tree.")
    vendor = (Path(root) / patch.MODEL_FILE).read_bytes()
    target = tmp_path / patch.MODEL_FILE
    target.parent.mkdir(parents=True)
    target.write_bytes(vendor)
    (tmp_path / "vllm/__init__.py").touch()
    info = tmp_path / "vllm-0.34.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: vllm\nVersion: 0.34.0\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(sys.modules, patch.MODEL_MODULE, ModuleType(patch.MODEL_MODULE))
    with pytest.raises(RuntimeError, match="before importing"):
        capture.install_weighted_capture()
    assert target.read_bytes() == vendor
    monkeypatch.delitem(sys.modules, patch.MODEL_MODULE)
    receipt = capture.install_weighted_capture()
    assert receipt["patched_sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    assert receipt["vendor_sha256"] != receipt["patched_sha256"]
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from gpu.modal_workers.weighted_vllm_capture import install_weighted_capture; "
                "print(install_weighted_capture()['patched_sha256'])"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=os.environ | {"PYTHONPATH": str(tmp_path)},
    )
    assert child.stdout.strip() == receipt["patched_sha256"]
    target.write_bytes(target.read_bytes() + b"# unexpected edit\n")
    with pytest.raises(ValueError, match="SHA-256"):
        capture.install_weighted_capture()
