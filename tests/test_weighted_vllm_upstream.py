"""Run the tagged target and projection methods on CPU tensors, without the CUDA wheel."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
import types
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from glm_flash_drafter.usage_weighted_mean import usage_weighted_mean
from gpu.modal_workers import weighted_vllm_capture as capture
from gpu.modal_workers.weighted_vllm_audit import ProjectionAudit
from gpu.modal_workers.weighted_vllm_patch import MODEL_FILE, patched_model_source

if TYPE_CHECKING:
    from torch import Tensor

_EAGLE = "vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils"
_DFLASH = "vllm/v1/worker/gpu/spec_decode/dflash/speculator.py"
_WIDTH = 8


@pytest.fixture
def tag_root() -> Path:
    pytest.importorskip("torch")
    root = os.getenv("GLM53_VLLM_SOURCE")
    if not root:
        pytest.skip("Set GLM53_VLLM_SOURCE to the pristine v0.34.0 source tree.")
    return Path(root)


def _load(source: bytes, env: dict[str, Any], name: str, *methods: str) -> Any:  # noqa: ANN401
    # Execute the tagged operations, replacing only external bindings and class construction.
    body = ast.parse(source).body
    (node,) = [n for n in body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name]
    if isinstance(node, ast.ClassDef):
        node.decorator_list = []
        node.bases = [ast.parse("nn.Module", mode="eval").body]
        node.body = [f for f in node.body if isinstance(f, ast.FunctionDef) and f.name in methods]
        assert {f.name for f in node.body if isinstance(f, ast.FunctionDef)} == set(methods)
    exec(compile(ast.Module([node], []), f"<vllm v0.34.0 {name}>", "exec"), env)  # noqa: S102
    return env[name]


def _runtime(root: Path, *, sp: bool = False, pristine: bool = False) -> SimpleNamespace:
    torch = pytest.importorskip("torch")
    dist = torch.distributed
    nn = torch.nn

    def gather(x: Tensor) -> Tensor:
        if not sp:
            return x
        parts = [torch.empty_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(parts, x.contiguous())
        return torch.cat(parts, 0)

    def shard(x: Tensor) -> Tensor:
        if not sp:
            return x
        padded = nn.functional.pad(x, (0, 0, 0, (-len(x)) % dist.get_world_size()))
        return padded.chunk(dist.get_world_size())[dist.get_rank()].contiguous()

    env: dict[str, Any] = {
        "torch": torch,
        "nn": nn,
        "get_pp_group": lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
        "sp_all_gather": gather,
        "sp_shard": shard,
        "sp_reduce_scatter": shard,
    }
    model_source = (root / MODEL_FILE).read_bytes()
    source = model_source if pristine else patched_model_source(model_source)
    native = (root / "vllm/model_executor/layers/mhc.py").read_bytes()
    _load(native, env, "hc_expand")
    contract = _load(native, env, "hc_contract")
    kernel = _load(
        (root / "vllm/model_executor/kernels/mhc/torch.py").read_bytes(), env, "mhc_post_torch"
    )
    post = type("NativePost", (nn.Module,), {"forward": staticmethod(kernel)})
    eagle = types.ModuleType(_EAGLE)
    resolver = _load(
        (root / (_EAGLE.replace(".", "/") + ".py")).read_bytes(),
        env,
        "get_eagle3_aux_layers_from_config",
    )
    eagle.get_eagle3_aux_layers_from_config = resolver  # type: ignore[attr-defined]

    def resolve(config: SimpleNamespace) -> tuple[tuple[int, ...], tuple[int, ...]]:
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(sys.modules, _EAGLE, eagle)
            return capture.resolve_target_capture(config)

    env.update(
        resolve_target_capture=resolve,
        usage_weighted_mean=usage_weighted_mean,
        MHCPostOp=post,
        Glm5NextMoE=object,
        _validate_supported_config=lambda _: None,
        get_fused_shared_expert_layers=lambda *_a, **_kw: [],
        get_tensor_model_parallel_world_size=lambda: 1,
        RMSNorm=lambda *_a, **_kw: nn.RMSNorm(_WIDTH).bfloat16(),
        current_platform=SimpleNamespace(device_type="cpu"),
        NATIVE_MEGA_MOE_BACKENDS=(),
        VocabParallelEmbedding=lambda *_a, **_kw: nn.Identity(),
    )
    decoder = _load(source, env, "Glm5NextDecoderLayer", "forward", "hc_post")

    def make_decoder(index: int) -> Any:  # noqa: ANN401
        layer = decoder()
        layer.layer_idx, layer.num_hidden_layers, layer.n = index, 45, 4
        layer.is_sequence_parallel, layer.is_mtp_layer, layer.mhc, layer._mlp_is_moe = (
            sp,
            False,
            True,
            False,
        )
        for stem in ("hc_attn", "hc_ffn"):
            for suffix in ("fn", "scale", "base"):
                setattr(layer, f"{stem}_{suffix}", None)
        norm = SimpleNamespace(weight=torch.ones(1), variance_epsilon=1e-5)
        layer.input_layernorm = layer.post_attention_layernorm = norm
        layer.mhc_post_op = post()
        layer.self_attn = lambda hidden_states, **_kw: hidden_states * 0.125
        layer.mlp = nn.Identity()

        def pre(completed: Tensor, *_unused: object, **_kw: object) -> tuple[Tensor, ...]:
            p = (
                torch.tensor([0.25, 0.5, 0.125, 0.0625])
                .view(1, 4, 1)
                .expand(len(completed), -1, -1)
            )
            c = torch.eye(4).expand(len(completed), -1, -1) * 0.875
            return p, c, completed.mean(1) + (index + 1) / 32

        def fused(
            x: Tensor, residual: Tensor, p: Tensor, c: Tensor, *_unused: object, **_kw: object
        ) -> tuple[Tensor, ...]:
            completed = kernel(x, residual, p, c)
            return (completed, *pre(completed))

        layer.hc_pre, layer.hc_fused_post_pre = pre, fused
        return layer

    env["Glm5NextDecoderLayer"] = lambda **kw: make_decoder(kw["layer_idx"])
    env["make_layers"] = lambda n, fn, prefix: (
        0,
        n,
        nn.ModuleList(fn(f"{prefix}.{i}") for i in range(n)),
    )
    target_class = _load(source, env, "Glm5NextModel", "__init__", "_aux_hidden_state", "forward")
    store = _load((root / _DFLASH).read_bytes(), env, "DFlashSpeculator", "_store_hidden_states")
    combine = _load(
        (root / "vllm/model_executor/models/qwen3_dflash.py").read_bytes(),
        env,
        "DFlashQwen3ForCausalLM",
        "combine_hidden_states",
    )
    return SimpleNamespace(
        torch=torch,
        target=target_class,
        resolver=resolver,
        store=store,
        combine=combine,
        gather=gather,
        contract=contract,
        sp=sp,
    )


def _target(rt: SimpleNamespace, arm: str, weighted: bool) -> Any:  # noqa: ANN401
    hf = SimpleNamespace(**capture.drafter_capture_fields(arm, weighted=weighted))
    spec = SimpleNamespace(
        method="dspark",
        draft_model_config=SimpleNamespace(hf_config=hf),
        uses_aux_hidden_states=True,
    )
    cfg = SimpleNamespace(
        model_type="glm5_next_text",
        hc_mult=4,
        mhc=True,
        num_hidden_layers=45,
        hidden_size=4096,
        vocab_size=17,
        num_attention_heads=4,
        rms_norm_eps=1e-5,
        index_topk=None,
    )
    vllm = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=cfg),
        speculative_config=spec,
        kernel_config=SimpleNamespace(moe_backend="default"),
        parallel_config=SimpleNamespace(
            enable_eplb=False, pipeline_parallel_size=1, use_sequence_parallel_moe=rt.sp
        ),
        additional_config=capture.capture_engine_kwargs(arm, weighted=weighted)[
            "additional_config"
        ],
    )
    target = rt.target(vllm_config=vllm)
    target.aux_hidden_state_layers = rt.resolver(spec)
    # Construction validated the actual 4096-wide target contract; numerical fixtures are narrow.
    target.config.hidden_size = _WIDTH
    return target


def _proposal(rt: SimpleNamespace, count: int) -> Any:  # noqa: ANN401
    store = rt.store()
    store._aux_staging = None
    store.hidden_states = rt.torch.zeros(64, _WIDTH, dtype=rt.torch.bfloat16)
    store.model = rt.combine()
    fc = rt.torch.nn.Linear(_WIDTH * count, _WIDTH, bias=False).bfloat16()
    fc.input_size, fc.params_dtype = _WIDTH * count, rt.torch.bfloat16
    store.model.model = SimpleNamespace(use_aux_hidden_state=True, fc=fc)

    def propose(
        self: object,
        input_batch: SimpleNamespace,
        last: Tensor,
        aux: list[Tensor],
        *,
        dummy_run: bool = False,
    ) -> None:
        store._store_hidden_states(input_batch.num_tokens, last, aux)

    return type("Proposer", (), {"propose": propose, "model": store.model})()


def _step(rt: SimpleNamespace, size: int, offset: int) -> tuple[Tensor, SimpleNamespace]:
    torch = rt.torch
    inputs = (torch.arange(size * _WIDTH).reshape(size, _WIDTH) / 13 + offset).bfloat16()
    batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["req"],
        pcp=None,
        num_tokens=size,
        num_draft_tokens=0 if offset == 0 else size - 1,
        is_prefilling_np=[offset == 0],
        positions=torch.arange(offset, offset + size),
        input_ids=torch.arange(offset, offset + size),
        num_computed_prefill_tokens_np=[offset],
        prefill_len_np=[5],
    )
    return inputs, batch


def _run_projection_steps(rt: SimpleNamespace, target: Any) -> list[tuple[Tensor, list[Tensor]]]:  # noqa: ANN401
    count = len(target.aux_hidden_state_layers)
    proposer = _proposal(rt, count)
    audit = ProjectionAudit(target, proposer, rt.gather, rt.contract)
    outputs = []
    with audit.hooks, rt.torch.inference_mode():
        audit.install()
        for size, offset, dummy in [(5, 0, True), (5, 0, False), (3, 5, False)]:
            inputs, batch = _step(rt, size, offset)
            normed, aux = target(None, batch.positions, None, inputs)
            assert len(aux) == count
            assert all(feature.shape == inputs.shape for feature in aux)
            proposer.propose(batch, normed, aux, dummy_run=dummy)
            if dummy:
                with pytest.raises(RuntimeError, match="Missing live"):
                    audit.evidence()
            else:
                outputs.append((normed, aux))
    phases = audit.evidence()["phases"]
    assert phases["prefill"]["positions"] == [0, 1, 2, 3, 4]
    assert phases["decode"]["positions"] == [5, 6, 7]
    for phase in phases.values():
        assert phase["target_norm_input_equals_raw"]
        assert [s["decoder"] for s in phase["slots"]] == list(audit.decoders)
        assert all(s["uniform_equals_vendor_raw"] for s in phase["slots"])
    return outputs


def _run_arm(rt: SimpleNamespace, arm: str) -> None:
    weighted = _run_projection_steps(rt, _target(rt, arm, weighted=True))
    raw = _run_projection_steps(rt, _target(rt, arm, weighted=False))
    for (normed, aux), (raw_normed, raw_aux) in zip(weighted, raw, strict=True):
        assert rt.torch.equal(normed, raw_normed)
        assert all(not rt.torch.equal(a, b) for a, b in zip(aux, raw_aux, strict=True))


@pytest.mark.parametrize("arm", ["A", "G", "B"])
def test_tagged_forward_and_projection_keep_target_raw_and_supply_matched_features(
    tag_root: Path, arm: str
) -> None:
    _run_arm(_runtime(tag_root), arm)


def test_patched_raw_control_is_identical_to_the_pristine_tag(tag_root: Path) -> None:
    rt = _runtime(tag_root)
    original = _runtime(tag_root, pristine=True)
    for arm in "AGB":
        control = _target(rt, arm, weighted=False)
        vendor = _target(original, arm, weighted=False)
        for size, offset in ((5, 0), (3, 5)):
            inputs, batch = _step(rt, size, offset)
            raw, aux = control(None, batch.positions, None, inputs)
            expected, vendor_aux = vendor(None, batch.positions, None, inputs)
            assert raw.equal(expected)
            assert all(a.equal(b) for a, b in zip(aux, vendor_aux, strict=True))


def _tp_worker(rank: int, root: str, rendezvous: str) -> None:
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=25)
    )
    try:
        _run_arm(_runtime(Path(root), sp=True), "B")
    finally:
        torch.distributed.destroy_process_group()


def test_two_cpu_ranks_gather_real_shards_and_remove_padding(
    tag_root: Path, tmp_path: Path
) -> None:
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("The SP test requires PyTorch's CPU Gloo backend.")
    torch.multiprocessing.spawn(
        _tp_worker, args=(str(tag_root), (tmp_path / "gloo").as_uri()), nprocs=2
    )


def test_tagged_compile_cache_hash_distinguishes_all_six_engines(tag_root: Path) -> None:
    torch = pytest.importorskip("torch")
    env: dict[str, Any] = {
        "nn": torch.nn,
        "hashlib": hashlib,
        "json": json,
        "SupportsCompileFactors": type(None),
    }
    config = _load(
        (tag_root / "vllm/config/vllm.py").read_bytes(), env, "VllmConfig", "compile_factors"
    )()
    digest = _load((tag_root / "vllm/config/utils.py").read_bytes(), env, "hash_factors")
    for field in config.compile_factors.__code__.co_names:
        if field.endswith("_config"):
            setattr(config, field, None)
    hashes = []
    for arm in "AGB":
        for weighted in (False, True):
            config.additional_config = capture.capture_engine_kwargs(arm, weighted=weighted)[
                "additional_config"
            ]
            hashes.append(digest(config.compile_factors(include_version=False)))
    assert len(set(hashes)) == 6


def test_tagged_forward_rejects_wrong_active_boundaries(tag_root: Path) -> None:
    rt = _runtime(tag_root)
    target = _target(rt, "B", weighted=True)
    target.aux_hidden_state_layers = (8, 17, 26, 35, 44)
    inputs, batch = _step(rt, 5, 0)
    with pytest.raises(RuntimeError, match="Active vLLM aux boundaries"):
        target(None, batch.positions, None, inputs)
    with pytest.raises(RuntimeError, match="Missing deferred"):
        target._aux_hidden_state(inputs, None, None, None, 35)


def test_projection_audit_detects_swapped_slots_and_missing_consumer(tag_root: Path) -> None:
    rt = _runtime(tag_root)
    target = _target(rt, "A", weighted=True)
    proposer = _proposal(rt, 3)
    inputs, batch = _step(rt, 5, 0)
    for faulty in ("swap", "skip"):
        audit = ProjectionAudit(target, proposer, rt.gather, rt.contract)
        with audit.hooks, rt.torch.inference_mode():
            audit.install()
            last, aux = target(None, batch.positions, None, inputs)
            if faulty == "swap":
                with pytest.raises(RuntimeError, match="prefill decoder 42:"):
                    proposer.propose(batch, last, aux[::-1])
            else:
                proposer.model.model.use_aux_hidden_state = False
                with pytest.raises(RuntimeError, match="Did not observe"):
                    proposer.propose(batch, last, [])
