# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Aleph Alpha GmbH
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from aleph_alpha_inference.model import vllm_model

from tensor_asserts import assert_equal


@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (9, 0)])
def test_supported_gpus_serve(monkeypatch, capability):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    vllm_model._require_supported_gpu()


@pytest.mark.parametrize("capability", [(8, 0), (8, 9), (12, 0)])
def test_other_gpus_are_rejected(monkeypatch, capability):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    with pytest.raises(ValueError, match="requires an SM100 GPU"):
        vllm_model._require_supported_gpu()


class _QKVLinear(nn.Linear):
    """Stands in for vLLM's QKV projection, which records the shards each
    parameter received during a load."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loaded_shard_ids = {}


class _AttentionWithoutCache(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.impl = SimpleNamespace()


def _model(monkeypatch):
    context = {"source": object(), "consumer": object()}

    def attention(vllm_config, name, *args, kv_source_name):
        module = _AttentionWithoutCache()
        context[name] = module
        return module

    monkeypatch.setattr(vllm_model, "sparse_attention", attention)
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=context),
        cache_config=None,
        quant_config=None,
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    layers = []
    for role, name in (("indexer", "source"), ("reindexer", "consumer")):
        original = SimpleNamespace(
            qkv_proj=_QKVLinear(4, 12, bias=False),
            o_proj=nn.Linear(4, 4, bias=False),
            q_norm=nn.RMSNorm(4),
            k_norm=nn.RMSNorm(4),
            q_size=4,
            kv_size=4,
            head_dim=4,
            num_heads=1,
            num_kv_heads=1,
            attn=SimpleNamespace(layer_name=name),
        )
        layer = nn.Module()
        layer.self_attn = vllm_model.NativeSparseAttention(
            original,
            vllm_config=config,
            source_name="source",
            role=role,
            share_kv=True,
        )
        context[name] = layer.self_attn.attn
        layers.append(layer)
    model = vllm_model.Bienenelfe1_1ForCausalLM.__new__(
        vllm_model.Bienenelfe1_1ForCausalLM
    )
    nn.Module.__init__(model)
    model.model = nn.Module()
    model.model.layers = nn.ModuleList(layers)
    return model


def test_native_loader_accepts_shared_kv_without_unused_norm(monkeypatch):
    model = _model(monkeypatch)
    assert model.model.layers[0].self_attn.k_norm is not None
    assert model.model.layers[1].self_attn.k_norm is None
    weights = {
        name: torch.full_like(value, 0.375)
        for name, value in model.state_dict().items()
    }
    loaded = model.load_weights(weights.items())
    assert loaded == set(weights)
    for name, value in model.state_dict().items():
        assert_equal(value, weights[name])


def test_native_loader_still_rejects_other_unexpected_weights(monkeypatch):
    model = _model(monkeypatch)
    with pytest.raises(ValueError):
        model.load_weights(
            [("model.layers.0.self_attn.unexpected.weight", torch.ones(4))]
        )


def test_native_loader_accepts_dense_checkpoint_with_unused_shared_norm(monkeypatch):
    model = _model(monkeypatch)
    weights = {
        name: torch.full_like(value, 0.625)
        for name, value in model.state_dict().items()
    }
    legacy_norm = "model.layers.1.self_attn.k_norm.weight"
    weights[legacy_norm] = torch.full((4,), 17.0)
    loaded = model.load_weights(iter(weights.items()))
    assert loaded == set(weights) - {legacy_norm}
    for name, value in model.state_dict().items():
        assert_equal(value, weights[name])


# Tensor parallelism: a toy layer with the model's 48 query and 4 KV heads.
_HEAD_DIM, _HIDDEN = 4, 8


def _rank_attention(monkeypatch, weights, rank, *, share_kv, quant_method=None):
    """The sparse attention of `rank` at tensor parallel size 2, with the rows
    of the full `weights` (q, k, v) that vLLM loads on that rank.
    `quant_method` is the method of its `qkv_proj`, unquantized by default."""
    q, k, v = weights
    q_rows = slice(24 * _HEAD_DIM * rank, 24 * _HEAD_DIM * (rank + 1))
    kv_rows = slice(2 * _HEAD_DIM * rank, 2 * _HEAD_DIM * (rank + 1))
    qkv_proj = nn.Linear(_HIDDEN, 28 * _HEAD_DIM, bias=False)
    qkv_proj.weight.data = torch.cat([q[q_rows], k[kv_rows], v[kv_rows]])
    # vLLM's linear layers return (output, bias).
    projection = lambda x: (qkv_proj(x), None)
    projection.weight = qkv_proj.weight
    projection.quant_method = quant_method or UnquantizedLinearMethod()
    original = SimpleNamespace(
        qkv_proj=projection,
        o_proj=None,
        q_norm=nn.RMSNorm(_HEAD_DIM),
        k_norm=nn.RMSNorm(_HEAD_DIM),
        q_size=24 * _HEAD_DIM,
        kv_size=2 * _HEAD_DIM,
        head_dim=_HEAD_DIM,
        num_heads=24,
        num_kv_heads=2,
        attn=SimpleNamespace(layer_name="consumer" if share_kv else "source"),
    )
    context = {"source": object(), "consumer": object()}

    def attention(config, name, num_heads, head_dim, num_kv_heads, *, kv_source_name):
        # The rank's own heads and the twelve routing heads.
        context[name] = SimpleNamespace(impl=SimpleNamespace(), num_heads=36)
        return context[name]

    monkeypatch.setattr(vllm_model, "sparse_attention", attention)
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=context),
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(hidden_size=_HIDDEN),
            dtype=torch.float32,
        ),
    )
    attention = vllm_model.NativeSparseAttention(
        original,
        vllm_config=config,
        source_name="source",
        role="reindexer" if share_kv else "indexer",
        share_kv=share_kv,
    )
    # Every rank projects the routing heads, the first one too.
    attention.route_proj.load("q", q)
    attention.route_proj.load("k", k)
    assert attention.route_proj.loaded == ({"q"} if share_kv else {"q", "k"})
    return attention


@pytest.mark.parametrize("share_kv", [False, True])
def test_every_rank_passes_its_heads_and_the_routing_heads(monkeypatch, share_kv):
    torch.manual_seed(0)
    weights = [
        torch.randn(heads * _HEAD_DIM, _HIDDEN, dtype=torch.float32)
        for heads in (48, 4, 4)
    ]
    hidden = torch.randn(5, _HIDDEN)
    norm = nn.RMSNorm(_HEAD_DIM)
    q, k, v = (
        torch.nn.functional.linear(hidden, weight).view(5, -1, _HEAD_DIM)
        for weight in weights
    )
    q, k = norm(q), norm(k)
    routed = []
    for rank in range(2):
        attention = _rank_attention(monkeypatch, weights, rank, share_kv=share_kv)
        # The Q-only projection of KV-sharing layers needs BF16 or FP16 weights.
        if share_kv:
            monkeypatch.setattr(
                attention,
                "_query_projection",
                lambda x, a=attention: a.qkv_proj(x)[0][:, : a.q_size],
            )
        got_q, got_k, got_v = attention.project(hidden)
        assert attention.query_size == 36 * _HEAD_DIM
        got_q = got_q.view(5, 36, _HEAD_DIM)
        q_heads = slice(24 * rank, 24 * rank + 24)
        torch.testing.assert_close(got_q[:, :24], q[:, q_heads], rtol=1e-5, atol=1e-6)
        # Every rank routes with the query heads and the key of KV head 0.
        torch.testing.assert_close(got_q[:, 24:], q[:, :12], rtol=1e-5, atol=1e-6)
        routed.append((got_q[:, 24:], None if share_kv else got_k[:, 2]))
        if share_kv:
            assert got_k is None and got_v is None
            continue
        kv_heads = slice(2 * rank, 2 * rank + 2)
        assert got_k.shape == got_v.shape == (5, 3, _HEAD_DIM)
        torch.testing.assert_close(got_k[:, :2], k[:, kv_heads], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(got_k[:, 2], k[:, 0], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(got_v[:, :2], v[:, kv_heads], rtol=1e-5, atol=1e-6)
    # The ranks select the same keys only if their routing heads agree in
    # every bit, so each rank computes them with the same operation.
    (first_q, first_k), (second_q, second_k) = routed
    assert torch.equal(first_q, second_q)
    if not share_kv:
        assert torch.equal(first_k, second_k)


def test_attend_drops_the_routing_heads_output(monkeypatch):
    weights = [torch.zeros(heads * _HEAD_DIM, _HIDDEN) for heads in (48, 4, 4)]
    attention = _rank_attention(monkeypatch, weights, 1, share_kv=False)
    output = torch.arange(2 * 36 * _HEAD_DIM, dtype=torch.float32).view(2, -1)

    def attn(q, k, v):
        return output

    attn.num_heads = 36
    attention.attn = attn
    attention.o_proj = lambda x: (x, None)
    assert_equal(attention.attend(None, None, None), output[:, : 24 * _HEAD_DIM])


def test_tensor_parallelism_requires_an_unquantized_projection(monkeypatch):
    weights = [torch.zeros(heads * _HEAD_DIM, _HIDDEN) for heads in (48, 4, 4)]
    # Every rank rejects every method but the unquantized one.
    for rank in range(2):
        with pytest.raises(ValueError, match="unquantized attention projections"):
            _rank_attention(
                monkeypatch, weights, rank, share_kv=False, quant_method=object()
            )


def test_route_projection_rejects_quantized_weights():
    projection = vllm_model.RouteProjection(_HIDDEN, _HEAD_DIM, with_key=True)
    with pytest.raises(ValueError, match="unquantized attention projections"):
        projection.load(
            "q", torch.zeros(48 * _HEAD_DIM, _HIDDEN, dtype=torch.float8_e4m3fn)
        )


def test_loader_requires_the_routing_rows(monkeypatch):
    model = _model(monkeypatch)
    attention = model.model.layers[1].self_attn
    attention.route_proj = vllm_model.RouteProjection(4, 4, with_key=False)
    weights = {
        name: torch.full_like(value, 0.5)
        for name, value in model.state_dict().items()
        if "route_proj" not in name
    }
    with pytest.raises(ValueError, match="lacks the query or key projection"):
        model.load_weights(weights.items())


def test_every_rank_routes_with_its_route_projection(monkeypatch):
    # Rank 0 holds the routing rows in its own `qkv_proj` too. Distinct
    # `route_proj` weights show that it routes with `route_proj` anyway.
    torch.manual_seed(0)
    weights = [torch.randn(h * _HEAD_DIM, _HIDDEN) for h in (48, 4, 4)]
    hidden = torch.randn(5, _HIDDEN)
    for rank in range(2):
        attention = _rank_attention(monkeypatch, weights, rank, share_kv=False)
        route = attention.route_proj
        route.weight.data = torch.randn_like(route.weight)
        q, k, _ = attention.project(hidden)
        route_q, route_k = route(hidden)
        expected_q = attention.q_norm(route_q.view(5, 12, _HEAD_DIM))
        assert_equal(q.view(5, 36, _HEAD_DIM)[:, 24:], expected_q)
        assert_equal(k[:, 2], attention.k_norm(route_k))


def test_loader_copies_the_routing_rows(monkeypatch):
    model = _model(monkeypatch)
    for layer, with_key in zip(model.model.layers, (True, False)):
        layer.self_attn.route_proj = vllm_model.RouteProjection(4, 4, with_key=with_key)
    q, k = torch.randn(48 * 4, 4), torch.randn(4 * 4, 4)
    checkpoint = [
        (f"model.layers.{i}.self_attn.{kind}_proj.weight", weight)
        for i in range(2)
        for kind, weight in (("q", q), ("k", k))
    ]
    # The native loader maps q/k/v into `qkv_proj`; only the routing rows
    # are under test here.
    monkeypatch.setattr(
        vllm_model.Bienenelfe1ForCausalLM,
        "load_weights",
        lambda self, weights: {name for name, _ in weights},
    )
    loaded = model.load_weights(checkpoint)
    attention = [layer.self_attn for layer in model.model.layers]
    assert_equal(attention[0].route_proj.weight, torch.cat([q[:48], k[:4]]))
    assert_equal(attention[1].route_proj.weight, q[:48])
    assert {f"model.layers.{i}.self_attn.route_proj.weight" for i in range(2)} <= loaded


def test_borrower_kv_shards_count_as_loaded(monkeypatch):
    model = _model(monkeypatch)
    owner, borrower = (layer.self_attn.qkv_proj for layer in model.model.layers)
    # A sparse export holds only the query projection of a borrower. An owner
    # missing its K and V must still be reported.
    owner.loaded_shard_ids["weight"] = {"q"}
    borrower.loaded_shard_ids["weight"] = {"q"}
    model.load_weights(
        (name, torch.zeros_like(value)) for name, value in model.state_dict().items()
    )
    assert owner.loaded_shard_ids == {"weight": {"q"}}
    assert borrower.loaded_shard_ids == {"weight": {"q", "k", "v"}}
