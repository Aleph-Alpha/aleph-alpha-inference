# SPDX-License-Identifier: Apache-2.0
"""SM120 (compute capability 12.0) serves without FA4: FA4's SM120 kernel has
no paged KV."""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from aleph_alpha_inference.kernels import arch
from aleph_alpha_inference.kernels import vllm_backend as backend
from aleph_alpha_inference.model import vllm_config
from aleph_alpha_inference.model.vllm_config import Kolibri1SparseConfig

from fake_vllm_config import fake_vllm_config
from sparse_hf_config import sparse_hf_config


def _cuda_device(monkeypatch, capability):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: capability)


def _platform_device(monkeypatch, capability):
    # vLLM's config hook reads the platform's capability, not CUDA's.
    monkeypatch.setattr(vllm_config, "_device_capability", lambda: capability)


@pytest.mark.parametrize(
    "capability,sm120",
    [((12, 0), True), ((12, 1), False), ((10, 0), False), ((9, 0), False)],
)
def test_is_sm120_reads_the_cuda_device(monkeypatch, capability, sm120):
    _cuda_device(monkeypatch, capability)
    assert arch.is_sm120() is sm120


def test_is_sm120_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert arch.is_sm120() is False


@pytest.mark.gpu
def test_config_hook_reads_the_cuda_device():
    assert vllm_config._device_capability() == torch.cuda.get_device_capability()


def _serving_config(flash_attn_version=None, swa_bounded_replay=False):
    return fake_vllm_config(
        cache_config=SimpleNamespace(
            cache_dtype="auto",
            user_specified_block_size=False,
            block_size=16,
            swa_bounded_replay=swa_bounded_replay,
            enable_prefix_caching=False,
        ),
        attention_config=SimpleNamespace(
            backend=None, flash_attn_version=flash_attn_version
        ),
    )


def test_sm120_serves_flash_attention_2(monkeypatch):
    # Given a deployment on SM120
    _platform_device(monkeypatch, (12, 0))
    config = _serving_config()
    # When vLLM applies the Kolibri serving defaults
    Kolibri1SparseConfig.verify_and_update_config(config)
    # Then FLASH_ATTN serves with FA2
    assert config.attention_config.backend == AttentionBackendEnum.FLASH_ATTN
    assert config.attention_config.flash_attn_version == 2
    assert config.cache_config.block_size == 128


def test_sm120_refuses_flash_attention_4(monkeypatch):
    _platform_device(monkeypatch, (12, 0))
    with pytest.raises(ValueError, match="flash_attn_version=2 on SM120"):
        Kolibri1SparseConfig.verify_and_update_config(_serving_config(4))


@pytest.mark.parametrize("capability,replay", [((12, 0), False), ((10, 0), True)])
def test_sm120_serves_without_bounded_replay(monkeypatch, capability, replay):
    # vLLM turns bounded replay on by default, and replay prefills attend the
    # SWA cache through FA4's paged KV.
    _platform_device(monkeypatch, capability)
    config = _serving_config(swa_bounded_replay=True)
    Kolibri1SparseConfig.verify_and_update_config(config)
    assert config.cache_config.swa_bounded_replay is replay


@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (9, 0)])
def test_other_gpus_serve_flash_attention_4(monkeypatch, capability):
    _platform_device(monkeypatch, capability)
    config = _serving_config()
    Kolibri1SparseConfig.verify_and_update_config(config)
    assert config.attention_config.flash_attn_version == 4


@pytest.mark.parametrize(
    "capability,staging", [((12, 0), False), ((10, 0), True), ((9, 0), True)]
)
def test_sm120_prefills_without_staging(monkeypatch, capability, staging):
    # Union-tile prefill runs FA4 over a page table of the staged context.
    _cuda_device(monkeypatch, capability)
    config = fake_vllm_config(
        hf_text_config=sparse_hf_config(index_topk=2048),
        max_model_len=32768,
        max_num_seqs=1,
        max_num_batched_tokens=1,
    )
    monkeypatch.setattr(backend, "get_current_vllm_config", lambda: config)
    impl = backend.Block8Impl(48, 128, 128**-0.5, num_kv_heads=4)
    assert impl._allow_prefill_staging is staging
