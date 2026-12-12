# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Aleph Alpha GmbH
"""The kernels serve the heads of a rank at tensor parallel size 2.

A rank stores two of the four KV heads and attends with their 24 query heads,
and routes with the query heads and keys of KV head 0. Its cache, routes and
outputs must equal the parts of its heads in those of the four-head kernels.
"""

import pytest
import torch
from serving_arena import new_owner, served_layer

pytestmark = pytest.mark.gpu

PAGE = 128
TOPK = 2048


def _record_cache(pages, heads):
    from aleph_alpha_inference.kernels.summary_cache import SummaryCache
    from aleph_alpha_inference.kernels.vllm_backend import record_bytes, record_fields

    # One record per page, so each field is a strided view as vLLM plans it.
    record = torch.zeros(
        pages, record_bytes(SummaryCache, PAGE, heads), device="cuda", dtype=torch.uint8
    )
    return SummaryCache(
        *(
            record[:, start : start + width]
            for start, width in record_fields(SummaryCache, PAGE, heads)
        ),
        page=PAGE,
        heads=heads,
    )


def _caches(lengths, seed=7, chunk=12345):
    """The four-head cache of requests of `lengths` tokens, the two-head
    caches of both ranks and the page table they share."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    pages = [(n + PAGE - 1) // PAGE for n in lengths]
    total = sum(pages) + 3
    full = _record_cache(total, 4)
    ranks = [_record_cache(total, 2) for _ in range(2)]
    perm = torch.randperm(total, device="cuda", generator=g).int()
    table = torch.zeros(len(lengths), max(pages) + 2, device="cuda", dtype=torch.int32)
    offset = 0
    for row, (n, count) in enumerate(zip(lengths, pages)):
        table[row, :count] = perm[offset : offset + count]
        offset += count
        ids = torch.arange(n, device="cuda")
        slots = table[row, ids // PAGE].long() * PAGE + ids % PAGE
        k = torch.randn(n, 4, 128, device="cuda", dtype=torch.bfloat16, generator=g)
        k = (
            k
            * torch.logspace(-1, 1, n, device="cuda", dtype=torch.bfloat16)[
                :, None, None
            ]
        )
        v = torch.randn(n, 4, 128, device="cuda", dtype=torch.bfloat16, generator=g)
        # Appends that end inside summary blocks exercise the partial sums.
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            full.append(k[s:e], v[s:e], slots[s:e])
            for rank, cache in enumerate(ranks):
                # As the model passes them: the rank's heads, then the routing
                # key head.
                passed_k = torch.cat([k[s:e, 2 * rank : 2 * rank + 2], k[s:e, :1]], 1)
                passed_v = torch.cat([v[s:e, 2 * rank : 2 * rank + 2], v[s:e, :1]], 1)
                cache.append(
                    passed_k[:, :2], passed_v[:, :2], slots[s:e], route_k=passed_k[:, 2]
                )
    return full, ranks, table


def _passed_queries(q, rank):
    """The queries a rank passes: its 24 heads, then the 12 routing heads."""
    return torch.cat([q[:, :, 24 * rank : 24 * rank + 24], q[:, :, :12]], dim=2)


def test_rank_caches_hold_their_heads():
    full, ranks, _ = _caches([37, 5000, 20001])
    for rank, cache in enumerate(ranks):
        heads = slice(2 * rank, 2 * rank + 2)
        for name in ("k", "v", "ks", "vs"):
            torch.testing.assert_close(
                getattr(cache, name).view(torch.uint8),
                getattr(full, name)[:, :, heads].view(torch.uint8),
                rtol=0,
                atol=0,
            )
        for name in ("rk", "rks", "summaries", "summary_scales", "partial"):
            torch.testing.assert_close(
                getattr(cache, name),
                getattr(full, name),
                rtol=0,
                atol=0,
                equal_nan=True,
            )


def test_cache_rejects_one_head():
    from aleph_alpha_inference.kernels.summary_cache import SummaryCache

    with pytest.raises(ValueError, match="2 or 4 KV heads"):
        SummaryCache.allocate(4, heads=1)


def _decode_scratch(layer, heads):
    from aleph_alpha_inference.kernels.sparse_decode import workspace_shapes

    return tuple(
        torch.empty(shape, device="cuda", dtype=torch.float32)
        for shape in workspace_shapes(layer.rows, layer.attention.splits, heads)
    )


def _run(cache, table, q, cu, ends, starts, span, decode, *, route_q=None, out):
    """Source then reindex layer; returns the routes and both outputs."""
    owner, pool, results = new_owner(), None, []
    for role in ("source", "reindex"):
        layer = served_layer(
            cache,
            table,
            q.shape[0],
            span,
            TOPK,
            decode,
            owner=owner,
            source=role == "source",
        )
        layer.run(
            q,
            cu,
            ends,
            role=role,
            pool=pool,
            out=out,
            bounds=[],
            query_starts=starts,
            route_q=route_q,
            attention_workspace=_decode_scratch(layer, cache.heads) if decode else None,
        )
        pool = layer.pool.clone()
        results.append((layer.route.clone(), layer.used.clone(), pool, out.clone()))
    return results


@pytest.mark.parametrize("decode", [True, "single_split", False])
def test_rank_routes_and_outputs_match_four_heads(decode):
    torch.manual_seed(5)
    if decode == "single_split":
        from aleph_alpha_inference.kernels.sparse_decode import fp4_decode_splits

        # Large decode batches attend each row in one split, which writes the
        # BF16 output itself; smaller ones combine FP32 partial outputs.
        lengths = [2200 + 3 * request for request in range(1000)]
        counts = [1] * len(lengths)
        assert fp4_decode_splits(len(lengths), 2184, 35) == 1
    elif decode:
        lengths = [129, 3000, 16385, 24000, 40000]
        counts = [1] * len(lengths)
    else:
        # Single-query requests and tails use the per-row kernel, the rest
        # union tiles.
        lengths, counts = [9, 20001, 4097, 40000], [1, 300, 1, 200]
    full, ranks, table = _caches(lengths)
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + count)
    rows = starts[-1]
    q = torch.randn(rows, 1, 48, 128, device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor(starts, device="cuda", dtype=torch.int32)
    ends = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    span = 262144 if decode else 65536
    decode = bool(decode)
    expected = _run(
        full,
        table,
        q,
        cu,
        ends,
        starts,
        span,
        decode,
        out=torch.full_like(q, float("nan")),
    )
    for rank, cache in enumerate(ranks):
        passed = _passed_queries(q, rank)
        out = torch.full_like(passed, float("nan"))
        got = _run(
            cache,
            table,
            passed[:, :, :24],
            cu,
            ends,
            starts,
            span,
            decode,
            route_q=passed[:, :, 24:],
            out=out[:, :, :24],
        )
        for (route, used, pool, full_out), (r_route, r_used, r_pool, r_out) in zip(
            expected, got
        ):
            # Every rank selects the keys of the four-head kernels.
            assert torch.equal(r_used, used)
            assert torch.equal(r_pool, pool)
            for row in range(rows):
                count = int(used[row])
                assert torch.equal(r_route[row, :count], route[row, :count])
            torch.testing.assert_close(
                r_out.float(),
                full_out[:, :, 24 * rank : 24 * rank + 24].float(),
                rtol=0,
                atol=0,
            )
        # The routing heads' output slots stay unwritten.
        assert bool(out[:, :, 24:].isnan().all())
