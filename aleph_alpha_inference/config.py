# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Aleph Alpha GmbH
"""HF configs of the Bienenelfe checkpoints."""

import os
from typing import Any

from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig


class Bienenelfe1Config(Qwen3MoeConfig):
    """HF config for Bienenelfe 1 checkpoints."""

    model_type = "bienenelfe1"

    # transformers generates `__init__` per config subclass; only `__post_init__` is inherited.
    def __post_init__(self, **kwargs: Any) -> None:
        super().__post_init__(**kwargs)
        # DeepGEMM would round our fp32 FP8 scales to powers of two
        os.environ["VLLM_USE_DEEP_GEMM"] = "0"
        os.environ["VLLM_USE_DEEP_GEMM_E8M0"] = "0"


# The class name follows the model name Bienenelfe 1.1.
class Bienenelfe1_1Config(Bienenelfe1Config):  # noqa: N801
    """HF config for Bienenelfe 1.1 checkpoints, the sparse variant of Bienenelfe 1."""

    model_type = "bienenelfe1_1"


class Kolibri1Config(Bienenelfe1Config):
    """HF config for Bienenelfe 1 checkpoints with the old `kolibri1` model type."""

    model_type = "kolibri1"


class Kolibri1_1Config(Bienenelfe1_1Config):  # noqa: N801
    """HF config for Bienenelfe 1.1 checkpoints with the old `kolibri1_1` model
    type."""

    model_type = "kolibri1_1"
