# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Validate the bundled Copy-SFA v2 path before the first graph capture."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.hisparse import fused_ops


@pytest.fixture
def runtime():
    return SimpleNamespace(device=torch.device("cpu"), max_num_reqs=2, max_swap_rows=8)


def test_fused_ops_load_before_capture_and_share_with_followers(monkeypatch, runtime):
    namespace = SimpleNamespace()
    monkeypatch.setattr(torch.ops, "_C_ascend", namespace, raising=False)
    imports = []

    def register(name):
        imports.append(name)
        namespace.hisparse_fused_quant_lightning_indexer_manage = object()
        namespace.hisparse_fused_scatter_copy_quant_sparse_flash_attention = object()
        namespace.hisparse_c8_host_view = object()

    monkeypatch.setattr(fused_ops.importlib, "import_module", register)
    leader = fused_ops.create_fused_ops(runtime=runtime, leader_ops=None)
    assert leader._native is namespace
    follower = fused_ops.create_fused_ops(runtime=runtime, leader_ops=SimpleNamespace(fused=leader))
    assert follower is leader
    assert follower._load_native() is namespace
    assert imports == ["vllm_ascend._hisparse_C"]


@pytest.mark.parametrize(
    "missing",
    [
        "hisparse_fused_quant_lightning_indexer_manage",
        "hisparse_c8_host_view",
        "hisparse_fused_scatter_copy_quant_sparse_flash_attention",
    ],
)
def test_incomplete_registration_fails_at_bind(monkeypatch, runtime, missing):
    # An older LIM on the same machine cannot satisfy the new C8 contract.
    registered = {op: object() for op in fused_ops._REQUIRED_OPS if op != missing}
    registered["fused_quant_lightning_indexer_manage"] = object()
    monkeypatch.setattr(torch.ops, "_C_ascend", SimpleNamespace(**registered), raising=False)
    monkeypatch.setattr(fused_ops.importlib, "import_module", lambda name: None)
    with pytest.raises(RuntimeError, match=missing):
        fused_ops.create_fused_ops(runtime=runtime, leader_ops=None)


def test_missing_pipeline_preserves_loader_error(monkeypatch, runtime):
    def missing(name):
        raise ImportError("libvllm_hisparse_pipeline.so: cannot open shared object file")

    monkeypatch.setattr(fused_ops.importlib, "import_module", missing)
    with pytest.raises(RuntimeError, match=r"Rebuild vllm-ascend.*libvllm_hisparse_pipeline[.]so"):
        fused_ops.create_fused_ops(runtime=runtime, leader_ops=None)
