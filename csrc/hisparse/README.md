# HiSparse C8 operators

The A3 and A5 builds include two operators in the existing `custom_transformer`
package. The `vllm_ascend._hisparse_C` extension registers their PyTorch bindings
and the mapped Host view in `torch.ops._C_ascend`. The worker imports this
extension when it binds the first fused HiSparse group, before graph capture.

| Source checkout | Revision | Files used |
| --- | --- | --- |
| `ops_lim_c8_hisparse` | `31d2a07db3016f055a737d53ef5dcd3c2a0faf73` | C8 LIM kernels, tiling, ACLNN wrapper, Torch adapter and Host view |
| `ops_copysfa_c8_hisparse` | `9cf2ad143bdab29b8ede11c5518d6378ce2f4505` | Fused Copy-SFA v2, its A5 pipeline and the shared queue-aware ACLNN adapter |

The [LIM sources](../attention/nanovllm_hisparse_fused_quant_lightning_indexer_manage)
use the CANN name `NanovllmHisparseFusedQuantLightningIndexerManage` to keep
the existing KV offload implementation independent. Its A3 schema uses INT8
with FP16 scales. The A5 schema uses FP8 E4M3FN with FP32 scales. The CANN
definition, shape inference, tiling and Torch adapter must agree on the target.

The [Copy-SFA sources](../attention/hisparse_fused_scatter_copy_quant_sparse_flash_attention)
include the ACLNN implementation for A3 and A5. On A5, `bisheng` also builds
`libvllm_hisparse_pipeline.so` for eligible BF16 queries with 64 heads. It
ships alongside the extension, which resolves it relative to its own location.
See the [Copy-SFA provenance](../attention/hisparse_fused_scatter_copy_quant_sparse_flash_attention/PROVENANCE.md)
and [license](../attention/hisparse_fused_scatter_copy_quant_sparse_flash_attention/LICENSE).

## Check a target build

After a standard installation on the target machine, run the following in a
fresh Python process. It checks both the compiled bindings and the matching
ACLNN symbols without loading a model or launching a kernel.

```python
import ctypes
import importlib
from pathlib import Path

import torch
import torch_npu
import vllm_ascend
from vllm_ascend.utils import bootstrap_custom_op_env

bootstrap_custom_op_env()
extension = importlib.import_module("vllm_ascend._hisparse_C")
print(extension.__file__)
for name in (
    "hisparse_fused_quant_lightning_indexer_manage",
    "hisparse_c8_host_view",
    "hisparse_fused_scatter_copy_quant_sparse_flash_attention",
):
    print(getattr(torch.ops._C_ascend, name).default._schema)

vendor = Path(vllm_ascend.__file__).parent / "_cann_ops_custom/vendors/custom_transformer"
api = ctypes.CDLL(str(vendor / "op_api/lib/libcust_opapi.so"))
for op in (
    "aclnnNanovllmHisparseFusedQuantLightningIndexerManage",
    "aclnnHisparseFusedScatterCopyQuantSparseFlashAttention",
):
    for suffix in ("GetWorkspaceSize", ""):
        print(op + suffix, getattr(api, op + suffix))
```

For model settings and trace verification, see the
[HiSparse guide](../../docs/source/user_guide/feature_guide/hisparse.md#fused-c8-decode-on-a3-and-a5).
