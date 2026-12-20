# Patches

None. This package runs on unpatched tt-metal `18b718f8cc9c9f15ecec754e28489d1dc915dd81` (v0.81.0-rc1). The fused
InstanceNorm kernel (`code/tt_nnunet_resenc/_vendor/tt_med_common/kernels/`) is compiled at run time through `ttnn.generic_op`; it is
part of the package, not a patch to tt-metal.
