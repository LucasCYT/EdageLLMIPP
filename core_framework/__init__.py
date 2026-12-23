"""Core framework contracts, protocols, selectors, and runtime wrappers."""

from core_framework.benchmark_schema import (
    BENCHMARK_CSV_COLUMNS,
    TRACE_CSV_COLUMNS,
    BaselineMode,
    BenchmarkRecord,
    HardwareTraceRecord,
    HardwareTraceSummary,
    TraceOpType,
    append_benchmark_records,
    append_trace_records,
)
from core_framework.config_loader import (
    GpuExecutionPlan,
    load_experiment_config,
    resolve_gpu_profile,
)
from core_framework.hardware_anchor import (
    AuditState,
    AuthenticationFailedError,
    AuthState,
    CardAbsentError,
    DebitReceipt,
    HardwareAnchor,
    HardwareAnchorError,
    InsufficientBalanceError,
    RollbackDetectedError,
    secure_zeroize,
)
from core_framework.key_envelope import (
    load_envelope,
    save_envelope,
    unwrap_mask_key,
    wrap_mask_key,
)
from core_framework.layer_selector import (
    HeadOnlySelector,
    SensitivityCrossLayerSelector,
)
from core_framework.masking_contract import (
    DepthBucket,
    LayerSelectionMode,
    LayerSelector,
    MaskingAlgorithm,
    MaskingKeyEnvelope,
    PluggableMasking,
    SelectedParameterSpec,
)
from core_framework.model_protector import (
    NumPyProtectedRuntime,
    PyTorchProtectedModel,
    SealedArtifact,
    seal_numpy_state_dict,
    seal_pytorch_model,
)
from core_framework.token_fsm import DualModeTokenFSM, HostFSMStateSnapshot
from core_framework.token_state_machine import (
    AuditSubToken,
    MeteringMode,
    TokenStateMachine,
)
from core_framework.trace_simulator import (
    SimulatedEV3CardState,
    TraceDrivenEV3Simulator,
)

__all__ = [
    "BENCHMARK_CSV_COLUMNS",
    "TRACE_CSV_COLUMNS",
    "AuditState",
    "AuditSubToken",
    "AuthState",
    "AuthenticationFailedError",
    "BaselineMode",
    "BenchmarkRecord",
    "CardAbsentError",
    "DebitReceipt",
    "DepthBucket",
    "DualModeTokenFSM",
    "GpuExecutionPlan",
    "HardwareAnchor",
    "HardwareAnchorError",
    "HardwareTraceRecord",
    "HardwareTraceSummary",
    "HeadOnlySelector",
    "HostFSMStateSnapshot",
    "InsufficientBalanceError",
    "LayerSelectionMode",
    "LayerSelector",
    "MaskingAlgorithm",
    "MaskingKeyEnvelope",
    "MeteringMode",
    "NumPyProtectedRuntime",
    "PluggableMasking",
    "PyTorchProtectedModel",
    "RollbackDetectedError",
    "SealedArtifact",
    "SelectedParameterSpec",
    "SensitivityCrossLayerSelector",
    "SimulatedEV3CardState",
    "TokenStateMachine",
    "TraceDrivenEV3Simulator",
    "TraceOpType",
    "append_benchmark_records",
    "append_trace_records",
    "load_envelope",
    "load_experiment_config",
    "resolve_gpu_profile",
    "save_envelope",
    "seal_numpy_state_dict",
    "seal_pytorch_model",
    "secure_zeroize",
    "unwrap_mask_key",
    "wrap_mask_key",
]
