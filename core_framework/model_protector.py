"""End-to-end offline sealing and Fail-Closed in-memory inference interceptor.

Supports both:
- Plain state-dict NumPy weights (lightweight local unit tests without torch).
- Live PyTorch `nn.Module` models via in-place parameter unmasking during forward pass
  with guaranteed re-masking and key zeroization in `finally` (minimal VRAM overhead).
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np

from core_framework.hardware_anchor import secure_zeroize
from core_framework.key_envelope import wrap_mask_key
from core_framework.masking_contract import (
    LayerSelector,
    MaskingKeyEnvelope,
    PluggableMasking,
    SelectedParameterSpec,
)
from core_framework.token_fsm import DualModeTokenFSM
from core_framework.token_state_machine import AuditSubToken


@dataclass(frozen=True)
class SealedArtifact:
    """Result of offline weight sealing: masked state, envelope, and selected layer specs."""

    envelope: MaskingKeyEnvelope
    selected_specs: tuple[SelectedParameterSpec, ...]
    total_parameters: int
    protected_parameters: int

    @property
    def actual_protect_ratio_pct(self) -> float:
        if self.total_parameters == 0:
            return 0.0
        return (self.protected_parameters / float(self.total_parameters)) * 100.0


def seal_numpy_state_dict(
    state_dict: Mapping[str, np.ndarray],
    *,
    unlock_secret: bytes | bytearray,
    masker: PluggableMasking,
    selector: LayerSelector,
    model_id: str,
    protect_ratio: float,
    sensitivity_scores: Mapping[str, float] | None = None,
) -> tuple[dict[str, np.ndarray], SealedArtifact]:
    """Offline seal a NumPy state dict: select 1%-5% weights, mask them, wrap K_mask, zeroize."""
    selected_specs = selector.select_parameters(
        state_dict.items(),
        protect_ratio,
        sensitivity_scores=sensitivity_scores,
    )
    selected_names = {s.param_name for s in selected_specs}
    total_params = sum(int(arr.size) for arr in state_dict.values())
    protected_params = sum(s.num_elements for s in selected_specs)

    mask_key = bytearray(os.urandom(32))
    try:
        masked_state: dict[str, np.ndarray] = {}
        for name, arr in state_dict.items():
            if name in selected_names:
                masked_state[name] = masker.mask_tensor(arr, bytes(mask_key), name)
            else:
                masked_state[name] = arr.copy()

        envelope = wrap_mask_key(
            mask_key,
            unlock_secret,
            model_id=model_id,
            algorithm=masker.algorithm_name,
            protect_ratio=protect_ratio,
            layer_selection=selector.selection_mode.value,
        )
    finally:
        secure_zeroize(mask_key)

    artifact = SealedArtifact(
        envelope=envelope,
        selected_specs=tuple(selected_specs),
        total_parameters=total_params,
        protected_parameters=protected_params,
    )
    return masked_state, artifact


class NumPyProtectedRuntime:
    """Fail-Closed runtime wrapper for sealed NumPy weight dictionaries."""

    def __init__(
        self,
        masked_state: dict[str, np.ndarray],
        selected_specs: tuple[SelectedParameterSpec, ...],
        masker: PluggableMasking,
        fsm: DualModeTokenFSM,
    ) -> None:
        self._masked_state = masked_state
        self._protected_names = tuple(s.param_name for s in selected_specs)
        self._masker = masker
        self._fsm = fsm

    @contextmanager
    def authorized_weights(
        self,
        nonce: bytes | None = None,
    ) -> Iterator[tuple[dict[str, np.ndarray], AuditSubToken]]:
        """Fail-Closed unmasking context: re-masks and zeroizes even if inference raises."""
        with self._fsm.authorize_inference(nonce=nonce) as (mask_key, audit_token):
            key_snapshot = bytes(mask_key)
            unmasked_names: list[str] = []
            try:
                for name in self._protected_names:
                    self._masked_state[name] = self._masker.unmask_tensor(
                        self._masked_state[name], key_snapshot, name
                    )
                    unmasked_names.append(name)
                yield self._masked_state, audit_token
            finally:
                for name in unmasked_names:
                    self._masked_state[name] = self._masker.mask_tensor(
                        self._masked_state[name], key_snapshot, name
                    )

    def raw_masked_state_for_bypass_eval(self) -> Mapping[str, np.ndarray]:
        """Expose locked weights strictly for Experiment C unauthorized-bypass collapse evaluation."""
        return self._masked_state


def seal_pytorch_model(
    model: Any,
    *,
    unlock_secret: bytes | bytearray,
    masker: PluggableMasking,
    selector: LayerSelector,
    model_id: str,
    protect_ratio: float,
    sensitivity_scores: Mapping[str, float] | None = None,
    preselected_specs: list[SelectedParameterSpec] | None = None,
) -> SealedArtifact:
    """Offline seal a PyTorch `nn.Module` in-place (minimal VRAM overhead)."""
    import torch  # type: ignore

    named_params = list(model.named_parameters())
    selected_specs = (
        preselected_specs
        if preselected_specs is not None
        else selector.select_parameters(
            named_params,
            protect_ratio,
            sensitivity_scores=sensitivity_scores,
        )
    )
    selected_names = {s.param_name for s in selected_specs}
    total_params = sum(int(p.numel()) for _, p in named_params)
    protected_params = sum(s.num_elements for s in selected_specs)

    mask_key = bytearray(os.urandom(32))
    try:
        with torch.no_grad():
            for name, param in named_params:
                if name in selected_names:
                    masked = masker.mask_tensor(param.data, bytes(mask_key), name)
                    param.data.copy_(masked)

        envelope = wrap_mask_key(
            mask_key,
            unlock_secret,
            model_id=model_id,
            algorithm=masker.algorithm_name,
            protect_ratio=protect_ratio,
            layer_selection=selector.selection_mode.value,
        )
    finally:
        secure_zeroize(mask_key)

    return SealedArtifact(
        envelope=envelope,
        selected_specs=tuple(selected_specs),
        total_parameters=total_params,
        protected_parameters=protected_params,
    )


class PyTorchProtectedModel:
    """Fail-Closed runtime interceptor for sealed PyTorch `nn.Module` / LoRA models.

    Unmasks only the selected 1%-5% parameters in-place right before forward execution,
    then re-masks and zeroizes ephemeral keys in `finally`.
    """

    def __init__(
        self,
        model: Any,
        selected_specs: tuple[SelectedParameterSpec, ...],
        masker: PluggableMasking,
        fsm: DualModeTokenFSM,
    ) -> None:
        self._model = model
        self._masker = masker
        self._fsm = fsm
        param_map = dict(model.named_parameters())
        self._protected_params = [(s.param_name, param_map[s.param_name]) for s in selected_specs]

    @contextmanager
    def authorized_forward(self, nonce: bytes | None = None) -> Iterator[AuditSubToken]:
        """Authorize via hardware FSM, unmask 1%-5% weights in-place, and guarantee re-masking."""
        import torch  # type: ignore

        with self._fsm.authorize_inference(nonce=nonce) as (mask_key, audit_token):
            key_snapshot = bytes(mask_key)
            unmasked: list[tuple[str, Any]] = []
            try:
                with torch.no_grad():
                    for name, param in self._protected_params:
                        restored = self._masker.unmask_tensor(param.data, key_snapshot, name)
                        param.data.copy_(restored)
                        unmasked.append((name, param))
                yield audit_token
            finally:
                with torch.no_grad():
                    for name, param in unmasked:
                        relocked = self._masker.mask_tensor(param.data, key_snapshot, name)
                        param.data.copy_(relocked)

    def __call__(self, *args: Any, nonce: bytes | None = None, **kwargs: Any) -> tuple[Any, AuditSubToken]:
        with self.authorized_forward(nonce=nonce) as audit_token:
            return self._model(*args, **kwargs), audit_token

    def unauthorized_bypass_forward(self, *args: Any, **kwargs: Any) -> Any:
        """Simulate an attacker patching out auth checks to evaluate utility collapse."""
        return self._model(*args, **kwargs)
