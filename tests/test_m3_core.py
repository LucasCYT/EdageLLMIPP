"""M3 acceptance tests: Key Envelope, lossless masking, dual-mode anti-rollback FSM, and runtime."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core_framework import (
    AuthenticationFailedError,
    AuthState,
    CardAbsentError,
    DepthBucket,
    DualModeTokenFSM,
    HardwareTraceSummary,
    HeadOnlySelector,
    InsufficientBalanceError,
    MaskingKeyEnvelope,
    MeteringMode,
    NumPyProtectedRuntime,
    RollbackDetectedError,
    SensitivityCrossLayerSelector,
    SimulatedEV3CardState,
    TraceDrivenEV3Simulator,
    load_envelope,
    save_envelope,
    seal_numpy_state_dict,
    unwrap_mask_key,
    wrap_mask_key,
)
from masking_baselines import (
    BitwiseXorMasking,
    PermSignMasking,
    get_masking_algorithm,
    list_masking_algorithms,
)


def _make_mock_network(seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    layers: dict[str, np.ndarray] = {}
    # 30 blocks (~3.2% per conv weight) to mirror realistic ResNet/ViT granularity
    for i in range(1, 31):
        layers[f"block{i}.conv.weight"] = rng.normal(0.0, 0.25, size=(16, 16, 3, 3)).astype(
            np.float16
        )
        layers[f"block{i}.conv.bias"] = rng.normal(0.0, 0.05, size=(16,)).astype(np.float16)
    layers["head.fc.weight"] = rng.normal(0.0, 0.2, size=(9, 128)).astype(np.float16)
    layers["head.fc.bias"] = rng.normal(0.0, 0.05, size=(9,)).astype(np.float16)
    return layers


def test_key_envelope_wrap_unwrap_and_tamper_resistance(tmp_path: Path) -> None:
    mask_key = b"K" * 32
    card_secret = b"S" * 32

    env = wrap_mask_key(
        mask_key,
        card_secret,
        model_id="resnet50-pneumoniamnist",
        algorithm="xor",
        protect_ratio=3.0,
        layer_selection="sensitivity_cross_layer",
    )
    env_path = tmp_path / "envelope.json"
    save_envelope(env, env_path)
    reloaded = load_envelope(env_path)

    unwrapped = unwrap_mask_key(reloaded, card_secret)
    assert bytes(unwrapped) == mask_key

    # Wrong card secret must Fail-Closed
    with pytest.raises(AuthenticationFailedError) as exc_info:
        unwrap_mask_key(reloaded, b"X" * 32)
    assert exc_info.value.auth_state == AuthState.WRONG_KEY

    # Tampering AAD-bound metadata must Fail-Closed
    tampered = MaskingKeyEnvelope(
        model_id="different-model",
        algorithm=reloaded.algorithm,
        protect_ratio=reloaded.protect_ratio,
        layer_selection=reloaded.layer_selection,
        wrapped_mask_key=reloaded.wrapped_mask_key,
        key_salt=reloaded.key_salt,
        envelope_version=reloaded.envelope_version,
    )
    with pytest.raises(AuthenticationFailedError):
        unwrap_mask_key(tampered, card_secret)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int8])
def test_bitwise_xor_bit_exact_and_finite_safe(dtype: type) -> None:
    rng = np.random.default_rng(123)
    if dtype is np.int8:
        weights = rng.integers(-128, 127, size=(32, 64), dtype=np.int8)
    else:
        weights = rng.normal(0.0, 0.5, size=(32, 64)).astype(dtype)

    key = b"\x11" * 32
    masker = BitwiseXorMasking(preserve_finite_exponent=True)
    assert masker.is_bit_exact is True

    masked = masker.mask_tensor(weights, key, "layer1.weight")
    assert masked.dtype == weights.dtype
    assert masked.shape == weights.shape
    assert masked.tobytes() != weights.tobytes()
    if dtype is not np.int8:
        assert np.all(np.isfinite(masked)), "Finite-safe XOR must not emit NaN/Inf."

    # Different param_id must yield different ciphertext
    masked_other = masker.mask_tensor(weights, key, "layer2.weight")
    assert masked_other.tobytes() != masked.tobytes()

    restored = masker.unmask_tensor(masked, key, "layer1.weight")
    assert restored.tobytes() == weights.tobytes()


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int8])
@pytest.mark.parametrize("shape", [(64,), (16, 32), (8, 4, 3, 3)])
def test_perm_sign_bit_exact_across_dtypes_and_shapes(
    dtype: type, shape: tuple[int, ...]
) -> None:
    rng = np.random.default_rng(456)
    if dtype is np.int8:
        weights = rng.integers(-128, 127, size=shape, dtype=np.int8)
    else:
        weights = rng.normal(0.0, 0.5, size=shape).astype(dtype)

    key = b"\x22" * 32
    masker = PermSignMasking()
    assert masker.is_bit_exact is True

    masked = masker.mask_tensor(weights, key, "conv.weight")
    assert masked.tobytes() != weights.tobytes()
    if dtype is not np.int8:
        assert np.all(np.isfinite(masked))

    restored = masker.unmask_tensor(masked, key, "conv.weight")
    assert restored.tobytes() == weights.tobytes()


def test_masking_registry_lists_public_baselines() -> None:
    assert set(list_masking_algorithms()) >= {"xor", "perm_sign"}
    assert isinstance(get_masking_algorithm("xor"), BitwiseXorMasking)
    assert isinstance(get_masking_algorithm("perm_sign"), PermSignMasking)
    with pytest.raises(KeyError):
        get_masking_algorithm("nonexistent_algo")


def test_strict_mode_valid_auth_tmv_and_guaranteed_zeroization() -> None:
    card = SimulatedEV3CardState.create_default(initial_balance=10)
    sim = TraceDrivenEV3Simulator(card, inject_sleep=False)
    mask_key = b"M" * 32
    env = wrap_mask_key(
        mask_key,
        card.unlock_secret,
        model_id="vit-base",
        algorithm="xor",
        protect_ratio=3.0,
        layer_selection="sensitivity_cross_layer",
    )
    fsm = DualModeTokenFSM(sim, env, mode=MeteringMode.STRICT, batch_size=1)

    nonce1 = b"nonce_0000000001"
    leaked_ref: bytearray | None = None
    with fsm.authorize_inference(nonce=nonce1) as (ephemeral_key, token):
        leaked_ref = ephemeral_key
        assert bytes(ephemeral_key) == mask_key
        assert token.batch_tmc == 1
        assert token.remaining_in_batch == 0
        assert sim.verify_tmv(
            tmc=1,
            batch_size=1,
            remaining_balance=9,
            nonce=nonce1,
            tmv=bytes.fromhex(token.batch_tmv_hex),
        )

    assert leaked_ref is not None
    assert leaked_ref == bytearray(len(mask_key)), "Ephemeral key must be zeroized on exit."

    # Verify zeroization also runs when inference raises an exception mid-forward
    nonce2 = b"nonce_0000000002"
    leaked_err_ref: bytearray | None = None
    with (
        pytest.raises(RuntimeError, match="simulated forward failure"),
        fsm.authorize_inference(nonce=nonce2) as (ephemeral_key, _),
    ):
        leaked_err_ref = ephemeral_key
        raise RuntimeError("simulated forward failure")

    assert leaked_err_ref is not None
    assert leaked_err_ref == bytearray(len(mask_key))
    assert card.value_balance == 8
    assert card.tmc_counter == 2


def test_batch_mode_hash_chain_and_automatic_reauth() -> None:
    card = SimulatedEV3CardState.create_default(initial_balance=20)
    sim = TraceDrivenEV3Simulator(card, inject_sleep=False)
    mask_key = b"B" * 32
    env = wrap_mask_key(
        mask_key,
        card.unlock_secret,
        model_id="qwen2.5-7b-lora",
        algorithm="perm_sign",
        protect_ratio=1.0,
        layer_selection="sensitivity_cross_layer",
    )
    fsm = DualModeTokenFSM(sim, env, mode=MeteringMode.BATCH, batch_size=5)

    seen_sub_tokens: set[str] = set()
    tmcs: list[int] = []
    for step in range(12):
        nonce = f"batch_nonce_{step:04d}".encode()
        with fsm.authorize_inference(nonce=nonce) as (ephemeral_key, token):
            assert bytes(ephemeral_key) == mask_key
            assert token.sub_token_hex not in seen_sub_tokens
            seen_sub_tokens.add(token.sub_token_hex)
            tmcs.append(token.batch_tmc)

    # 12 steps with batch_size=5 triggers 3 hardware debits (5 + 5 + 5 = 15 credits)
    assert card.tmc_counter == 3
    assert card.value_balance == 5
    assert tmcs == [1] * 5 + [2] * 5 + [3] * 2
    assert fsm.batch_remaining == 3

    # Manual zeroize purges cached batch allowance
    fsm.zeroize_all()
    assert fsm.batch_remaining == 0


def test_fail_closed_edge_cases() -> None:
    card = SimulatedEV3CardState.create_default(initial_balance=1)
    env = wrap_mask_key(
        b"Z" * 32,
        card.unlock_secret,
        model_id="m1",
        algorithm="xor",
        protect_ratio=1.0,
        layer_selection="head_only",
    )

    # 1. Wrong EV2 key
    bad_sim = TraceDrivenEV3Simulator(card, host_auth_key=b"\x00" * 16)
    bad_fsm = DualModeTokenFSM(bad_sim, env, mode=MeteringMode.STRICT, batch_size=1)
    with pytest.raises(AuthenticationFailedError) as exc_wrong:
        bad_fsm.acquire_inference_key(b"err_nonce_000001")
    assert exc_wrong.value.auth_state == AuthState.WRONG_KEY

    # 2. Card removed (NO_CARD)
    good_sim = TraceDrivenEV3Simulator(card)
    good_fsm = DualModeTokenFSM(good_sim, env, mode=MeteringMode.STRICT, batch_size=1)
    card.card_present = False
    with pytest.raises(CardAbsentError) as exc_absent:
        good_fsm.acquire_inference_key(b"err_nonce_000002")
    assert exc_absent.value.auth_state == AuthState.NO_CARD

    # 3. Exhaust balance -> ZERO_TOKEN
    card.card_present = True
    key_buf, _ = good_fsm.acquire_inference_key(b"ok_nonce_0000001")
    good_fsm.release_inference_key(key_buf)
    assert card.value_balance == 0

    with pytest.raises(InsufficientBalanceError) as exc_zero:
        good_fsm.acquire_inference_key(b"err_nonce_000003")
    assert exc_zero.value.auth_state == AuthState.ZERO_TOKEN

    # 4. Debit without prior authenticate_ev2 must Fail-Closed
    card.value_balance = 5
    good_sim.reset_auth_state()
    with pytest.raises(AuthenticationFailedError):
        good_sim.debit_and_fetch_secret(1, b"unauth_nonce_001")


def test_replay_attack_and_vm_snapshot_rollback_blocked() -> None:
    card = SimulatedEV3CardState.create_default(initial_balance=50)
    sim = TraceDrivenEV3Simulator(card)
    env = wrap_mask_key(
        b"R" * 32,
        card.unlock_secret,
        model_id="clinical-model",
        algorithm="xor",
        protect_ratio=3.0,
        layer_selection="sensitivity_cross_layer",
    )

    # --- Replay attack (duplicate nonce) ---
    strict_fsm = DualModeTokenFSM(sim, env, mode=MeteringMode.STRICT, batch_size=1)
    with strict_fsm.authorize_inference(nonce=b"replay_nonce_001"):
        pass
    with pytest.raises(RollbackDetectedError) as exc_replay:
        strict_fsm.acquire_inference_key(b"replay_nonce_001")
    assert exc_replay.value.auth_state == AuthState.ROLLBACK_ATTEMPT

    # --- VM Snapshot Rollback in Strict Mode ---
    snapshot_at_tmc1 = strict_fsm.export_host_snapshot()
    with strict_fsm.authorize_inference(nonce=b"strict_step_0002"):
        pass
    with strict_fsm.authorize_inference(nonce=b"strict_step_0003"):
        pass
    assert card.tmc_counter == 3

    # Adversary restores host VM to snapshot_at_tmc1 while external card stays at TMC=3
    strict_fsm.restore_host_snapshot(snapshot_at_tmc1)
    with pytest.raises(RollbackDetectedError) as exc_rb:
        strict_fsm.acquire_inference_key(b"post_rollback_01")
    assert exc_rb.value.auth_state == AuthState.ROLLBACK_ATTEMPT

    # --- VM Snapshot Rollback in Batch Mode ---
    card2 = SimulatedEV3CardState.create_default(initial_balance=50)
    sim2 = TraceDrivenEV3Simulator(card2)
    env2 = wrap_mask_key(
        b"Q" * 32,
        card2.unlock_secret,
        model_id="llm-model",
        algorithm="xor",
        protect_ratio=1.0,
        layer_selection="sensitivity_cross_layer",
    )
    batch_fsm = DualModeTokenFSM(
        sim2,
        env2,
        mode=MeteringMode.BATCH,
        batch_size=3,
        verify_card_continuity_on_batch_step=True,
    )

    with batch_fsm.authorize_inference(nonce=b"b_step_000000001"):
        pass
    snap_mid_batch1 = batch_fsm.export_host_snapshot()

    # Finish Batch 1 and trigger Batch 2 debit (card TMC advances from 1 -> 2)
    for i in range(2, 5):
        with batch_fsm.authorize_inference(nonce=f"b_step_{i:09d}".encode()):
            pass
    assert card2.tmc_counter == 2

    # Roll back host VM to mid-Batch-1 snapshot -> immediately blocked
    batch_fsm.restore_host_snapshot(snap_mid_batch1)
    with pytest.raises(RollbackDetectedError):
        batch_fsm.acquire_inference_key(b"b_rollback_00001")


def test_sensitivity_cross_layer_vs_head_only_selector() -> None:
    net = _make_mock_network()
    total_params = sum(int(v.size) for v in net.values())

    head_selector = HeadOnlySelector()
    head_specs = head_selector.select_parameters(net.items(), protect_ratio=5.0)
    assert any("head" in s.param_name for s in head_specs)
    assert all(s.depth_bucket == DepthBucket.DEEP for s in head_specs)

    # Provide explicit Fisher/gradient sensitivity scores highlighting specific layers per bucket
    scores = {name: 0.1 for name in net}
    scores["block2.conv.weight"] = 9.5  # SHALLOW
    scores["block15.conv.weight"] = 8.7  # MIDDLE
    scores["head.fc.weight"] = 9.9  # DEEP

    cross_selector = SensitivityCrossLayerSelector()
    cross_specs = cross_selector.select_parameters(
        net.items(),
        protect_ratio=10.0,
        sensitivity_scores=scores,
    )
    buckets = {s.depth_bucket for s in cross_specs}
    selected_names = {s.param_name for s in cross_specs}
    protected_pct = sum(s.num_elements for s in cross_specs) / total_params * 100.0

    assert buckets == {DepthBucket.SHALLOW, DepthBucket.MIDDLE, DepthBucket.DEEP}
    assert {"block2.conv.weight", "block15.conv.weight", "head.fc.weight"} <= selected_names
    assert 6.0 <= protected_pct <= 13.0


@pytest.mark.parametrize("algo_name", ["xor", "perm_sign"])
def test_end_to_end_numpy_runtime_bit_exact_and_bypass_collapse(algo_name: str) -> None:
    rng = np.random.default_rng(2026)
    # 3-layer FP16 MLP representing a clinical binary classifier
    orig_state = {
        "layer1.weight": rng.normal(0.0, 0.3, size=(32, 16)).astype(np.float16),
        "layer2.weight": rng.normal(0.0, 0.3, size=(32, 32)).astype(np.float16),
        "head.weight": rng.normal(0.0, 0.3, size=(2, 32)).astype(np.float16),
    }

    def forward(state: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
        h1 = np.maximum(0.0, x @ state["layer1.weight"].T)
        h2 = np.maximum(0.0, h1 @ state["layer2.weight"].T)
        return h2 @ state["head.weight"].T

    x_batch = rng.normal(0.0, 1.0, size=(16, 16)).astype(np.float16)
    native_logits = forward(orig_state, x_batch)

    card = SimulatedEV3CardState.create_default(initial_balance=10)
    masker = get_masking_algorithm(algo_name)
    selector = SensitivityCrossLayerSelector()

    masked_state, artifact = seal_numpy_state_dict(
        orig_state,
        unlock_secret=card.unlock_secret,
        masker=masker,
        selector=selector,
        model_id="mlp-clinical-demo",
        protect_ratio=10.0,
    )
    assert artifact.protected_parameters > 0

    sim = TraceDrivenEV3Simulator(card)
    fsm = DualModeTokenFSM(sim, artifact.envelope, mode=MeteringMode.STRICT, batch_size=1)
    runtime = NumPyProtectedRuntime(masked_state, artifact.selected_specs, masker, fsm)

    # 1. Valid authorization -> bit-exact 0.0 difference
    with runtime.authorized_weights(nonce=b"e2e_valid_000001") as (unmasked_state, token):
        auth_logits = forward(unmasked_state, x_batch)
        assert token.batch_tmc == 1
    assert np.array_equal(auth_logits, native_logits), "Authorized inference must be bit-exact."

    # 2. After exiting context, weights are immediately re-locked on disk/RAM
    locked_logits = forward(dict(runtime.raw_masked_state_for_bypass_eval()), x_batch)
    assert np.all(np.isfinite(locked_logits))
    assert not np.allclose(locked_logits, native_logits, atol=1e-2)

    # 3. Card absent -> Fail-Closed blocks inference completely
    card.card_present = False
    with pytest.raises(CardAbsentError), runtime.authorized_weights(nonce=b"e2e_absent_00001"):
        pass


def test_trace_simulator_latency_distribution_within_5pct() -> None:
    summary = HardwareTraceSummary(
        op_type="full_cycle",
        sample_count=1000,
        mean=18.2,
        std=1.5,
        p50=18.0,
        p95=20.6,
        p99=21.9,
    )
    card = SimulatedEV3CardState.create_default(initial_balance=5000)
    sim = TraceDrivenEV3Simulator(card, trace_summary=summary, inject_sleep=False, rng_seed=99)

    latencies: list[float] = []
    for i in range(2000):
        sim.reset_auth_state()
        sim.authenticate_ev2()
        rec = sim.debit_and_fetch_secret(1, f"lat_{i:06d}".encode())
        latencies.append(rec.latency_ms)
        rec.zeroize()

    emp_mean = float(np.mean(latencies))
    emp_std = float(np.std(latencies))
    assert abs(emp_mean - summary.mean) / summary.mean < 0.05
    assert abs(emp_std - summary.std) / summary.std < 0.05
