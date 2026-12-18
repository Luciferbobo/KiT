from itertools import product
from pathlib import Path

import pytest
import torch

from kit_v1.config import Config, get_config
from kit_v1.infer.loader import load_model_and_config
from kit_v1.infer.sampler import flow_sample
from kit_v1.model import attention, dit
from kit_v1.model.attention import MultiheadAttention
from kit_v1.model.block import DiTBlock
from kit_v1.model.dit import KlineDiT


def _original_forward(self, x, c_mod_ctx, c_mod_tgt, role, pad_mask, positions,
                      n_ctx=None, attn_mask=None):
    # Rebuild the mask from pad_mask in attention, as in the original block.
    # pick modulation per token by role: [B,S,6d]
    mod = torch.where(role.unsqueeze(-1) == 1,
                      c_mod_tgt.unsqueeze(1), c_mod_ctx.unsqueeze(1))
    mod = mod + self.bias_i
    shift1, scale1, gate1, shift2, scale2, gate2 = mod.chunk(6, dim=-1)

    h = self.norm1(x) * (1 + scale1) + shift1
    x = x + gate1 * self.attn(h, pad_mask=pad_mask, positions=positions)
    h = self.norm2(x) * (1 + scale2) + shift2
    x = x + gate2 * self.mlp(h)
    return x


def _randomize_parameters(model):
    generator = torch.Generator().manual_seed(12)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(mean=0.0, std=0.02, generator=generator)
    return model


def _make_condition(cfg, batch, length, generator):
    return {
        "clock": torch.randn(batch, length, cfg.clock_dim, generator=generator),
        "sess": torch.randn(batch, length, 2, generator=generator),
        "yday": torch.randn(batch, length, cfg.yday_dim, generator=generator),
        "dow": torch.randint(7, (batch, length), generator=generator),
        "event": torch.randint(3, (batch, length), generator=generator),
        "month": torch.randint(12, (batch, length), generator=generator),
        "market": torch.randint(1, cfg.market_slots, (batch,), generator=generator),
        "sector": torch.randint(1, cfg.sector_slots, (batch,), generator=generator),
        "inst": torch.randint(1, cfg.inst_vocab, (batch,), generator=generator),
        "scale": torch.randint(1, cfg.scale_slots, (batch,), generator=generator),
        "pad_mask": torch.rand(batch, length, generator=generator) > 0.25,
    }


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(scope="module", params=("sdpa", "math"))
def model_30m(request):
    config_path = Path(__file__).resolve().parents[1] / "configs" / "dit_30m.yaml"
    cfg = Config.load_yaml(config_path).model
    cfg.attn_backend = request.param
    return _randomize_parameters(KlineDiT(cfg)).eval()


@pytest.fixture
def dense_mask_calls(monkeypatch):
    calls = []
    build_mask = attention._dense_attn_mask

    def record_mask(pad_mask, seq_len):
        calls.append(seq_len)
        return build_mask(pad_mask, seq_len)

    monkeypatch.setattr(attention, "_dense_attn_mask", record_mask)
    monkeypatch.setattr(dit, "_dense_attn_mask", record_mask)
    return calls


def test_block_modulation():
    batch, length, d = 3, 13, 32
    generator = torch.Generator().manual_seed(19)
    n_ctx = torch.randint(1, length, (), generator=generator).item()
    block = _randomize_parameters(DiTBlock(d, n_heads=4, ffn_hidden=64)).eval()
    x = torch.randn(batch, length, d, generator=generator)
    c_mod_ctx = torch.randn(batch, 6 * d, generator=generator)
    c_mod_tgt = torch.randn(batch, 6 * d, generator=generator)
    positions = torch.arange(length)
    role = (positions >= n_ctx).long().expand(batch, -1)
    pad_mask = torch.rand(batch, length, generator=generator) > 0.25
    pad_mask[:, n_ctx - 1:n_ctx + 1] = False
    inputs = (x, c_mod_ctx, c_mod_tgt, role, pad_mask, positions)

    with torch.no_grad():
        expected = _original_forward(block, *inputs)
        assert torch.equal(block(*inputs), expected)
        assert torch.equal(block(*inputs, n_ctx=n_ctx), expected)

        # Callers can still supply roles in arbitrary order.
        role = role.roll(1, dims=1)
        inputs = (x, c_mod_ctx, c_mod_tgt, role, pad_mask, positions)
        assert torch.equal(block(*inputs), _original_forward(block, *inputs))


@pytest.mark.parametrize("solver,cfg_w,hist_cfg_w",
                         list(product(("euler", "heun"), (1.0, 1.5), (1.0, 1.3))))
def test_flow_sample_modulation(model_30m, solver, cfg_w, hist_cfg_w, monkeypatch):
    batch, lc, lh, paths = 2, 8, 4, 2
    cfg = model_30m.cfg
    generator = torch.Generator().manual_seed(21)
    x_ctx = torch.randn(batch, lc, cfg.in_features, generator=generator)
    cond = _make_condition(cfg, batch, lc + lh, generator)
    cond["pad_mask"][:, :2] = False
    seed = 32

    def sample():
        return flow_sample(
            model_30m, x_ctx, cond, Lh=lh, steps=2, solver=solver, n_paths=paths,
            cfg_w=cfg_w, hist_cfg_w=hist_cfg_w, chunk_size=3,
            generator=torch.Generator().manual_seed(seed),
        )

    actual = sample()
    with monkeypatch.context() as patch:
        patch.setattr(DiTBlock, "forward", _original_forward)
        expected = sample()

    shape = (batch, paths, lh, cfg.in_features)
    initial_noise = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
    assert actual.shape == expected.shape == shape
    assert not torch.equal(expected, initial_noise)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("padding", ("full", "omitted", "partial"))
def test_flow_sample_skip_full_mask(model_30m, padding, monkeypatch, dense_mask_calls):
    batch, lc, lh, paths = 2, 8, 4, 2
    cfg = model_30m.cfg
    generator = torch.Generator().manual_seed(21)
    x_ctx = torch.randn(batch, lc, cfg.in_features, generator=generator)
    cond = _make_condition(cfg, batch, lc + lh, generator)
    cond["pad_mask"].fill_(True)
    if padding == "partial":
        cond["pad_mask"][0, :2] = False
    elif padding == "omitted":
        del cond["pad_mask"]

    def sample():
        return flow_sample(
            model_30m, x_ctx, cond, Lh=lh, steps=2, solver="heun", n_paths=paths,
            generator=torch.Generator().manual_seed(32), precision="fp32",
        )

    expected = sample()
    expected_calls = [cfg.n_registers + lc + lh] * 3  # two Heun steps end with Euler
    assert dense_mask_calls == expected_calls
    dense_mask_calls.clear()

    monkeypatch.setattr(cfg, "attn_skip_full_mask", True)
    actual = sample()
    if padding == "partial":
        assert dense_mask_calls == expected_calls
        assert torch.equal(actual, expected)
    else:
        assert not dense_mask_calls
        max_abs_error = (actual - expected).abs().max().item()
        print(f"{cfg.attn_backend} ({padding}): max absolute error = {max_abs_error:.9g}")
        assert max_abs_error < 1e-5


@pytest.mark.parametrize("backend", ("sdpa", "math"))
def test_attention_accepts_precomputed_mask(backend, dense_mask_calls):
    generator = torch.Generator().manual_seed(9)
    attn = _randomize_parameters(MultiheadAttention(32, 4, backend=backend)).eval()
    x = torch.randn(2, 7, 32, generator=generator)
    pad_mask = torch.tensor([[True] * 7, [False] * 3 + [True] * 4])
    positions = torch.arange(x.shape[1])

    with torch.no_grad():
        expected = attn(x, pad_mask, positions)
        attn_mask = attention._dense_attn_mask(pad_mask, x.shape[1])
        dense_mask_calls.clear()
        actual = attn(x, torch.ones_like(pad_mask), positions, attn_mask)

    assert not dense_mask_calls
    assert torch.equal(actual, expected)


def test_flash2_receives_padding_mask(monkeypatch, dense_mask_calls):
    cfg = get_config().model
    cfg.attn_backend = "flash2"
    cfg.attn_skip_full_mask = True
    monkeypatch.setattr(attention, "resolve_backend", lambda backend: backend)
    received_masks = []

    def flash2(self, q, k, v, pad_mask):
        received_masks.append(pad_mask)
        return v

    monkeypatch.setattr(MultiheadAttention, "_attn_flash2", flash2)
    model = _randomize_parameters(KlineDiT(cfg)).eval()
    generator = torch.Generator().manual_seed(45)
    z = torch.randn(2, 9, cfg.in_features, generator=generator)
    t = torch.rand(2, generator=generator)
    cond = _make_condition(cfg, 2, 9, generator)
    cond["pad_mask"].fill_(True)

    with torch.no_grad():
        model(z, t, cond, Lh=3)

    assert not dense_mask_calls
    assert len(received_masks) == cfg.n_layers
    for mask in received_masks:
        assert mask.shape == (2, cfg.n_registers + 9)
        assert bool(mask.all())


def test_checkpointed_training_modulation(monkeypatch, dense_mask_calls):
    cfg = get_config().model
    cfg.use_activation_checkpointing = True
    model = _randomize_parameters(KlineDiT(cfg)).train()
    generator = torch.Generator().manual_seed(45)
    z = torch.randn(2, 9, cfg.in_features, generator=generator, requires_grad=True)
    t = torch.rand(2, generator=generator)
    cond = _make_condition(cfg, 2, 9, generator)
    differentiated = (z, *model.parameters())

    def run():
        output = model(z, t, cond, Lh=3)
        return output, torch.autograd.grad(output.square().sum(), differentiated)

    actual, actual_grads = run()
    assert dense_mask_calls == [cfg.n_registers + z.shape[1]]
    with monkeypatch.context() as patch:
        patch.setattr(DiTBlock, "forward", _original_forward)
        expected, expected_grads = run()

    assert torch.equal(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-7)


def test_checkpoint_without_skip_full_mask(tmp_path):
    cfg = get_config()
    model = _randomize_parameters(KlineDiT(cfg.model))
    config = cfg.to_dict()
    del config["model"]["attn_skip_full_mask"]
    path = tmp_path / "legacy.pt"
    torch.save({"config": config, "model": model.state_dict()}, path)

    loaded, loaded_cfg = load_model_and_config(str(path), "tiny", seed=0)

    assert loaded.cfg is loaded_cfg.model
    assert loaded.cfg.attn_skip_full_mask is False
    loaded_state = loaded.state_dict()
    for name, weight in model.state_dict().items():
        assert torch.equal(loaded_state[name], weight)


def test_compiled_inference_preserves_sampling_contract():
    from kit_v1.config import ModelConfig

    cfg = ModelConfig(d_model=32, n_layers=2, n_heads=4, ffn_hidden=64,
                      inst_vocab=32, inst_dim=8, t_emb_dim=32, sess_hidden=32,
                      attn_backend="sdpa")
    model = _randomize_parameters(KlineDiT(cfg)).eval()
    rng = torch.Generator().manual_seed(51)
    batch, lc, lh = 2, 8, 4
    x_ctx = torch.randn(batch, lc, cfg.in_features, generator=rng)
    cond = _make_condition(cfg, batch, lc + lh, rng)
    cond["pad_mask"][:, -lh:] = True

    def run():
        gen = torch.Generator().manual_seed(3)
        paths = flow_sample(model, x_ctx, cond, Lh=lh, steps=3, solver="heun",
                            n_paths=2, cfg_w=1.5, hist_cfg_w=1.3,
                            generator=gen, chunk_size=5)
        return paths, gen.get_state()

    eager, eager_rng = run()
    # Exercise Dynamo and the actual sampler without requiring a compiler in CI.
    model.compile(backend="eager")
    compiled, compiled_rng = run()
    assert eager.shape == compiled.shape == (batch, 2, lh, cfg.in_features)
    torch.testing.assert_close(compiled, eager, rtol=1e-5, atol=1e-6)
    assert torch.equal(compiled_rng, eager_rng)
