"""CPU unit tests: python -m pytest tests -q (no GPU, no simulator, seconds)."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brainpolicy.brain.attention import latent_mask_from_ids, reference_mask, splice_prefix  # noqa: E402
from brainpolicy.brain.collate import expand_latent_block, gather_latents, latent_positions  # noqa: E402
from brainpolicy.brain.decoder import AlignmentHead  # noqa: E402

START, END, LAT, FILL = 101, 102, 100, 0


def _batch():
    rows = [[5, 6, START, LAT, END, 7], [5, START, LAT, END, 7, 8, 9]]
    width = max(map(len, rows))
    ids = torch.tensor([r + [FILL] * (width - len(r)) for r in rows])
    mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows])
    return ids, mask


def test_expand_latent_block():
    ids, mask = expand_latent_block(*_batch(), START, END, LAT, 4, FILL)
    assert ids[0].tolist() == [5, 6, START, LAT, LAT, LAT, LAT, END, 7, FILL]
    assert ids[1].tolist() == [5, START, LAT, LAT, LAT, LAT, END, 7, 8, 9]
    assert mask.sum(1).tolist() == [9, 10]
    pos = latent_positions(ids, START, LAT)
    assert pos.sum(1).tolist() == [4, 4]


def test_gather_reads_previous_position():
    ids, mask = expand_latent_block(*_batch(), START, END, LAT, 4, FILL)
    pos = splice_prefix(latent_positions(ids, START, LAT), 3)
    hidden = torch.arange(pos.numel(), dtype=torch.float32).reshape(*pos.shape, 1)
    out = gather_latents(hidden, pos, num_images=2, k=2)
    first = (pos[0] != 0).nonzero().flatten()
    assert out[0].flatten().tolist() == (hidden[0, first - 1, 0]).tolist()


def test_bidirectional_mask_matches_reference():
    from transformers import AutoConfig
    from brainpolicy.brain.attention import build_latent_attention_mask

    ids, mask = expand_latent_block(*_batch(), START, END, LAT, 4, FILL)
    is_latent = latent_mask_from_ids(ids, LAT, mask)
    config = AutoConfig.for_model("qwen2", hidden_size=16, num_attention_heads=2,
                                  num_key_value_heads=1, num_hidden_layers=1)
    config._attn_implementation = "sdpa"
    embeds = torch.zeros(ids.shape[0], ids.shape[1], 16)
    built = build_latent_attention_mask(config, embeds, mask, torch.arange(ids.shape[1]), is_latent)
    ref = reference_mask(is_latent, mask)
    valid_q = mask.bool()[:, None, :, None]
    assert torch.equal(built.bool() & valid_q, ref & valid_q)


def test_alignment_head_shapes_and_roundtrip():
    head = AlignmentHead(num_layers=4, k=4, width=32, num_target_tokens=20, target_dim=48, heads=4).eval()
    other = AlignmentHead(num_layers=4, k=4, width=32, num_target_tokens=20, target_dim=48, heads=4).eval()
    other.load_state_dict(head.state_dict(), strict=True)
    latents = [torch.randn(3, 4, 32) for _ in range(4)]
    out = head(latents)
    assert out.shape == (3, 20, 48)
    assert torch.equal(out, other(latents))


def test_adapters_start_as_identity_and_stay_out_of_state_dict():
    from brainpolicy.policy import guidance
    from brainpolicy.policy.action_expert import ActionExpert

    torch.manual_seed(0)
    policy = ActionExpert(image_shape=(3, 48, 64), lang_dim=8).eval()
    keys = set(policy.state_dict())
    x = torch.randn(2, 16, 8)
    t = torch.tensor([5, 50])
    cond = torch.randn(2, policy.global_cond_dim)
    with torch.no_grad():
        base = policy.model(x, t, global_cond=cond)
        adapters = guidance.build_guidance_adapters(policy, [8, 13, 18, 23], guidance_dim=32)
        guidance.attach(policy, adapters)
        adapters.set_guidance(torch.randn(2, 4, 4, 32))
        guided = policy.model(x, t, global_cond=cond)
    assert torch.equal(base, guided)
    assert set(policy.state_dict()) == keys
    assert len(adapters.adapters) == 12
