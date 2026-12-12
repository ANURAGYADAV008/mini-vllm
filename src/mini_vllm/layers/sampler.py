import torch


def sample(logits, params):
    # logits: B * V
    # params: [sampling_1, sampling_2, sampling_3]
    greedy = logits.argmax(dim=-1)

    if all(p.temperature == 0 for p in params):
        return greedy.tolist()

    dev = logits.device

    temp = torch.tensor([p.temperature or 1.0 for p in params], device=dev)
    logits = logits / temp[:, None]  # B*V / B*1

    V = logits.shape[-1]

    top_k = torch.tensor([p.top_k if p.top_k > 0 else V for p in params], device=dev)
    top_p = torch.tensor([p.top_p for p in params], device=dev)

    sorted_logits, idx = logits.sort(-1, descending=True)

    ranks = torch.arange(V, device=dev)[None, :]

    probs = sorted_logits.softmax(dim=-1)

    drop = (ranks >= top_k[:, None]) | (probs.cumsum(-1) - probs > top_p[:, None])
    sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))

    probs = torch.empty_like(logits).scatter_(-1, idx, sorted_logits).softmax(dim=-1)

    # Gumbel-max: argmax(log p + Gumbel(0,1)) ~ categorical(p).
    # G = -log Exp(1), so argmax(p / Exp(1)) is the same thing.
    gumble = -torch.empty_like(probs).exponential_().log()
    sampled = (probs.log() + gumble).argmax(-1)

    is_greedy = torch.tensor([p.temperature == 0 for p in params], device=dev)

    return torch.where(is_greedy, greedy, sampled).tolist()
