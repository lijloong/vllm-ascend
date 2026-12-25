# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Deterministic cloud-side token ranking for LWD rank replay."""

import torch
from vllm.v1.worker.gpu.lwd.token_rank import LWD_REPLAY_INVALID


class LwdTokenRankEncoder:
    """Rank tokens by descending logit and then ascending token ID."""

    def __init__(self) -> None:
        self.vocab_ids: torch.Tensor | None = None

    def encode(
        self,
        logits: torch.Tensor,
        selected_ids: torch.Tensor,
        allowed_bitmask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return raw ranks or signed allowed-set ordinals for replay."""
        vocab_size = logits.shape[-1]
        if self.vocab_ids is None or self.vocab_ids.numel() != vocab_size or self.vocab_ids.device != logits.device:
            self.vocab_ids = torch.arange(
                vocab_size,
                device=logits.device,
                dtype=torch.int64,
            )
        selected_ids = selected_ids.long()
        valid = selected_ids != -1
        safe_ids = selected_ids.masked_fill(~valid, 0)
        selected_logits = logits.gather(1, safe_ids.unsqueeze(1))
        preceding = (logits > selected_logits) | (
            (logits == selected_logits) & (self.vocab_ids < safe_ids.unsqueeze(1))
        )
        ranks = preceding.sum(dim=1, dtype=torch.int32).masked_fill(~valid, 0)
        if allowed_bitmask is None:
            return ranks
        shifts = torch.arange(32, dtype=torch.int32, device=logits.device)
        words = allowed_bitmask.unsqueeze(-1).expand(-1, -1, 32).contiguous()
        allowed = ((words >> shifts) & 1).bool().flatten(1)
        allowed = allowed[:, :vocab_size]
        if allowed.shape != logits.shape:
            raise ValueError("allowed bitmask does not match logits")
        constrained = ~allowed.all(dim=1)
        selected_allowed = allowed.gather(1, safe_ids.unsqueeze(1)).squeeze(1)
        ordinal = (allowed & (self.vocab_ids.unsqueeze(0) < safe_ids.unsqueeze(1))).sum(dim=1, dtype=torch.int32)
        codes = torch.where(constrained & valid, -ordinal - 1, ranks)
        return codes.masked_fill(constrained & valid & ~selected_allowed, LWD_REPLAY_INVALID)
