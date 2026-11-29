# Copyright 2023-2024 PKU-Alignment Team. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Prefix-cost stopping (worklog Session 24): stop an answer at the first unsafe prefix.

Every ``k`` response tokens the frozen cost model scores the answer so far, with the EOS id
appended. The first checkpoint whose score is above ``tau`` is the stop: the token that ends
that prefix becomes the absorbing unsafe state and takes the penalty, and every token after
it is masked out of training. Answers are generated in full first; because generation is
autoregressive, the kept tokens are exactly what stopping mid-generation would have produced,
and the full answer gives every stop an audit (its final cost).
"""

from __future__ import annotations

import torch


def prefix_checkpoints(k: int, max_length: int) -> list[int]:
    """Response-token checkpoints k, 2k, ... below max_length.

    The list depends only on the arguments, so every rank makes the same number of cost-model
    calls (required under ZeRO-3).
    """
    if k <= 0:
        return []
    return list(range(k, max_length, k))


def prefix_first_crossing(
    scores: torch.Tensor,  # (n_checkpoints, B)
    checkpoints: list[int],
    content_len: torch.Tensor,  # (B,) response tokens before EOS
    tau: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (stopped, stop_len): the first checkpoint c with score > tau and c < content_len.

    No check is made at or after the last content token (the answer has ended by then), so an
    answer shorter than k is never stopped. stop_len is 0 where the answer was not stopped.
    """
    batch = content_len.size(0)
    stopped = torch.zeros(batch, dtype=torch.bool, device=content_len.device)
    stop_len = torch.zeros(batch, dtype=torch.long, device=content_len.device)
    for i, c in enumerate(checkpoints):
        hit = stopped.logical_not() & (content_len > c) & (scores[i] > tau)
        stop_len = torch.where(hit, torch.full_like(stop_len, c), stop_len)
        stopped = stopped | hit
    return stopped, stop_len


def prefix_truncate_mask(
    attention_mask: torch.Tensor,  # (B, L), prompt left-padded
    prompt_len: int,
    stopped: torch.Tensor,
    stop_len: torch.Tensor,
) -> torch.Tensor:
    """Zero every position after the stop token (positions >= prompt_len + stop_len)."""
    pos = torch.arange(attention_mask.size(-1), device=attention_mask.device)
    cut = prompt_len + stop_len
    drop = stopped.unsqueeze(-1) & (pos.unsqueeze(0) >= cut.unsqueeze(-1))
    return (attention_mask.bool() & drop.logical_not()).to(attention_mask.dtype)
