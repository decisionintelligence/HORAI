import json
import random
from pathlib import Path
from typing import List, Optional, Tuple, Union

import math
import torch
import torch.nn.functional as F
from einops import rearrange
from safetensors import safe_open
from torch import nn
from transformers import PreTrainedModel
from transformers.activations import ACT2FN
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.modeling_outputs import MoeModelOutputWithPast, MoeCausalLMOutputWithPast
# from utils.tools import Discretizer, Serializer
from .configuration_horai import HORAIConfig
from .ts_generation_mixin import TSGenerationMixin
from peft import LoraConfig, get_peft_model

def RoPE(query: torch.Tensor, key: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply Rotary Position Embedding (RoPE) to the query and key tensors.

    Args:
        query (torch.Tensor): Query tensor with shape (bs, head, max_len, output_dim).
        key (torch.Tensor): Key tensor with shape (bs, head, max_len, output_dim).

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Query and key tensors after applying RoPE.
    """
    # Get the shape information of the input tensors
    batch_size, num_heads, max_len, output_dim = query.shape
    # Generate sinusoidal position embeddings
    pos_emb = sinusoidal_position_embedding(batch_size, num_heads, max_len, output_dim, query.device, factor=1)

    # Extract cosine and sine position embeddings
    cos_pos = pos_emb[..., 1::2].repeat_interleave(2, dim=-1)
    sin_pos = pos_emb[..., ::2].repeat_interleave(2, dim=-1)

    # Apply RoPE to the query tensor
    query_rot = torch.stack([-query[..., 1::2], query[..., ::2]], dim=-1).reshape(query.shape)
    query = query * cos_pos + query_rot * sin_pos

    # Apply RoPE to the key tensor
    key_rot = torch.stack([-key[..., 1::2], key[..., ::2]], dim=-1).reshape(key.shape)
    key = key * cos_pos + key_rot * sin_pos

    return query, key


def RoPE_decoder(query: torch.Tensor, key: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply Rotary Position Embedding (RoPE) to the query and key tensors in the decoder.

    Args:
        query (torch.Tensor): Query tensor with shape (bs, head, q_max_len, output_dim).
        key (torch.Tensor): Key tensor with shape (bs, head, k_max_len, output_dim).

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Query and key tensors after applying RoPE.
    """
    # Get the shape information of the input tensors
    batch_size, num_heads, q_max_len, output_dim = query.shape
    _, _, k_max_len, _ = key.shape
    # Generate sinusoidal position embeddings
    pos_emb = sinusoidal_position_embedding(batch_size, num_heads, k_max_len + q_max_len, output_dim, query.device,
                                            factor=1)

    # Extract cosine and sine position embeddings
    cos_pos = pos_emb[..., 1::2].repeat_interleave(2, dim=-1)
    sin_pos = pos_emb[..., ::2].repeat_interleave(2, dim=-1)

    # Apply RoPE to the query tensor
    query_rot = torch.stack([-query[..., 1::2], query[..., ::2]], dim=-1).reshape(query.shape)
    query = query * cos_pos[:, :, -q_max_len:, :] + query_rot * sin_pos[:, :, -q_max_len:, :]

    # Apply RoPE to the key tensor
    key_rot = torch.stack([-key[..., 1::2], key[..., ::2]], dim=-1).reshape(key.shape)
    key = key * cos_pos[:, :, :k_max_len, :] + key_rot * sin_pos[:, :, :k_max_len, :]

    return query, key


def sinusoidal_position_embedding(
        batch_size: int,
        num_heads: int,
        max_len: int,
        output_dim: int,
        device: torch.device,
        factor: float = 1.0
) -> torch.Tensor:
    """
    Generate sinusoidal position embeddings.

    Args:
        batch_size (int): Batch size.
        num_heads (int): Number of attention heads.
        max_len (int): Maximum sequence length.
        output_dim (int): Output dimension.
        device (torch.device): Device type.
        factor (float, optional): Scaling factor. Defaults to 1.0.

    Returns:
        torch.Tensor: Sinusoidal position embedding tensor with shape (bs, head, max_len, output_dim).
    """
    # Generate position indices
    position = torch.arange(0, max_len * factor, 1 / factor, dtype=torch.float).unsqueeze(-1)
    # Generate frequency indices
    ids = torch.arange(0, output_dim // 2, dtype=torch.float)
    theta = torch.pow(10000, -2 * ids / output_dim)

    # Calculate position embeddings
    embeddings = position * theta
    embeddings = torch.stack([torch.sin(embeddings), torch.cos(embeddings)], dim=-1)

    # Expand dimensions to match batch size and number of attention heads
    embeddings = embeddings.repeat((batch_size, num_heads, *([1] * len(embeddings.shape))))
    embeddings = torch.reshape(embeddings, (batch_size, num_heads, -1, output_dim))
    embeddings = embeddings.to(device)

    # If the factor is greater than 1, perform interpolation
    if factor > 1.0:
        interpolation_indices = torch.linspace(0, embeddings.shape[2] - 1, max_len).long()
        embeddings = embeddings[:, :, interpolation_indices, :]

    return embeddings


def causal_attention_mask(seq_length):
    mask = torch.triu(torch.ones(seq_length, seq_length) * float('-inf'), diagonal=1)
    return mask.unsqueeze(0).unsqueeze(0)



def resize(x, target_patch_len):
    '''
    x: tensor [bs x num_patch x n_vars x patch_len]]
    '''
    bs, num_patch, patch_len = x.shape
    x = x.reshape(bs*num_patch, patch_len)
    # x = F.interpolate(x, size=target_patch_len, mode='linear')
    x = x.unsqueeze(1)  # Shape: [bs*num_patch, 1, patch_len]
    x = F.interpolate(x, size=target_patch_len, mode='linear', align_corners=False)
    x = x.squeeze(1)  # Remove channel dimension
    return x.reshape(bs, num_patch, target_patch_len)



class HORAIPatchEmbedding(nn.Module):
    def __init__(self, config: HORAIConfig):
        super().__init__()
        self.proj_layer = nn.Linear(config.token_len, config.hidden_size, bias=False)
        self.token_len = config.token_len
        self.threshold_ratio = config.threshold_ratio
        self.mask_ratio = config.mask_ratio

    def _freq_masking(self, x):
        x_fft = torch.fft.rfft(x, dim=-1)
        x_ifft_list = []
        for ratio in self.threshold_ratio:
            temp = x_fft.clone()
            truncation = int(temp.shape[-1] * ratio)
            if random.random() > self.mask_ratio:
                temp[:, :truncation] = 0
            else:
                temp[:, truncation:] = 0

            x_ifft = torch.fft.irfft(temp, dim=-1)
            x_ifft_list.append(x_ifft)
        x_ifft = torch.stack(x_ifft_list, dim=0)
        return rearrange(x_ifft, 's b l -> (s b) l')

    def _split_high_low_freq_masking(self, x, ratio):
        x_fft = torch.fft.rfft(x, dim=-1)
        x_ifft_list = []
        temp = x_fft.clone()
        temp_1 = x_fft.clone()
        truncation = int(temp.shape[-1] * ratio)

        temp[:, truncation:] = 0
        x_ifft_low = torch.fft.irfft(temp, dim=-1)
        x_ifft_list.append(x_ifft_low)

        temp_1[:, :truncation] = 0
        x_ifft_high = torch.fft.irfft(temp_1, dim=-1)
        x_ifft_list.append(x_ifft_high)
        x_ifft = torch.stack(x_ifft_list, dim=0)
        return rearrange(x_ifft, 's b l -> (s b) l')

    def _predict(self, x, inference_token_len=48):
        """
        Predict the output for inference.

        Args:
            x (torch.Tensor): Input tensor with shape (batch_size, seq_len).
            inference_token_len (int, optional): Inference token length. Defaults to 48. token length == Patch size

        Returns:
            torch.Tensor: Output tensor with shape (batch_size, seq_len, hidden_size).
        """
        # x: (batch_size, seq_len)
        # proj_layer: (hidden_size, token_len)
        # output: (batch_size, seq_len, hidden_size)

        # assert inference_token_len <= x.shape[-1]

        input_length = x.shape[-1]
        padding_length = (inference_token_len - (input_length %
                                                 inference_token_len)) % inference_token_len
        x = F.pad(x, (padding_length, 0))
        x_high_low = self._split_high_low_freq_masking(x, 0.05)
        x = x.unfold(dimension=-1, size=inference_token_len,
                     step=inference_token_len) ###overlap stride

        x_high_low = x_high_low.unfold(dimension=-1, size=inference_token_len,
                                       step=inference_token_len)


        if inference_token_len != self.token_len:
            x = resize(x, self.token_len)
            x_high_low = resize(x_high_low, self.token_len)

        output_high_low = self.proj_layer(x_high_low)

        output = self.proj_layer(x)

        return output, None, output_high_low

    def forward(self, x, inference_token_len=48):
        if not self.training:
            return self._predict(x, inference_token_len=inference_token_len)

        input_length = x.shape[-1]
        padding_length = (self.token_len - (input_length %
                                            self.token_len)) % self.token_len
        x = F.pad(x, (padding_length, 0))

        x_masked = self._freq_masking(x)

        x_high_low = self._split_high_low_freq_masking(x, 0.05)

        x_origin = x.unfold(dimension=-1, size=self.token_len,
                            step=self.token_len)
        output_origin = self.proj_layer(x_origin)

        x_masked = x_masked.unfold(dimension=-1, size=self.token_len,
                                   step=self.token_len)
        output_masked = self.proj_layer(x_masked)

        x_high_low = x_high_low.unfold(dimension=-1, size=self.token_len,
                                   step=self.token_len)
        output_high_low = self.proj_layer(x_high_low)

        return output_origin, output_masked, output_high_low


class Decoder_Attention(nn.Module):
    def __init__(self, config: HORAIConfig, layer_idx: Optional[int] = None, rope: bool = False):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.attention_dropout = config.dropout_rate
        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.rope = rope

    def forward(
            self,
            hidden_states: torch.Tensor,
            key_embedding: torch.Tensor = None,
            value_embedding: torch.Tensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            output_attentions: bool = False,
            **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, q_len, _ = hidden_states.size()

        if key_embedding is None:
            key_embedding = hidden_states
        if value_embedding is None:
            value_embedding = hidden_states

        _, k_len, _ = key_embedding.size()
        _, v_len, _ = value_embedding.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(key_embedding)
        value_states = self.v_proj(value_embedding)

        query_states = query_states.view(
            bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(
            bsz, k_len, self.num_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(
            bsz, v_len, self.num_heads, self.head_dim).transpose(1, 2)

        if self.rope:
            query_states, key_states = RoPE_decoder(query_states, key_states)

        attn_output = F.scaled_dot_product_attention(
            query_states, key_states, value_states, attention_mask,
            dropout_p=(self.attention_dropout if self.training else 0.0))

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_weights = attn_output.clone()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights



class HORAIAttention(nn.Module):
    def __init__(self, config: HORAIConfig, layer_idx: Optional[int] = None, rope: bool = False):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.attention_dropout = config.dropout_rate
        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.rope = rope

    def forward(
            self,
            hidden_states: torch.Tensor,
            key_embedding: torch.Tensor = None,
            value_embedding: torch.Tensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            output_attentions: bool = False,
            **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, q_len, _ = hidden_states.size()

        if key_embedding is None:
            key_embedding = hidden_states
        if value_embedding is None:
            value_embedding = hidden_states

        _, k_len, _ = key_embedding.size()
        _, v_len, _ = value_embedding.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(key_embedding)
        value_states = self.v_proj(value_embedding)

        query_states = query_states.view(
            bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(
            bsz, k_len, self.num_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(
            bsz, v_len, self.num_heads, self.head_dim).transpose(1, 2)

        if self.rope:
            query_states, key_states = RoPE_decoder(query_states, key_states)

        attn_output = F.scaled_dot_product_attention(
            query_states, key_states, value_states, attention_mask,
            dropout_p=(self.attention_dropout if self.training else 0.0))

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_weights = attn_output.clone()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights

class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False):
        super().__init__()
        self.dims, self.contiguous = dims, contiguous
    def forward(self, x):
        if self.contiguous: return x.transpose(*self.dims).contiguous()
        else: return x.transpose(*self.dims)

class HORAIFFN(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str):
        super().__init__()
        self.ffn = nn.Sequential(nn.Linear(hidden_size, intermediate_size),
                                 ACT2FN[hidden_act],
                                 nn.Linear(intermediate_size, hidden_size))

    def forward(self, hidden_state):
        return self.ffn(hidden_state)


class FreqMOEFFN(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str, num_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.top_k = top_k



        # 专家网络 (每个专家都是一个标准FFN)
        self.experts = nn.ModuleList([
            HORAIFFN(hidden_size, intermediate_size, hidden_act)
            for _ in range(num_experts)
        ])

        # 频域门控网络 - 计算频域特征维度
        self.freq_feature_dim = (hidden_size // 2 + 1) * 2  # 实部+虚部拼接
        self.gate = nn.Sequential(
            nn.Linear(self.freq_feature_dim, self.freq_feature_dim // 2),
            nn.GELU(),
            nn.Linear(self.freq_feature_dim // 2, num_experts)
        )

        self.gate_time = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.GELU(),
            nn.Linear(self.hidden_size // 2, num_experts)
        )

    def forward(self, hidden_state):
        batch_size, num_patch, _ = hidden_state.shape
        hidden_state = hidden_state.reshape(-1, self.hidden_size)  # [batch_size*num_patch, hidden_size]

        # 1. 时域转频域 (实值快速傅里叶变换)
        hidden_fft = torch.fft.rfft(hidden_state, dim=-1)  # [B, freq_bins] complex64

        # 2. 提取实部和虚部特征并拼接
        hidden_real = hidden_fft.real  # [B, freq_bins]
        hidden_imag = hidden_fft.imag  # [B, freq_bins]
        hidden_freq = torch.cat([hidden_real, hidden_imag], dim=-1)  # [B, freq_bins*2]

        # 门控计算
        # gate_logits = self.gate(hidden_freq)  # [batch_size*num_patch, num_experts]

        # 门控计算
        gate_freq_logits = self.gate(hidden_freq)  # [batch_size*num_patch, num_experts]
        gate_time_logits = self.gate_time(hidden_state)
        gate_logits = gate_freq_logits + gate_time_logits
        top_k_logits, top_k_indices = torch.topk(gate_logits, self.top_k, dim=1)
        top_k_weights = F.softmax(top_k_logits, dim=1)  # [batch_size*num_patch, top_k]



        # 专家输出加权组合
        expert_outputs = torch.zeros_like(hidden_state)
        for i in range(self.top_k):
            expert_indices = top_k_indices[:, i]
            weights = top_k_weights[:, i].unsqueeze(1)


            # Apply each expert to the elements that selected it
            for exp_id in range(self.num_experts):
                mask = (expert_indices == exp_id)
                if mask.any():
                    expert_output = self.experts[exp_id](hidden_state[mask])
                    expert_outputs[mask] += weights[mask] * expert_output


        return expert_outputs.reshape(batch_size, num_patch, self.hidden_size)








class MOEFFN(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str, num_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.top_k = top_k

        # 专家网络 (每个专家都是一个标准FFN)
        self.experts = nn.ModuleList([
            HORAIFFN(hidden_size, intermediate_size, hidden_act)
            for _ in range(num_experts)
        ])

        # 门控网络 (用于选择专家)
        self.gate = nn.Linear(hidden_size, num_experts)

    def forward(self, hidden_state):
        batch_size, num_patch, _ = hidden_state.shape
        hidden_state = hidden_state.reshape(-1, self.hidden_size)  # [batch_size*num_patch, hidden_size]

        # 门控计算
        gate_logits = self.gate(hidden_state)  # [batch_size*num_patch, num_experts]
        top_k_logits, top_k_indices = torch.topk(gate_logits, self.top_k, dim=1)
        top_k_weights = F.softmax(top_k_logits, dim=1)  # [batch_size*num_patch, top_k]

        # 专家输出加权组合
        expert_outputs = torch.zeros_like(hidden_state)
        for i in range(self.top_k):
            expert_indices = top_k_indices[:, i]
            weights = top_k_weights[:, i].unsqueeze(1)


            # Apply each expert to the elements that selected it
            for exp_id in range(self.num_experts):
                mask = (expert_indices == exp_id)
                if mask.any():
                    expert_output = self.experts[exp_id](hidden_state[mask])
                    expert_outputs[mask] += weights[mask] * expert_output


        return expert_outputs.reshape(batch_size, num_patch, self.hidden_size)


class HORAIDecoderLayer(nn.Module):
    def __init__(self, config: HORAIConfig, layer_idx: int):
        super().__init__()
        self.self_attn = HORAIAttention(config, layer_idx, rope=False)
        # self.cross_attn = HORAIAttention(config, layer_idx, rope=True)

        self.ffn_layer = FreqMOEFFN(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act
        )

        self.norm1 = nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(config.hidden_size), Transpose(1, 2))
        self.norm2 = nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(config.hidden_size), Transpose(1, 2))
        self.norm3 = nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(config.hidden_size), Transpose(1, 2))

    def forward(
            self,
            hidden_states: torch.Tensor,
            output_attentions: Optional[bool] = False,
            **kwargs,
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        residual = hidden_states

        num_token = hidden_states.shape[1]
        attention_mask = causal_attention_mask(num_token).to(hidden_states.device)

        # Self Attention

        hidden_states, self_attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
        )
        x_attn = residual + self.norm1(hidden_states)

        # x_cross, cross_attn_weights = self.cross_attn(hidden_states=x_attn, key_embedding=cross_states,
        #                                               value_embedding=cross_states)
        # x_cross = self.norm2(x_cross) + x_attn

        # Fully Connected
        output_states = self.ffn_layer(x_attn)
        output_states = self.norm3(output_states) + x_attn

        if not output_attentions:
            self_attn_weights = None


        return output_states, self_attn_weights


class HORAIEncoderLayer(nn.Module):
    def __init__(self, config: HORAIConfig, layer_idx: int):
        super().__init__()
        self.self_attn = HORAIAttention(config, layer_idx, rope=False)
        self.ffn_layer = HORAIFFN(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act
        )
        self.norm1 = nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(config.hidden_size), Transpose(1, 2))
        self.norm2 = nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(config.hidden_size), Transpose(1, 2))

        self.dropout_1 = nn.Dropout(config.dropout_rate)
        self.dropout_2 = nn.Dropout(config.dropout_rate)

    def forward(
            self,
            hidden_states: torch.Tensor,
            output_attentions: Optional[bool] = False,
            **kwargs
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor]:
        residual = hidden_states
        # Self Attention
        hidden_states, self_attn_weights = self.self_attn(
            hidden_states=hidden_states,
            output_attentions=output_attentions,
        )
        x_attn = self.norm1(residual + self.dropout_1(hidden_states))

        # Fully Connected
        output_states = self.ffn_layer(x_attn)
        output_states = self.norm2(self.dropout_2(output_states) + x_attn)

        if not output_attentions:
            self_attn_weights = None

        return output_states, self_attn_weights



class Flow_Attention(nn.Module):
    def __init__(self, attention_dropout=0.1):
        super(Flow_Attention, self).__init__()
        self.dropout = nn.Dropout(attention_dropout)

    def kernel_method(self, x):
        return torch.sigmoid(x)

    def forward(self, queries, keys, values):
        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)
        # kernel
        queries = self.kernel_method(queries)
        keys = self.kernel_method(keys)
        # incoming and outgoing
        normalizer_row = 1.0 / (torch.einsum("nhld,nhd->nhl", queries + 1e-6, keys.sum(dim=2) + 1e-6))
        normalizer_col = 1.0 / (torch.einsum("nhsd,nhd->nhs", keys + 1e-6, queries.sum(dim=2) + 1e-6))
        # reweighting
        normalizer_row_refine = (
            torch.einsum("nhld,nhd->nhl", queries + 1e-6, (keys * normalizer_col[:, :, :, None]).sum(dim=2) + 1e-6))
        normalizer_col_refine = (
            torch.einsum("nhsd,nhd->nhs", keys + 1e-6, (queries * normalizer_row[:, :, :, None]).sum(dim=2) + 1e-6))
        # competition and allocation
        normalizer_row_refine = torch.sigmoid(
            normalizer_row_refine * (float(queries.shape[2]) / float(keys.shape[2])))
        normalizer_col_refine = torch.softmax(normalizer_col_refine, dim=-1) * keys.shape[2]  # B h L vis
        # multiply
        kv = keys.transpose(-2, -1) @ (values * normalizer_col_refine[:, :, :, None])
        x = (((queries @ kv) * normalizer_row[:, :, :, None]) * normalizer_row_refine[:, :, :, None]).transpose(1, 2).contiguous()
        return x


class FlowAttentionLayer(nn.Module):
    def __init__(self, config: HORAIConfig, d_keys=None,
                 d_values=None):
        super(FlowAttentionLayer, self).__init__()
        d_model = config.hidden_size
        n_heads = config.num_attention_heads
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)
        self.inner_attention = Flow_Attention()
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        out = self.inner_attention(
            queries,
            keys,
            values
        )
        out = out.reshape(B, L, -1)

        return self.out_projection(out)




class HORAIPredictHead(nn.Module):
    def __init__(self, config: HORAIConfig):
        super().__init__()
        self.output_proj = nn.Linear(config.hidden_size, config.token_len, bias=False)
        self.dropout = nn.Dropout(config.dropout_rate)
        self.pretrain_token_len = config.token_len

    def _predict(self, hidden_states: torch.Tensor, inference_token_len=48):
        output = self.output_proj(hidden_states)
        if inference_token_len != self.pretrain_token_len:
            output = resize(output, inference_token_len)
        return output

    def forward(
            self,
            hidden_states: torch.Tensor,
            inference_token_len: int = 48,
            **kwargs
    ) -> torch.FloatTensor:
        if not self.training:
            return self._predict(hidden_states, inference_token_len)

        return self.output_proj(self.dropout(hidden_states))



def _checkpoint_weights_path(config: HORAIConfig) -> Path:
    weights_path = Path(config.name_or_path) / "model.safetensors"
    if not config.name_or_path or not weights_path.is_file():
        raise FileNotFoundError(f"HORAI checkpoint weights require {weights_path.resolve()}.")
    return weights_path


class VisionEncoder(nn.Module):
    def __init__(self, config: HORAIConfig):
        super().__init__()
        weights_path = _checkpoint_weights_path(config)
        vision_dir = weights_path.parent / (config.internvl_vision_dir or "vit")
        with (vision_dir / "config.json").open(encoding="utf-8") as f:
            vision_settings = json.load(f)["vision_config"]

        vision_cls = get_class_from_dynamic_module(
            "modeling_intern_vit.InternVisionModel",
            str(vision_dir),
            local_files_only=True,
        )
        vision_config = vision_cls.config_class.from_dict(vision_settings)
        if vision_config.hidden_size != config.vit_hidden_size:
            raise ValueError(
                f"InternVL3 vision hidden size {vision_config.hidden_size} does not match "
                f"HORAI vit_hidden_size {config.vit_hidden_size}."
            )
        vision_config.use_flash_attn = False
        self.vision_encoder = vision_cls(vision_config).eval()
        self.vision_ts_mlp = nn.Sequential(
            nn.LayerNorm(config.vit_hidden_size * int(1 / 0.5) ** 2),
            nn.Linear(config.vit_hidden_size * int(1 / 0.5) ** 2, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.hidden_size)
        )
        self.select_vision_layer = config.select_vision_layer

        # 冻结视觉基础参数
        for param in self.vision_encoder.parameters():
            param.requires_grad = False


        # 应用LoRA适配（如果需要微调）
        if config.use_vision_lora:
            lora_config = LoraConfig(
                r=16,
                lora_alpha=32,
                target_modules=["qkv","proj"],
                lora_dropout=0.1,
                bias="none"
            )
            self.vision_encoder = get_peft_model(self.vision_encoder, lora_config)

        prefix = "vision_enc_layers.vision_encoder."
        with safe_open(str(weights_path), framework="pt", device="cpu") as checkpoint:
            keys = checkpoint.keys()
            if any(key.startswith("model.") for key in keys):
                prefix = f"model.{prefix}"
            vision_weights = {
                key[len(prefix):]: checkpoint.get_tensor(key)
                for key in keys
                if key.startswith(prefix)
            }
        if not vision_weights:
            raise ValueError(f"No visual encoder weights matching {prefix}* in {weights_path}.")
        self.vision_encoder.load_state_dict(vision_weights, strict=True)

    def pixel_shuffle(self, x, scale_factor=0.5):
        n, w, h, c = x.size()
        # N, W, H, C --> N, W, H * scale, C // scale
        x = x.view(n, w, int(h * scale_factor), int(c / scale_factor))
        # N, W, H * scale, C // scale --> N, H * scale, W, C // scale
        x = x.permute(0, 2, 1, 3).contiguous()
        # N, H * scale, W, C // scale --> N, H * scale, W * scale, C // (scale ** 2)
        x = x.view(n, int(h * scale_factor), int(w * scale_factor),
                   int(c / (scale_factor * scale_factor)))
        x = x.permute(0, 2, 1, 3).contiguous()
        return x

    def extract_feature(self, pixel_values):
        if self.select_vision_layer == -1:
            vit_embeds = self.vision_encoder(
                pixel_values=pixel_values,
                output_hidden_states=False,
                return_dict=True).last_hidden_state
        else:
            vit_embeds = self.vision_encoder(
                pixel_values=pixel_values,
                output_hidden_states=True,
                return_dict=True).hidden_states[self.select_vision_layer]
        vit_embeds = vit_embeds[:, 1:, :]

        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = self.pixel_shuffle(vit_embeds, scale_factor=0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
        vit_embeds = self.vision_ts_mlp(vit_embeds)
        return vit_embeds

    def forward(self, pixel_values):
        vit_embeds = self.extract_feature(pixel_values)
        return vit_embeds


class FusionModule(nn.Module):
    def __init__(self, config: HORAIConfig):
        super().__init__()

        weights_path = _checkpoint_weights_path(config)
        embedding_key = "fusion_module.text_embedding_layer.weight"
        with safe_open(str(weights_path), framework="pt", device="cpu") as checkpoint:
            if any(key.startswith("model.") for key in checkpoint.keys()):
                embedding_key = f"model.{embedding_key}"
            embedding_weight = checkpoint.get_tensor(embedding_key)

        if embedding_weight.ndim != 2 or embedding_weight.shape[1] != config.llm_hidden_size:
            raise ValueError(
                f"Invalid text embedding shape {tuple(embedding_weight.shape)} in {weights_path}. "
                f"Expected (vocab_size, {config.llm_hidden_size})."
            )
        self.text_embedding_layer = nn.Embedding.from_pretrained(
            embedding_weight.to(dtype=torch.get_default_dtype()),
        )

        self.language_ts_mlp = nn.Sequential(
            nn.Linear(config.llm_hidden_size, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.hidden_size)
        )

        # self.language_ts_fusion = HORAIAttention(config)
        # self.vision_ts_fusion = HORAIAttention(config)
        self.language_ts_fusion = FlowAttentionLayer(config)
        self.vision_ts_fusion = FlowAttentionLayer(config)


        self.weight_proj = nn.Linear(config.hidden_size * 2, 2)

        self.alpha = 0.5



        # 冻结语言基础参数
        for param in self.text_embedding_layer.parameters():
            param.requires_grad = False



    def forward(self,
                text_ids, image_embeds, high_ts_embeds, low_ts_embeds
                ):
        if text_ids is not None and image_embeds is not None:
            text_embeds = self.text_embedding_layer(text_ids)
            text_embeds = self.language_ts_mlp(text_embeds)


            # fusion_image_embeds = self.vision_ts_fusion(hidden_states=high_ts_embeds, key_embedding=image_embeds,
            #                                                value_embedding=image_embeds)[0]
            # fusion_text_embeds = self.language_ts_fusion(hidden_states=low_ts_embeds, key_embedding=text_embeds,
            #                                                value_embedding=text_embeds)[0]

            fusion_image_embeds = self.vision_ts_fusion(queries=high_ts_embeds, keys=image_embeds,
                                                        values=image_embeds)
            fusion_text_embeds = self.language_ts_fusion(queries=low_ts_embeds, keys=text_embeds,
                                                         values=text_embeds)

            # input_embeds = torch.cat([fusion_text_embeds, fusion_image_embeds, ts_embeds], dim=1)

            # 拼接图像和文本嵌入 [B, N, 2D]
            concat_embeds = torch.cat([fusion_image_embeds, fusion_text_embeds], dim=-1)
            # 映射到权重空间并归一化 [B, N, 2]
            weights = F.softmax(self.weight_proj(concat_embeds), dim=-1)
            # 应用权重到各自模态
            weighted_image = fusion_image_embeds * weights[..., 0:1]  # [B, N, D]
            weighted_text = fusion_text_embeds * weights[..., 1:2]  # [B, N, D]
            # 加权融合
            fusion_embeds = self.alpha*(weighted_image + weighted_text)
            return fusion_embeds

        if text_ids is None and image_embeds is not None:
            fusion_image_embeds = self.vision_ts_fusion(queries=high_ts_embeds, keys=image_embeds,
                                                        values=image_embeds)
            fusion_embeds = self.alpha*fusion_image_embeds
            return fusion_embeds

        # else:
        #     input_embeds = ts_embeds

        # return input_embeds


class HORAIPreTrainedModel(PreTrainedModel):
    config_class = HORAIConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = [HORAIEncoderLayer.__name__, HORAIDecoderLayer.__name__]
    _supports_flash_attn_2 = True
    _supports_sdpa = False
    _supports_cache_class = False





class HORAIModel(HORAIPreTrainedModel):
    def __init__(self, config: HORAIConfig):
        super().__init__(config)
        self.embed_layer = HORAIPatchEmbedding(config)
        self.ts_enc_layers = nn.ModuleList(
            [HORAIEncoderLayer(config, layer_idx)
             for layer_idx in range(config.num_enc_layers)]
        )

        self.vision_enc_layers = VisionEncoder(config)
        self.fusion_module = FusionModule(config)



        self.mask_num = len(config.threshold_ratio)
        self.gradient_checkpointing = False

        self.ts_dec_layers = nn.ModuleList(
            [HORAIDecoderLayer(config, layer_idx)
             for layer_idx in range(config.num_dec_layers)]
        )




    def forward(
            self,
            input_ids: torch.FloatTensor = None,
            pixel_values: Optional[torch.FloatTensor] = None,
            text_input_ids: torch.FloatTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            predict_token_num: Optional[int] = None,
            inference_token_len: Optional[int] = None
    ) -> Union[Tuple, MoeModelOutputWithPast]:
        # input_ids is the input of time series, its shape is [batch_size, seq_len]
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # retrieve input_ids and inputs_embeds
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError(
                "You cannot specify both decoder_input_ids and decoder_inputs_embeds at the same time")
        elif input_ids is not None:
            batch_size, seq_length = input_ids.shape
        elif inputs_embeds is not None:
            batch_size, seq_length, _ = inputs_embeds.shape
        else:
            raise ValueError(
                "You have to specify either decoder_input_ids or decoder_inputs_embeds")
        masked_embeds = None
        if inference_token_len is None:
            inference_token_len = self.config.token_len

        if inputs_embeds is None:
            inputs_embeds, masked_embeds, input_low_high_embeds = self.embed_layer(input_ids, inference_token_len)

        if masked_embeds is None:
            x_enc = torch.cat([inputs_embeds, input_low_high_embeds], dim=0)
        else:
            x_enc = torch.concat([inputs_embeds, masked_embeds, input_low_high_embeds], dim=0)





        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        for encoder_layer in self.ts_enc_layers:
            if output_hidden_states:
                all_hidden_states += (x_enc,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    encoder_layer.__call__,
                    x_enc,
                    output_attentions
                )
            else:
                layer_outputs = encoder_layer(
                    x_enc,
                    output_attentions=output_attentions,
                )

            x_enc = layer_outputs[0]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        if x_enc.shape[0] > 3*batch_size:
            x_enc, x_rec, x_low_enc, x_high_enc = torch.split(x_enc, [batch_size, x_enc.shape[0] - 3*batch_size, batch_size, batch_size], dim=0)
            x_rec = rearrange(x_rec, '(s b) n d -> s b n d', s=self.mask_num)
            x_rec = x_rec.mean(0)

        else:
            x_rec = None
            x_enc, x_low_enc, x_high_enc = torch.split(x_enc, [batch_size, batch_size, batch_size], dim=0)





        ts_x_enc = x_enc

        if pixel_values is not None:
            vision_x_enc = self.vision_enc_layers(pixel_values)
        else:
            vision_x_enc = None

        ###
        # if text_input_ids is not None and vision_x_enc is not None:
        fusion_embeds = self.fusion_module(text_input_ids, vision_x_enc, x_high_enc, x_low_enc)
        fusion_enc = fusion_embeds + ts_x_enc
        x_dec= fusion_enc

        # ###输出均值
        # print("x_dec:", x_dec.mean())
        # print("fusion_embeds:", fusion_embeds.mean())

        if x_rec is not None:
            x_rec = fusion_embeds + x_rec




        for decoder_layer in self.ts_dec_layers:
            if output_hidden_states:
                all_hidden_states += (x_dec,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    x_dec,
                    output_attentions
                )
            else:
                layer_outputs = decoder_layer(
                    x_dec,
                    output_attentions=output_attentions,
                )

            x_dec = layer_outputs[0]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (x_dec,)

        if not return_dict:
            return tuple(
                v
                for v in [x_dec, all_hidden_states, all_self_attns]
                if v is not None
            )

        if x_rec is None:
            output_states = torch.concat([fusion_enc, x_dec], dim=1)
        else:
            output_states = torch.concat([x_rec, x_dec], dim=1)

        return MoeModelOutputWithPast(
            last_hidden_state=output_states,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


class HORAIForPrediction(HORAIModel, TSGenerationMixin):
    def __init__(self, config: HORAIConfig):
        super().__init__(config)
        self.config = config
        self.model = HORAIModel(config)
        self.point_loss = torch.nn.MSELoss()
        self.point_loss1 = torch.nn.L1Loss()
        self.forecast_head = HORAIPredictHead(config)

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    def forward(
            self,
            input_ids: torch.FloatTensor = None,
            pixel_values: torch.FloatTensor = None,
            text_input_ids: torch.FloatTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.FloatTensor] = None,
            loss_masks: Optional[torch.FloatTensor] = None,
            mask_y: Optional[torch.FloatTensor] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            imputation_mask: Optional[torch.FloatTensor] = None,
            max_output_length: Optional[int] = None,
            revin: Optional[bool] = True,
            num_samples: Optional[int] = 1,
            inference_token_len: Optional[int] = 48,
            task: Optional[str] = 'Pretrain',
    ):
        '''
        input ids: [batch_size, seq_len]
        labels: [batch_size, pred_len]
        '''
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # print("-----------------labels.shape------------")
        # print(labels.shape)
        seq_len = input_ids.shape[1]
        if labels is not None:
            if max_output_length is None:
                max_output_length = labels.shape[1]
            predict_token_num = math.ceil(max_output_length / self.config.token_len)
        else:
            predict_token_num = math.ceil(max_output_length / inference_token_len)

        input_token_num = math.ceil(seq_len / self.config.token_len)
        origin_input = input_ids.clone()
        if revin:
            means = input_ids.mean(1, keepdim=True).detach()
            stdev = input_ids.std(dim=1, keepdim=True, unbiased=False).detach() + 1e-5
            input_ids = (input_ids - means) / stdev

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            text_input_ids=text_input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            predict_token_num=predict_token_num,
            inference_token_len=inference_token_len
        )

        hidden_states = outputs[0]



        loss = None
        if labels is not None:
            hidden_len = hidden_states.shape[1]
            x_rec, x_dec = torch.split(hidden_states, [input_token_num, hidden_len-input_token_num], dim=1)
            ### dec取时序部分
            x_dec = x_dec[:, -input_token_num:]
            reconstruction = rearrange(self.forecast_head(x_rec), 'b n p -> b (n p)')
            predictions = rearrange(self.forecast_head(x_dec), 'b n p -> b (n p)')

            reconstruction = reconstruction[:, -seq_len:]
            if revin:
                predictions = (predictions * stdev) + means
                reconstruction = (reconstruction * stdev) + means

            if task == 'Pretrain':
                if self.config.cal_forecast_loss:
                    predictions = predictions[:, -inference_token_len:]
                    labels = labels[:, -inference_token_len:]
                    loss = self.point_loss(reconstruction, origin_input) + self.point_loss1(predictions, labels)
                else:
                    labels = torch.cat([origin_input, labels], dim=1).to(labels.device)[:,
                             -seq_len:]  ###这里lables len的长度就是一个token的长度
                    predictions = predictions[:, -seq_len:]
                    loss = self.point_loss(reconstruction, origin_input) + self.point_loss(predictions, labels)
            if task == 'Anomaly_Detection':
                loss = self.point_loss(reconstruction, origin_input)

            if task == 'Forecast':

                # 最后一个 token 的预测
                last_pred = predictions[:, -inference_token_len:]
                # 取 labels 实际长度
                actual_len = min(inference_token_len, labels.shape[1])
                loss = self.point_loss(last_pred[:, :actual_len], labels[:, :actual_len])

                # # 内部 next-token: predictions[i] 预测 input[i+1]
                # inner_pred = predictions[:, :-self.config.token_len]
                # inner_target = origin_input[:, self.config.token_len:]
                # min_inner = min(inner_pred.shape[1], inner_target.shape[1])
                #
                # # 未来预测
                # last_pred = predictions[:, -self.config.token_len:]
                # actual_len = min(self.config.token_len, labels.shape[1])
                #
                # loss = self.point_loss(inner_pred[:, :min_inner], inner_target[:, :min_inner]) + \
                #        self.point_loss(last_pred[:, :actual_len], labels[:, :actual_len])


                # predictions = predictions[:, :-inference_token_len]
                # labels = labels[:, inference_token_len:]
                # loss = self.point_loss(predictions, labels)

            if task == 'Imputation':
                predictions = predictions[:, :-inference_token_len]
                labels = labels[:, inference_token_len:]
                imputation_mask = imputation_mask[:, inference_token_len:]
                loss = self.point_loss(predictions[imputation_mask == 0], labels[imputation_mask == 0])


        else:

            hidden_len = hidden_states.shape[1]
            input_token_num = math.ceil(seq_len / inference_token_len)
            x_enc, x_dec = torch.split(hidden_states, [input_token_num, hidden_len - input_token_num], dim=1)
            predictions = rearrange(self.forecast_head(x_dec, inference_token_len), 'b n p -> b (n p)')
            # predictions = predictions[:, -inference_token_len:] ###取最后的一个token的预测值
            reconstruction = rearrange(self.forecast_head(x_enc, inference_token_len), 'b n p -> b (n p)')



            if revin:
                predictions = (predictions * stdev) + means
                reconstruction = (reconstruction * stdev) + means

        return MoeCausalLMOutputWithPast(
            loss=loss,
            logits=torch.cat([reconstruction, predictions], dim=1),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


HORAIForPrediction.register_for_auto_class("AutoModelForCausalLM")
