from typing import Any, Dict, List, Optional, Union, Callable

import torch
from transformers import GenerationMixin, LogitsProcessorList, StoppingCriteriaList
from transformers.generation.utils import GenerationConfig, GenerateOutput
from transformers.utils import ModelOutput


class TSGenerationMixin(GenerationMixin):
    @torch.no_grad()
    def generate(
            self,
            inputs: Optional[torch.Tensor] = None,
            text_inputs: Optional[torch.Tensor] = None,
            image_inputs: Optional[torch.Tensor] = None,
            generation_config: Optional[GenerationConfig] = None,
            logits_processor: Optional[LogitsProcessorList] = None,
            stopping_criteria: Optional[StoppingCriteriaList] = None,
            prefix_allowed_tokens_fn: Optional[Callable[[int, torch.Tensor], List[int]]] = None,
            synced_gpus: Optional[bool] = None,
            assistant_model: Optional["PreTrainedModel"] = None,
            streamer: Optional["BaseStreamer"] = None,
            negative_prompt_ids: Optional[torch.Tensor] = None,
            negative_prompt_attention_mask: Optional[torch.Tensor] = None,
            revin: Optional[bool] = True,
            num_samples: Optional[int] = 1,
            max_output_length: Optional[int] = 96,
            inference_token_len: Optional[int] = None,
            **kwargs,
    ) -> Union[GenerateOutput, torch.Tensor]:
        if len(inputs.shape) != 2:
            raise ValueError('Input shape must be: [batch_size, seq_len]')
        if revin:
            means = inputs.mean(dim=-1, keepdim=True)
            stdev = inputs.std(dim=-1, keepdim=True, unbiased=False) + 1e-5
            inputs = (inputs - means) / stdev

        model_inputs = self.prepare_inputs_for_generation(
            inputs,
            text_inputs,
            image_inputs,
            generation_config=generation_config,
            max_output_length=max_output_length,
            inference_token_len=inference_token_len,
            **kwargs
        )

        outputs = self(**model_inputs, return_dict=True, revin=False, num_samples=num_samples)

        # predictions = outputs.logits
        seq_len = inputs.shape[1]

        reconstructions, predictions = torch.split(outputs.logits, [seq_len, outputs.logits.shape[1] - seq_len], dim=1)

        if revin:
            # stdev = stdev.unsqueeze(1).repeat(1, num_samples, 1)
            # means = means.unsqueeze(1).repeat(1, num_samples, 1)
            # print("prdiction.shaep", predictions.shape)
            predictions = (predictions * stdev) + means
            reconstructions = (reconstructions * stdev) + means

        return reconstructions, predictions

    def prepare_inputs_for_generation(
            self,
            inputs: torch.Tensor,
            text_inputs: torch.Tensor,
            image_inputs: torch.Tensor,
            generation_config: Optional[GenerationConfig] = None,
            max_output_length: Optional[int] = None,
            inference_token_len: Optional[int] = None,
            **kwargs
    ):
        return {
            "input_ids": inputs,
            "pixel_values": image_inputs,
            "text_input_ids": text_inputs,
            "max_output_length": max_output_length,
            "inference_token_len": inference_token_len,
            **kwargs
        }

    def _update_model_kwargs_for_generation(
            self,
            outputs: ModelOutput,
            model_kwargs: Dict[str, Any],
            horizon_length: int = 1,
            is_encoder_decoder: bool = False,
            standardize_cache_format: bool = False,
    ) -> Dict[str, Any]:
        return model_kwargs
