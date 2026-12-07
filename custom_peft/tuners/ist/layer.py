from __future__ import annotations

import math
import warnings
from typing import Any, Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import svd_lowrank
from transformers.pytorch_utils import Conv1D

from peft.tuners.tuners_utils import BaseTunerLayer, check_adapters_to_merge
from peft.utils.integrations import (
    dequantize_module_weight,
    gather_params_ctx,
    get_bnb_param_type,
    skip_init_on_device,
)

from peft.tuners.tuners_utils import BaseTunerLayer, check_adapters_to_merge
from peft.utils import transpose

#from .layer import LoraLayer

class ISTStatLoraLayer(BaseTunerLayer):
    adapter_layer_names = ("lora_A", "lora_B", "lora_stat_mean", "lora_stat_var")
    other_param_names = ("r", "lora_alpha", "scaling", "enable_stats", "seq_len")
    def __init__(self, base_layer: nn.Module, **kwargs) -> None:
        # Virutally identical to LoRA initialization 
        self.base_layer = base_layer
        self.r = {}
        self.lora_alpha = {}
        self.scaling = {}
        self.lora_dropout = nn.ModuleDict({})

        self.lora_A = nn.ParameterDict({}) 
        self.lora_B = nn.ParameterDict({})
        self.lora_stat_mean = nn.ParameterDict({})
        self.lora_stat_var = nn.ParameterDict({})

        # Mark the weight as unmerged
        self._disable_adapters = False
        self.merged_adapters = []

        # Only implemented for Linear layer for now
        base_layer = self.get_base_layer()
        if isinstance(base_layer, nn.Linear):
            in_features, out_features = base_layer.in_features, base_layer.out_features

        self.in_features = in_features
        self.out_features = out_features
        self.kwargs = kwargs

    def update_layer(
            self, 
            adapter_name: str, 
            r: int, 
            lora_alpha, 
            lora_dropout, 
            init_lora_weights, 
            enable_stats: bool = False, 
            seq_len: int = 0,
            hook_wrapper: StatShiftRegister = None
        ):
        if r <= 0:
            raise ValueError(f"`r` should be a positive integer, but the value passed is {r}")

        if enable_stats and (seq_len == 0 or hook_wrapper is None):
            raise ValueError("Batch stats enabled but hook or sequence length not provided")

        self.r[adapter_name] = r
        self.lora_alpha[adapter_name] = lora_alpha
        if lora_dropout > 0.0:
            lora_dropout_layer = nn.Dropout(p=lora_dropout)
        else:
            lora_dropout_layer = nn.Identity()
        self.lora_dropout[adapter_name] = lora_dropout_layer

        self.lora_A[adapter_name] = nn.Parameter(torch.randn(r, self.in_features))
        self.lora_B[adapter_name] = nn.Parameter(torch.randn(self.out_features, r))
        self.lora_stat_mean[adapter_name] = nn.Parameter(torch.randn(seq_len, self.out_features)) # Not used if enable_stats=False
        self.lora_stat_var[adapter_name] = nn.Parameter(torch.randn(seq_len, self.out_features))

        self.scaling[adapter_name] = lora_alpha / r

        self.enable_stats = enable_stats
        if enable_stats and hook_wrapper is not None:
            self.register_forward_hook(hook_wrapper.hook) # Post process output

        self.reset_lora_parameters(adapter_name, init_lora_weights)
        self._move_adapter_to_device_of_base_layer(adapter_name)
        self.set_adapter(self.active_adapters)

    def reset_lora_parameters(self, adapter_name, init_lora_weights):
        if adapter_name in self.lora_A.keys():
            if init_lora_weights is True:
                # initialize A the same way as the default for nn.Linear and B to zero
                # https://github.com/microsoft/LoRA/blob/a0a92e0f26c067cf94747bdbf1ce73793fa44d19/loralib/layers.py#L124
                nn.init.kaiming_uniform_(self.lora_A[adapter_name].weight, a=math.sqrt(5))
            elif init_lora_weights.lower() == "gaussian":
                nn.init.normal_(self.lora_A[adapter_name].weight, std=1 / self.r[adapter_name])
            else:
                raise ValueError(f"Unknown initialization {init_lora_weights=}")
            nn.init.zeros_(self.lora_B[adapter_name].weight)
            if self.lora_bias[adapter_name]:
                nn.init.zeros_(self.lora_B[adapter_name].bias)

            nn.init.zeros_(self.lora_stat_mean[adapter_name])
            nn.init.zeros_(self.lora_stat_var[adapter_name])

class ISTStatLoraLinear(nn.Linear, ISTStatLoraLayer):
    def __init__(
        self,
        base_layer: nn.Module,
        adapter_name: str,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        fan_in_fan_out: bool = False,
        init_lora_weights: bool = True,
        enable_stats: bool = False,
        seq_len: int = 0,
        hook_wrapper: StatShiftRegister = None,
        **kwargs,
    ):
        super(nn.Linear, self).__init__()
        ISTStatLoraLayer.__init__(self, base_layer, kwargs)
        self.get_base_layer().weight.requires_grad = False
        
        self.fan_in_fan_out = fan_in_fan_out
        self._active_adapter = adapter_name
        self.update_layer(adapter_name, r, lora_alpha, lora_dropout, init_lora_weights, enable_stats, seq_len, hook_wrapper)

    # Does merge/unmerge need to be modified?
    def merge(self, safe_merge: bool = False, adapter_names: Optional[list[str]] = None) -> None:
        """
        Merge the active adapter weights into the base weights

        Args:
            safe_merge (`bool`, *optional*):
                If True, the merge operation will be performed in a copy of the original weights and check for NaNs
                before merging the weights. This is useful if you want to check if the merge operation will produce
                NaNs. Defaults to `False`.
            adapter_names (`list[str]`, *optional*):
                The list of adapter names that should be merged. If None, all active adapters will be merged. Defaults
                to `None`.
        """
        adapter_names = check_adapters_to_merge(self, adapter_names)
        if not adapter_names:
            # no adapter to merge
            return

        for active_adapter in adapter_names:
            if active_adapter in self.lora_A.keys():
                base_layer = self.get_base_layer()
                if safe_merge:
                    # Note that safe_merge will be slower than the normal merge
                    # because of the copy operation.
                    orig_weight = base_layer.weight.data.clone()
                    orig_weight += self.get_delta_weight(active_adapter)

                    if not torch.isfinite(orig_weight).all():
                        raise ValueError(
                            f"NaNs detected in the merged weights. The adapter {active_adapter} seems to be broken"
                        )

                    base_layer.weight.data = orig_weight

                    # Why does VBLoRA not have bias? # TODO
                    if self.lora_bias[active_adapter]:
                        new_bias = base_layer.bias + self.lora_B[active_adapter].bias
                        if not torch.isfinite(new_bias).all():
                            raise ValueError(
                                f"NaNs detected in the merged weights. The adapter {active_adapter} seems to be broken"
                            )
                        base_layer.bias.data = new_bias

                else:
                    delta_weight = self.get_delta_weight(active_adapter)
                    base_layer.weight.data += delta_weight

                    if self.lora_bias[active_adapter]:
                        base_layer.bias.data += self.lora_B[active_adapter].bias

                self.merged_adapters.append(active_adapter)

    def unmerge(self) -> None:
        """
        This method unmerges all merged adapter layers from the base weights.
        """
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return

        while len(self.merged_adapters) > 0:
            active_adapter = self.merged_adapters.pop()
            if active_adapter in self.lora_A.keys():
                self.get_base_layer().weight -=  self.get_delta_weight(active_adapter)

                # TODO Again why does bias not use in vblora?
                if self.lora_bias[active_adapter]:
                    self.get_base_layer().bias.data -= self.lora_B[active_adapter].bias

    def get_delta_weight(self, adapter) -> torch.Tensor:
        """
        Compute the delta weight for the given adapter.

        Args:
            adapter (str):
                The name of the adapter for which the delta weight should be computed.
        """
        device = self.lora_B[adapter].weight.device
        dtype = self.lora_B[adapter].weight.dtype
        cast_to_fp32 = device.type == "cpu" and dtype == torch.float16
        
        weight_A = self.lora_A[adapter].weight
        weight_B = self.lora_B[adapter].weight
        if cast_to_fp32:
            weight_A = weight_A.float()
            weight_B = weight_B.float()

        output_tensor = transpose(weight_B @ weight_A, self.fan_in_fan_out) * self.scaling[adapter]

        if cast_to_fp32:
            output_tensor = output_tensor.to(dtype=dtype)

            # cast back the weights
            self.lora_A[adapter].weight.data = weight_A.to(dtype)
            self.lora_B[adapter].weight.data = weight_B.to(dtype)

        return output_tensor

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        previous_dtype = x.dtype
        #self._check_forward_args(x, *args, **kwargs)
        #adapter_names = kwargs.pop("adapter_names", None)

        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            result = self.base_layer(x, *args, **kwargs)
        elif self.merged:
            result = self.base_layer(x, *args, **kwargs)
        else:
            result = self.base_layer(x, *args, **kwargs)
            lora_A_keys = self.lora_A.keys()
            for active_adapter in self.active_adapters:
                if active_adapter not in lora_A_keys:
                    continue

                lora_A = self.lora_A[active_adapter]
                lora_B = self.lora_B[active_adapter]
                dropout = self.lora_dropout[active_adapter]
                scaling = self.scaling[active_adapter]
                x = self._cast_input_dtype(x, lora_A.weight.dtype)

                y = lora_B(lora_A(dropout(x))) * scaling
                result += y 
                y = y.detach() # This was in original ISTLoRA implementation because y was secondary output

        if self.enable_stats:
            lora_stat_mean = self.lora_stat_mean[active_adapter]
            lora_stat_var = self.lora_stat_var[active_adapter]
            #result = result.to(torch_result_dtype) 
            result = shift_batch_stats(result, lora_stat_mean, lora_stat_var, dim=0)

        result = result.to(previous_dtype) 
        return result # Despite consolidating to one output we still need hook

    def __repr__(self) -> str:
        rep = super().__repr__()
        return "iststatlora." + rep

# Accumulator used to track stat computations across multiple ISTStatLayer modules
# Needs to be instantiated outside model as it is dealing with multiple independent models
class StatShiftRegister:
    def __init__(self, layer, name, batch_aggregator, shape=0):
        self.layer = layer
        self.name = name
        self.agg = batch_aggregator
        self.shape = shape # int or tuple

    def hook(self, module, input, grad):
        # TODO Now that I use full LoRA output rather than just A*B for stat shift, I only have one output in grad
        #if not isinstance(grad, tuple):
        #    return grad # In case statshift not used
        #lora_output = grad[1]
        if isinstance(self.shape, int):
            divide_len = grad.shape[self.shape]
        else:
            divide_len = 1
            for i in self.shape:
                divide_len *= grad.shape[self.shape[i]]
        first = torch.sum(grad, dim=self.shape).detach()
        second = torch.sum(torch.square(grad), dim=self.shape).detach()
        if self.name not in self.agg:
            self.agg[self.name] = {
                "sum": first,
                "sqsum": second,
                "count": divide_len
            }
        else:
            self.agg[self.name]["sum"] = torch.add(self.agg[self.name]["sum"], first)
            self.agg[self.name]["sqsum"] = torch.add(self.agg[self.name]["sqsum"], second)
            self.agg[self.name]["count"] += divide_len
        return grad

# Copied from implementation in above level
def shift_batch_stats(batch, mean, var, dim=0):
    # DEBUG 
    DEBUG = True
    log_file = "/ws/fs_mount/logs/ist_lora_stats.log"

    batch = batch.to(torch.float32).detach()
    batch_size = batch.size(dim)

    batch_mean = torch.mean(batch, dim=dim)

    #batch_var= torch.var(batch, dim=dim)
    # Maybe mask out the zero batch stddev parts
    sigma = torch.sqrt(var) 
    batch_sigma = torch.std(batch, dim=dim) 
    # DEV
    if DEBUG: 
        batch_sigma_mask = (batch_sigma!=0).to(torch.float32)
        match_zeroes = ((sigma == 0) & (batch_sigma == 0)).to(torch.float32)
        div_zeroes = ((sigma != 0) & (batch_sigma == 0)).to(torch.float32)
    if DEBUG:
        with open(log_file, "a") as lf:
            lf.write(f"match_zero: {match_zeroes.sum().item()}, div_zero: {div_zeroes.sum().item()}\n")

    rescale = torch.div(sigma, batch_sigma)
    if DEBUG:
        with open(log_file, "a") as lf:
            lf.write(f"rescale_min: {torch.min(rescale).item()}, rescale_max: {torch.max(rescale).item()}\n")
    bias = torch.sub(mean, torch.mul(batch_mean, rescale))

    batch_split = torch.tensor_split(batch, batch_size, dim=dim)
    batch_stack = []
    for x in batch_split:
        x = torch.squeeze(x)
        rescale_x = torch.mul(x, rescale)
        rescale_x = torch.add(rescale_x, bias)
        rescale_x = torch.nan_to_num(rescale_x, nan=9e6) # Replace nans
        rescale_x = torch.mul(rescale_x, batch_sigma_mask)
        batch_mask_complement = 1 - batch_sigma_mask
        rescale_x = torch.add(rescale_x, torch.mul(x, batch_mask_complement))
        batch_stack.append(rescale_x)

    new_batch = torch.stack(batch_stack, dim=dim)
    new_batch = new_batch.to(torch.float32)
    return new_batch