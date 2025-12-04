from peft import set_peft_model_state_dict
import torch
import os
from torch.nn.functional import normalize
import math


def _clip_updates(update_dict, clip_norm):
    """
    Clips each parameter tensor in update_dict to have L2 norm <= clip_norm.
    """
    total_norm = 0.0
    for k, v in update_dict.items():
        total_norm += v.norm().item() ** 2
    total_norm = math.sqrt(total_norm)

    if total_norm > clip_norm:
        scale = clip_norm / (total_norm + 1e-12)
        for k in update_dict.keys():
            update_dict[k] = update_dict[k] * scale

    return update_dict


def _add_gaussian_noise(update_dict, noise_multiplier, clip_norm):
    """
    Adds Gaussian noise to each parameter tensor.
    Noise std = noise_multiplier * clip_norm
    """
    std = noise_multiplier * clip_norm
    for k, v in update_dict.items():
        noise = torch.randn_like(v) * std
        update_dict[k] = v + noise
    return update_dict


def FedAvg(
    model,
    selected_clients_set,
    output_dir,
    local_dataset_len_dict,
    epoch,
    dp=False,
    clip_norm=1.0,
    noise_multiplier=0.5,
):
    """
    Federated Averaging with optional Differential Privacy.
    """

    # uniform weighting across selected clients
    weights_array = normalize(
        torch.tensor([1 for _ in selected_clients_set], dtype=torch.float32),
        p=1,
        dim=0
    )

    aggregated = None

    # Loop through clients
    for k, client_id in enumerate(selected_clients_set):
        single_output_dir = os.path.join(
            output_dir, str(epoch), f"local_output_{client_id}", "pytorch_model.bin"
        )
        client_update = torch.load(single_output_dir)

        # -------------------------------
        # ⭐ Differential Privacy Step
        # -------------------------------
        if dp:
            # 1) Clip update
            client_update = _clip_updates(client_update, clip_norm)
            # 2) Add Gaussian noise
            client_update = _add_gaussian_noise(client_update, noise_multiplier, clip_norm)

        # -------------------------------
        # Weighted Averaging
        # -------------------------------
        if k == 0:
            aggregated = {key: client_update[key] * weights_array[k] for key in client_update.keys()}
        else:
            for key in aggregated.keys():
                aggregated[key] += client_update[key] * weights_array[k]

    # Load averaged weights into model
    set_peft_model_state_dict(model, aggregated, "default")

    return model
