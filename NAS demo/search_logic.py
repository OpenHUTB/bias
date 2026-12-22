"""Standalone search space and bias score adapted from the project image search."""
import json
import random
import time
import numpy as np
import torch

FIXED_WEIGHT_SEED = 0
INVALID_SCORE = -999.0
INVALID_SCORE_THRESHOLD = -900.0

def set_global_seed(seed: int = FIXED_WEIGHT_SEED) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def calculate_geometric_fitness(model, dataloader, device, num_classes, target_idx):
    """Continuous soft OVE search surrogate used by both TPE and random search."""
    model.eval()

    with torch.no_grad():
        dummy_input = torch.randn(1, 3, 128, 128, device=device)
        dummy_feat, _ = model(dummy_input, return_features=True)
        if dummy_feat.ndim == 4:
            _, channels, height, width = dummy_feat.shape
            if height < 7 or width < 7:
                return INVALID_SCORE
            if channels * height * width > 40000:
                return INVALID_SCORE

    sum_cls = [None] * num_classes
    sq_sum_cls = [None] * num_classes
    count_cls = [0] * num_classes

    with torch.no_grad():
        for imgs, lbls in dataloader:
            imgs = imgs.to(device)
            lbls = lbls.to(device)
            feats_raw, _ = model(imgs, return_features=True)
            feats_flat = feats_raw.flatten(1)

            feats_cpu = feats_flat.to(torch.float64).cpu()
            lbls_cpu = lbls.cpu()

            for class_index in range(num_classes):
                mask = lbls_cpu == class_index
                feats_class = feats_cpu[mask]
                if feats_class.size(0) == 0:
                    continue

                class_sum = feats_class.sum(dim=0)
                class_sq_sum = (feats_class ** 2).sum(dim=0)
                if sum_cls[class_index] is None:
                    sum_cls[class_index] = class_sum
                    sq_sum_cls[class_index] = class_sq_sum
                else:
                    sum_cls[class_index] += class_sum
                    sq_sum_cls[class_index] += class_sq_sum
                count_cls[class_index] += int(feats_class.size(0))

            time.sleep(0.001)

    if any(count == 0 for count in count_cls):
        return INVALID_SCORE

    sums_tensor = torch.stack(sum_cls)
    sq_sums_tensor = torch.stack(sq_sum_cls)
    counts_tensor = torch.tensor(count_cls, dtype=torch.float64).unsqueeze(1)

    means = sums_tensor / counts_tensor
    variances = (sq_sums_tensor / counts_tensor) - (means ** 2)
    variances = torch.clamp(variances, min=0.0)

    mean_target = means[target_idx]
    var_target = variances[target_idx]
    n_target = counts_tensor[target_idx]

    background_indices = [i for i in range(num_classes) if i != target_idx]
    bg_means = means[background_indices, :]
    bg_vars = variances[background_indices, :]
    bg_counts = counts_tensor[background_indices, :]

    strongest_non_target_mean, _ = torch.max(bg_means, dim=0)
    rank1_mask = mean_target > strongest_non_target_mean

    pairwise_z_threshold = 2.33
    gap_matrix = mean_target.unsqueeze(0) - bg_means
    z_denominator = torch.sqrt(
        (var_target.unsqueeze(0) / n_target)
        + (bg_vars / bg_counts)
        + 1e-8
    )
    pairwise_z = gap_matrix / z_denominator

    soft_temperature = 0.75
    soft_pairwise_pass = torch.sigmoid(
        (pairwise_z - pairwise_z_threshold) / soft_temperature
    )
    soft_pairwise_pass *= (gap_matrix > 0).to(torch.float64)
    soft_ove_fraction = torch.mean(soft_pairwise_pass, dim=0)

    worst_pairwise_z, _ = torch.min(pairwise_z, dim=0)
    worst_margin_bonus = torch.log1p(
        torch.clamp(worst_pairwise_z - pairwise_z_threshold, min=0.0)
    )

    hard_competitor_gap = mean_target - strongest_non_target_mean
    hard_gap_bonus = torch.log1p(
        torch.clamp(hard_competitor_gap, min=0.0)
    )

    unit_score = (
        100.0 * soft_ove_fraction
        + 10.0 * worst_margin_bonus
        + 0.1 * hard_gap_bonus
    )
    unit_score = torch.where(rank1_mask, unit_score, torch.zeros_like(unit_score))

    top_k = min(20, int(unit_score.numel()))
    if top_k <= 0:
        return INVALID_SCORE

    top_values, _ = torch.topk(unit_score, top_k)
    return float(torch.mean(top_values).item())


def build_search_space():
    return {
        "stage1_ks": {"_type": "choice", "_value": ["3", "5", "7"]},
        "stage1_stride": {"_type": "choice", "_value": [2]},
        "stage1_pool": {"_type": "choice", "_value": ["none", "max", "avg"]},
        "stage2_ks": {"_type": "choice", "_value": ["3", "5", "dw_3"]},
        "stage2_stride": {"_type": "choice", "_value": [1, 2]},
        "stage2_pool": {"_type": "choice", "_value": ["none", "max", "avg"]},
        "stage2_skip": {"_type": "choice", "_value": ["none", "from_stage1"]},
        "stage3_ks": {
            "_type": "choice",
            "_value": ["3", "5", "dw_3", "asym_3", "rect_h_3x5", "rect_h_5x3", "hp_dw_3"],
        },
        "stage3_stride": {"_type": "choice", "_value": [1]},
        "stage3_pool": {"_type": "choice", "_value": ["none", "max_s1", "avg_s1"]},
        "stage3_skip": {"_type": "choice", "_value": ["none", "from_stage1", "from_stage2"]},
        "stage4_ks": {
            "_type": "choice",
            "_value": ["3", "5", "dw_3", "asym_3", "rect_h_3x7", "rect_h_7x3", "dil_3"],
        },
        "stage4_stride": {"_type": "choice", "_value": [1]},
        "stage4_pool": {"_type": "choice", "_value": ["none", "max_s1", "avg_s1"]},
        "stage4_skip": {"_type": "choice", "_value": ["none", "from_stage2", "from_stage3"]},
        "stage5_ks": {
            "_type": "choice",
            "_value": ["1", "3", "dw_3", "asym_3", "rect_h_3x9", "rect_h_9x3", "hp_dw_5"],
        },
        "stage5_stride": {"_type": "choice", "_value": [1]},
        "stage5_pool": {"_type": "choice", "_value": ["none", "max_s1", "avg_s1"]},
        "stage5_skip": {"_type": "choice", "_value": ["none", "from_stage3", "from_stage4"]},
        "readout_stage": {"_type": "choice", "_value": [3, 4, 5]},
    }


def normalize_parameter_payload(raw_parameters):
    value = raw_parameters
    for _ in range(5):
        if isinstance(value, str):
            try:
                value = json.loads(value)
                continue
            except Exception:
                return None
        if isinstance(value, dict):
            for key in ("parameters", "parameter", "params"):
                wrapped = value.get(key)
                if isinstance(wrapped, (dict, str)):
                    value = wrapped
                    break
            else:
                return value if value else None
            continue
        return None
    return value if isinstance(value, dict) and value else None


def parse_metric(raw_value):
    value = raw_value
    for _ in range(5):
        if isinstance(value, str):
            stripped = value.strip()
            try:
                return float(stripped)
            except Exception:
                try:
                    value = json.loads(stripped)
                    continue
                except Exception:
                    return None
        if isinstance(value, dict):
            for key in ("default", "value", "metric"):
                if key in value:
                    value = value[key]
                    break
            else:
                return None
            continue
        try:
            return float(value)
        except Exception:
            return None
    return None
