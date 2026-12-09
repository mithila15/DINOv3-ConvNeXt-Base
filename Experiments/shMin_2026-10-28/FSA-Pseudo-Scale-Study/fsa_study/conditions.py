"""Architecture/experiment identities, importable without torch."""
import math


# Keep the original plan reproducible. The main comparison adds one matched control.
_DYSAMPLE4_PAIRS = (("dysample", "mean"), ("dysample", "sk"), ("native_conv", "sk"))
DYSAMPLE_COMPARISONS = {
    "dysample4": _DYSAMPLE4_PAIRS,
    "dysample5": (*_DYSAMPLE4_PAIRS, ("projection", "sk")),
}
DYSAMPLE_BRANCHES = ("up", "down")
BILINEAR_PHASES = {
    "dysample-bilinear": ("bilinear_no_down", "mean"),
    "dysample-double-up": ("bilinear_double_up", "mean"),
    "dysample-spatial-fusion": ("bilinear_double_up", "asff_uniform"),
}
ZOOM_VARIANTS = {
    "zoom-teacher": ("image_pyramid__mean",),
    "zoom-distill": ("projection__mean", "native_conv__mean"),
}
PINNED_PHASES = (*DYSAMPLE_COMPARISONS, "dysample-ablation", *BILINEAR_PHASES, *ZOOM_VARIANTS)


def dysample_generator_name(identity_branch):
    if identity_branch is None:
        return "dysample"
    if identity_branch not in DYSAMPLE_BRANCHES:
        raise ValueError("DySample identity_branch must be 'up' or 'down'")
    return f"dysample_no_{identity_branch}"


def variant_name(config):
    if config.get("baseline", False):
        return "single"
    if config.get("legacy_reference", False):
        return "legacy_full"
    if config.get("input_mode", "single") == "image_pyramid":
        return f"image_pyramid__{config['utilizer']}"
    generator = config["generator"]
    if generator == "dysample":
        generator = dysample_generator_name((config.get("generator_options") or {}).get("identity_branch"))
    return f"{generator}__{config['utilizer']}"


def validate_scale_options(backbone, feature_mode, output_stride=32, input_mode="single",
                           baseline=False, legacy_reference=False):
    if output_stride not in (16, 32):
        raise ValueError("output_stride must be 16 or 32")
    if output_stride == 16 and (backbone != "convnext_tiny" or feature_mode != "last"):
        raise ValueError("Stride16 adaptation requires ConvNeXt-Tiny and feature_mode=last")
    if backbone == "dinov3_convnext_base" and output_stride != 32:
        raise ValueError("DINOv3 ConvNeXt-Base currently supports output_stride=32 only")
    if input_mode not in ("single", "image_pyramid"):
        raise ValueError("input_mode must be single or image_pyramid")
    if input_mode == "image_pyramid" and (feature_mode != "last" or baseline or legacy_reference):
        raise ValueError("Image-pyramid reference requires last mode without baseline/legacy flags")


def validate_distillation_options(teacher, weight, model):
    if not math.isfinite(weight) or weight < 0 or bool(teacher) != (weight > 0):
        raise ValueError("Supply both --distill-teacher and positive --distill-weight, or neither")
    if teacher and (model.get("feature_mode") != "last" or model.get("baseline")
                    or model.get("legacy_reference") or model.get("input_mode", "single") != "single"
                    or model.get("generator") not in {"native_conv", "projection"}
                    or model.get("generator_options")):
        raise ValueError("Feature distillation supports last-mode native_conv/projection with default scale options")


def validate_zoom_plan(phase, trains):
    """Keep the single-seed Zoom experiment comparable to its undistilled controls."""
    if phase not in ZOOM_VARIANTS:
        return
    variants = sorted(variant_name(train) for train in trains)
    if variants != sorted(ZOOM_VARIANTS[phase]):
        raise ValueError(f"{phase} requires exactly {', '.join(ZOOM_VARIANTS[phase])}")
    required = {"backbone": "convnext_tiny", "feature_mode": "last", "output_stride": 32,
                "training_protocol": "full_train", "seed": 3407,
                "distill_weight": 0.1 if phase == "zoom-distill" else 0.0}
    for train in trains:
        for field, value in required.items():
            if train[field] != value:
                raise ValueError(f"{phase} requires {field}={value}")
    if phase == "zoom-distill":
        first, second = trains
        if not all(train.get("match_teacher_training") for train in trains):
            raise ValueError("zoom-distill requires matching teacher training conditions")
        for field in first:
            if field not in {"generator", "output"} and first[field] != second[field]:
                raise ValueError(f"{phase} students must share the same {field}")
