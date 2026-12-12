VALID_RANGES = {
    "N": (0.0, 200.0, "kg/ha"),
    "P": (0.0, 200.0, "kg/ha"),
    "K": (0.0, 250.0, "kg/ha"),
    "temperature": (-5.0, 55.0, "°C"),
    "humidity": (5.0, 100.0, "%"),
    "ph": (3.0, 10.0, "pH"),
    "rainfall": (0.0, 500.0, "mm"),
}

LABELS_FRIENDLY = {
    "N": "Nitrogen (N)",
    "P": "Phosphorus (P)",
    "K": "Potassium (K)",
    "temperature": "Temperature",
    "humidity": "Humidity",
    "ph": "Soil pH",
    "rainfall": "Rainfall",
}


def validate_inputs(inputs: dict) -> list:
    errors = []
    for key, (low, high, unit) in VALID_RANGES.items():
        val = inputs.get(key)
        if val is None or not (low <= float(val) <= high):
            errors.append(
                f"{LABELS_FRIENDLY[key]} must be between {low} and {high} {unit}."
            )
    return errors


def explain_crop_fit(crop_name: str, inputs: dict, crop_profiles: dict) -> list:
    profile = crop_profiles.get(crop_name, {})
    reasons = []
    for feat, stats in profile.items():
        val = float(inputs[feat])
        q25, q75, mn, mx = stats["q25"], stats["q75"], stats["min"], stats["max"]
        label = LABELS_FRIENDLY[feat]
        if q25 <= val <= q75:
            reasons.append(
                f"**{label} ({val})** sits directly inside the ideal core range ({q25}–{q75})."
            )
        elif mn <= val <= mx:
            reasons.append(
                f"**{label} ({val})** falls within the agronomically tolerated range ({mn}–{mx})."
            )
    if not reasons:
        reasons.append(
            "Recommended based on overall multi-feature similarity across soil and climate parameters."
        )
    return reasons[:4]
