import datetime

def build_feature_vector(fire_result, weapon_result, mask_result,
                         fight_result, timestamp=None):
    """
    Combines all model outputs + time into a single list of numbers.
    This list is the 'input' to the final risk classifier.
    """
    if timestamp is None:
        timestamp = datetime.datetime.now()

    # ── Time features ──────────────────────────────────────
    hour        = timestamp.hour            # 0–23
    day_of_week = timestamp.weekday()       # 0=Monday, 6=Sunday
    month       = timestamp.month           # 1–12

    is_night     = 1 if (hour >= 22 or hour <= 5) else 0
    is_weekend   = 1 if day_of_week >= 5 else 0
    is_rush_hour = 1 if hour in [7, 8, 9, 17, 18, 19] else 0

    # ── Build the feature list ──────────────────────────────
    features = [
        # --- Fire model outputs ---
        1 if fire_result['fire_detected'] else 0,   # Feature 0: fire detected?
        fire_result['confidence'],                   # Feature 1: how confident?

        # --- Weapon model outputs ---
        1 if weapon_result['weapon_detected'] else 0, # Feature 2: weapon detected?
        weapon_result['confidence'],                   # Feature 3: how confident?

        # --- Mask model outputs ---
        mask_result['mask_type'],    # Feature 4: 0=no mask, 1=medical, 2=suspicious
        mask_result['confidence'],   # Feature 5: how confident?

        # --- Fight model outputs ---
        1 if fight_result['fight_detected'] else 0, # Feature 6: fight detected?
        fight_result['confidence'],                  # Feature 7: how confident?

        # --- Time features ---
        hour,          # Feature 8:  raw hour (0–23)
        is_night,      # Feature 9:  is it nighttime? (0 or 1)
        is_weekend,    # Feature 10: is it the weekend? (0 or 1)
        is_rush_hour,  # Feature 11: rush hour? (0 or 1)
        month          # Feature 12: which month? (1–12)
    ]

    return features  # A list of 13 numbers


