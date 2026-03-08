def rule_based_risk(features):
    """
    Assign danger points based on what was detected.
    More points = higher risk.
    """
    fire_detected   = features[0]
    fire_conf       = features[1]
    weapon_detected = features[2]
    weapon_conf     = features[3]
    mask_type       = features[4]
    fight_detected  = features[6]
    is_night        = features[9]
    is_weekend      = features[10]

    score = 0

    # ── Assign points ──────────────────────────────────────
    if weapon_detected:
        score += 50               # Highest threat
        score += weapon_conf * 10 # More confident = more points

    if fire_detected:
        score += 40
        score += fire_conf * 10

    if fight_detected:
        score += 30

    if mask_type == 2:   # Suspicious mask (balaclava)
        score += 20
    elif mask_type == 0: # No mask — slightly more identifiable
        score += 0

    if is_night:
        score += 10  # Nighttime = higher risk

    if is_weekend:
        score += 5   # Weekends = more incidents statistically

    # ── Thresholds ─────────────────────────────────────────
    if score >= 55:
        return {'risk_level': 'High Risk',   'score': score, 'alert': True}
    elif score >= 25:
        return {'risk_level': 'Medium Risk', 'score': score, 'alert': False}
    else:
        return {'risk_level': 'Low Risk',    'score': score, 'alert': False}
