import datetime
from fire_model      import predict_fire
from weapon_model    import predict_weapon
from mask_model      import predict_mask
from fight_model     import predict_fight
from feature_builder import build_feature_vector
from risk_classifier import rule_based_risk

def analyze_image(image_path):
    print(f'\n🔍 Analyzing: {image_path}')
    print('─' * 50)

    # ── Step 1: Run all 4 sub-models ──────────────────────
    print('Checking for fire...')
    fire_result   = predict_fire(image_path)

    print('Checking for weapons...')
    weapon_result = predict_weapon(image_path)

    print('Analyzing mask...')
    mask_result   = predict_mask(image_path)

    print('Analyzing body posture...')
    fight_result  = predict_fight(image_path)

    # ── Step 2: Capture timestamp ──────────────────────────
    now = datetime.datetime.now()

    # ── Step 3: Build feature vector ───────────────────────
    features = build_feature_vector(
        fire_result, weapon_result, mask_result, fight_result, now
    )

    # ── Step 4: Get risk level ─────────────────────────────
    risk = rule_based_risk(features)

    # ── Step 5: Print report ───────────────────────────────
    print('\n📊 DETECTION RESULTS:')
    print(f"  🔥 Fire:   {'YES ⚠️' if fire_result['fire_detected'] else 'No '} "
          f"(confidence: {fire_result['confidence']})")
    print(f"  🔫 Weapon: {'YES ⚠️' if weapon_result['weapon_detected'] else 'No '} "
          f"(confidence: {weapon_result['confidence']})")
    print(f"  😷 Mask:   {mask_result['mask_label']} "
          f"(confidence: {mask_result['confidence']})")
    print(f"  👊 Fight:  {'YES ⚠️' if fight_result['fight_detected'] else 'No '} "
          f"(confidence: {fight_result['confidence']})")
    print(f"  🕐 Time:   {now.strftime('%Y-%m-%d %H:%M:%S')}")

    emoji = {'Low Risk': '🟢', 'Medium Risk': '🟡', 'High Risk': '🔴'}
    print(f"\n{emoji[risk['risk_level']]} RISK LEVEL: {risk['risk_level']}"
          f" (Score: {risk['score']})")

    if risk['alert']:
        print('⚠️  ALERT! Sending notification to security team!')

    return {
        'timestamp':  now.isoformat(),
        'image':      image_path,
        'detections': {
            'fire':   fire_result,
            'weapon': weapon_result,
            'mask':   mask_result,
            'fight':  fight_result
        },
        'features': features,
        'risk':     risk
    }

# ── Run it ────────────────────────────────────────────────────
if __name__ == '__main__':
    
    # Examples:
    result = analyze_image('datasets/fire/val/fire/fire.669.png')
    #result = analyze_image('datasets/poses/val/aggressive/images496.jpg')
    #result = analyze_image('datasets/mask/val/suspicious_mask/OIP-13-_webp.rf.0efba95e3641137b79febbfdee9992ff.jpg')
    #result = analyze_image('datasets/poses/val/aggressive/images464.jpg')