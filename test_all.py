import os
import random
from main import analyze_image

def get_random_image(folder):
    """Automatically gets a random valid image from a folder"""
    if not os.path.exists(folder):
        print(f"  ⚠️  Folder not found: {folder}")
        return None
    files = [f for f in os.listdir(folder)
             if f.endswith(('.jpg', '.jpeg', '.png'))]
    if not files:
        print(f"  ⚠️  No images found in: {folder}")
        return None
    return os.path.join(folder, random.choice(files))


print("=" * 60)
print("       🧪 FULL SYSTEM TEST — ALL SCENARIOS")
print("=" * 60)

# ── TEST 1: Fire only ─────────────────────────────────────────
print("\n📌 TEST 1: Fire image (expect: High Risk)")
print("-" * 60)
img = get_random_image('datasets/fire/val/fire/')
if img:
    analyze_image(img)

# ── TEST 2: No fire (normal scene) ───────────────────────────
print("\n📌 TEST 2: No fire image (expect: Low Risk)")
print("-" * 60)
img = get_random_image('datasets/fire/val/no_fire/')
if img:
    analyze_image(img)

# ── TEST 3: Aggressive/fight pose ────────────────────────────
print("\n📌 TEST 3: Aggressive pose (expect: Medium or High Risk)")
print("-" * 60)
img = get_random_image('datasets/poses/val/aggressive/')
if img:
    analyze_image(img)

# ── TEST 4: Normal/calm pose ─────────────────────────────────
print("\n📌 TEST 4: Normal calm pose (expect: Low Risk)")
print("-" * 60)
img = get_random_image('datasets/poses/val/normal/')
if img:
    analyze_image(img)

# ── TEST 5: Suspicious mask ───────────────────────────────────
print("\n📌 TEST 5: Suspicious mask (expect: Medium Risk)")
print("-" * 60)
img = get_random_image('datasets/mask/val/suspicious_mask/')
if img:
    analyze_image(img)

# ── TEST 6: Medical mask ──────────────────────────────────────
print("\n📌 TEST 6: Medical mask (expect: Low Risk)")
print("-" * 60)
img = get_random_image('datasets/mask/val/medical_mask/')
if img:
    analyze_image(img)

# ── TEST 7: No mask ───────────────────────────────────────────
print("\n📌 TEST 7: No mask / normal face (expect: Low Risk)")
print("-" * 60)
img = get_random_image('datasets/mask/val/no_mask/')
if img:
    analyze_image(img)

# ── SUMMARY ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("✅ All tests complete!")
print("=" * 60)
print("""
Expected results summary:
  Test 1 — Fire image       → 🔴 High Risk
  Test 2 — No fire          → 🟢 Low Risk
  Test 3 — Aggressive pose  → 🟡 Medium or 🔴 High Risk
  Test 4 — Calm pose        → 🟢 Low Risk
  Test 5 — Suspicious mask  → 🟡 Medium Risk
  Test 6 — Medical mask     → 🟢 Low Risk
  Test 7 — No mask          → 🟢 Low Risk
""")