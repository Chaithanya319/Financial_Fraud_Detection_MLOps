import json
from pathlib import Path

WEIGHT_FILE = Path("models/class_weights.json")

print("=" * 60)
print("CLASS IMBALANCE VALIDATION")
print("=" * 60)

if not WEIGHT_FILE.exists():
    raise FileNotFoundError("Class weights file not found!")

with open(WEIGHT_FILE, "r") as file:
    weights = json.load(file)

print("\nLoaded class weights:")
print(weights)

if "0" not in weights or "1" not in weights:
    raise ValueError("Missing class weights!")

if weights["0"] <= 0 or weights["1"] <= 0:
    raise ValueError("Invalid class weights!")

if weights["1"] <= weights["0"]:
    raise ValueError("Fraud weight should be higher!")

print("\nGenuine class weight: VALID")
print("Fraud class weight: VALID")
print("Fraud weight is higher: YES")

print("\nCLASS IMBALANCE VALIDATION: PASSED")

print("=" * 60)
print("VALIDATION COMPLETED")
print("=" * 60)