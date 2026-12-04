# Uruchamia po kolei: inspekcja modelu, ekstrakcja splotu, model bitowy, eksport.
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ["inspect_model.py", "extract_conv.py", "bit_model.py", "export.py"]

for s in STEPS:
    print(f"\n=== {s} ===", flush=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, s)], cwd=HERE)
    if r.returncode != 0:
        print(f"BLAD w {s} (kod {r.returncode})")
        sys.exit(r.returncode)
print("\nWszystkie kroki zakonczone poprawnie.")
