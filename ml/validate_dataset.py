#!/usr/bin/env python3
"""Valida el dataset JSONL de Vekthor-1 antes de entrenar en GPU (Colab / CI)."""
import json
import sys
from pathlib import Path

DATASET_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "dataset" / "vekthor1_train.jsonl"

def main() -> None:
    if not DATASET_PATH.exists():
        print(f"ERROR: No existe {DATASET_PATH}", file=sys.stderr)
        sys.exit(1)

    lines = [l for l in DATASET_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    seen_users: set[str] = set()
    errors: list[str] = []

    for idx, line in enumerate(lines, 1):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"Línea {idx}: JSON inválido ({e})")
            continue

        msgs = obj.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 3:
            errors.append(f"Línea {idx}: 'messages' debe tener al menos system, user y assistant")
            continue

        roles = [m.get("role") for m in msgs]
        if roles[0] != "system" or "user" not in roles or "assistant" not in roles:
            errors.append(f"Línea {idx}: roles inválidos {roles}")
            continue

        user_txt = next((m.get("content", "").strip() for m in msgs if m.get("role") == "user"), "")
        asst_txt = next((m.get("content", "").strip() for m in msgs if m.get("role") == "assistant"), "")
        if len(user_txt) < 4 or len(asst_txt) < 12:
            errors.append(f"Línea {idx}: contenido demasiado corto")
        if user_txt.lower() in seen_users:
            errors.append(f"Línea {idx}: prompt de usuario duplicado -> {user_txt[:50]}")
        seen_users.add(user_txt.lower())

    if errors:
        print("FALLÓ VALIDACIÓN DEL DATASET:", file=sys.stderr)
        for err in errors:
            print(" -", err, file=sys.stderr)
        sys.exit(1)

    print(f"OK: {len(lines)} ejemplos válidos y únicos listos para QLoRA en {DATASET_PATH.name}")

if __name__ == "__main__":
    main()
