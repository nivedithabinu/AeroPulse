import json
import random

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKLIST_PATH = ROOT / "data" / "checklists" / "engine_inspection_checklists.json"
OUT_PATH = ROOT / "data" / "lora_train.jsonl"

SENSORS = ["s2_roll_mean", "s3_roll_mean", "s4_roll_mean", "s9_roll_mean", "s11_roll_mean", "s15_roll_mean",]

def status_from_rul(rul: float) -> str:
    if rul<25:
        return "CRITICAL"
    if rul<50:
        return "WARNING"
    
    return "NORMAL"

def action_window(status: str) -> str:
    if status=="CRITICAL":
        return "Immediate grounding required: complete inspection before next dispatch."
    if status=="WARNING":
        return "Schedule maintenance within the next 10–15 flight cycles."
    
    return "No immediate action required: continue routine telemetry monitoring."

def make_example(rng: random.Random, checklists: list[dict]) -> dict:
    band = rng.choice(["CRITICAL", "WARNING", "NORMAL"])
    if band=="CRITICAL":
        rul = round(rng.uniform(2.0, 24.5), 1)
    elif band=="WARNING":
        rul = round(rng.uniform(25.0, 49.5), 1)
    else:
        rul = round(rng.uniform(50.0, 125.0), 1)
    
    status = status_from_rul(rul)
    top_sensors = rng.sample(SENSORS, k=rng.randint(2,3))
    selected = rng.sample(checklists, k=min(2, len(checklists)))
    
    checklist_lines = []
    for i in selected:
        cid = i.get("id", "CHK-UNK")
        comp = i.get("component", "Engine Component")
        steps = i.get("checklist", [])[:2]
        checklist_lines.append(f"- [{cid}] {comp}: " + "; ".join(steps))
    
    prompt = (
        "Generate a concise aviation maintenance brief from the following telemetry.\n"
        f"Predicted RUL: {rul} cycles\n"
        f"Triage Status: {status}\n"
        f"Top SHAP Drivers: {', '.join(top_sensors)}\n"
        "Retrieved Checklists:\n" + "\n".join(checklist_lines)
    )
    
    actions = []
    for i in selected:
        cid = i.get("id", "CHK-UNK")
        comp = i.get("component", "Engine Component")
        first_step = i.get("checklist", ["Inspect component per AMM."])[0]
        actions.append(f"  - [{cid}] {comp}: {first_step}")

    completion = (
        f"Severity: {status} ({rul} cycles remaining)\n"
        f"Root Cause Drivers: {', '.join(top_sensors)}\n"
        "Immediate Actions:\n"
        + "\n".join(actions)
        + f"\nDispatch Guidance: {action_window(status)}"
    )
    
    return {"prompt": prompt, "completion": completion}

def main():
    rng = random.Random(42)
    with CHECKLIST_PATH.open("r", encoding="utf-8") as f:
        checklists = json.load(f)

    if isinstance(checklists, dict):
        checklists = checklists.get("checklists", checklists.get("documents", []))

    examples = [make_example(rng, checklists) for _ in range(180)]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for i in examples:
            f.write(json.dumps(i) + "\n")

    print(f"Wrote {len(examples)} training examples to {OUT_PATH}")

if __name__ == "__main__":
    main()