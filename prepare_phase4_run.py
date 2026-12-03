import json
from pathlib import Path

root = Path.home() / "broutegpt_playground"
state_dir = root / ".broutegpt"
state_dir.mkdir(parents=True, exist_ok=True)

goal_text = (
    "Phase 4 (DP-101..DP-108): Upgrade MCP bridge & tooling across "
    "broutegpt_agent/mcp_bridge.py and broutegpt_agent/tool_schemas.py "
    "(transport timeout/lifecycle handling, hydrated MCP tool schema exposure "
    "without mutating AGENT_TOOL_SPECS, and unittest verification in verify_dp165_168.py)."
)

# Ensure .broutegpt/settings.json permits headless python3 verification in --resume
settings_path = state_dir / "settings.json"
settings = {}
if settings_path.is_file():
    try:
        loaded = json.loads(settings_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            settings = loaded
    except Exception:
        settings = {}

allowed = settings.get("allowed_commands")
if not isinstance(allowed, list):
    allowed = []
for cmd in ("python3 *", "/opt/homebrew/opt/python@3.15/bin/python3.15 *"):
    if cmd not in allowed:
        allowed.append(cmd)
settings["allowed_commands"] = allowed
settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

# Seed dp_plan.json with top-level "dps" list for DP 165..DP 168
plan_path = root / "dp_plan.json"
plan_data = {
    "goal": goal_text,
    "dps": [
        {
            "id": "DP 165",
            "roadmap_ref": "DP-101..DP-103",
            "title": "Hydrated MCP tool schema builder and non-mutating schema merger",
            "target_files": ["broutegpt_agent/mcp_bridge.py", "broutegpt_agent/tool_schemas.py"],
            "status": "pending",
        },
        {
            "id": "DP 166",
            "roadmap_ref": "DP-104..DP-105",
            "title": "StdioMCPClient read timeout guard and safe stderr teardown",
            "target_files": ["broutegpt_agent/mcp_bridge.py"],
            "status": "pending",
        },
        {
            "id": "DP 167",
            "roadmap_ref": "DP-106..DP-107",
            "title": "MCP tool error/content normalization and registry health reporting",
            "target_files": ["broutegpt_agent/mcp_bridge.py", "broutegpt_agent/tool_schemas.py"],
            "status": "pending",
        },
        {
            "id": "DP 168",
            "roadmap_ref": "DP-108",
            "title": "Standard-library unittest verification script verify_dp165_168.py",
            "target_files": ["verify_dp165_168.py"],
            "status": "pending",
        },
    ],
}
plan_path.write_text(json.dumps(plan_data, indent=2) + "\n", encoding="utf-8")

# Sync goal across condenser_state.json, build_report.json, and events.jsonl if present
for json_name in ("condenser_state.json", "build_report.json"):
    p = state_dir / json_name
    if p.is_file():
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                obj["goal"] = goal_text
                p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass

events_path = state_dir / "events.jsonl"
if events_path.is_file():
    updated_lines = []
    for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
            if isinstance(ev, dict) and ev.get("kind") == "goal":
                ev["goal"] = goal_text
                line = json.dumps(ev, ensure_ascii=False)
        except Exception:
            pass
        updated_lines.append(line)
    events_path.write_text("\n".join(updated_lines) + ("\n" if updated_lines else ""), encoding="utf-8")

print("Prepared Phase 4 setup at", root)

