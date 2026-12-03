---
yaml
version: "0.2.0"
generated_at: "2026-11-30"
source_inventory_hash: "workspace_inventory.json"
total_dps: 226
target_phases:
  - phase: 0
    name: "Inspection & Baseline Establishment"
    dp_range: "DP-001..DP-012"
    status: "PENDING"
  - phase: 1
    name: "Core Infrastructure & Provider Enhancements"
    dp_range: "DP-013..DP-060"
    status: "PENDING"
  - phase: 2
    name: "Agent & Checkpoint Engine Upgrades"
    dp_range: "DP-061..DP-090"
    status: "PENDING"
  - phase: 3
    name: "Security, Permissions & Sandboxing"
    dp_range: "DP-091..DP-100"
    status: "PENDING"
  - phase: 4
    name: "MCP Bridge & Tooling"
    dp_range: "DP-101..DP-108"
    status: "PENDING"
  - phase: 5
    name: "Observability & Event Streaming"
    dp_range: "DP-109..DP-113"
    status: "PENDING"
  - phase: 6
    name: "Condensation & Context Management"
    dp_range: "DP-114..DP-117"
    status: "PENDING"
  - phase: 7
    name: "Model Routing"
    dp_range: "DP-118..DP-139"
    status: "PENDING"
  - phase: 8
    name: "Multimodal & Artifact Export"
    dp_range: "DP-140..DP-160"
    status: "PENDING"
  - phase: 9
    name: "Provider Reliability & Cooldowns"
    dp_range: "DP-161..DP-178"
    status: "PENDING"
  - phase: 10
    name: "CLI & Developer Experience"
    dp_range: "DP-179..DP-194"
    status: "PENDING"
  - phase: 11
    name: "Documentation & Knowledge"
    dp_range: "DP-195..DP-208"
    status: "PENDING"
  - phase: 12
    name: "Performance & Cost Optimization"
    dp_range: "DP-209..DP-218"
    status: "PENDING"
  - phase: 13
    name: "Hardening & Release Engineering"
    dp_range: "DP-219..DP-223"
    status: "PENDING"
  - phase: 14
    name: "Final Integration & Release"
    dp_range: "DP-224..DP-226"
    status: "PENDING"
---

# UPGRADE_ROADMAP.md

## BrouteGPT Self-Upgrade Roadmap (DP-001 through DP-226)

This document outlines the complete roadmap for upgrading BrouteGPT from v0.2.0 across 226 Decision Points (DPs), grouped into 15 strategic phases.

## Table of Contents
1. Executive Summary & Goals
2. Phase Breakdown (Phase 0 - Phase 14)
3. Module Ownership & Mapping Matrix
4. Risk Management & Rollback Checkpoints
5. Document Control

---

## 1. Executive Summary & Goals

The BrouteGPT self-upgrade project executes 226 discrete Decision Points (DPs) to evolve the v0.2.0 codebase into a robust, self-healing autonomous coding and routing platform.

### Core Guiding Principles:
- **Atomic Changes:** Each DP represents a single, verifiable change.
- **Invariant Protection:** Protected routing invariants must be validated at every step.
- **Read-Only Phase 0:** No modifications to core/agent Python files during baseline establishment.

---

## 2. Phase Breakdown

### Phase 0: Inspection & Baseline Establishment (DP-001..DP-012)
- **Description:** Workspace inventory, module-to-DP mapping, baseline test execution, protected routing invariant validation and Phase 0 governance artifacts. Read-only with respect to broutegpt_core/ and broutegpt_agent/.
- **Priority:** P0
- **Owner Module:** `broutegpt_agent/dp_orchestrator.py`

### Phase 1: Core Infrastructure & Provider Enhancements (DP-013..DP-060)
- **Description:** Core configuration, provider registry, CLI surface and shared infrastructure hardening for the v0.2.0 baseline.
- **Priority:** P0
- **Owner Module:** `broutegpt_core/config.py`

### Phase 2: Agent & Checkpoint Engine Upgrades (DP-061..DP-090)
- **Description:** Checkpoint manager, shadow-repo/worktree protocol and agent orchestration capability upgrades.
- **Priority:** P1
- **Owner Module:** `broutegpt_agent/checkpoint_manager.py`

### Phase 3: Security, Permissions & Sandboxing (DP-091..DP-100)
- **Description:** Permission model, sandbox enforcement and secret-handling review.
- **Priority:** P1
- **Owner Module:** `broutegpt_agent/permissions.py`

### Phase 4: MCP Bridge & Tooling (DP-101..DP-108)
- **Description:** MCP bridge, tool schemas and external tool integration surface.
- **Priority:** P2
- **Owner Module:** `broutegpt_agent/mcp_bridge.py`

### Phase 5: Observability & Event Streaming (DP-109..DP-113)
- **Description:** Event stream, diagnostics and routing telemetry improvements.
- **Priority:** P2
- **Owner Module:** `broutegpt_agent/event_stream.py`

### Phase 6: Condensation & Context Management (DP-114..DP-117)
- **Description:** Rolling condenser and context-window management refinements.
- **Priority:** P2
- **Owner Module:** `broutegpt_agent/condenser.py`

### Phase 7: Model Routing (DP-118..DP-139)
- **Description:** Model routing pipeline: router.py and router_adapter.py extension, provider selection, cooldown handling and zero-retirement guarantees.
- **Priority:** P0
- **Owner Module:** `broutegpt_core/router.py`

### Phase 8: Multimodal & Artifact Export (DP-140..DP-160)
- **Description:** Multimodal chatbot pipeline and multi-format artifact exporters.
- **Priority:** P1
- **Owner Module:** `broutegpt_core/exporters.py`

### Phase 9: Provider Reliability & Cooldowns (DP-161..DP-178)
- **Description:** Provider reliability, cooldown policy and free-model cache protection.
- **Priority:** P1
- **Owner Module:** `broutegpt_core/router.py`

### Phase 10: CLI & Developer Experience (DP-179..DP-194)
- **Description:** CLI ergonomics, headless/piping modes and developer tooling scripts.
- **Priority:** P2
- **Owner Module:** `broutegpt_core/cli.py`

### Phase 11: Documentation & Knowledge (DP-195..DP-208)
- **Description:** Documentation refresh, runbooks and knowledge-base consolidation.
- **Priority:** P2
- **Owner Module:** `broutegpt_core/sources.py`

### Phase 12: Performance & Cost Optimization (DP-209..DP-218)
- **Description:** Latency, token-efficiency and cost optimization passes.
- **Priority:** P3
- **Owner Module:** `broutegpt_core/router.py`

### Phase 13: Hardening & Release Engineering (DP-219..DP-223)
- **Description:** Release engineering, packaging, CI hardening and rollback rehearsal.
- **Priority:** P3
- **Owner Module:** `broutegpt_agent/dp_orchestrator.py`

### Phase 14: Final Integration & Release (DP-224..DP-226)
- **Description:** Final end-to-end integration, regression sign-off and release cut.
- **Priority:** P3
- **Owner Module:** `broutegpt_agent/dp_orchestrator.py`

---

## 3. Module Ownership & Mapping Matrix

Derived from `module_dp_map.json`:

| Module Path | Category | Status | Assigned DP Range |
|-------------|----------|--------|-------------------|
| `broutegpt_agent/__init__.py` | agent | EXTEND | DP-061 .. DP-090 |
| `broutegpt_agent/checkpoint_manager.py` | agent | EXTEND | DP-061 .. DP-090 |
| `broutegpt_agent/cli_runner.py` | agent | EXTEND | DP-061 .. DP-090 |
| `broutegpt_agent/code_editor.py` | agent | EXTEND | DP-061 .. DP-090 |
| `broutegpt_agent/condenser.py` | agent | EXTEND | DP-061 .. DP-090 |
| `broutegpt_agent/dp_orchestrator.py` | agent | EXTEND | DP-061 .. DP-090 |
| `broutegpt_agent/event_stream.py` | agent | EXTEND | DP-061 .. DP-090 |
| `broutegpt_agent/hook_engine.py` | agent | EXTEND | DP-061 .. DP-090 |
| `broutegpt_agent/input_inspector.py` | agent | EXTEND | DP-061 .. DP-090 |
| `broutegpt_agent/mcp_bridge.py` | agent | EXTEND | DP-061 .. DP-090 |
| `broutegpt_agent/permissions.py` | agent | EXTEND | DP-061 .. DP-090 |
| `broutegpt_agent/repo_map.py` | agent | EXTEND | DP-061 .. DP-090 |
| `broutegpt_agent/router_adapter.py` | agent | EXTEND | DP-118 .. DP-139 |
| `broutegpt_agent/subagent.py` | agent | EXTEND | DP-061 .. DP-090 |
| `broutegpt_agent/terminal_executor.py` | agent | EXTEND | DP-061 .. DP-090 |
| `broutegpt_agent/tool_schemas.py` | agent | EXTEND | DP-061 .. DP-090 |
| `broutegpt_core/__init__.py` | core | EXTEND | DP-013 .. DP-060 |
| `broutegpt_core/cli.py` | core | EXTEND | DP-013 .. DP-060 |
| `broutegpt_core/config.py` | core | EXTEND | DP-013 .. DP-060 |
| `broutegpt_core/exporters.py` | core | EXTEND | DP-013 .. DP-060 |
| `broutegpt_core/router.py` | core | EXTEND | DP-118 .. DP-139 |
| `broutegpt_core/sources.py` | core | EXTEND | DP-013 .. DP-060 |
| `broutegpt.py` | root | KEEP | DP-001 .. DP-012 |
| `fix_regex_escape.py` | root | KEEP | DP-001 .. DP-012 |
| `run_inventory.py` | root | KEEP | DP-001 .. DP-012 |
| `verify_dp1.py` | root | KEEP | DP-001 .. DP-012 |
| `verify_routing_cooldowns.py` | root | KEEP | DP-001 .. DP-012 |
| `tools/compare_provider_debug.py` | scripts | KEEP | DP-001 .. DP-012 |
| `tools/summarize_routing_debug.py` | scripts | KEEP | DP-001 .. DP-012 |
| `workspace/fasta_analyzer/analyze.py` | scripts | KEEP | DP-001 .. DP-012 |
| `workspace/fasta_analyzer/parser.py` | scripts | KEEP | DP-001 .. DP-012 |
| `workspace/tabdisplay/fix_dp3_gradle.py` | scripts | KEEP | DP-001 .. DP-012 |
| `workspace/tabdisplay/fix_dp3_kt.py` | scripts | KEEP | DP-001 .. DP-012 |
| `workspace/tabdisplay/fix_dp5_handler.py` | scripts | KEEP | DP-001 .. DP-012 |
| `workspace/tabdisplay/fix_green_mac.py` | scripts | KEEP | DP-001 .. DP-012 |
| `workspace/tabdisplay/fix_import.py` | scripts | KEEP | DP-001 .. DP-012 |
| `workspace/tabdisplay/patch_green_screen.py` | scripts | KEEP | DP-001 .. DP-012 |
| `workspace/tabdisplay/patch_sc.py` | scripts | KEEP | DP-001 .. DP-012 |
| `workspace/tabdisplay/patch_shim.py` | scripts | KEEP | DP-001 .. DP-012 |
| `workspace/tabdisplay/tabdisplay.py` | scripts | KEEP | DP-001 .. DP-012 |
| `workspace/tabdisplay/verify_dp1.py` | scripts | KEEP | DP-001 .. DP-012 |
| `workspace/tabdisplay/verify_dp2.py` | scripts | KEEP | DP-001 .. DP-012 |
| `workspace/tabdisplay/verify_dp3.py` | scripts | KEEP | DP-001 .. DP-012 |
| `workspace/tabdisplay/verify_dp4.py` | scripts | KEEP | DP-001 .. DP-012 |
| `workspace/tabdisplay/verify_dp5.py` | scripts | KEEP | DP-001 .. DP-012 |
| `tests/test_build_tool_prompt_modes.py` | tests | KEEP | DP-001 .. DP-012 |
| `tests/test_provider_routing.py` | tests | KEEP | DP-001 .. DP-012 |
| `tests/test_routing_diagnostics.py` | tests | KEEP | DP-001 .. DP-012 |

---

## 4. Risk Management & Rollback Checkpoints

- **Git Shadow Worktrees:** Each DP operates in a isolated shadow branch or worktree managed by `CheckpointManager`.
- **Automatic Rollback:** If any `verify_dp<k>.py` fails, the checkpoint engine automatically rolls back workspace state to the last verified DP.
- **Cache Integrity:** `.free_models_cache.json` is protected against deletion or truncation.

---

## Document Control

- **Generated by:** `generate_roadmap.py` on 2026-11-30
- **Depends on:** `dp_catalog.json`, `module_dp_map.json`
- **Next DP:** DP 8 (DECISION_POINT_STATUS.json & Final Verification)