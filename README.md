# AIventure

A text adventure with a deterministic game engine and a local LLM as
narrator and content generator. The engine owns the rules: world grid,
combat, inventory, quests, economy, time, and a Virtual DM that moves
events through the world whether you act or not. The model writes prose
and proposes content (locations, NPCs, quests, meals); everything it
proposes is validated, sanitized, and capped by the engine before it
touches game state.

It is designed for small local models. When a model returns damaged
JSON, the engine repairs it locally; when that is not enough, it retries
with the exact error; when the model or server fails outright, it falls
back to deterministic procedural content. The game never blocks on the
model, and transport errors never appear as narration.

## Requirements

- Python 3.11+
- Any OpenAI-compatible chat completions endpoint:
  - **LM Studio** (default assumption, `http://localhost:1234`)
  - **Ollama** via its OpenAI-compatible endpoint
    (`http://localhost:11434`, the engine appends `/v1/...`)
  - llama.cpp server, vLLM, or anything else speaking the same API

Small models are the target. Known reasonable choices:
`ibm/granite-4-h-tiny` (current default), `qwen3:0.6b` (Helm default),
Qwen2.5-Coder 1.5B, or any 1–8B instruct model. Bigger models write
better prose; the engine does not need them to function.

## Quick start

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Point at your model server (defaults shown)
export OLLAMA_URL=http://localhost:1234        # LM Studio
# export OLLAMA_URL=http://localhost:11434     # Ollama
export OLLAMA_MODEL=ibm/granite-4-h-tiny

python cli.py
```

Configuration lives in `config.py` (pydantic-settings, `.env` supported).
The `OLLAMA_*` names are historical; they configure any
OpenAI-compatible endpoint.

## How to play

Movement `go north` / `n`, `look`, `map`, `examine <thing>`,
`talk <npc>`, `ask <npc> about <topic>`, `pick/drop/equip/use <item>`,
`enter <building>`, `shop`, `buy/sell <item>`, `cook`, `hunt`, `forage`,
`status`, `inv`, `save`, `load`, `help`, `quit`. Anything else you type
is treated as a free-form action and handed to the Virtual DM, which
narrates the outcome and applies bounded game effects. Each location
prints three suggested actions (`Try: ...`) so you never need the full
command list to start playing.

The world is hierarchical (world → regions → districts/buildings →
rooms), locations are generated as you explore, NPCs keep a memory of
you, and regional events (storms, festivals, bandits) modify stamina,
danger, and prices while they last. Saves are JSON files in `saves/`.

## Web terminal and Docker

```bash
docker build -t aiventure .
docker run -p 8080:8080 \
  -e OLLAMA_URL=http://host.docker.internal:1234 \
  -e OLLAMA_MODEL=ibm/granite-4-h-tiny \
  aiventure
```

Open `http://localhost:8080`. The same port serves the UI and the
WebSocket (`/ws`).

## Helm

A chart lives in `helm/` (single replica, PVC for saves/stories,
optional Traefik ingress). It assumes an in-cluster Ollama by default;
override `ollama.url` and `ollama.model` in values for LM Studio or any
other endpoint:

```bash
helm install aiventure ./helm \
  --set ollama.url=http://ollama.ollama.svc.cluster.local:11434 \
  --set ollama.model=qwen3:0.6b
```

## Architecture

```
cli.py               terminal UI, command registry, affordance hints
web_terminal.py      browser terminal (aiohttp + pexpect), port 8080
config.py            settings (env / .env)
src/
  models.py          pydantic game state: world, characters, items, quests
  ai_provider.py     OpenAI-compatible client; failures raise, never narrate
  json_repair.py     tolerant parser for small-model JSON damage
  utils.py           spinner, colors, parse_llm_json entry point
  playtest.py        automated playtest with a mock provider (no LLM needed)
  engine/
    base.py          generation pipeline: repair → feedback retry → fallback
    fallbacks.py     deterministic procedural content for every prompt shape
    world_gen.py     world, regions, locations, dungeons, interiors
    dm.py            Virtual DM: tension, events, free-form actions
    quests.py        fetch and dynamic quests
    npc.py           NPC memory, rumors, lore, services
    inventory.py     items, crafting, economy
    combat.py        turn-based combat
    activities.py    cooking, hunting, foraging, item-on-feature puzzles
    persistence.py   JSON save/load
tests/               unit tests for JSON repair and generation resilience
```

Generation pipeline, in order: the model answers → `json_repair`
fixes fences, prose wrapping, single quotes, unquoted keys, Python
literals, trailing commas, comments, and truncated structures →
expected keys and validators are checked → on failure the model gets
the exact problem and is asked for corrected JSON only (max 3 attempts)
→ on exhaustion, `fallbacks.py` produces playable content and any
partial model output is merged into it.

## Development

```bash
pip install pytest
python -m pytest tests -q

# Full automated playtest against a mock provider, no model server needed:
PYTHONPATH=.:src python src/playtest.py
```

The playtest drives a scripted session (world creation, movement,
quests, combat, cooking, save/load) and prints a bug report. It is the
fastest way to check engine changes without a model.
