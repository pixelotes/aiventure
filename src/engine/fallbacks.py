"""Deterministic procedural fallbacks for LLM content generation.

When a small local model cannot produce usable JSON after retries (or the
server is down), the game still needs a world, a location, a quest, a meal.
These templates provide playable content for every shape the engine asks
for, chosen deterministically from the prompt so the same failure produces
the same content instead of reshuffling on every call.

The LLM is the narrator and content garnish; the engine must never block
on it.  Anything generated here is deliberately plain but coherent, and
the regular sanitizers and enum coercion still run on top of it.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List

_WORLD_NAMES = ["Emberfall", "Thornmere", "Ashenvale", "Gloamreach", "Ravenmoor"]
_LOCATION_NAMES = [
    "The Old Crossroads", "Mossy Hollow", "The Broken Milestone",
    "Windswept Clearing", "The Sunken Lane", "Crow's Perch",
]
_NPC_NAMES = ["Marta", "Old Fenwick", "Sister Alba", "Tommin", "Wren"]
_QUEST_ITEMS = ["a sealed letter", "a brass key", "a bundle of herbs", "a lost signet ring"]


def _pick(prompt: str, options: List[str], salt: str = "") -> str:
    digest = hashlib.sha256((salt + prompt).encode("utf-8")).digest()
    return options[digest[0] % len(options)]


def _quoted(prompt: str, pattern: str) -> str:
    match = re.search(pattern, prompt)
    return match.group(1) if match else ""


def _count(prompt: str, pattern: str, default: int) -> int:
    match = re.search(pattern, prompt)
    return max(1, min(6, int(match.group(1)))) if match else default


def _location(prompt: str, name: str = "") -> Dict[str, Any]:
    name = name or _pick(prompt, _LOCATION_NAMES, "loc")
    return {
        "name": name,
        "description": (
            f"{name} is quiet in a way that feels deliberate. Old tracks "
            "cross the ground and the air smells of rain that has not fallen yet."
        ),
        "short_description": "A quiet place with old tracks.",
        "general_type": "clearing",
        "atmosphere": "still and watchful",
        "notable_features": [
            {"name": "Weathered Marker Stone",
             "description": "A marker stone worn smooth, its carving long gone."},
            {"name": "Old Campfire Ring",
             "description": "Cold ashes ringed by stones. Someone rested here recently."},
        ],
        "buildings": [],
        "npc": None,
    }


def procedural_fallback(prompt: str) -> Dict[str, Any]:
    """Return playable content matching the shape a prompt asked for."""
    text = prompt.lower()

    if "'levels'" in text or '"levels"' in text or "level dungeon" in text:
        depth = _count(prompt, r"(\d+)-level dungeon", 2)
        theme = _quoted(prompt, r"dungeon called '([^']+)'") or "Forgotten Depths"
        levels = []
        for index in range(depth):
            final = index == depth - 1
            level = _location(prompt, f"{theme} — Level {index + 1}")
            level["general_type"] = "cave"
            level["enemy"] = None if final else {
                "name": "Cave Scavenger",
                "description": "A lean, hungry thing that nests in the dark.",
            }
            levels.append(level)
        return {"levels": levels}

    if "'floors'" in text or '"floors"' in text or "generate the interior" in text:
        floors = _count(prompt, r"has (\d+) floor", 1)
        building = _quoted(prompt, r"interior of '([^']+)'") or "The Old House"
        result = []
        for index in range(floors):
            floor = _location(prompt, building if index == 0 else f"{building} — Floor {index + 1}")
            floor["general_type"] = "clearing"
            floor["npcs"] = []
            result.append(floor)
        return {"floors": result}

    if "optional_regions" in text or "high-level details for a new fantasy world" in text:
        name = _pick(prompt, _WORLD_NAMES, "world")
        return {
            "name": name,
            "description": f"{name} is a land of old roads, older grudges, and places the maps leave blank.",
            "theme": "classic fantasy",
            "lore_summary": f"Once united, {name} splintered when its last high king vanished. The roads remember.",
            "quest_name": "The Vanished King",
            "quest_description": "Follow the old roads and learn what became of the last high king.",
            "player_background": "You grew up on stories of the old kingdom and finally ran out of reasons to stay home.",
            "starter_region_type": "Greenhollow Village",
            "goal_region_type": "The Sunken Citadel",
            "optional_regions": [
                {"name": "Port of Grey Tides", "region_type": "port_city",
                 "description": "A harbor town that trades in salt, rope, and rumors.",
                 "connected_to": "start"},
                {"name": "Ruins of the Bell Tower", "region_type": "ancient_ruins",
                 "description": "A tower with no bell that still tolls on windless nights.",
                 "connected_to": "boundary"},
                {"name": "The Ashen Fields", "region_type": "wilderness",
                 "description": "Black fields where nothing grows and everything is remembered.",
                 "connected_to": "goal"},
            ],
        }

    if "quest_type" in text and "quest encounter" in text:
        npc = _pick(prompt, _NPC_NAMES, "quest-npc")
        item = _pick(prompt, _QUEST_ITEMS, "quest-item")
        return {
            "quest_type": "fetch",
            "name": "A Small Favor",
            "description": f"{npc} needs {item} recovered and is willing to pay.",
            "npc_name": npc,
            "npc_description": "A local with more worries than coin.",
            "npc_role": "quest_giver",
            "objective_description": f"Recover {item} and bring it back.",
            "item_name": item.removeprefix("a ").title(),
            "item_description": "Worth more to its owner than to anyone else.",
            "target_location_hint": "Search the notable places nearby.",
            "reward_gold": 20,
            "reward_xp": 50,
        }

    if "fetch quest" in text or ("item_name" in text and "location_hint" in text):
        item = _pick(prompt, _QUEST_ITEMS, "fetch-item")
        return {
            "name": "A Small Favor",
            "description": f"Recover {item} and return it to its owner.",
            "item_name": item.removeprefix("a ").title(),
            "item_description": "Worth more to its owner than to anyone else.",
            "location_hint": "Search the notable places nearby.",
        }

    if "'summary'" in text and "sentiment" in text:
        return {"summary": "A brief, ordinary exchange.", "sentiment": 0.0}

    if "'trigger'" in text and "plot shift" in text:
        return {"trigger": False, "name": "", "description": "",
                "scope": "global", "duration_days": 1}

    if "choose one action" in text and "dungeon master" in text:
        return {
            "action": "premonition",
            "description": "A cold wind moves through the place, though nothing else stirs.",
            "npc_name": None,
            "npc_description": None,
            "event_name": None,
            "dm_note": "Procedural fallback: quiet omen, no state change.",
        }

    if "new_name" in text:
        return {
            "new_name": "The Changed Place",
            "new_description": "The place bears the mark of what happened here.",
            "state_tag": "changed",
        }

    if "freeform dm command" in text or '"narrative"' in text:
        return {
            "narrative": "You act, and the world answers with silence. Nothing obvious changes.",
            "effects": [],
        }

    if "cooking at a campfire" in text or "heal_amount" in text:
        return {
            "name": "Trail Stew",
            "description": "Simple, hot, and better than it has any right to be.",
            "effects": [{"stat": "stamina", "bonus": 1, "duration_minutes": 60}],
            "heal_amount": 10,
        }

    if "outcome_description" in text:
        return {
            "success": False,
            "outcome_description": "Nothing happens. Perhaps a different approach would work.",
            "new_exit_direction": None,
            "new_exit_description": None,
        }

    if "combine '" in text or ("item_type" in text and "rarity" in text):
        return {
            "name": "Makeshift Tool",
            "description": "Roughly joined, but it might serve.",
            "item_type": "tool",
            "value": 10,
            "rarity": "common",
        }

    # Locations, sub-levels, districts and anything else: a playable place.
    return _location(prompt)
