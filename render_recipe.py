#!/usr/bin/env python3
"""Render a recipe JSON to WAV via ArrangementRenderer."""
import asyncio
import json
import sys
from pathlib import Path

from server.recipe import Recipe
from server.arrangement_renderer import ArrangementRenderer


async def main():
    recipe_path = sys.argv[1] if len(sys.argv) > 1 else "output/dashboard_recipes/deep_minimal.json"
    data = json.loads(Path(recipe_path).read_text())
    recipe = Recipe(**data)

    renderer = ArrangementRenderer()
    print(f"Rendering {recipe_path} ({len(recipe.sections)} sections, {recipe.globals.bpm} BPM)...")

    result = await renderer.render_full(recipe)
    print(f"Done: {result.file_path}")
    print(f"  Duration: {result.duration_sec:.1f}s")
    print(f"  Peak: {result.peak_db:.1f} dB")
    renderer.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
