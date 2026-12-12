#!/bin/sh
set -e
uv run python -m rppg.face_boxes
uv run python -m rppg.register
uv run python -m rppg.traces
uv run python -m rppg.score
uv run python -m rppg.still_face
uv run python -m rppg.figures
