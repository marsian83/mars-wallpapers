#!/bin/sh
# Usage: render-all.sh [--width W --height H]
cd "$(dirname "$0")"
for n in storm-front phobos-rise heat-ray cowl reaper moth retro-rocket phobos red-weed tracks visor; do python3 -I "$n.py" "$@"; done
