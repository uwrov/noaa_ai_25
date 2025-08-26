#!/bin/bash

INPUT_PREFIX="$1"
OUTPUT_FILE="${2:-output.mp4}"

ffmpeg -framerate 30 -pattern_type glob -i "${INPUT_PREFIX}_*.png" -c:v libx264 -pix_fmt yuv420p $OUTPUT_FILE
