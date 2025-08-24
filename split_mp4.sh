#!/bin/bash

INPUT_FILE="$1"
OUTPUT_DIR="${2:-frames}"

mkdir -p "$OUTPUT_DIR"

ffmpeg -i "$INPUT_FILE" -q:v 1 "$OUTPUT_DIR/frame_%06d.jpg"
