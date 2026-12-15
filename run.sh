#!/bin/sh
# Build and run chum. Arguments are passed on, e.g.:  ./run.sh objects/aikahead.glb

cmake -S . -B build && cmake --build build --clean-first && ./build/chum "$@"
