#!/bin/sh

cmake -S . -B build && cmake --build build --clean-first && ./build/chum

