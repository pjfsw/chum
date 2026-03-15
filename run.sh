#!/bin/sh

cmake -S . -B build && cmake --build build --clean-first && cd build && ./chum

