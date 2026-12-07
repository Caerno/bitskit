#!/bin/sh
# the drop-in zip from the git index (what is committed or staged): unpack it into a folder named bitskitten
set -e
cd "$(dirname "$0")/.."
T=$(git write-tree)
git archive --format=zip --prefix=bitskitten/ -o "${1:-download/bitskitten.zip}" "$T" __init__.py _deps.py _sink.py bandit.py \
    classes.py codegraph.py facts.py input.py mcp_server.py metrics.py output.py text.py qa search llm nollm process/__init__.py process/bpmn.py \
    process/examples/*.bpmn process/examples/*.md LICENSE NOTICE
