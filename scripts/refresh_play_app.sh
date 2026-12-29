#!/bin/bash
# Refresh code in an existing play-app build context. The piles stay; build_play_app.py makes them.
# usage: refresh_play_app.sh CONTEXT
set -e
cd "$(dirname "$0")/.."
three=$(mktemp -d)
cp "$1"/src/so101/play/page/three/* "$three"
rm -rf "$1/src"
git archive HEAD src | tar -x -C "$1"
mkdir -p "$1/src/so101/play/page/three"
cp "$three"/* "$1/src/so101/play/page/three"
cp deploy/play/Dockerfile deploy/play/serve.py "$1"
chmod -R a+rX "$1"
rm -r "$three"
