#!/bin/sh
set -eu
cd "$(dirname "$0")"
npm ci
dest=../../static/vendor
mkdir -p "$dest/images"
cp node_modules/leaflet/dist/leaflet.js node_modules/leaflet/dist/leaflet.css "$dest/"
cp node_modules/leaflet/dist/images/*.png "$dest/images/"
cp node_modules/leaflet/LICENSE "$dest/leaflet.LICENSE.txt"
cp node_modules/three/LICENSE "$dest/three.LICENSE.txt"
node_modules/.bin/esbuild viewer.js --bundle --minify --format=iife --global-name=Room3D --outfile="$dest/room.js"
