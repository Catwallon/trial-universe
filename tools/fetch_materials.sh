#!/usr/bin/env bash
# Downloads the CC0 PBR materials (ambientCG, 2K JPG) used by the terrain into
# assets/materials/<slot>/ (Earth + Mars). ~210 MB. Licence: CC0 1.0 (https://ambientcg.com/).
set -euo pipefail
cd "$(dirname "$0")/.."
dest=assets/materials
mkdir -p "$dest"
# slot      ambientCG asset id
for pair in grass:Grass004 sand:Ground080 rock:Rock058 snow:Snow010A mars_regolith:Ground108 mars_dust:Ground097 mars_rock:Rock029; do
    slot=${pair%%:*}
    id=${pair##*:}
    if [ -f "$dest/$slot/${id}_2K-JPG_Color.jpg" ]; then
        echo "$slot: $id already present"
        continue
    fi
    echo "$slot: downloading $id"
    tmp=$(mktemp -d)
    curl -fL --retry 3 -o "$tmp/$id.zip" "https://ambientcg.com/get?file=${id}_2K-JPG.zip"
    rm -rf "$dest/$slot"
    mkdir -p "$dest/$slot"
    unzip -q -o "$tmp/$id.zip" '*.jpg' -d "$dest/$slot"
    rm -rf "$tmp"
done
echo "done: $(du -sh "$dest" | cut -f1) in $dest"
