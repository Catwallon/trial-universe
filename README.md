# trial-universe — planète voxel 1/100

Rust + Vulkan 1.3 (ash, winit). Sphère de rayon 63,71 km (Terre / 100) en voxels de 2,5 mm,
coins déformables (étirement max ×1,5), bordures de voxels affichées.

```bash
cargo run --release                 # vue orbitale
cargo run --release -- --preset 3   # à 3,5 cm du sol
cargo test --release
```

Requiert `glslc` (shaderc) pour compiler les shaders au build.

## Contrôles

| Touche | Action |
|---|---|
| clic gauche | capturer la souris (Échap pour relâcher) |
| ZQSD / WASD, Espace, C | se déplacer (vitesse ∝ altitude), Maj = ×5, molette = multiplicateur |
| 1 / 2 / 3 / 4 | orbite · 1,7 m · 3,5 cm · coin du cube (3 faces) |
| E / Q | monter / descendre le coin visé (point rouge) |
| flèches | glisser le coin visé dans le plan de la surface |
| R / Retour arrière | réinitialiser le coin / tous les coins |
| G | bordures on/off · `+` / `-` : seuil LOD · F12 : capture `.ppm` |

Options : `--preset N`, `--screenshot fichier.ppm`, `--demo-edits`, `--bench N`, variable `LOD_DEBUG=1`.

## Architecture

**Ordres de grandeur.** ~8·10¹⁵ voxels en surface, ~7·10²² en volume : rien ne peut être stocké
explicitement. La sphère est *implicite* (fonction analytique des indices du réseau) ; seuls les
coins déplacés sont stockés (`HashMap`, 4 octets par coin).

**Réseau** (`planet.rs`). Cube-sphère à projection équi-angulaire (tan), N = 40 030 174 cellules
par arête de face (= quart de méridien / 2,5 mm). Un coin est identifié par ses coordonnées
entières sur le cube (X,Y,Z) ∈ [0,N]³ + couche radiale k : un coin sur une arête ou un sommet du
cube a un identifiant unique quelle que soit la face, les coutures sont exactes par construction.

**Coins déformables.** Chaque coin peut se déplacer de ±0,25 cellule par axe (quantifié en i8,
résolution ≈ 5 µm). Comme deux voxels voisins partagent leurs coins, chaque arête reste dans
[0,5 ; 1,5] cellule : la contrainte ×1,5 est garantie localement, sans solveur. Un coin sur une
arête du cube peut glisser sur la face voisine (repli sur le cube).

**LOD** (`lod.rs`). Un quadtree par face, tuiles de 32×32 quads ; au niveau 0, un quad = un voxel
et chaque sommet est un vrai coin. Subdivision par erreur en pixels, culling frustum + horizon
en f64. Les zones contenant des coins déplacés sont raffinées jusqu'au voxel. Un nœud n'est
subdivisé que si tous ses enfants visibles sont prêts : ni trou ni recouvrement pendant le
streaming. Des jupes (skirts) bouchent les fissures entre niveaux.

**Maillage asynchrone** (`mesh.rs`). Pool de threads ; chaque thread écrit directement dans un
emplacement d'une arène de vertex GPU mappée en permanence (pas de copie). Les emplacements ne
sont recyclés qu'une fois sortis des frames en vol. Les tan() de la projection sont séparables :
2×35 par tuile au lieu de 3 par sommet.

**Rendu** (`gpu.rs`, `shaders/`). Vertex de 16 octets (position f32 relative à la tuile +
normale octaédrique snorm16×2) ; les coordonnées du réseau ne sont pas stockées mais déduites de
`gl_VertexIndex`. Positions en f64 côté CPU, rendu relatif à la caméra (le 2,5 mm reste exact à
63 km du centre), profondeur inversée infinie en D32F (plan proche à 0,5 mm). Un index buffer
partagé, **un seul `vkCmdDrawIndexedIndirect` pour toute la planète**. Les bordures sont tracées
analytiquement dans le fragment shader (anticrénelage par `fwidth`, fondu quand un voxel fait
moins de ~3 px) : voxel (noir), bloc de 32 (orange), bloc de 1024 (cyan).

Mesuré sur Intel Panther Lake (iGPU) : 120 fps (vsync), 0,08 à 0,3 ms CPU par frame pour LOD et
culling, environ 450 tuiles à 1,7 m d'altitude.
