# trial-universe — planète voxel 1/100

Rust + Vulkan 1.3 (ash, winit). Planète de rayon 63,71 km (Terre / 100) en voxels de 2,5 mm,
coins déformables (étirement max ×1,5), bordures de voxels affichées, relief procédural à
l'échelle **réelle** de la Terre (1:1).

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
| 1 … 6 | orbite · 1,7 m · 3,5 cm · au-dessus du plus haut sommet · coin du cube · rivage |
| `[` / `]` | baisser / monter le niveau de la mer (10 m, Maj = 100 m) |
| E / Q | monter / descendre le coin visé (point rouge) |
| flèches | glisser le coin visé dans le plan de la surface |
| R / Retour arrière | réinitialiser le coin / tous les coins |
| G | bordures on/off · `+` / `-` : seuil LOD · F12 : capture `.ppm` |

Options : `--preset N`, `--screenshot fichier.ppm`, `--demo-edits`, `--bench N`, variable `LOD_DEBUG=1`.

## Relief (`terrain.rs`)

La planète est 100× plus petite que la Terre, mais le bruit ne l'est pas : 6 couches, 31 octaves
de bruit de gradient f64, de 2000 km à 3,75 mm.

| Couche | Longueurs d'onde | Amplitude |
|---|---|---|
| Continents | 2000 → 250 km | ±3 km |
| Montagnes (ridged) | 120 → 7,5 km | jusqu'à ~6 km |
| Collines | 6 km → 375 m | ±350 m |
| Détail du terrain | 300 → 9 m | ±25 m |
| Rochers / sol | 6 m → 4,7 cm | ±45 cm |
| Graviers | 3 cm → 3,75 mm | ±2,5 mm |

Conséquence honnête du 1:1 : une planète de 127 km de diamètre n'est qu'un morceau de « Terre ».
La couche continentale y est presque constante ; on découpe la planète dans un continent, et le
relief total fait environ 1,7 km (ordre de grandeur Massif central / Pyrénées).

- Gradients par hachage entier (pas de table de permutation, qui se répéterait tous les 256
  longueurs d'onde, soit ~1 m pour les graviers).
- Troncature d'octaves par LOD (Nyquist : rien sous 2 quads) : une tuile racine évalue ~9
  octaves, une tuile voxel les 31.
- Les octaves longues sont évaluées aux 4 coins de la tuile puis interpolées bilinéairement
  (erreur < 10 µm, garantie par une borne analytique) : une tuile voxel de 8 cm n'évalue
  pleinement que les octaves sous ~375 m.

**Voxels liés, surface lisse.** Le réseau de voxels suit le relief : chaque coin de surface
est posé sur le relief à sa propre position, et comme les voxels voisins partagent leurs coins,
la surface est continue, sans marches. Les voxels se cisaillent dans les pentes ; mesuré sur
845 000 arêtes de 400 tuiles tirées au hasard, l'étirement maximal est de ×1,405, donc la
règle ×1,5 tient naturellement sur ce relief (test `voxel_stretch_on_relief`). Les coins
déplacés à la main (±0,25 voxel) s'ajoutent par-dessus.

## Eau

Une simple surface : la mer est la sphère d'altitude 0, et elle n'apparaît que là où le sol
est plus bas. Le zéro d'altitude est placé au 30ᵉ centile du relief, donc environ 30 % de la
surface est sous l'eau (fonds jusqu'à ~−630 m) ; `[` et `]` déplacent le niveau en direct.

- Pas de maillage dédié : les tuiles dont le relief descend sous le niveau de la mer (connu
  grâce à leurs bornes d'altitude) sont redessinées une seconde fois, projetées sur la
  surface de la mer. C'est le même vertex shader, spécialisé par une *specialization
  constant*. Là où le sol est plus haut, l'eau passe dessous et le test de profondeur la cache.
- L'altitude de chaque sommet est calculée au second ordre depuis l'origine de la tuile
  (précise au millimètre sans coordonnées f32 à l'échelle de la planète).
- Couleur selon la profondeur d'eau (turquoise transparent au bord, bleu sombre au large),
  reflet du ciel (Fresnel de Schlick) et reflet du soleil.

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
et chaque sommet est un vrai coin. Subdivision par erreur en pixels ; les zones contenant des coins
déplacés sont raffinées jusqu'au voxel. Chaque tuile connaît la plage d'altitude de son relief (mesurée à la
construction) ; ses enfants en héritent, élargie de l'amplitude des octaves trop fines pour le
parent. Culling frustum + horizon en f64. Un nœud n'est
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
partagé, **un `vkCmdDrawIndexedIndirect` pour toute la planète**, plus un pour l'eau. Les bordures sont tracées
analytiquement dans le fragment shader (anticrénelage par `fwidth`, fondu quand un voxel fait
moins de ~3 px) : voxel (noir), bloc de 32 (orange), bloc de 1024 (cyan).

Mesuré sur Intel Panther Lake (iGPU), en vol continu : 120 fps (vsync) à toutes les altitudes,
0,2 à 0,6 ms CPU par frame pour LOD et culling, jusqu'à ~1000 tuiles près du sol.
