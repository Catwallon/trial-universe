# trial-universe — planète voxel 1/100

Rust + Vulkan 1.3 (ash, winit). Planète de rayon 63,71 km (Terre / 100) en voxels de 25 cm,
coins déformables (un coin peut aller jusqu'à 1 voxel au-delà de son voxel), relief procédural à
l'échelle **réelle** de la Terre (1:1), une mer plate, des surfaces en couleurs unies avec
transitions naturelles, une **ville de tours voxel** sur toutes les terres, façon Coruscant,
et une **seconde planète martienne** voisine, visible en grand dans le ciel et où
l'on peut se poser.

```bash
cargo run --release                 # vue orbitale
cargo run --release -- --preset 3   # à 60 cm du sol
cargo test --release
```

Requiert `glslc` (shaderc) pour compiler les shaders au build. Aucun fichier externe : pas de
textures, de modèles 3D ni d'ombres portées.

## Contrôles

| Touche | Action |
|---|---|
| clic gauche | capturer la souris (Échap pour relâcher) |
| ZQSD / WASD, Espace, C | se déplacer (vitesse ∝ altitude), Maj = ×5, molette = multiplicateur |
| 1 … 8 | orbite · prairie à 1,7 m · prairie à 60 cm · au-dessus du plus haut sommet · coin du cube · rivage · désert · pente rocheuse |
| 9 / 0 | la ville vue au-dessus des toits (520 m) · parmi les tours (45 m) |
| F1 … F4 | Mars vue depuis la Terre · Mars en orbite · au sol sur Mars face à la Terre · cratères martiens |
| `[` / `]` | baisser / monter le niveau de la mer (10 m, Maj = 100 m) |
| E / Q | monter / descendre le coin visé (point rouge) |
| flèches | glisser le coin visé dans le plan de la surface |
| R / Retour arrière | réinitialiser le coin / tous les coins |
| `+` / `-` | seuil LOD · F12 : capture `.ppm` |
| V | visibilité : normale (30 km) · brumeuse (10 km) · brume (2,5 km) · très claire (80 km) |
| G | debug : arêtes des polygones des tours (superposées · seules · off) |
| H | debug : en haut à gauche, bâtiments à l'écran et poids de leur géométrie (chacun à son niveau de détail) |
| N | simulation du téléchargement des bâtiments, chaque fois à zéro : par paliers · direct au niveau voulu · arrêt (`src/stream.rs`) |

Options : `--preset N`, `--pitch DEG` (lever le regard après le preset), `--haze N` (visibilité, 0 à 3), `--screenshot fichier.ppm`, `--demo-edits`, `--wire N` (arêtes des tours, 1 ou 2), `--net` / `--net-mbps M` / `--net-direct` (téléchargement simulé dès le départ, 125 Mbit/s par défaut, direct au niveau voulu), `--bench N` (`--still` : caméra immobile). Variables : `NO_VSYNC=1` (mesure sans vsync), `LOD_DEBUG=1`.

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

Les octaves plus courtes que 2 voxels (50 cm) ne sont pas dans la géométrie.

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
845 000 arêtes de 400 tuiles tirées au hasard, l'étirement maximal est de ×1,22, loin de la
limite de la règle des voxels (×3 au plus, test `voxel_stretch_on_relief`). Les coins
déplacés à la main (±1 voxel) s'ajoutent par-dessus.

## Surfaces (`shaders/common.glsl`, `shaders/terrain.frag`)

Pas de textures : chaque surface a une couleur unie. **Surfaces décidées à l'échelle du paysage, avec transitions.** Règles, par ordre de priorité :
1. **Roche** sur les pentes raides : pente du relief > 14° mesurée à l'échelle du paysage (32 m).
   La pente locale d'un voxel n'entre pas en compte : pas de points de roche isolés.
2. **Neige / glace** aux pôles (latitude > ~56°, plus bas en altitude).
3. **Sable** au bord de l'eau (moins de 4 m au-dessus de la mer, et le fond marin) et dans les
   zones désertiques (bruit basse fréquence, régions d'environ 20 km).
4. **Herbe** partout ailleurs.

- La pente « raide » est mesurée à échelle fixe et non sur le maillage, dont la résolution change
  avec le LOD : sinon la roche apparaîtrait et disparaîtrait en s'approchant. Le relief filtré à
  64 m est échantillonné sur une grille globale de 32 m, identique pour toutes les tuiles, et la
  pente est stockée dans chaque sommet.
- Pas de surface par voxel : les poids des surfaces varient continûment. Les frontières sont
  déformées par un bruit (motifs de ~1,5 m et ~6 m) pour ne pas suivre des courbes de niveau, et
  les couleurs sont mélangées selon ces poids.
- Soleil local : 40° au-dessus de l'horizon où que l'on soit (pas de cycle jour/nuit).

## Structures voxel (`structure.rs`, `city.rs`, `shaders/structure.*`)

Des bâtiments faits de **leurs propres voxels**, indépendants du réseau de la planète : une
structure est une boîte dense de voxels dans son propre repère (x, y horizontaux, z vers le
haut), chaque voxel portant un **matériau** (octet, 0 = vide). Elle est posée sur la planète
par un point d'ancrage et une rotation autour de la verticale ; les voxels et les coins de la
planète ne sont pas touchés.

**Coins déformables, même règle que la planète** : chaque coin d'un voxel peut aller jusqu'à
1,5 voxel du centre de ce voxel. Un coin partagé doit respecter tous les voxels pleins qui
l'entourent : ±1 voxel s'il a des voxels pleins des deux côtés le long d'un axe, jusqu'à
2 voxels du côté d'un voxel isolé. C'est ce qui permet les surfaces rondes, les pentes et des
barres plus fines qu'un voxel.

Une structure est décrite par une **forme** (champ de distance signée, en mètres) et une
fonction de matériaux. Chaque niveau de détail en est voxelisé (un voxel est plein si son
centre est à moins d'un demi-voxel de la forme, si bien qu'une barre plus fine qu'un voxel
garde une file de voxels continue), puis chaque coin des faces visibles est tiré sur la
vraie surface (pas de Newton le long du gradient), borné par la règle. Les normales des
sommets viennent du gradient (lissées), sauf de part et d'autre d'une arête vive (normale de
la face) ; l'occlusion ambiante vient du champ de distance.

- **Matériaux** : palette fixe de 13 matériaux (béton, panneau céramique, métal sombre,
  verre, fenêtres éclairées chaudes et froides, bandes lumineuses cyan, balises rouges, or,
  marquages jaunes de plateforme, grilles, lampes, pierre), reprise dans `structure.frag` :
  albédo, rugosité, métal, émission. Les surfaces lumineuses sont atténuées de jour.
- **La tour** (`Tower`) : 350 m de haut, voxels de 50 cm (boîte 160 × 160 × 760, dont 30 m
  de fondations sous l'ancrage pour les terrains en pente). Tambour de pierre, jupe de
  vitrines en pente, corniche torique dorée, étage à bandes, pont à bord arrondi, entrées
  voûtées, contreforts en lames inclinées, climatiseurs arrondis sur le pont ; fût central
  carré à coins très arrondis qui s'affine en continu sur toute sa hauteur (une pente, pas de
  retraits) puis devient cylindrique, allèges en léger relief, rainures lumineuses creusées
  dans les coins, ailettes fines (20 cm) au milieu des façades, deux balcons à garde-corps sur
  poteaux fins ; quatre pylônes coniques à colliers toriques, fenêtres meurtrières et bande
  lumineuse, chapeaux coniques, antennes fines, mâts et balises ; croisillons en X (barres de
  44 cm) entre les pylônes ; passerelles en tubes vitrés ; deux anneaux-plateformes en
  soucoupe à bord arrondi, tenus par des jambes de force fines ; couronne à quatre lames
  courbes, halo torique à lampes et rayons, coupole-lanterne vitrée, aiguille conique à
  disques et balise.
- **Maillage** : chaque face visible d'un voxel donne un quad aux coins déformés ; les faces
  restées sur la grille (planes, non déplacées ou décalées d'un bloc, même occlusion) sont
  fusionnées en rectangles (greedy). Puis chaque niveau est **simplifié** (meshoptimizer :
  sommets soudés, arêtes effondrées tant que la surface bouge de moins de 0,08 voxel du
  niveau) : les points alignés, les pans plats ou réglés et les pentes en marches de voxels
  tombent ; les arêtes vives restent des coutures. Sommet de 12 octets : position déformée
  (1/32 de voxel), normale octaédrique, occlusion. Les **matériaux restent dans les
  voxels** (un seul tampon pour les 8 niveaux, 22 Mo) : le fragment shader lit le premier voxel plein
  sous la surface, si bien que le maillage n'est pas coupé à chaque changement de matériau.
  **8 niveaux de détail** (voxels de 50 cm à 64 m), chacun voxelisé depuis la forme, donc
  lisse lui aussi ; à partir du niveau 1 le matériau est tiré en un point haché du voxel,
  si bien qu'une façade garde de loin sa proportion de fenêtres allumées. 241 000 triangles
  au niveau 0 (763 000 avant simplification), 72 au niveau 7 ; tout est construit en ~2 s
  au démarrage.
- **Ville** : chaque face du cube est découpée en cellules de 250 m (1000 voxels) ; une
  cellule porte au plus une tour, décalée et orientée par hachage (≥ 125 m entre voisines,
  coutures comprises), 6 % de cellules vides. Une tour n'est posée que si le sol sous son
  emprise est au-dessus de la mer et ne varie pas de plus de 26 m. Rien n'est stocké pour la
  planète entière : les cellules sont groupées en morceaux de 4 km, générés par 3 threads à
  l'approche de la caméra (jusqu'à 40 km) et oubliés quand elle s'éloigne.
- **Rendu** : culling par tour (frustum, horizon, brume, niveau de la mer actuel), niveau de
  détail choisi pour qu'un voxel couvre au plus 4 px (distance à l'axe de la tour),
  **un `vkCmdDrawIndexed` instancié par niveau**. Les tours sont dessinées en premier, en une
  seule passe triée d'avant en arrière, avant la prépasse de profondeur du terrain : elles
  cachent le terrain, et une prépasse doublerait le coût de leurs nombreux petits
  triangles. Coutures de panneaux le long des faces des voxels (qui suivent les coins
  déformés) et teinte légèrement différente par voxel dans le shader.
- Coût mesuré (Intel PTL, 1600×900) : ~19 ms GPU parmi les tours (preset 0), ~12 ms au-dessus des toits (preset 9)
  (~8 000 tours dessinées, la plupart au niveau le plus grossier).

## Mars (`planets.rs`, `terrain.rs`, `shaders/atmosphere.glsl`)

Une seconde planète, de **même rayon** que la Terre (63,7 km) : le réseau de voxels de 25 cm, le
LOD et le maillage sont partagés, seuls la position, le relief, les matériaux et l'atmosphère
changent. Son centre est à 330 km du centre de la Terre : vue depuis la face tournée vers elle,
elle couvre ~28° du ciel (55 fois la Lune), et les deux atmosphères ne se touchent pas.

- **Relief martien à l'échelle 1:1** : dichotomie hémisphérique, réseau de canyons (bruit
  « ridged » creusé), **cratères sur 11 échelles** (20 km → 1,3 m : cuvette, rebord surélevé,
  éjectas ; profondeur 5 % du diamètre pour les grands, 12 % pour les petits, parois ≤ ~35°),
  collines, sol rocailleux et dunes dans les creux et les fonds de cratères. Les cratères sont
  des « octaves » comme les autres : tronqués par LOD, interpolés aux coins des tuiles.
- **Surfaces** (couleurs ocre unies) : régolithe, poussière et dunes, roche sur les parois de
  cratères et de canyons, glace polaire légèrement poussiéreuse. Mêmes 4 emplacements que sur
  Terre (couleurs 4 à 7).
- **Atmosphère** : CO₂ très ténu (~2,6 % de la diffusion gazeuse terrestre) et beaucoup de
  poussière (épaisseur optique ~0,3, diffusant plus le rouge que le bleu, échelle de hauteur
  6 km) : ciel caramel, halo vers l'avant autour du soleil, limbe orangé depuis l'espace. Le
  modèle physique de l'atmosphère est paramétré par planète (`Atmo`) ; un rayon traverse les
  deux atmosphères dans l'ordre : Mars vue depuis la Terre est délavée par le ciel bleu de jour,
  comme la Lune.
- **Moteur** : un LOD par planète (l'arène de sommets est partagée en deux), les tuiles portent
  leur planète (`face + 8 × planète`) ; la caméra suit la verticale de la planète la plus
  proche et vole librement dans l'espace entre les deux (au-delà de ~25-60 km d'altitude), en
  conservant la direction du regard quand elle se recale.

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
- **Rendu simple** (`shaders/water.frag`) : surface plate et opaque d'une couleur unie, éclairée
  par le soleil et le ciel, voilée par l'air au loin. Ni
  vagues, ni reflets, ni réfraction, ni écume, ni caustiques. L'eau est dessinée dans la même
  passe que le terrain, avant le ciel ; ses jupes pendent sous la surface pour boucher les
  fissures entre tuiles de LOD différents.

## Atmosphère (`shaders/atmosphere.glsl`, `shaders/sky.frag`)

Diffusion physique Rayleigh + Mie et absorption par l'ozone, avec les valeurs **réelles** de
la Terre (hauteurs d'échelle 8 km / 1,2 km, sommet à 80 km), cohérentes avec le relief 1:1 :
ciel bleu au sol, horizon plus clair, le ciel s'assombrit en montant et devient noir étoilé
vers 30–50 km ; depuis l'orbite, limbe lumineux et ombre de la planète dans l'air.

- L'épaisseur optique le long d'un rayon vient d'une approximation analytique de la
  fonction de Chapman ; l'intégrale de diffusion est échantillonnée (resserrée vers le
  point le plus bas du rayon).
- Diffusion simple + terme approché de diffusion multiple (qui adoucit l'ombre de la planète).
- Calculé une fois par image en basse résolution, puis lu par les pixels : une **table du
  ciel** (384×192 directions autour de la verticale, lignes resserrées vers l'horizon) et un
  **volume de perspective aérienne** (192×108 directions × 128 distances, interpolé entre
  les deux tranches qui encadrent chaque point).
- Passe ciel : dessinée en dernier, là où rien d'autre ne l'a été ; disque solaire, halo et
  étoiles procédurales (visibles seulement quand le ciel devant elles est sombre) calculés
  par pixel, transmittance exacte.
- Terrain et eau : perspective aérienne (voile bleuté au loin), lumière du soleil filtrée
  par l'air au-dessus du point, lumière du ciel qui s'éteint au crépuscule. Les deux sont
  dans la prépasse de profondeur : chaque pixel n'est ombré qu'une fois (le fond sous la mer
  jamais).

**Visibilité réelle (`haze.rs`).** L'air pur seul laisserait voir une crête à 200 km ; sur
Terre, les aérosols de la couche limite (poussières, sel, gouttelettes) ramènent la visibilité
à 10–40 km le plus souvent. La composante de Mie de l'atmosphère est donc la brume du jour :
son extinction au niveau de la mer vient de la visibilité choisie (loi de Koschmieder,
contraste 2 % : V = 3,912 / β, l'air pur déduit) et elle décroît avec l'altitude (hauteur
d'échelle 1 à 1,5 km, 250 m pour la brume qui remplit les vallées) : les sommets émergent, le
relief lointain se fond dans la couleur de l'horizon, plus clair et plus blanc vers le soleil.
Le ciel, le terrain et l'eau lisent les mêmes valeurs (bloc uniforme
par image), V les change en direct.

- **Distance de vue réduite** : une tuile que la brume cache entièrement (transmittance
  < 0,1 % sur tout trajet vers elle, borne prise à la densité de l'air au point le plus haut
  du trajet) n'est plus dessinée ; le ciel montre le même voile à sa place. Les tuiles entièrement sous
  la mer ne sont pas concernées (leur surface d'eau peut être plus proche qu'elles).

## Architecture

**Ordres de grandeur.** ~8·10¹¹ voxels en surface, ~7·10¹⁹ en volume : rien ne peut être stocké
explicitement. La sphère est *implicite* (fonction analytique des indices du réseau) ; seuls les
coins déplacés sont stockés (`HashMap`, 4 octets par coin).

**Réseau** (`planet.rs`). Cube-sphère à projection équi-angulaire (tan), N = 400 302 cellules
par arête de face (= quart de méridien / 25 cm). Un coin est identifié par ses coordonnées
entières sur le cube (X,Y,Z) ∈ [0,N]³ + couche radiale k : un coin sur une arête ou un sommet du
cube a un identifiant unique quelle que soit la face, les coutures sont exactes par construction.

**Coins déformables : la règle des voxels.** Un voxel occupe ±0,5 cellule autour de son
centre ; chacun de ses coins peut aller n'importe où à ±1,5 cellule de ce centre (jusqu'à
1 voxel au-delà de ses faces, pas plus : de −0,5…0,5 on peut aller à −1,5…1,5, pas à
−2,5…0,5). Un coin du réseau est partagé par les 8 voxels qui l'entourent ; leurs boîtes
permises se recoupent en ±1 cellule autour de sa position de repos, d'où son déplacement :
±1 cellule par axe (quantifié en i8, résolution ≈ 2 mm), garanti localement, sans solveur.
Une arête mesure donc au plus 3 cellules par axe. Un coin sur une arête du cube peut glisser
sur la face voisine (repli sur le cube).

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
`gl_VertexIndex`. Positions en f64 côté CPU, rendu relatif à la caméra (précision millimétrique à
63 km du centre), profondeur inversée infinie en D32F (plan proche à 1 cm). Un index buffer
partagé, **un `vkCmdDrawIndexedIndirect` pour toute la planète**, plus un pour l'eau.

