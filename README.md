# trial-universe — planète voxel 1/100

Rust + Vulkan 1.3 (ash, winit). Planète de rayon 63,71 km (Terre / 100) en voxels de 25 cm,
coins déformables (étirement max ×1,5), bordures de voxels affichées, relief procédural à
l'échelle **réelle** de la Terre (1:1), eau, matériaux PBR photoréalistes avec transitions
naturelles, et une **seconde planète martienne** voisine, visible en grand dans le ciel et où
l'on peut se poser.

```bash
./tools/fetch_materials.sh          # une fois : télécharge les matériaux Terre + Mars (~180 Mo, CC0)
./tools/convert_trees.py ~/Downloads/pine-trees-pack-lowpoly-game-ready-lods   # une fois : arbres
./tools/convert_rocks.py ~/Downloads/rock-17-free-rock-pack-vol3              # une fois : rochers
cargo run --release                 # vue orbitale
cargo run --release -- --preset 3   # à 60 cm du sol
cargo test --release
```

Requiert `glslc` (shaderc) pour compiler les shaders au build. Sans les matériaux, le jeu tourne
avec des couleurs unies ; sans les packs d'arbres ou de rochers, sans arbres ou rochers.

## Contrôles

| Touche | Action |
|---|---|
| clic gauche | capturer la souris (Échap pour relâcher) |
| ZQSD / WASD, Espace, C | se déplacer (vitesse ∝ altitude), Maj = ×5, molette = multiplicateur |
| 1 … 9, 0 | orbite · prairie à 1,7 m · prairie à 60 cm · au-dessus du plus haut sommet · coin du cube · rivage · désert · pente rocheuse · dans une forêt · au-dessus d'une lisière (120 m) |
| F1 … F4 | Mars vue depuis la Terre · Mars en orbite · au sol sur Mars face à la Terre · cratères martiens |
| `[` / `]` | baisser / monter le niveau de la mer (10 m, Maj = 100 m) |
| K / L | moins / plus de nuages |
| E / Q | monter / descendre le coin visé (point rouge) |
| flèches | glisser le coin visé dans le plan de la surface |
| R / Retour arrière | réinitialiser le coin / tous les coins |
| G | bordures : voxels / voxels + blocs de 32 et 1024 / aucune · `+` / `-` : seuil LOD · F12 : capture `.ppm` |
| O | ombres du soleil : oui / non |
| V | visibilité : normale (30 km) · brumeuse (10 km) · brume (2,5 km) · très claire (80 km) |

Options : `--preset N`, `--pitch DEG` (lever le regard après le preset), `--clouds X` (couverture nuageuse, −1 ciel clair … +1 couvert), `--haze N` (visibilité, 0 à 3), `--screenshot fichier.ppm`, `--demo-edits`, `--bench N` (`--still` : caméra immobile). Variables : `NO_VSYNC=1` (mesure sans vsync), `NO_SHADOWS=1` (sans ombres), `TESS_WIRE=1` (fil de fer de la tessellation), `LOD_DEBUG=1`.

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

Les octaves plus courtes que 2 voxels (50 cm) ne sont pas dans la géométrie : à cette échelle,
ce sont les matériaux (relief par tessellation et cartes de normales) qui portent le détail.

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
845 000 arêtes de 400 tuiles tirées au hasard, l'étirement maximal est de ×1,22, donc la
règle ×1,5 tient naturellement sur ce relief (test `voxel_stretch_on_relief`). Les coins
déplacés à la main (±0,25 voxel) s'ajoutent par-dessus.

## Matériaux (`materials.rs`, `shaders/terrain.frag`)

Quatre matériaux PBR CC0 d'[ambientCG](https://ambientcg.com/), en 2K, avec couleur, normales,
rugosité, occlusion ambiante et hauteur : **Grass004** (herbe), **Ground080** (sable),
**Rock058** (roche), **Snow010A** (neige / glace des pôles). `tools/fetch_materials.sh` les
télécharge dans `assets/` (hors git).

**Matériaux décidés à l'échelle du paysage, avec transitions.** Règles, par ordre de priorité :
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
- Pas de matériau par voxel : les poids des matériaux varient continûment. Les frontières sont
  déformées par un bruit (motifs de ~1,5 m et ~6 m) pour ne pas suivre des courbes de niveau, puis
  mélangées **selon les cartes de hauteur** : dans une transition, le matériau le plus haut à cet
  endroit l'emporte (le sable remplit les creux entre les pierres, l'herbe perce le sable) au lieu
  d'un simple fondu. Le displacement de la tessellation utilise exactement le même mélange.
- **Relief réel (tessellation + displacement)** : à moins de 12 m, chaque triangle des tuiles
  voxel est subdivisé sur le GPU (une micro-arête ≈ 10 px, 24 subdivisions max) et soulevé par la
  carte de hauteur des matériaux : roche 25 cm, sable et neige 6 cm, herbe 4 cm. Vraie
  géométrie, donc vraies silhouettes. Les hauteurs sont mélangées de façon continue entre
  matériaux (pas de fissure entre deux voxels différents) ; le niveau de subdivision d'une arête
  ne dépend que de ses deux extrémités (pas de fissure entre triangles). Un patch n'est
  subdivisé que si son relief dépasse 2 px à l'écran ; le déplacement s'estompe entre 6 et
  12 m ; les jupes ne sont ni subdivisées ni déplacées.
- Rendu : textures à l'échelle réelle (1,5 à 2,5 m), ombres propres par marche dans la carte de
  hauteur jusqu'à 15 m, GGX, ciel hémisphérique, occlusion ambiante, anticrénelage spéculaire
  géométrique, tone mapping ACES, anisotrope 16×, mipmaps générés sur GPU.
- Soleil local : 40° au-dessus de l'horizon où que l'on soit (pas de cycle jour/nuit).

## Arbres (`trees.rs`, `tools/convert_trees.py`, `shaders/tree.*`)

Pack « pine trees, lowpoly, game ready, LODs » : 15 pins (jeunes plants 1,5 m, petits 4 m, moyens
10–14 m, grands 16–20 m, très grands 30 m), chacun en 3 maillages LOD + un billboard, écorce et
aiguilles PBR (opacité, normales, rugosité, occlusion, translucidité).

- **Conversion** : `tools/fbx.py` est un petit lecteur de FBX binaire (nœuds, propriétés, tableaux
  zlib) ; `convert_trees.py` triangule, dé-indexe les attributs, passe de Z-up à Y-up et écrit
  `assets/trees/trees.bin` + les textures (hors git).
- **Placement procédural, déterministe** : la planète est découpée en cellules de 32 m (8×8
  candidats sur une grille de 4 m avec jitter). La probabilité vient d'un champ de **forêts**
  (taches de quelques km aux lisières découpées, partagé avec les shaders) et, hors forêt, d'une
  faible probabilité d'**arbres isolés** (≈ 1 pour 1000 m²). Les arbres ne poussent que sur
  l'herbe : ni plage, ni désert, ni pente rocheuse (> 12° à l'échelle du paysage), ni calotte
  polaire. Grands pins au cœur des forêts, jeunes en lisière, mélange pour les isolés ; taille
  ±15 %, rotation aléatoire, troncs alignés sur la verticale locale.
- Les cellules sont générées sur 2 threads, en cache, à partir des tuiles de terrain dessinées
  (déjà culled) ; chaque arbre choisit son LOD selon sa distance × sa taille (maillages jusqu'à
  ~80 m pour un pin de 16 m, billboard jusqu'à 1,5 km) ; un draw instancié par espèce × LOD.
- **Rendu** : alpha-test des aiguilles dont l'alpha est renforcé dans les petites mips (les
  arbres ne se dégarnissent pas au loin), feuillage double face, translucidité à contre-jour,
  occlusion ambiante cuite. Sous les forêts, la canopée assombrit le sol ; au-delà de la portée
  des arbres, la forêt reste visible comme une teinte sombre du terrain.

## Rochers (`rocks.rs`, `tools/convert_rocks.py`, `shaders/rock.*`)

Pack « Rock 17 » : un seul rocher scanné (125 000 triangles, textures 4K couleur, normales,
rugosité), sans LOD.

- **LOD générés à la conversion** par regroupement de sommets (clustering) : 125 000 → 14 000
  → 2 600 → 440 triangles. Les UV sont regroupées par îlot (la texture ne se déchire pas) mais
  les positions par cellule seulement, donc les deux bords d'une couture restent soudés.
- **Variété à partir d'un seul modèle** : rotation 3D aléatoire uniforme, étirement non uniforme,
  tailles de 15 cm (galets) à 6,5 m (gros blocs), enfoui de 15 à 40 % (plus sur les pentes).
- **Placement** (mêmes cellules de 32 m que les arbres, déterministe) : champs de blocs et
  éboulis sur les pentes rocheuses, quelques pierres et blocs erratiques dans les prairies,
  galets sur les plages ; rien sous la neige polaire ni dans la mer ; les blocs se regroupent
  en amas (champ de bruit à ~100 m).
- **LOD et distance d'affichage selon la taille à l'écran** : un bloc de 6 m reste visible de
  loin, un galet disparaît vite.
- Éclairés comme le reste (ombres reçues, soleil filtré par l'air, perspective aérienne) et
  **projettent leur ombre** : les rochers de 40 cm et plus sont dessinés dans les cascades
  (pipeline profondeur seule), y compris ceux hors écran dont l'ombre (jusqu'à 40 m) entre
  dans l'image ; comme pour les arbres, chaque groupe d'instances est trié par première
  cascade atteinte et chaque cascade en dessine un préfixe. Les galets n'en projettent pas
  (invisible face au coût).

## Ombres (`shadow.rs`, `shaders/shadow.glsl`)

Ombres portées du soleil par le relief, les arbres et les rochers, sur le sol, les arbres (y compris leurs
propres branches) et l'eau : 4 cascades de cartes d'ombre 2048², profondeur D32.

- **Cascades** : découpe géométrique entre le sol le plus proche et la portée des ombres (4 km au
  sol, tout le disque visible depuis l'orbite). Chaque cascade est la sphère englobante de sa
  tranche du frustum : sa taille ne change pas quand la caméra tourne, et son centre est aligné
  sur la grille de texels en coordonnées planète (f64) : pas de scintillement des bords. Fondu
  enchaîné entre cascades, et vers « pas d'ombre » au bout de la portée.
- **Pénombre réelle (PCSS)** : le soleil est un disque de 0,53°, donc un bord d'ombre s'élargit
  de ~9,3 mm par mètre entre l'obstacle et le sol. Une recherche des bloqueurs donne la distance
  moyenne de l'obstacle, puis un filtre PCF de cette largeur (comparaison matérielle bilinéaire,
  disque de Vogel tourné par pixel) : ombre nette au pied d'un tronc, floue sous la canopée.
- **Sans acné** : décalage selon la normale, biais de pente au rendu, et chaque échantillon du
  filtre est comparé au plan du récepteur (depuis sa normale géométrique), pas à une profondeur
  plate. Le terrain tessellé est testé sur sa surface non déplacée : le relief fin (< 25 cm)
  garde ses ombres par marche dans la carte de hauteur.
- **Obstacles hors écran** : un arbre ou une colline derrière la caméra peut projeter son ombre
  dans l'image. Le culling garde donc aussi les tuiles et cellules d'arbres dont le volume,
  balayé à l'opposé du soleil (3 km pour le relief, 60 m pour les arbres), entre dans le
  frustum ; elles ne sont dessinées que dans les cartes d'ombre.
- **Coût maîtrisé** : chaque cascade a sa propre liste de tuiles (sphères testées contre sa
  boîte, un `vkCmdDrawIndexedIndirect`) ; les instances d'arbres sont triées par première
  cascade atteinte, si bien que chaque cascade dessine un préfixe de chaque groupe d'instances.
- Sous les forêts, la canopée n'assombrit plus le soleil « à la main » (ce sont ses vraies
  ombres) ; elle masque toujours une partie du ciel (lumière ambiante).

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
- **Matériaux** (ambientCG, CC0, teintés ocre) : régolithe **Ground108**, poussière et dunes
  **Ground097**, roche litée **Rock029** sur les parois de cratères et de canyons, glace polaire
  (la neige, légèrement poussiéreuse). Mêmes 4 emplacements que sur Terre (couches 4 à 7).
- **Atmosphère** : CO₂ très ténu (~2,6 % de la diffusion gazeuse terrestre) et beaucoup de
  poussière (épaisseur optique ~0,3, diffusant plus le rouge que le bleu, échelle de hauteur
  6 km) : ciel caramel, halo vers l'avant autour du soleil, limbe orangé depuis l'espace. Le
  modèle physique de l'atmosphère est paramétré par planète (`Atmo`) ; un rayon traverse les
  deux atmosphères dans l'ordre : Mars vue depuis la Terre est délavée par le ciel bleu de jour,
  comme la Lune.
- **Moteur** : un LOD par planète (l'arène de sommets est partagée en deux), les tuiles portent
  leur planète (`face + 8 × planète`) ; la caméra suit la verticale de la planète la plus
  proche et vole librement dans l'espace entre les deux (au-delà de ~25-60 km d'altitude), en
  conservant la direction du regard quand elle se recale. Ombres portées sur la planète où
  l'on se trouve. Pas encore d'arbres ni de rochers sur Mars.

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
- **Vagues** (`shaders/water.glsl`) : 48 trains de vagues directionnels, de la houle de 36 m
  aux rides de 5 cm, dispersion d'eau profonde (ω² = g k), profil exp(sin θ − 1) (crêtes
  pointues, creux plats), amorties quand le fond remonte. Chaque vecteur d'onde fait un nombre
  entier de cycles sur 8192 voxels du réseau : la phase est calculée exactement depuis l'origine
  entière de la tuile (pas de coordonnées f32 à l'échelle de la planète, pas de couture entre
  tuiles). Les grandes vagues déplacent la géométrie (celles que l'espacement des sommets de la
  tuile peut porter, ≥ 4 quads), toutes courbent la normale par pixel ; celles plus fines que le
  pixel élargissent le lobe spéculaire au lieu de scintiller. Les jupes de l'eau pendent sous
  les vagues pour boucher les fissures entre tuiles de LOD différents.
- **Rendu en deux temps** : le terrain est dessiné, puis sa couleur et sa profondeur sont
  copiées ; l'eau (opaque) compose elle-même ce qu'il y a derrière :
  - réfraction (IOR 1,333) avec rejet des échantillons hors de l'eau (le rivage), flou du fond
    selon l'épaisseur d'eau traversée ;
  - absorption de Beer-Lambert par canal le long du vrai trajet sous l'eau (le rouge disparaît
    en quelques mètres, le bleu-vert porte ~15 m) et diffusion : turquoise sur le sable, bleu
    marine au large, sans couleurs codées en dur ;
  - réflexions en espace écran (marche de rayon sur la profondeur du terrain : collines et
    rivages se reflètent), vrai ciel de l'atmosphère ailleurs, Fresnel, reflet du soleil GGX
    (ombré par le relief et les arbres), perspective aérienne au loin ;
  - écume en dentelle (Voronoï + bruit) : liseré sur le sable, rouleaux qui avancent vers la
    plage, moutons sur les plus hautes crêtes ; lumière à travers les crêtes face au soleil.
- **Le fond** (`terrain.frag`) reçoit la lumière atténuée par l'eau au-dessus et des caustiques
  animées, vu d'en haut comme d'en dessous.
- **Sous l'eau** : brouillard d'eau sur le terrain, surface vue d'en dessous avec la fenêtre de
  Snell et la réflexion totale au-delà.

## Atmosphère (`shaders/atmosphere.glsl`, `shaders/sky.frag`)

Diffusion physique Rayleigh + Mie et absorption par l'ozone, avec les valeurs **réelles** de
la Terre (hauteurs d'échelle 8 km / 1,2 km, sommet à 80 km), cohérentes avec le relief 1:1 :
ciel bleu au sol, horizon plus clair, le ciel s'assombrit en montant et devient noir étoilé
vers 30–50 km ; depuis l'orbite, limbe lumineux et ombre de la planète dans l'air.

- Sans tables précalculées : l'épaisseur optique le long d'un rayon vient d'une
  approximation analytique de la fonction de Chapman ; l'intégrale de diffusion est
  échantillonnée (resserrée vers le point le plus bas du rayon, décalage par pixel).
- Diffusion simple + terme approché de diffusion multiple (qui adoucit l'ombre de la planète).
- Passe ciel : triangle plein écran dessiné en premier (sans profondeur), disque solaire,
  étoiles procédurales visibles seulement quand le ciel devant elles est sombre.
- Terrain et eau : perspective aérienne (voile bleuté au loin), lumière du soleil filtrée
  par l'air au-dessus du point, lumière du ciel qui s'éteint au crépuscule.

**Visibilité réelle (`haze.rs`).** L'air pur seul laisserait voir une crête à 200 km ; sur
Terre, les aérosols de la couche limite (poussières, sel, gouttelettes) ramènent la visibilité
à 10–40 km le plus souvent. La composante de Mie de l'atmosphère est donc la brume du jour :
son extinction au niveau de la mer vient de la visibilité choisie (loi de Koschmieder,
contraste 2 % : V = 3,912 / β, l'air pur déduit) et elle décroît avec l'altitude (hauteur
d'échelle 1 à 1,5 km, 250 m pour la brume qui remplit les vallées) : les sommets émergent, le
relief lointain se fond dans la couleur de l'horizon, plus clair et plus blanc vers le soleil.
Le ciel, le terrain, l'eau, les arbres et les rochers lisent les mêmes valeurs (bloc uniforme
par image), V les change en direct.

- **Distance de vue réduite** : une tuile que la brume cache entièrement (transmittance
  < 0,1 % sur tout trajet vers elle, borne prise à la densité de l'air au point le plus haut
  du trajet) n'est plus dessinée ; le ciel montre le même voile à sa place. Elle reste une
  source d'ombre pour le sol visible dans la portée des ombres. Les tuiles entièrement sous
  la mer ne sont pas concernées (leur surface d'eau peut être plus proche qu'elles).

## Nuages volumétriques (`clouds.rs`, `shaders/clouds.frag`)

Une passe plein écran, dessinée en dernier par-dessus l'image finie, lit la profondeur
(terrain, arbres, rochers, eau) et marche le long du rayon de chaque pixel.

- **Couche** de 1,5 à 5 km d'altitude, ray marching jusqu'à la profondeur de la scène (les
  sommets percent les nuages) : jusqu'à 400 pas, de 12 m près de la caméra à 400 m au loin,
  grands pas dans l'air clair puis retour en arrière au bord d'un nuage.
- **Forme** : bruit Perlin-Worley 128³ (cellules de ~2 km), découpé par un champ météo 3D
  (couverture, type de nuage : stratus plats → cumulus bourgeonnants) et un profil vertical
  par type (bases plates, sommets arrondis) ; bords érodés par du Worley 64³ (bases
  effilochées, sommets en chou-fleur), plus une octave fine à moins de 6 km. Le champ météo
  est lu en 3D sur la sphère (pas de carte 2D à replier), deux fois, à deux échelles
  tournées, pour casser la répétition.
- **Éclairage** : marche vers le soleil (auto-ombrage sur ~4 km), phase Henyey-Greenstein à
  deux lobes (liseré argenté à contre-jour), diffusion multiple approchée par octaves
  (Wrenninge), lumière du ciel au-dessus et rebond du sol en dessous, occultée dans les
  parties denses ; intégration conservant l'énergie (Hillaire). Couleur du soleil, lumière
  du ciel et voile atmosphérique devant les nuages viennent de `atmosphere.glsl`.
- **Composition** : les nuages sont tone mappés seuls puis posés par « over » prémultiplié ;
  le facteur de destination du mélange assombrit aussi le sol sous leur **ombre** (~80 % de
  la lumière du terrain, ~40 % sur l'eau qui reflète surtout le ciel, atténuée avec le voile).
- Le vent (11 m/s) déplace les nuages, les sommets penchent sous le vent, le détail évolue.
- Les trois volumes de bruit (périodiques) sont générés au démarrage sur tous les cœurs
  (< 1 s) avec leurs mipmaps (blits GPU), choisis selon l'empreinte de chaque échantillon.

## Architecture

**Ordres de grandeur.** ~8·10¹¹ voxels en surface, ~7·10¹⁹ en volume : rien ne peut être stocké
explicitement. La sphère est *implicite* (fonction analytique des indices du réseau) ; seuls les
coins déplacés sont stockés (`HashMap`, 4 octets par coin).

**Réseau** (`planet.rs`). Cube-sphère à projection équi-angulaire (tan), N = 400 302 cellules
par arête de face (= quart de méridien / 25 cm). Un coin est identifié par ses coordonnées
entières sur le cube (X,Y,Z) ∈ [0,N]³ + couche radiale k : un coin sur une arête ou un sommet du
cube a un identifiant unique quelle que soit la face, les coutures sont exactes par construction.

**Coins déformables.** Chaque coin peut se déplacer de ±0,25 cellule par axe (quantifié en i8,
résolution ≈ 0,5 mm). Comme deux voxels voisins partagent leurs coins, chaque arête reste dans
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
`gl_VertexIndex`. Positions en f64 côté CPU, rendu relatif à la caméra (précision millimétrique à
63 km du centre), profondeur inversée infinie en D32F (plan proche à 1 cm). Un index buffer
partagé, **un `vkCmdDrawIndexedIndirect` pour toute la planète**, plus un pour l'eau
(après copie de la couleur et de la profondeur du terrain). Les bordures sont tracées
analytiquement dans le fragment shader (anticrénelage par `fwidth`, fondu quand un voxel fait
moins de ~3 px) : voxel (noir), bloc de 32 (orange), bloc de 1024 (cyan).

Mesuré sur Intel Panther Lake (iGPU), fenêtre HiDPI en 2880×1620 (4,7 Mpx), caméra immobile,
sans vsync : 65 à 76 fps sur les vues au sol, 120 en orbite. Détail du coût au sol : la
tessellation ≈ 10 %, les ombres de carte de hauteur ≈ 0, l'échantillonnage des textures
(RGBA8 non compressées) l'essentiel ; sans textures, le même shader tourne à 130 fps. Piste
suivante : compression GPU des textures (BC1/BC4/BC5, 4× moins de bande passante).
LOD et culling : 0,5 à 0,6 ms CPU par image.
