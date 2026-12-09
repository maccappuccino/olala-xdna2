# Roofline multiniveau et cascade pour Mamba sur XDNA 2

## Enseignements de la publication

L’étude FlashAttention compare quatre placements du même algorithme. L’implémentation fusionnée MLIR-AIR conserve scores et état de softmax dans la mémoire des cœurs AIE, consomme les résultats dans leur disposition matricielle et fusionne les partiels sur la cascade. Le placement IRON évalué conserve davantage d’intermédiaires en MemTile. Sur le HX 370 fixé à 1,3 GHz, pour la configuration comparée de dimension de tête 64, le chemin fusionné atteint environ deux fois le débit IRON aux séquences longues. La latence publiée est un minimum après chauffe, et la Table 5 compte le travail des GEMM tout en chronométrant l’attention entière. Les chiffres de débit et d’énergie ne se transfèrent pas à Krackan ni à Olala. [Publication, sections 4–7](https://arxiv.org/html/2609.21264v1)

Les principes transférables sont le placement de l’état près de ses consommateurs, la circulation explicite entre niveaux, le broadcast quand les tuiles réutilisent les mêmes données, et un épilogue qui consomme les accumulateurs sans réorganisation en mémoire externe. L’étude partage aussi un canal entrant entre deux opérandes et tolère de la réplication locale pour respecter le routage. Pour Olala, une réplication limitée en SRAM peut servir le pipeline quand elle évite des relectures DDR ou des routes longues. Mesurer chaque niveau séparément prévient un déplacement du goulet de DDR vers MemTile ou L1. [Publication, sections 4.4 et 5](https://arxiv.org/html/2609.21264v1)

## Budget Mamba

Projection INT8 à 512 × 1 536 × 7 680, 12,08 Gop, K96 à deux rejeux. Les intensités et planchers ci-dessous utilisent les octets logiques et les capacités agrégées du papier, à 32 bits/canal/cycle. La colonne 1,8 GHz est une sensibilité au HCLK rapporté par le pilote. La fréquence effective et les capacités par direction sur Krackan restent à mesurer. Les lignes ne s’additionnent pas avec un pipeline idéal, et les charges inégales, arbitrages, DDR et verrous augmentent la durée.

| Niveau, volume par appel | Intensité utile | Plancher à 1,3 GHz | Sensibilité à 1,8 GHz |
| --- | ---: | ---: | ---: |
| Shim A + B + C, 20,97 MB | 576 op/B | 252 µs | 182 µs |
| Trajets entre MemTile et cœurs, comptés au côté MemTile avant/après diffusion, 44,73 MB | 270 op/B | 179 µs | 129 µs |
| Trajets entre MemTile et cœurs, comptés à chaque interface de cœur, 204,47 MB | 59 op/B | **614 µs** | **444 µs** |

A est réémis quinze fois et B est réémis deux fois, soit 12,29 MB et 24,58 MB aux sources MemTile. Le broadcast envoie A à huit colonnes et B à quatre rangées, donc chaque entrée représente 98,30 MB aux récepteurs L1 pris ensemble. Les 7,86 MB de C sont comptés une fois dans ces deux lignes. La ligne MemTile exclut les trajets depuis/vers le shim. Il faut aussi compter en local les relectures des accumulateurs depuis SRAM et les écritures entre panneaux K. Le modèle donne un plafond de 19,7 à 27,2 TOPS à la frontière des cœurs même avant ces coûts. La cible de 30–35 TOPS exige de réutiliser les données en aval du broadcast, y compris si le trafic shim est idéal. Les 1,851 ms mesurés sans MAC englobent en plus la configuration, les verrous et l’épilogue. [Budget de cycles expérimental](budget-aie2p-olala.md#budget-du-flux-k96-et-groupement-des-blocs-m)

Réduire de moitié les réceptions L1 de chaque opérande donne un **budget de conception** d’environ 106 MB avec C. À 1,3 GHz, le plancher agrégé devient 319 µs, soit environ 38 TOPS. Le plancher de calcul tiré de 38,32 TOPS résidents est de 315 µs. Une projection à 35 TOPS doit terminer en 345 µs. La marge de 26 µs au-dessus du plus grand de ces planchers demande un recouvrement presque complet. Le chiffre de 106 MB est une condition d’architecture à vérifier, pas le trafic d’un prototype. La publication donne aussi une géométrie BFP16 native 8 × 8 × 8. Son plafond pour FlashAttention provient d’un comptage d’instructions du kernel fusionné entier. Il ne valide ni le débit par cycle ni le plafond retenu précédemment pour une projection BFP16 Olala. Le nouvel étalon devra utiliser les paquets VLIW réellement émis et mesurer le débit résident BFP16 séparément. [Publication, Tables 1–2 et section 5.2](https://arxiv.org/html/2609.21264v1)

## Architecture à départager

Utiliser deux paires verticales par colonne. Dans chaque paire, les cœurs calculent deux moitiés de K du même bloc M×N. Le cœur nord expédie sa somme INT32 sur la cascade vers le cœur sud. Seul le sud agrège, applique les échelles et émet BF16. Deux flux de retour par colonne au lieu de quatre ramènent la coupure de sortie à **16 flux visés** contre les 32 du graphe K96. À sortie identique, la quantité de C écrite en DDR reste la même. La cascade déplace 15,73 MB INT32 logiques à l’échelle de la projection si chaque élément ne traverse qu’un seul lien, et doit à son tour faire partie du budget. Les deux moitiés utilisent les mêmes échelles par token et par canal. Limiter l’arrondi au BF16 final préserve la somme INT32 de référence.

Le split-K seul ne garantit aucune baisse globale d’A ou de B. Le plan de réutilisation doit faire tourner plusieurs sous-blocs M sur le même panneau B à l’intérieur de L1, et plusieurs sous-blocs N sur A. Commencer par évaluer des sous-blocs M/N de 32, dimensionner les partiels et les fenêtres ping-pong dans les 64 Kio par cœur, puis vérifier les volumes issus des descripteurs. Réduire l’étendue M d’un sous-bloc augmente le nombre de passages sur B si le nombre de réutilisations locales reste fixe. Le budget des fenêtres — accumulateurs, buffers DMA, pile et banques — précède donc l’autotuning. Un premier incrément doit isoler la coupure de sortie avec un contrôle sans MAC sur deux paires par colonne. Une fois le calendrier de transferts validé, conserver les MAC indépendants dans des paquets qui émettent aussi les chargements. À terme, l’épilogue pourra livrer les bandes BF16 utiles directement au consommateur Mamba pour réduire encore C. Cela nécessite de respecter les dépendances chronologiques et l’ordre des états MIMO. [Cascade et récurrence dans Olala](xdna-engine.md)

## Choix de compilateur et validation locale

MLIR-AIR représente ce placement avec `air.launch`, `air.segment`, des herds à placement contrôlé et des canaux entre mémoires explicites. Les dépendances asynchrones et les passes de broadcast, ping-pong et optimisation de descripteurs aident à explorer un pipeline différent. Le canal `npu_cascade` relie des voisins physiquement compatibles. AIR abaisse vers la même architecture et doit satisfaire les mêmes banques, DMA et routes. Un changement de compilateur seul ne libère donc aucune voie. L’expérience comparative doit conserver les noyaux Peano et le calendrier logique, puis comparer route, buffers et descripteurs abaissés. AIR n’a pas été compilé ni exécuté sur cet hôte dans cette série. [Modèle de calcul AIR](https://xilinx.github.io/mlir-air/dev/AIRComputeModel/) · [Passes AIR](https://xilinx.github.io/mlir-air/dev/AIRTransformPasses/) · [Exemple matériel de cascade entre herds](https://github.com/Xilinx/mlir-air/blob/main/programming_examples/herd_dataflow/run.py)

Le SDK IRON local permet déjà de vérifier le mécanisme avec `CascadeFlow` et les intrinsics Peano. Sur Krackan, le banc `--mamba-cascade` a transmis **16 Kio** de partiels INT32 (64×64, deux moitiés K=768) et vérifié **4 096 valeurs exactes** après réduction. Les partiels de ce microbanc sont préparés sur CPU. Le désassemblage émet `vmov mcd`, `vmov … scd` et `vadd.32`. Ce test valide la liaison physique et la convention numérique. Le débit du pipeline complet et la validité du placement sur 32 cœurs restent à mesurer. Réutiliser cette brique avec le MMUL et l’épilogue BF16 existants dans IRON avant d’introduire une deuxième chaîne de build. [Reprise](history/status-2026-12-08.md#roofline-et-cascade-de-la-projection-mamba)

```bash
bash scripts/quantized-tile-job.sh --mamba-cascade
```

Journal local `.work/results/quantized-tile.ojkCP6M4/tile.json`. Profils stables sans changement. La validation Olala BF16/Safe2, des logits, et des tokens par joule doit suivre uniquement si le nouveau graphe dépasse le contrôle IRON à dimensions identiques.

## Flux complet sans MAC à 32 tuiles

Le nouveau graphe physique réalise deux paires verticales par colonne. Les panneaux B sont répartis en deux moitiés de K et diffusés à deux cœurs par moitié. Chaque cœur conserve un panneau B assez longtemps pour le partager entre deux panneaux A correspondant à deux blocs M. Seize queues C remontent les résultats BF16. À l’interface des cœurs, les réceptions logiques de B passent de 98,30 à 49,15 MB. A reste à 98,30 MB et C à 7,86 MB. Le total est donc d’environ 155,32 MB hors cascade. Les buffers côté hôte restent à 20,97 MB.

Le banc remplace les MMUL par une réduction légère des marqueurs de chaque panneau. Cela vérifie l’association des flux, la cascade et l’épilogue sans ajouter le coût du GEMM. Les chronos sont des médianes hôte après trois chauffes et sur 25 appels. Les résultats ne mesurent ni les TOPS utiles ni les tokens/joule.

| Contrôle sans MAC à la forme Olala | Routes de sortie | Octets de cascade par appel | Médiane |
| --- | ---: | ---: | ---: |
| K96 à deux rejeux, sans cascade | 32 | 0 | 1,851 ms |
| Split-K, réduction dense et épilogue séparé | 16 | 15,73 MB | 3,744 ms |
| Split-K, marqueur compact et épilogue séparé | 16 | 0,061 MB | 3,683 ms |
| Split-K, réduction dense fusionnée à l’épilogue | 16 | 15,73 MB | **2,907 ms** |

Le contrôle compact transporte un seul vecteur de marqueurs par sortie. Il préserve le rendez-vous de cascade et ne constitue pas un format pour les vrais partiels. La différence de 61 µs avec le contrôle dense indique que réduire les octets sur la cascade seule laisse l’essentiel du coût de ce graphe. La fusion évite le tampon INT32 matérialisé sur le cœur sud et gagne environ 0,81 ms dans le contrôle initial à échelles uniformes (2,933 ms). Le test fusionné à échelles distinctes reproduit exactement les 3 932 160 valeurs BF16 attendues et mesure 2,907 ms. Les résultats ne répartissent pas le coût restant entre l’ordonnancement des entrées, la concentration de l’épilogue et les attentes de sortie. L’architecture ne dépasse pas le contrôle sans MAC actuel. Le calcul complet n’est donc pas intégré. La prochaine comparaison doit distinguer l’agrégation des routes d’une réduction du nombre de cœurs exécutant l’épilogue. IRON permet de mener cette comparaison sans introduire une deuxième chaîne de build.

```bash
bash scripts/quantized-tile-job.sh --mamba-cascade-floor
bash scripts/quantized-tile-job.sh --mamba-cascade-floor --compact-cascade
bash scripts/quantized-tile-job.sh --mamba-cascade-floor --fused-epilogue
```

[Commandes et journaux de reprise](history/status-2026-12-08.md#flux-en-cascade-à-32-tuiles-sans-mac)

## Épilogue distribué et sorties mutualisées

L’ablation garde le graphe K96 sans MAC avec rejeu A et B. Tous les chemins utilisent les mêmes entrées synthétiques, initialisent les sommes à zéro INT32 et gardent les mêmes acquisitions de panneaux. Le routage à paquets utilise un regroupement temporel de quatre producteurs vers un canal de réception MemTile par colonne et conserve les 32 cœurs actifs pour l’épilogue. L’IR abaissé montre les quatre FIFO source par colonne. Un marqueur BF16 par enregistrement vérifie les quatre producteurs et le nombre de sorties. L’ordre entre producteurs est libre, donc cette disposition demeure un contrôle et ne garantit pas la restitution ordonnée du tenseur Olala.

| Contrôle sans MAC, 25 appels | Routage | Sortie BF16 | Médiane |
| --- | --- | ---: | ---: |
| Épilogue complet | Circuit | 7,86 MB | 2,456 ms |
| Conversion INT32 → BF16 sans échelles | Circuit | 7,86 MB | 0,887 ms |
| Remplissage BF16, sans conversion ni échelles | Circuit | 7,86 MB | 0,716 ms |
| Remplissage BF16, sortie mince | Circuit | 61,44 kB | 0,592 ms |
| Épilogue complet et marquage | Paquets | 7,86 MB | 2,522 ms |
| Remplissage BF16 et marquage | Paquets | 7,86 MB | 0,702 ms |
| Épilogue 16 voies, sortie bloquée 8×8 | Circuit | 7,86 MB | 1,997 ms |

À trafic constant, la conversion expose 171 µs et les échelles exposent 1 569 µs sur le chemin critique. Réduire la sortie de 128× en mode remplissage enlève 125 µs. Les 592 µs restants incluent l’amorçage, les entrées A/B, les verrous, les écritures minimales et la terminaison hôte. Ces différences sont des effets nets sur le temps total. Elles ne s’additionnent pas comme des mesures séparées des unités matérielles quand le recouvrement varie. La référence sans MAC de 1,851 ms est issue d’une session antérieure. La comparaison de routage s’appuie sur le contrôle de cette campagne à 2,456 ms. Le marquage ajoute du travail au chemin à paquets.

Le désassemblage Peano du noyau complet contient des séquences `vconv.fp32.bf16`, `vconv.bf16.fp32`, `vmul.f` et de la conversion au stockage. Dans les deux objets examinés, les multiplications et conversions vectorielles ne partagent pas de paquet VLIW avec un chargement ou stockage vectoriel ordinaire. Certaines partagent un paquet avec de l’arithmétique scalaire ou des mises à jour d’adresse. Ce constat est statique et ne donne pas les cycles d’attente. Le noyau bloqué double le nombre d’éléments traités par itération et stocke deux rangées du bloc dans un vecteur contigu. Son contrôle sans MAC gagne 18,7 %. Un essai avec MAC à 256 × 192 × 512 vérifie 48 lignes non nulles bit à bit après déblocage de C. La disposition bloquée nécessitera un consommateur compatible pour réaliser le gain de bout en bout.

La cascade Split-K à 16 épilogues reste écartée. La mutualisation par paquets valide le routage sans amortir l’épilogue. La réduction des mises à l’échelle flottantes est prioritaire sur le tuilage. Évaluer toute contrainte sur les facteurs de quantification avec un contrôle numérique, puis des logits sur Olala complet. Les modes stables et le format de sortie historique restent disponibles.

Journaux locaux `.work/results/quantized-tile.TGEeJi09/` (complet circuit), `.work/results/quantized-tile.sjOZoKFb/` (conversion), `.work/results/quantized-tile.NgTD7bOB/` (remplissage), `.work/results/quantized-tile.kjLeqop9/` (sortie mince), `.work/results/quantized-tile.M9Pdfjmi/` (paquets), `.work/results/quantized-tile.Aie0bPeh/` (paquets remplissage), `.work/results/quantized-tile.IAORmt0D/` (bloqué) et `.work/results/quantized-tile.oqmIr37G/` (contrôle non nul).

## English summary

The FlashAttention study motivates rewriting the Olala dataflow around core-local intermediates, broadcasting and hardware cascade. On the current K96 projection, the logical core-facing traffic is 204.47 MB per call, yielding an optimistic 444–614 µs floor under the paper's channel-rate model. The proposed split-K schedule targets 16 output routes instead of 32 and requires additional input reuse inside L1. A two-core Krackan test moved 16 KiB over the actual cascade and produced 4,096 exact INT32 sums. AIR provides the constructs to express the new schedule and inspect lowering. Its performance and the full-array mapping remain unvalidated.

On all 32 tiles, the split-K transport reduced output routes from 32 to 16 and halved logical B arrivals at L1. The fused no-MAC control took 2.907 ms with exact BF16 canary outputs, behind the existing 1.851 ms no-MAC control. The full GEMM remains unintegrated.

With 32 epilogue cores, packet merging took 2.522 ms against a matched 2.456 ms circuit control. Scaling exposed most of the runtime in the no-MAC ablation. A 16-lane blocked BF16 epilogue reduced the no-MAC time to 1.997 ms, with a separate exact small nonzero check. Split-K cascade remains on hold.

## Cycles INT8 mesurés avec le tampon HRX explicite

La projection K96 à 16 cœurs et 256 × 1536 × 7680 marque un seul cœur pour la trace. Les panneaux MAC prennent 2 216 cycles médians. La conversion et l’application des échelles prennent 71 049 cycles par sortie. Le traitement bloqué à 16 valeurs les réduit à 35 539 cycles et celui à 32 valeurs à 19 593 cycles. Sur 32 cœurs et M512, la sortie à 32 valeurs passe de 3,097 à 1,370 ms par projection. Les 48 lignes échantillonnées sont exactes après remise en ordre, hors chronométrage. [Lecture des traces IRON](https://xilinx.github.io/mlir-aie/latest/programming_guide/section-4/section-4b/)

The explicit HRX trace buffer validated the INT8 epilogue as the dominant phase before vectorization. Processing 32 output values at once reduced the matched 32-core projection from 3.097 to 1.370 ms. The tested rows matched the BF16 reference after unpacking. The kernel remains experimental.

À 64 valeurs, l’épilogue K96 prend 11 433 cycles médians sur le cœur tracé et le noyau complet 1,265 ms sur 32 cœurs, soit 9,55 TOPS. Les 48 lignes contrôlées restent exactes après remise en ordre. Le microbloc avec huit accumulateurs est écarté après une hausse de 2 216 à 4 725 cycles médians par panneau MAC et un débit complet de 4,21 TOPS.
