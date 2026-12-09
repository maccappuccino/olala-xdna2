# Choix de précision et de dataflow pour les GEMM Mamba

## Résultats publiés et techniques réutilisables

*Striking the Balance* publie sur Ryzen AI 7 350 jusqu’à 38,05 TOPS INT8 → INT8, 31,52 TOPS INT8 → INT16, 25,31 TOPS INT8 → INT32 et 14,71 TFLOPS BF16 → BF16. Ce sont les maxima d’un balayage de grandes formes, sans notre épilogue Olala. Les résultats sont moyennés sur 100 appels hôte. Le BFP16 natif est hors de son périmètre expérimental. Ne pas comparer ces maxima avec un dénominateur BFP16 supposé identique. [Publication, §5.2–5.3](https://arxiv.org/html/2512.13282v1)

Le papier équilibre trois niveaux de tuilage. Les registres déroulent le MMUL. Le tuilage L1 réutilise A et B et conserve C jusqu’à la fin de K, avec double tampon pour les deux entrées. Le tuilage L2 élargit la tranche K contiguë en DDR, tandis que les DMAs de shim, MemTile et tuile de calcul se partagent les transformations de disposition avant MMUL. Les groupes de descripteurs sont pipelinés et se libèrent derrière les fins de sortie. L’étude mesure 30,77 TOPS INT8 → INT16 avec ce recouvrement, contre 22,21 TOPS en reconfiguration séquentielle. Sur sa forme proche de 4K carrée, garder un seul tampon C libère assez de SRAM pour monter de 26,1 à 30,77 TOPS. Ce compromis ne peut pas être extrapolé à K1536 à partir de la seule forme du micro-noyau. [Publication, §4 et §5.3.2–5.3.3](https://arxiv.org/html/2512.13282v1)

*TileFuse* pré-empaquette les poids en ordre de consommation par colonne AIE, avec les échelles et les offsets dans le flux. Le cœur décompresse le panneau W4 ou W8 une fois, le garde en L1 et réutilise sa représentation BF16 sur plusieurs blocs d’activation. Les auteurs utilisent des groupes de 128 en W4A16 et une échelle par canal en W8A16. Sur leurs plateformes, Krackan atteint environ 12 TOPS et Strix environ 9 TOPS dans la série mixte. Les gains annoncés sur l’énergie portent sur le préremplissage de modèles différents, dans un moteur hybride avec attention iGPU. Les GEMV restent derrière le CPU de la publication. Cette répartition renforce la priorité à Mamba préremplissage et garde le décodage SIMD comme référence. [TileFuse, §4–6](https://arxiv.org/html/2606.11357v1)

La propriété importante pour Olala est d’éviter une échelle flottante par produit de sortie quand le format permet de déquantifier une fois par poids réutilisé. Un épilogue fixe avec mantisse entière et décalage est également envisageable, mais le gain dépend des instructions Peano et du périmètre de la conversion finale BF16. Restreindre les deux échelles à une puissance de deux est un test de qualité distinct d’une approximation fixe à mantisse fine. Un facteur précalculé par élément de C gonflerait le trafic et annulerait une partie du bénéfice. Dans FastFlowLM, les poids BFP16 sont déjà convertis et placés hors du chemin chaud. Le port a des panneaux B contigus, un pool MemTile, la diffusion aux cœurs et un épilogue BF16 sans les deux échelles du chemin INT8.

## Test Olala BF16 complet, largeur FastFlowLM compacte

Les 7 344 sorties utiles sont arrondies à 7 360 au lieu de 7 680. Le noyau FastFlowLM existant garde le bloc N de 64 et programme moins de blocs sur les dernières colonnes. Les 29 poids sont empaquetés directement depuis le BF16 officiel. Un seul binaire de bench et une même bibliothèque expérimentale servent les deux variantes. Série ABBA sur Krackan, Ubuntu Balanced et NPU Default, six cœurs CPU épinglés, trois passages par point. La sortie garde l’ordre attendu par Olala. La largeur compacte intervient uniquement pour un lot exact de 512 tokens.

| Variante | Préremplissage 512 | Débit sur 512 + 32 | J SoC/token | Tokens/J SoC |
| --- | ---: | ---: | ---: | ---: |
| FastFlowLM BFP16 N7680 | 386,10–386,51 t/s | 187,76–188,21 t/s | 0,1264–0,1285 | 7,78–7,91 |
| FastFlowLM BFP16 N7360 | 386,34–389,10 t/s | 186,73–187,63 t/s | 0,1263–0,1269 | 7,88–7,92 |

Les poids liés passent de 367,03 à 351,74 Mio pour les 29 couches (−4,17 %). Les 29 déports sont vérifiés sur les deux profils. Sur quatre blocs WikiText-2, les deux variantes donnent le même KLD moyen affiché de 0,002489 et 98,333 % d’accord top-1 face au CPU BF16. Le modèle complet ne montre pas de gain de débit ou d’énergie suffisamment net pour promouvoir la variante. Les journaux du compilateur signalent des DMA potentiellement non libérés explicitement. Les passages ont terminé, mais les charges longues restent à valider. Journaux `.work/results/bf16-xdna.aOj3dwe7/`.

## Criblage numérique W8A16, W4A16 et échelles fixes

Six tenseurs BF16 officiels des couches 0, 15 et 28 et 32 entrées synthétiques BF16. Calcul CPU FP32 des produits après reconstruction des poids en BF16. W8 est symétrique par canal. W4 utilise un quantificateur min/max affine par groupe K de 128, sans calibration AWQ. Le contrôle W8A8-pow2 impose des puissances de deux à A et B. Les erreurs sont des L2 relatives sur les sorties, face à la projection des poids BF16 d’origine.

| Format simulé | Erreur L2 relative |
| --- | ---: |
| W8A16 | 0,80–0,94 % |
| W8A8, échelles libres | 1,17–1,27 % |
| W8A8, puissances de deux | 1,57–1,75 % |
| W4A16 affine G128 | 9,59–10,91 % |

Ce contrôle ne prédit pas les logits ni le débit NPU. Il justifie d’essayer W8A16 avant le W4 non calibré sur les projections sensibles. Le chemin W4 de la publication est un candidat pour des poids calibrés ou les projections qui passent un contrôle de sensibilité. Le port public TileFuse/Peano a été relu au commit `9f05d55d859a57e00ff53e9dcc09f62d6effc0a9`. Son lancement aux dimensions Olala bloque au démarrage sur `TensorTiler2D`, absent du SDK FastFlow 0.1.0 local. Le port est prévu pour MLIR-AIE 1.4.1. Aucun temps W4A16 n’a été mesuré ici. L’opérateur local FastFlow `DequantBFP` produit le format BFP16 à partir de q4nx dans une étape dédiée. Il ne valide pas une déquantification de panneaux fusionnée au GEMM. [Port et mesures Strix](https://github.com/Jonas-Augustinus-Linus/ryzen-npu-linux/tree/9f05d55d859a57e00ff53e9dcc09f62d6effc0a9/examples/mlir-aie/w4a16_gemm) · [Sources TileFuse](https://github.com/glassescrab/mlir-aie/tree/feature/update-mix-mm-int4-verification)

## Reproduction et suite

```bash
FLM_REFERENCE="$PWD/.work/results/bf16-xdna.GaFCPU4I" bash scripts/bf16-xdna-job.sh --compact-flm
OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/.work/llama.cpp/gguf-py" \
  .work/iron/bin/python -B scripts/mamba-quantization-proxy.py .work/models/Olala-v1.0-mini-7A1B-bf16.gguf
```

Conserver FastFlowLM BFP16 N7680 comme contrôle expérimental et les profils stables existants. L’essai suivant doit reprendre le micro-noyau W8A16 publié en conservant la diffusion B de FastFlowLM ou la chaîne TileFuse compatible. Comparer à l’échelle de la projection avec échelles embarquées, déquantification unique en SRAM, données contiguës et sortie BF16, puis valider les logits et l’énergie sur le modèle complet seulement si le noyau progresse. Les 60–70 % du plafond restent un objectif de recherche mesuré par format et par phase.

## English summary

The published fast integer GEMMs benefit from compact outputs, multilevel tiling and overlapped buffer descriptor scheduling. TileFuse gives a separate W8A16/W4A16 path that dequantizes each weight panel once and reuses it across several activation blocks. On full BF16 Olala, removing 320 padding channels from FastFlowLM saved 4.17% of projection weight storage with unchanged reported WikiText-2 quality and no clear throughput or energy gain. A numerical proxy using official Mamba weights favors W8A16 over uncalibrated W4A16. The public W4A16 port needs an isolated compatible compiler environment. No stable profile changed.

## W8A16 — budget local et réutilisation native

Le banc conserve les bandes de 32 lignes et le panneau 128 × 64 du micro-noyau FastFlowLM. Le BF16 des activations et le MMUL BFP16 natif ne changent pas. Une voie convertit les codes W8 avec 64 échelles générales BF16, transpose les sous-blocs 8×8 puis produit le flux natif `bfp16ebs8`. Une seconde voie contraint l’échelle de chaque canal à une puissance de deux. Le panneau arrive prétransposé et le décodeur associe ses mantisses aux octets d’exposant avant l’écriture du flux BFP16. Les deux reconstructions contrôlées sont exactes par rapport à leur représentation de référence.

| Objet mesuré | Temps | Entrée B par panneau 128 × 64 |
| --- | ---: | ---: |
| FastFlowLM N7680, projection complète, 512 × 1 536 × 7 680 | 1,075 ms / 11,23 TFLOPS | 9 216 octets |
| Décodeur W8 à échelles générales, pente en SRAM | 0,763 µs/panneau | 8 320 octets |
| Construction W8 à exposants, pente en SRAM | 0,505 µs/panneau | 8 256 octets |

Les pentes utilisent la différence des médianes de 128 et 16 passages dans un dispatch, avec deux contrôles à 16. Le modèle complet n’a pas été modifié. Un second banc enchaîne 32 panneaux résidents sur une tuile avec le **même** noyau FastFlowLM. Il compare le BFP16 pré-empaqueté et la reconstruction W8 à exposant du **même** contenu BFP16 avant le premier MMUL. Chaque panneau déquantifié sert à un ou deux appels du noyau à activations résidentes. Le test vérifie la dernière sortie non nulle bit à bit. Les deux appels à activations identiques servent à mesurer la réutilisation, sans prétendre former deux blocs Olala distincts.

| Calculs par panneau | BFP16 empaqueté | W8 → BFP16 sur tuile | Surcoût W8 par bloc |
| ---: | ---: | ---: | ---: |
| 1 | 264,77 µs | 277,55 µs | 0,399 µs |
| 2 | 318,24 µs | 330,49 µs | 0,192 µs |

À N7680, BFP16 lit 13,27 MB de poids liés. Le W8 à exposant en lirait 11,89 MB par passage, soit 1,38 MB de moins. À 50 GB/s, le gain de transfert pour un passage unique est d’environ 28 µs. Avec 15 groupes N, 12 panneaux K et deux blocs M par cœur, amortir la déquantification sur les deux blocs ramène à 180 conversions par cœur. Au surcoût résident mesuré, cela correspond à environ 69 µs si la reconstruction reste séquentielle. Ce sont des budgets et non une mesure sur les 32 cœurs. Il faudrait recouvrir au moins une quarantaine de microsecondes à ce point de fonctionnement, tout en respectant les banques et les tampons SRAM. Accumuler les deux blocs M dans le même passage consomme davantage de L1. Un surcoût de routage ou une réduction de la profondeur de double tampon peut effacer l’économie.

Le proxy de qualité utilisant six poids Mamba officiels donne 1,08–1,29 % de L2 pour W8A16 à échelle puissance de deux, contre 0,80–0,94 % avec des échelles libres. Ce contrôle porte sur des activations synthétiques et ne suffit pas pour décider du mode de quantification de production. Les mesures actuelles favorisent le BFP16 pré-empaqueté tant que le décodeur W8 reste sur le chemin critique. Le prochain essai doit comparer une déquantification recouverte avec le noyau natif, sans nouveau transfert hôte des poids élargis. Aucun token par joule W8A16 n’a été mesuré.

```bash
bash scripts/xdna-hardware-audit-job.sh --w8-bfp-budget
bash scripts/xdna-hardware-audit-job.sh --w8-bfp-pow2
bash scripts/xdna-hardware-audit-job.sh --w8-bfp-native-reuse
```

Journaux locaux `.work/results/xdna-hardware.FmIsuL9t/`, `.work/results/xdna-hardware.usWsjPdP/` et `.work/results/xdna-hardware.W7DtzXdb/`.

In the W8A16 probe, a reconstructed panel matched the prepacked native BFP16 reference bit for bit when fed to the same FastFlowLM kernel. Reusing the panel twice halved the incremental decode cost per block; projected savings in weight transfers do not yet cover the measured sequential cost. The next viability test is decode/compute overlap with the original 32-tile flow.
