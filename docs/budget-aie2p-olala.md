# Budget de rendement AIE2P pour Olala

Le programme de recherche vise **30 à 35 TOPS INT8 utiles** sur les projections matricielles compatibles, soit 60 à 70 % des 50 TOPS annoncés par AMD pour le Ryzen AI 5 340. Le point de départ est 6,16 TOPS en Performance, 6,32 TOPS en Turbo pour le GEMM carré et 6,02 TOPS dans l’audit Balanced/Default. Le nouveau travail est mesuré avec Ubuntu Balanced et NPU Default, sans écriture de mode. Les conclusions matérielles portent sur Krackan. [Fiche AMD](https://www.amd.com/en/products/processors/laptop/ryzen/ai-300-series/amd-ryzen-ai-5-340.html) · [Audit initial](audit-materiel-xdna2.md)

## Sous-plafond mesuré dans une tuile

Le nouveau noyau INT8 conserve quatre accumulateurs 8 × 8 et réutilise chaque vecteur d’opérande deux fois. Il charge une fois 1 Kio de A et 1 Kio de B depuis l’hôte, répète une contraction 16 × 64 × 16 sur ces panneaux en SRAM locale, puis rend 1 Kio de résultats INT32. Les quatre sorties bloquées ont été vérifiées à l’entier près face à NumPy à chaque durée. Le désassemblage Peano présente des paquets qui émettent `vlda`, `vldb` et `vmac` ensemble.

| Passes résidentes | Médiane hôte, 25 appels |
| ---: | ---: |
| 1 024, contrôle initial | 234,77 µs |
| 8 192 | 424,51 µs |
| 16 384 | 636,50 µs |
| 1 024, retour contrôle | 234,93 µs |

La pente entre les deux plus longues durées donne **1,27 TOPS sur une tuile**, soit **40,5 TOPS projetés sur 32 tuiles dans les mêmes conditions locales**. Le calcul retranche la partie fixe commune aux appels. L’ordonnée à l’origine, environ 213 µs, inclut l’API, les FIFO et le transfert unique. Elle ne représente pas un coût HRX universel. Avec HCLK déclaré à 1,8 GHz, la pente correspond à environ **47 cycles équivalents** par panneau de 32 instructions matricielles, face à 32 cycles au plafond de 512 MAC/cycle. Ces cycles sont estimés à partir du temps hôte, sans compteur AIE. Il reste à démontrer le débit simultané de l’array et à mesurer la part DMA, les blocages de FIFO et la fréquence effective de calcul. [Caractéristiques et hiérarchie AIE2P](https://xilinx.github.io/mlir-aie/1.4.5/skills/aie-iron-design/references/architecture/) · [Planification des noyaux](https://xilinx.github.io/mlir-aie/latest/programming_guide/section-4/section-4d/)

Le plafond de calcul extrapolé à partir de 1,8 GHz et de 512 MAC/cycle est de 58,98 TOPS INT8 (deux opérations par MAC), distinct de la spécification produit de 50 TOPS. Pour le BFP16, l’hypothèse de 256 MAC/cycle donne 29,49 TFLOPS au même HCLK, soit **17,7–20,6 TFLOPS** pour une cible de 60–70 % de ce plafond analytique. Le chemin FastFlowLM est à 11,22 TFLOPS mesurés. Pour l’INT4, la cible doit être définie sur l’implémentation INT8 × INT4 effectivement émise, en comptant les instructions de dépaquetage et les échelles par groupe. L’API AIE expose des chemins mixtes avec dépaquetage avant MAC INT8, donc compacter B ne justifie pas de doubler le plafond de calcul. Le débit résident INT4 et celui du bloc de quantification restent à mesurer. [AIE API, produits mixtes AIE2P](https://github.com/Xilinx/aie_api/blob/main/include/aie_api/detail/aie2p/mmul_8_4.hpp) · [Documentation FastFlow](https://rocm.github.io/FastFlow-SDK/reference/operators/)

## Budget Mamba-3 MIMO, projection jointe

La forme de benchmark est 512 × 1 536 × 7 680, soit **12,08 milliards d’opérations** sur l’image actuelle. Les 336 canaux de remplissage représentent 4,375 % de ce travail. Pour les seuils de 30 puis 35 TOPS, une projection physique devrait se terminer en **403 puis 345 µs**, soit 725 000 et 621 000 cycles équivalents à 1,8 GHz. Le plancher idéal arithmétique seul est de 205 µs. L’extrapolation du noyau résident donne 298 µs, ce qui ne laisse que 105 puis 47 µs au reste de la chaîne si tout était séquentiel. Le recouvrement DMA/calcul est nécessaire.

| Sortie, A/B INT8 | Minimum A + B + C par projection | Bande passante minimale à 30 / 35 TOPS |
| --- | ---: | ---: |
| INT32 vers l’hôte | 28,31 MB | 70,3 / 82,0 GB/s |
| BF16 après échelle sur AIE | 20,45 MB | 50,8 / 59,2 GB/s |
| INT8 après échelle sur AIE | 16,52 MB | 41,0 / 47,9 GB/s |

Ces budgets supposent une lecture unique de A et B et une écriture de C. Relectures, métadonnées de quantification et pages non contiguës s’ajoutent. Le repère de lecture CPU de 62,07 GB/s ne mesure pas la bande passante DDR vue depuis le NPU. Il situe l’exigence de 70–82 GB/s d’une sortie INT32. La réduction des octets de C et la consommation locale des intermédiaires sont prioritaires. [Repère mémoire Krackan](cpu-zen5.md#topologie-et-lecture-mémoire)

| IRON INT8 → INT32 sur 32 tuiles | Tuile M × K × N | Latence | TOPS |
| --- | --- | ---: | ---: |
| Standard | 64 × 64 × 64 | 1 619 µs | 7,463 |
| Panneaux K128 | 32 × 128 × 64 | 2 207 µs | 5,473 |
| Panneaux K256 | 32 × 256 × 32 | 1 640 µs | 7,364 |

Les trois variantes ont passé le contrôle numérique entier échantillonné. Le contrôle livre 14,9 % du chiffre produit. Le simple élargissement de K ne rapproche pas le chemin de 30 TOPS. La différence entre 1 619 et 298 µs donne une enveloppe d’environ 1,32 ms entre l’expérience locale extrapolée et le GEMM mesuré. Ce résidu englobe des différences de noyau, de disposition mémoire, de transfert et de synchronisation. Il ne peut pas être imputé uniquement au DMA.

## Architecture à prototyper

- **Projection Mamba.** Garder le poids intercalé dans l’ordre des vecteurs MMUL et transférer des blocs contigus. Répliquer le schéma FastFlowLM de pool par colonne, diffusion de B et double tampon. Faire circuler les panneaux sur K avec deux fenêtres indépendantes, en tenant les partiels INT32 dans les accumulateurs pour toute la contraction. La première sortie à viser applique l’échelle et produit directement les deux bandes BF16 utiles dans l’ordre attendu par Olala. Les groupes K n’imposent une réduction intermédiaire que lorsque leurs échelles diffèrent. Comparer les échelles par sortie, puis par groupe pour les tenseurs sensibles, en séparant qualité et coût. [Opérateurs et schémas FastFlow](https://rocm.github.io/FastFlow-SDK/reference/operators/)
- **Récurrence Mamba-3 MIMO.** Sur AIE, consommer les projections d’un bloc et garder les états et les contractions de rang 4 près des tuiles propriétaires. Utiliser une cascade sur K seulement lorsque le découpage local devient limitant et que les partiels n’ont pas à sortir en DDR. Garder les frontières de graphe requises par les couches d’attention et d’experts. Mesurer séparément disponibilité des portes, attente de transfert, contrat d’état et lecture du résultat. La récurrence ne relève pas des mêmes cibles TOPS qu’un gros GEMM. [Réduction inter-tuiles et constat Olala](xdna-engine.md)
- **MoE.** Un expert réalise 1,18 M d’opérations utiles par token sur les deux projections. Ses poids prennent 576 Kio en INT8 et 288 Kio en INT4 avant échelles. À 62 GB/s et sans réutilisation, un modèle idéal plafonne à environ 0,124 et 0,248 TOPS par expert actif, même en ignorant tous les autres flux. Avec 512 tokens, six choix et 256 experts, la moyenne arithmétique n’est que de 12 tokens routés par expert. Le bon seuil dépend de l’histogramme observé. Regrouper les lots réellement routés, puis fusionner montée, ReLU², requantification et descente dans une partition avec intermédiaire local. Maintenir le décodeur GGML pour les petits lots tant qu’un noyau dédié ne prouve pas un gain en latence et joules/token. [Contrôles GGML et asynchronisme](asynchronisme-xdna2.md)

Pour la prochaine mesure, dissocier trois niveaux avec la même boucle INT8 et les mêmes entrées. Mesurer d’abord la pente résidente sur plusieurs colonnes, puis les panneaux empaquetés avec DMA et sortie échelonnée, puis le passage à travers Olala avec contrôle de logits, débit par phase et énergie SoC. La géométrie lue du périphérique doit déterminer les groupes et le nombre de colonnes disponibles. Le noyau local ne dépend pas du nombre de colonnes. Krackan reste la cible minimale et Strix Point/Strix Halo restent à valider sur matériel.

## Mesure sur 32 tuiles et panneaux en flux

Sur Krackan, le banc diffuse une paire de panneaux pré-empaquetés par colonne via la tuile mémoire et agrège les quatre sorties de cette colonne. Le placement est dérivé de la géométrie de la cible IRON. Chaque rangée de calcul effectue les mêmes opérations indépendamment et renvoie ses 256 valeurs. Le contrôle vérifie toutes les sorties à l’entier près. Une première disposition avec deux éclatements indépendants par colonne a dépassé les canaux DMA allouables. Les deux diffusions et la jonction se compilent et s’exécutent sur le NPU. Ce banc mesure la concurrence des cœurs sous une charge résidente.

| Cœurs | Médiane 8 192 passes | Médiane 16 384 passes | TOPS marginaux | TOPS par cœur |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 478,38 µs | 680,60 µs | 1,33 | 1,33 |
| 4 | 428,36 µs | 649,22 µs | 4,86 | 1,22 |
| 16 | 432,68 µs | 655,37 µs | 19,29 | 1,21 |
| 32 | 437,20 µs | 661,35 µs | **38,32** | **1,20** |

Le débit complet représente environ 95 % du repère initial extrapolé (40,5 TOPS) et 90 % de l’extrapolation du contrôle à une tuile de cette série. L’écart par cœur entre 4 et 32 tuiles n’est que de 1,5 %. Le changement de topologie entre une tuile directe et quatre tuiles avec diffusion est confondu avec la variabilité des mesures. La charge minimale de 1 024 passes dure 244–250 µs sur 32 tuiles, contre 235–240 µs sur quatre tuiles. Ces relevés isolent un coût fixe et une légère perte marginale. Ils ne mesurent pas les blocages DMA du GEMM Mamba.

L’expérience suivante enchaîne 64 paires **distinctes** de panneaux par colonne, avec des FIFO à un ou deux tampons. Elle transfère au minimum 1 Mio d’entrées et 2 Mio de sorties INT32 par appel. À une contraction par panneau, le débit hôte est d’environ 0,17–0,24 TOPS, avec une variation importante du contrôle. Avec 64 contractions sur chaque panneau résident, les médianes sont 355,3 µs à un tampon et 350,2 µs avec deux tampons. Le double tampon ne démontre pas de gain robuste ici. Les 64 contractions répétées n’équivalent pas à des projections supplémentaires d’Olala. Accumuler les panneaux K successifs dans un même résultat et échelonner la sortie dans les tuiles évite la réécriture INT32 systématique de ce banc. C’est la prochaine différence architecturale à tester sur Mamba. Journaux `.work/results/quantized-tile.aFGM8qre/` et `.work/results/quantized-tile.KwCue35r/`.

## MoE groupé sur poids Safe2

Le prototype reprend trois experts sélectionnés fréquemment par le routeur de la couche 0 sur 512 activations synthétiques. Le choix stable top-6 utilise les poids réels et conserve l’association token–expert. Pour chaque expert testé, les panneaux BF16 de montée et de descente sont transférés une fois par groupe. Le ReLU² et les intermédiaires restent en SRAM. Les sorties de chaque groupe sont identiques bit à bit au noyau NPU à un token.

| Tokens par expert | NPU groupé, trois experts | Contrôle SIMD GGML, activations distinctes | L2 relative avec GGML |
| ---: | ---: | ---: | ---: |
| 1 | 212–213 µs | 52 µs | 1,17 % |
| 4 | 599 µs | 203 µs | 1,20 % |
| 8 | 1 071 µs | 400 µs | 0,57 % |

À huit tokens, le coût NPU amorti passe d’environ 212 à 134 µs par ensemble de trois experts, soit −37 %. Le CPU SIMD reste environ 2,7 fois plus rapide. Le contrôle CPU appelle la bibliothèque existante séparément par expert pour utiliser les bonnes activations. Le banc couvre un sous-ensemble des routes, avec poids déjà préparés, sans mesure du rassemblement, de la réduction pondérée du top-6 complet ou des tokens par joule. Le prototype ne change pas le placement du modèle. La piste retenue pour le bloc expert est le produit matriciel groupé, où le même panneau sert plusieurs lignes dans des instructions MMUL, suivi d’un épilogue local. Journaux `.work/results/async-experts.DwMkohpw/`.

## Accumulation Mamba avec sortie BF16

Le prototype garde un tampon INT32 de 16 Kio par tuile. Il accumule les 24 panneaux K=64 localement. Le dernier panneau fournit les échelles FP32 par token et par canal, appliquées aux sommes avant l’écriture BF16. Les partiels INT32 ne transitent pas vers l’hôte. Les 48 lignes échantillonnées sur toute la largeur de sortie correspondent bit à bit à la référence NumPy INT32 suivie des mêmes échelles et de l’arrondi BF16.

| Projection 512 × 1 536 × 7 680 | Médiane hôte | TOPS | Buffers liés |
| --- | ---: | ---: | ---: |
| IRON INT8 → INT32 | 1,619 ms | 7,463 | 28,31 MB |
| Accumulation SRAM, échelles et BF16 | 3,055 ms | 3,954 | 45,47 MB |

La programmation stridée avec répétition d’A et B a dépassé la limite de 16 descripteurs actifs par shim. Le prototype mesuré utilise deux tampons et des flux linéaires. Il répète A pour chacun des 15 groupes de colonnes et B pour chacun des deux groupes de lignes. Les 45,47 MB liés se ventilent en 12,53 MB pour A, 25,07 MB pour B et 7,86 MB pour la sortie. À débit de calcul identique, la réduction des écritures de C est absorbée par les relectures liées à cette disposition. Le test ne mesure pas les octets physiques DDR et ne répartit pas le surcoût entre les canaux, le calcul et les blocages FIFO.

La variante `--replay-b` reprend le principe de rejeu de FastFlowLM via la répétition du DMA de tuile mémoire. Elle charge une fois par colonne chaque fenêtre B de 104 448 octets et la diffuse aux quatre cœurs pour chacun des deux blocs M. Avec les mêmes 48 lignes exactes, la médiane passe de 3,055 à **2,404 ms (5,025 TOPS)**. Les buffers liés passent de 45,47 à 32,93 MB. La duplication d’A subsiste et le flux reste derrière IRON INT8 à 1,619 ms. Journaux `.work/results/quantized-tile.Fck9nVXW/`. La comparaison de bout en bout avec le modèle ne devient pertinente qu’après rétablissement du débit de la projection face aux chemins existants. Journaux `.work/results/quantized-tile.4lFH0Nng/`. [Organisation FastFlow](bfp16-fastflowlm.md#doù-vient-le-débit-de-la-projection)

### Rejeu des activations et tuilage K

Le rejeu A conserve une fenêtre par rangée de calcul sur la tuile mémoire, avec les deux blocs de lignes nécessaires. Il la diffuse et la rejoue quinze fois pour les groupes de colonnes. À K96, A passe de 12,29 à 0,819 MB et le total A+B+C lié de 32,44 à 20,97 MB. Le noyau conserve l’accumulation et l’épilogue BF16 validés. Chaque ligne du tableau correspond à 25 appels hôte à 512 × 1 536 × 7 680, avec 48 lignes exactes face à NumPy.

| Rejeu et tuilage | Latence | TOPS |
| --- | ---: | ---: |
| B seul, K96 | 2,997 ms | 4,031 |
| A+B, K64 | 2,984 ms | 4,049 |
| A+B, K96 | **2,255 ms** | **5,357** |
| A+B, K96 déroulé | 2,358 ms | 5,123 |
| A+B, K128 | 2,841 ms | 4,251 |
| A+B, K192 | 2,965 ms | 4,074 |

K96 conserve les deux tampons de sortie et les deux tampons locaux par entrée, tandis que K128 passe à un seul tampon local de sortie et K192 à un seul tampon local A et C. Les mesures indiquent un compromis entre profondeur des FIFO et longueur des panneaux. Elles ne décomposent pas encore le temps d’attente et le calcul. Le meilleur cas reste 0,636 ms derrière IRON. Journaux `.work/results/quantized-tile.GUoe53H2/` et `.work/results/quantized-tile.YaJwrdRe/` pour le contrôle apparié en K96. [Point de reprise](history/status-2026-12-08.md#projection-mamba-int8-à-sortie-bf16)

### Budget du flux K96 et groupement des blocs M

Le contrôle `--dma-floor` garde les mêmes mouvements, FIFO, acquisitions et libérations, zérotage et conversion BF16. Il retire le MMUL et vérifie une sortie BF16 nulle. Ce contrôle mesure le temps du graphe sans MAC, donc également son occupation DMA avec des consommateurs plus rapides. La différence avec le GEMM complet représente le coût exposé par les MAC et les changements de recouvrement. Elle ne donne pas une somme de cycles matériels par unité.

| Mesure ou borne pour 512 × 1 536 × 7 680 | Temps | Cycles équivalents à 1,8 GHz |
| --- | ---: | ---: |
| Plafond analytique INT8 à 512 MAC/cycle/tile | 0,205 ms | 0,369 M |
| Extrapolation du débit effectivement mesuré en résidence sur 32 tuiles | 0,315 ms | 0,567 M |
| Objectif 30–35 TOPS | 0,403–0,345 ms | 0,725–0,621 M |
| K96 à deux rejeux, sans MAC | 1,851 ms | 3,333 M |
| K96 à deux rejeux, complet | 2,255 ms | 4,059 M |
| Différence des deux temps mesurés | 0,404 ms | 0,726 M |

Chaque appel complet contient 12,08 milliards d’opérations. Le volume hôte lié est 20,97 MB. Même une seule lecture/écriture de chaque octet exige 52,1–60,8 GB/s pour 30–35 TOPS. Avec les deux rejeux, les sources DMA des tuiles mémoire émettent en plus des flux A et B de 12,29 et 24,58 MB respectivement, avant diffusion vers les consommateurs. Ces chiffres sont des volumes logiques issus des descripteurs et non des compteurs DDR. Les 32 voies de circuit utilisées à la frontière entre rangées 1 et 2 suffisent à la compilation du calcul. Le compilateur refuse l’ajout d’un flux de trace, qui demande une 33e voie. Après réduction à 16 cœurs, la compilation passe et HRX refuse la lecture de trace. Une attribution précise des cycles d’attente A, B et C reste à instrumenter. [Trace AIE](https://github.com/Xilinx/mlir-aie/blob/main/programming_guide/section-4/section-4b/README.md)

Le groupement de deux blocs M réduit de deux à une émission locale de B par panneau. A arrive sous forme intercalée K–M et les deux accumulateurs sont conservés jusqu’à l’épilogue. K64 conserve deux tampons d’entrée et réduit la latence de 2,984 à **2,323 ms** face à son contrôle. K96 groupé exige un tampon A unique et passe de 2,255 à **2,919 ms**. Les deux variantes groupées ont un tampon de sortie local. Les lignes contrôlées restent exactes. Les résultats justifient un découpage plus fin de l’accumulateur avant d’élargir ce groupement. [Point de reprise et journaux](history/status-2026-12-08.md#projection-mamba-int8-à-sortie-bf16)

## Sortie d’une chaîne Mamba fusionnée

La projection conjointe produit 7 344 canaux utiles. Les 6 288 statiques transportent `z`, `x` et les trois paramètres de récurrence par tête. Les 1 056 dynamiques transportent `B`, `C` et les angles. En dehors des 336 canaux de remplissage, raccourcir cette sortie exige de déplacer le calcul qui la consomme. La récurrence restitue 3 072 canaux après la réduction MIMO. La projection de sortie `wo` en restitue 1 536.

Le diagnostic `--consumer-drain` reproduit le volume BF16 arrondi à la granularité du noyau et vérifie une sentinelle par bloc et tous les autres éléments. Il conserve le graphe K96 et simule uniquement la production de la sortie. À 3 072 canaux, les temps sans MAC sont de 652 µs avec les entrées et 406 µs en sortie seule. À 1 536 canaux, ils donnent 593 et 580 µs. Les deux tailles dépassent le budget de 403 µs lorsque le trafic A/B est actif. Le plancher de sortie n’est pas proportionnel au volume sur ce graphe.

La fusion complète doit aussi allouer 1,5 Mio d’état FP32 pour 48 têtes de 64 × 128, soit 48 Kio en moyenne sur chacune des 32 AIE. Il reste 16 Kio par tuile en moyenne sur les 64 Kio locaux, avant la pile, les clés/valeurs, les tampons et la projection. Une répartition uniforme demande des têtes fractionnées. Le noyau de récurrence direct effectue environ 5,03 milliards d’opérations FP pour 512 tokens, à raison d’une multiplication et de douze MAC par élément d’état et par token, aux conventions usuelles. Ce compte exclut les réductions, rotations, activations et `wo`. Il motive une récurrence par blocs qui utilise les unités matricielles et un chemin de données commun conçu autour des fragments de tête.

### English summary

The joined projection emits 7,344 live channels. The recurrent MIMO readout emits 3,072, and the output projection emits 1,536. Tagged transport probes at those two widths took 652 and 593 µs with A/B traffic and no MACs, above the 403 µs budget for 30 TOPS. The probes measure transport, with no recurrent or output-projection compute. Retaining full FP32 recurrence state requires 1.5 MiB across the array, leaving an average of 16 KiB per core for the stack, key/value tiles and projection buffers before placement constraints. These bounds favor head-sharded, matrix-based block recurrence and a redesigned transport schedule.

Sur une AIE Krackan, la corrélation QK de huit tokens passe de 5,241 µs en BF16 à 0,973 µs en BFP16 EBS8 natif avec réutilisation de Q, selon la pente des répétitions résidentes. Appliquer le masque causal et les portes FP32 localement réduit ce coût à 0,600 µs. L’erreur L2 relative pondérée est de 0,984 % par rapport au FP32 synthétique, avec les futurs exactement nuls. Le dispatch unitaire prend 199 µs. La fusion avec `C @ V` et le groupement des blocs sont donc les prochains contrôles.

On one Krackan AIE, the eight-token QK correlation takes 5.241 µs per resident pass in BF16 and 0.973 µs in native BFP16 EBS8 with query reuse. Fusing FP32 causal weights brings that to 0.600 µs. Weighted relative L2 error is 0.984% against synthetic FP32, with future coefficients exactly zero. A standalone dispatch takes 199 µs, so this path requires fused, grouped execution before full-model validation.

Le bloc fusionné garde la corrélation en L1, applique V et la contribution de l’état antérieur, puis restitue le nouvel état FP32 d’un fragment 32 × 128. Le stockage des portes par token économise 5 120 octets. Sur deux blocs synthétiques de huit tokens, l’erreur L2 relative face au FP32 est de 0,95 puis 1,14 % sur la lecture et de 0,59 puis 0,92 % sur l’état. Le banc réinjecte l’état par l’hôte. L’étape suivante est la résidence entre blocs dans un dispatch groupé.

The fused block retains the correlation in L1, applies V and the incoming-state contribution, and emits updated FP32 state for a 32 × 128 head fragment. Compact per-token gates save 5,120 bytes. Across two synthetic eight-token blocks, relative L2 error versus FP32 is 0.95% then 1.14% for readout and 0.59% then 0.92% for state. State currently returns through the host between calls.

Le banc de résidence utilise une seule tuile Krackan et compare un dispatch par bloc avec un dispatch groupé. Avec quatre blocs de huit tokens, conserver l’état sur place et transférer chaque entrée dans une transaction contiguë donne 335 µs contre 1 058 µs avec réinjection hôte. Les quatre lectures et le dernier état FP32 sont identiques bit pour bit. Les entrées sont synthétiques, l’état initial est nul et la dernière paire K/V est préparée sur l’hôte.

In the resident-chain benchmark on one Krackan tile, four eight-token blocks took 335 µs in one dispatch with contiguous transfers, versus 1,058 µs with state returned through the host between blocks. All four readouts and the final FP32 state were bitwise identical. The inputs were synthetic, initial state was zero, and cross-block K/V carry was prepared on the host.

La reprise avec état initial FP32 non nul donne 344 µs contre 1 065 µs sur quatre blocs synthétiques, avec des résultats bit à bit identiques. Sur des activations issues des 48 têtes de la première couche du GGUF BF16 officiel, la sortie réduite diffère du dump CPU de 0,161 % en L2 relative. Les 96 fragments sont testés en série sur une seule AIE et représentent 14,36 Mo de tampons liés pour 32 tokens. Le banc isole la précision de la récurrence avant un test multicœur et un raccordement au moteur.

Loading nonzero FP32 initial state takes 344 µs for the resident four-block chain versus 1,065 µs with host reinjection, with bitwise identical outputs. On captured activations from all 48 heads of the first Mamba layer in the official BF16 model, the reduced output differs from the CPU layer dump by 0.161% relative L2. The 96 fragments are tested serially on one AIE and bind 14.36 MB of buffers for 32 tokens. This validates recurrence accuracy ahead of array placement and inference integration.

Le multicast direct de Q entre deux fragments parallèles conserve les sorties et états bit pour bit et réduit les tampons alloués de 14,90 à 12,36 Mo par couche expérimentale. Le contrôle parallèle avec Q dupliqué prend 537 µs par tête, face à 542 µs pour le multicast direct et 546 µs via MemTile. Grouper quatre têtes sur huit AIE donne 868 µs par lot, avec les mêmes sorties, sur la capture de 48 têtes. L’énergie et le débit à l’échelle du modèle restent à mesurer.

Direct Q multicast across two parallel head fragments preserves readouts and states bit for bit and reduces allocated buffers from 14.90 to 12.36 MB on the captured workload. The duplicated-Q parallel control takes 537 µs per head, versus 542 µs for direct multicast and 546 µs via a memory tile. Grouping four heads on eight AIE tiles takes 868 µs per batch with the same outputs across all 48 captured heads. Full-model throughput and energy remain unmeasured for this path.

En regroupant les entrées par colonne et en les redistribuant en tuile mémoire, seize AIE traitent huit têtes en 1,507 ms. Avec un seul objet entrant par fragment et une sortie agrégée par colonne, les 32 AIE traitent seize têtes en 2,576 ms. Lectures et états sont bit pour bit identiques au contrôle sur les 48 têtes capturées. Le contrôle sans MAC sur ce dernier graphe donne 2,234 ms, ce qui fixe la priorité au transport.

Grouping inputs by column and redistributing them through memory tiles takes 1.507 ms for eight heads on sixteen AIEs. With one input object per fragment and column-wise output aggregation, 32 AIEs process sixteen heads in 2.576 ms. Readouts and states match the reference bit for bit across all 48 captured heads. The no-MAC control on the same 32-tile graph takes 2.234 ms, making transport the priority.

Des descripteurs MemTile explicites partagent Q entre deux lectures qui se chevauchent. Sur les 32 AIE, les tampons liés passent de 14,90 à 12,39 Mo, avec des sorties bit pour bit identiques. Le lot complet prend 2,521 ms et le contrôle sans MAC 2,176 ms. Pour le début du préremplissage, initialiser l’état à zéro sur place ramène les tampons à 10,30 Mo et prend 2,538 ms face à 2,799 ms avec zéro transféré, sur la même capture de début de séquence.

Explicit memory-tile descriptors share Q across two overlapping reads. On 32 AIEs, bound buffers decrease from 14.90 to 12.39 MB with bitwise identical readouts and states. The full batch takes 2.521 ms and the no-MAC control 2.176 ms. At the start of prefill, local state zeroing reduces bound buffers to 10.30 MB and takes 2.538 ms versus 2.799 ms when transferring the zero state on the same captured workload.

Au début du préremplissage, inclure K dans la fenêtre partagée avec Q réduit les tampons de 10,30 à 7,75 Mo sur 32 tokens et 48 têtes. Les lectures et les états restent identiques bit pour bit. Les lots de seize têtes prennent 2,438–2,557 ms dans les deux premières séries et le contrôle sans MAC prend 2,164 ms dans la série appariée. Le même flux avec une sortie de contrôle réduite à des sentinelles passe de 2,199 à 2,128 ms. La priorité demeure le chemin entrant et le coût de la synchronisation.

At the start of prefill, sharing K alongside Q reduces bound buffers from 10.30 to 7.75 MB for 32 tokens and 48 heads, with bitwise identical readouts and states. The first two runs take 2.438–2.557 ms per sixteen-head batch. In a separate no-MAC run, reducing the output to sentinels only changes the transport floor from 2.199 to 2.128 ms, so the input route and synchronization remain the priority.

À volume identique par colonne et avec vidange de sentinelles, le plancher mesuré est de 546, 746, 1 167 et 2 074 µs avec 1, 2, 4 et 8 colonnes. Ce relevé mesure le chemin HRX/DMA complet et les synchronisations, sans isoler le débit DDR physique. Le temps complet Q/K partagé varie de 2,438 à 2,747 ms selon la série. La réduction des tampons est validée et le gain en débit reste à démontrer.

With unchanged work per column and a sentinel-only drain, the measured floor is 546, 746, 1,167 and 2,074 µs for 1, 2, 4 and 8 columns. This measures the complete HRX/DMA path and synchronization. Shared Q/K full-batch latency varied from 2.438 to 2.747 ms across runs. Buffer savings are validated and throughput gains remain inconclusive.

La mesure séparée des appels à image réutilisée et à images alternées explique la pente précédente. À 1, 2, 4 et 8 colonnes, `dispatch` + `synchronize` HRX prennent respectivement 117, 127, 113 et 128 µs à chaud, contre 440, 624, 1 055 et 1 931 µs en alternance. Sur les activations réelles des 48 têtes, la chaîne à image fixe traite les trois lots de la couche en 0,626–0,630 ms, contre 1,113–1,120 ms en appels successifs. Les résultats restent exacts. Une chaîne avec changement d’image au milieu prend 4,490 ms. Ces mesures excluent l’empaquetage et les autres étapes du modèle.

Separating image reuse from image switching explains the earlier scaling trend. For 1, 2, 4 and 8 columns, HRX dispatch and synchronization take 117, 127, 113 and 128 µs with a reused image, versus 440, 624, 1,055 and 1,931 µs when rotating images. On the captured 48 heads, chaining the three batches with one image takes 0.626–0.630 ms versus 1.113–1.120 ms for consecutive calls, with bitwise identical state and readout. A chain that changes images in the middle takes 4.490 ms. Packing and the rest of Olala are excluded.

L’alternance entre les images réelles confirme le coût. FastFlowLM M128 prend environ 0,40 ms à image réutilisée et 2,58 ms après la récurrence. Le premier lot de récurrence prend 0,24–0,28 ms à chaud et 2,11–2,14 ms après la projection. Une projection limitée à quatre colonnes donne les mêmes poids empaquetés et les mêmes sorties, avec environ 0,58 ms à chaud. Deux exécutables quatre colonnes indépendants gardent un coût de transition. Ils motivent une configuration commune avec un placement explicite. Le test utilise des tampons indépendants pour les deux stades.

The actual FastFlowLM M128 image takes about 0.40 ms when reused and 2.58 ms after recurrence. The first recurrence batch takes 0.24–0.28 ms with image reuse and 2.11–2.14 ms after projection. A four-column projection produces identical packed weights and outputs at about 0.58 ms warm. Two independent four-column executables still incur switching overhead, motivating a common configuration with explicit placement. The timing control uses separate buffers for the two stages.

Une image commune place FastFlowLM en colonnes 0–3 et la récurrence en colonnes 4–7. La projection M128 et la récurrence des 48 têtes sur 32 tokens prennent 1,44–1,48 ms dans HRX, contre environ 5,00 ms avec deux images. Les sorties et états concordent bit pour bit avec les images indépendantes sur les mêmes entrées. Avec une préparation hôte effectuée depuis la sortie de projection FastFlowLM, l’erreur L2 relative de la sortie réduite vaut 0,560 % face au dump Olala FP32. Le chronométrage utilise les entrées préparées avant l’appel.

A common image assigns columns 0–3 to FastFlowLM and 4–7 to recurrence. M128 projection and recurrence for all 48 heads over 32 tokens take 1.44–1.48 ms in HRX, versus about 5.00 ms with two images. Outputs and state are bitwise identical to the separate images on the same inputs. Host preparation using actual FastFlowLM projection output yields 0.560% reduced-output relative L2 error against the FP32 Olala dump. Timing uses inputs prepared before submission.

Le banc causal expose deux points d’entrée de la même image. La sortie de la projection est lue, empaquetée sur l’hôte et effectivement consommée par la récurrence. Les paquets et sorties sont identiques bit pour bit au contrôle. Sur capture, le total est de 12,14 ms avec SiLU hôte optimisé, dont 8,99 ms pour préparer les entrées, 0,65 ms de projection HRX et 1,05 ms de récurrence HRX. Le chiffre de 1,44–1,48 ms du banc précédent exclut cette préparation.

The causal benchmark exposes two entry points in one image. Its recurrence consumes inputs packed on the host from the actual projection output, with bitwise identical packets and results against the reference. On the captured workload, the tuned host path takes 12.14 ms end to end, including 8.99 ms for input preparation, 0.65 ms for projection in HRX and 1.05 ms for recurrence in HRX. The earlier 1.44–1.48 ms benchmark excludes preparation.

## Reproduction

```bash
bash scripts/quantized-tile-job.sh --resident-int8
bash scripts/quantized-tile-job.sh --resident-array
bash scripts/quantized-tile-job.sh --stream-array
bash scripts/quantized-tile-job.sh --mamba-int8
bash scripts/quantized-tile-job.sh --mamba-int8 --replay-b
bash scripts/quantized-tile-job.sh --mamba-int8 --replay-b --replay-a --panel-k 96
bash scripts/quantized-tile-job.sh --mamba-int8 --replay-a --replay-b --panel-k 96 --dma-floor
bash scripts/quantized-tile-job.sh --mamba-int8 --replay-a --replay-b --panel-k 64 --pair-m
bash scripts/quantized-tile-job.sh --mamba-correlation --resident
bash scripts/quantized-tile-job.sh --mamba-correlation --resident --reuse-query --causal
bash scripts/quantized-tile-job.sh --mamba-correlation --reuse-query --causal --fused-readout --incoming-state --update-state
bash scripts/quantized-tile-job.sh --mamba-correlation --reuse-query --causal --fused-readout --incoming-state --update-state --persistent-pair --persistent-blocks 4 --packed-dma
bash scripts/quantized-tile-job.sh --mamba-correlation --capture .work/results/mamba-real-inputs-prim --model .work/models/Olala-v1.0-mini-7A1B-bf16.gguf --reduce-on-aie --multicast direct --head-batch 16 --packed-array --array-dma-floor
bash scripts/quantized-tile-job.sh --mamba-correlation --capture .work/results/mamba-real-inputs-prim --model .work/models/Olala-v1.0-mini-7A1B-bf16.gguf --reduce-on-aie --multicast direct --head-batch 16 --packed-array --array-dma-floor --shared-dma
bash scripts/quantized-tile-job.sh --mamba-correlation --capture .work/results/mamba-real-inputs-prim --model .work/models/Olala-v1.0-mini-7A1B-bf16.gguf --reduce-on-aie --multicast direct --head-batch 16 --packed-array --shared-dma --zero-start --share-key --array-dma-floor --short-dma-floor --sweep-columns
bash scripts/quantized-tile-job.sh --mamba-correlation --capture .work/results/mamba-real-inputs-prim --model .work/models/Olala-v1.0-mini-7A1B-bf16.gguf --reduce-on-aie --multicast direct --head-batch 16 --packed-array --shared-dma --zero-start --share-key --layer-chain --mixed-layer-chain
bash scripts/quantized-tile-job.sh --mamba-correlation --capture .work/results/mamba-real-inputs-prim --model .work/models/Olala-v1.0-mini-7A1B-bf16.gguf --reduce-on-aie --multicast direct --head-batch 16 --packed-array --shared-dma --zero-start --share-key --layer-chain --projection-bundle .work/results/bf16-boundary.k9sofr3A/shared --projection-partition
bash scripts/quantized-tile-job.sh --mamba-correlation --capture .work/results/mamba-real-inputs-prim --model .work/models/Olala-v1.0-mini-7A1B-bf16.gguf --reduce-on-aie --multicast direct --head-batch 16 --packed-array --shared-dma --zero-start --share-key --layer-chain --projection-bundle .work/results/bf16-boundary.k9sofr3A/shared --unified-image --projected-input
bash scripts/quantized-tile-job.sh --mamba-correlation --capture .work/results/mamba-real-inputs-prim --model .work/models/Olala-v1.0-mini-7A1B-bf16.gguf --reduce-on-aie --multicast direct --head-batch 16 --packed-array --shared-dma --zero-start --share-key --layer-chain --projection-bundle .work/results/bf16-boundary.k9sofr3A/shared --unified-image --projected-input --causal-image --fast-host-gate
bash scripts/async-experts-job.sh --grouped "$PWD/.work/results/async-experts.bEXSJZID/cpu-expert.so"
bash scripts/xdna-hardware-audit-job.sh --int8-mamba-panels
```

Journaux locaux `.work/results/quantized-tile.ra4YnI8S/` et `.work/results/xdna-hardware.Nid6HNU2/`. Comparaisons d’isolement sur le NPU, sans échange de binaires, poids ou images des profils Safe2 et BF16. Le passage sur le modèle complet, la qualité de la future quantification INT8 et les tokens/joule restent à valider avant promotion.

## English summary

The research target is 30–35 INT8 TOPS on suitable Olala projections. An exact native INT8 microkernel with four accumulators reached a marginal 1.27 TOPS on a single AIE2P tile, equivalent to 40.5 TOPS if 32 tiles can sustain the same local rate. The actual 32-tile INT8 Mamba-shaped GEMM reached 7.46 TOPS. At 30–35 TOPS, a projection has a 403–345 µs total budget. A full INT32 host output requires at least 70–82 GB/s of total traffic, so the proposed design scales or consumes results on the array and reuses packed panels. MoE decoding needs a separately measured small-batch path. These experiments retain the stable Olala artifacts and validate Krackan only.

The full array subsequently sustained 38.32 marginal resident INT8 TOPS. Streaming distinct panels and writing every INT32 result sharply reduced useful throughput. Double buffering alone showed no robust gain. Grouped Safe2 experts matched the single-token NPU output exactly and reduced amortized NPU latency, while GGML remained faster.

Replaying A and B in memory tiles removed host-side activation duplication. At K96, the projection reached 2.255 ms versus 2.997 ms with B replay alone and 1.619 ms for the IRON INT8 reference. The candidate remains experimental.

The K96 transfer control without MMUL takes 1.851 ms with the same FIFO and BF16 epilogue, compared with 2.255 ms for the full projection. Sharing each B panel across two M blocks improved the K64 control by 22.1%, while K96 pairing regressed under a tighter buffer budget. Full hardware cycle attribution remains pending because full-grid output flows exhaust the trace route and the installed HRX runtime does not capture trace.

## Préparation Q/K pour Mamba-3 MIMO

Le noyau AIE fusionne normalisation RMS de B/C, biais et rotation par tête, puis écrit les panneaux BF16 au format de la récurrence. Le CPU fournit les sinus et cosinus. Sur la capture BF16 officielle de 32 tokens et 48 têtes, 99,9966 % des valeurs BF16 coïncident avec la préparation CPU. À chaud, la normalisation locale mesure 133,694 µs HRX sur un lot de huit têtes et huit tokens. La diffusion des B/C normalisés en FP32 mesure 138,104 µs et utilise une tuile supplémentaire. Le rejeu des panneaux AIE via l'hôte maintient l'erreur L2 relative de la récurrence à 0,56007 % sur la capture GGML.

```bash
bash scripts/quantized-tile-job.sh --mamba-prepare-qk --capture .work/results/mamba-real-inputs-prim --model .work/models/Olala-v1.0-mini-7A1B-bf16.gguf --projection-bundle .work/results/bf16-boundary.k9sofr3A/shared --heads 8 --shared-normalization --export-panels
```

Le fichier produit `aie_qk.npy` peut être fourni à `--qk-from-aie` en ajoutant l'option à la commande de rejeu `--unified-image --projected-input` ci-dessus.

### Q/K preparation on AIE

The Q/K stage combines B/C RMS normalization, per-head bias and rotary embedding, and writes BF16 panels in recurrence layout. The CPU supplies the rotary sine and cosine tables. On 32 captured tokens across 48 heads, 99.9966% of BF16 values match CPU preparation. Local normalization takes 133.694 µs HRX per batch of eight heads and eight tokens. FP32 broadcast takes 138.104 µs with an extra tile. Replaying AIE panels through the host preserves the recurrence's 0.56007% relative L2 error against the GGML capture. Direct on-array handoff and full-model energy remain to be measured.

### Panneaux V et SiLU–MIMO

Sur la même capture de couche 0, ajouter `--prepare-private --export-panels` au banc `--mamba-prepare-qk`, sans `--shared-normalization`. Le fichier `aie_private.npy` contient les panneaux BF16 de V transposé et des coefficients SiLU–MIMO pour quatre blocs et 96 fragments. Les huit fragments en parallèle prennent environ 130 µs HRX à chaud. Le rejeu `--private-from-aie` compare le résultat du moteur au dump GGML sur la couche entière. Ajouter `--prepare-private-on-core` au rejeu pour comparer de façon exacte les panneaux importés à ceux générés dans les cœurs de récurrence.

Le mode `--causal-image --causal-private-on-core` compare le chemin causal complet avec préparation des panneaux privés sur l’hôte et avec préparation intégrée au cœur de récurrence. Utiliser les mêmes données et options que le rejeu causal de référence, en retirant les options de rejeu `--qk-from-aie` et `--private-from-aie`. Il vérifie l’état bit pour bit et mesure l’écart L2 des lectures MIMO.

On the layer-0 capture, the V and SiLU–MIMO kernel emits BF16 panels for all 96 fragments. The fused experiment builds those panels in the recurrent core and consumes them there. The causal benchmark checks state bit for bit and reports readout error relative to the CPU-prepared path. Its timings describe one Mamba layer and still include a host handoff for shared inputs.

### Taille des objets de sortie INT8

Le diagnostic K96 `--consumer-drain 1536 --coalesce-drain 5` regroupe cinq panneaux par objet. Le volume reste de 1,597 Mo. Les 192 objets sont validés par sentinelles. Avec A/B et sans MAC, ce regroupement donne 607 µs face à 620–622 µs pour des groupes de deux ou trois, au-delà des 403 µs nécessaires pour une projection à 30 TOPS. Les temps de sortie seule restent de 463–477 µs. [Mesures et point de reprise](history/status-2026-12-08.md)

Grouping five output panels validates all 192 objects, but the K96 transport probe with both inputs still takes 607 µs before INT8 MACs, above the 403 µs projection budget for 30 TOPS.

### Projection INT8 avec lecture échantillonnée de C

```bash
bash scripts/quantized-tile-job.sh --mamba-int8 --replay-a --replay-b \
  --cursor-k --early-release --panel-k 128 --epilogue-probe sample --init-panel
```

La commande vérifie un bloc 8×8 pour chacune des 960 tuiles de sortie après avoir exécuté tous les MAC. Employer `--epilogue-probe wider` pour la sortie complète. Pour isoler le transport sans MAC, exécuter `--dma-floor --epilogue-probe fill --consumer-drain 1536` avec les deux rejeux, puis comparer `--omit-a-floor`, `--omit-b-floor` et `--omit-b-floor --output-only-floor` à sortie identique.

The sampled epilogue executes the full projection and verifies one output block per tile. The sampled diagnostic reached 14.30 TOPS, while full BF16 output reached 10.86 TOPS. The K128 no-MAC floor with a 120 KiB output was 661 µs, so this layout still exceeds the 403 µs total budget for 30 TOPS. [Measurements](history/status-2026-12-08.md)

### Cadence K et capacité SRAM

```bash
bash scripts/quantized-tile-job.sh --mamba-int8 --replay-a --replay-b \
  --cursor-k --early-release --panel-k 64 --group-k 2 --group-prefetch both \
  --epilogue-probe wider --init-panel
```

Deux panneaux partagent une acquisition et un chargement des accumulateurs. Le double tampon A/B tient à K64 avec un seul tampon C pour la sortie complète. Sur K128 les groupes à un tampon ralentissent la projection malgré un plancher sans MAC plus bas. Sur K64 à deux tampons, la variante à sortie complète reste dans la plage mesurée sur les contrôles K128.

Two adjacent K panels share one acquire and one accumulator load/store. Double buffering both inputs fits at K64 with a single full-size output buffer. Full-output performance remains within the spread of the K128 controls. The results favor testing smaller compute tiles before grouping larger panels. [Results and next experiment](history/status-2026-12-08.md)

Avec `--panel-k 128 --unroll-k --epilogue-probe wider`, sur le chemin à deux rejeux, `--cursor-k --early-release` donne 11,58–11,77 TOPS avec la sortie BF16 complète. Le groupement K64 également déroulé donne 11,33–11,44 TOPS et son diagnostic à sortie échantillonnée atteint 15,17 TOPS. Les contrôles à sortie complète favorisent K128 déroulé.

Unrolling the ungrouped K128 kernel raises full-output throughput to 11.58–11.77 TOPS. Grouped K64 reaches 15.17 TOPS with sampled outputs and 11.33–11.44 TOPS with full BF16 output.

### Tuiles rectangulaires et partage local de B

```bash
bash scripts/quantized-tile-job.sh --mamba-int8 --replay-a --replay-b \
  --cursor-k --unroll-k --panel-k 128 --tile-m 32 --pair-m \
  --epilogue-probe sample
```

La commande vérifie un bloc 8×8 dans chacune des 1 920 tuiles. Le partage local de B donne 807 µs contre 848 µs pour les tuiles 32×64 indépendantes. La sortie complète s’obtient avec `--epilogue-probe wider`. Le contrôle `--pair-update --early-release` assemble les deux produits dans un noyau commun et permet de balayer la profondeur A avec `--pair-a-depth`. La latence reste supérieure au contrôle avec deux produits successifs.

The 32×64 kernel reduces per-core scratch space. Reusing B across two adjacent tiles lowers the sampled runtime from 848 to 807 µs. Fusing the two dot-product loops increases the number of A objects held together and slows the projection at every tested prefetch depth.

À sortie BF16 complète, le meilleur essai 32×64 apparié à K128 donne 11,57 TOPS. Le 32×64 K192 à double tampon A atteint 11,33 TOPS. Garder 64×64 K128 déroulé et initialisé au premier panneau comme référence, avec un meilleur passage à 11,89 TOPS. Les variantes rectangulaires restent accessibles pour reproduire les contrôles de trafic.

With full BF16 output, paired 32×64 K128 reaches 11.57 TOPS and double-buffered 32×64 K192 reaches 11.33 TOPS. The reference remains the unrolled 64×64 K128 path with first-panel initialization, which reached 11.89 TOPS.

### Diagnostic Q/K M128 sur quatre voies

Le contrôle groupé avec préparation Q/K complète prend 6,64 ms HRX. Supprimer la préparation Q/K en conservant les transferts et X/Z donne 1,13 ms. L’écriture directe 8×8 depuis les registres donne 8,25 ms. Sur la disposition d’origine, remplacer la réduction RMS par un gain unitaire donne 5,06 ms. Le diagnostic à gain unitaire garde le biais, la rotation et l’empaquetage. Les 786 432 sentinelles et la projection concordent dans chaque comparaison. Le contrôle sentinelle mesure la latence du pipeline et ne compare pas les valeurs Q/K. Le budget CPU d’environ 4 ms par couche est déjà dépassé avant la récurrence avec les deux variantes de préparation.

```bash
args=(--mamba-prepare-qk --capture .work/results/mamba-m128-inputs.GYZJTavs
  --model .work/models/Olala-v1.0-mini-7A1B-bf16.gguf
  --projection-bundle .work/results/bf16-boundary.k9sofr3A/shared
  --route-recurrence --route-heads 48 --route-lanes 4 --route-tokens 128
  --route-private-on-core --route-direct-private --route-group-wave --route-floor)
bash scripts/quantized-tile-job.sh "${args[@]}" --route-direct-qk-pack
bash scripts/quantized-tile-job.sh "${args[@]}" --route-qk-unit-rms
```

Journaux locaux `.work/results/quantized-tile.{Z787fsC6,qAk5JXm8,jufh6T0a,58cBInXc}/`. Modes Ubuntu Balanced et NPU Default, lus via `.work/results/fastflow-access.HtPKPQJS/`.

Le rejeu avec récurrence active s’obtient en retirant `--route-floor` des arguments et en omettant les deux options de diagnostic. Sur les 48 têtes, le groupement donne 12,008 ms HRX et 1,293 ms de préparation hôte. Le contrôle historique sans groupement donne 12,013 ms et 1,309 ms. Le nouveau rejeu conserve 0,392 % d’erreur relative L2 en lecture, 0,385 % sur l’état et des résultats identiques sur dix soumissions. Les journaux sont `.work/results/quantized-tile.wOLjCwUQ/` et `.work/results/quantized-tile.P1dcpyFt/`.

Avec la récurrence active, `--route-bf16-rms` calcule les carrés directement en BF16 avec accumulation FP32. Sur la même capture M128, il mesure 12,031 ms HRX et 1,355 ms de préparation hôte, face à 11,994 ms et 1,353 ms lors du contrôle réexécuté. L’erreur L2 concorde et la projection est identique bit à bit. `--route-qk-depth 2` essaie de recouvrir la préparation du bloc suivant avec la consommation du bloc courant. IRON refuse le deuxième tampon Q/K de 20 480 octets sur la quatrième voie lors du placement L1. Journaux `.work/results/quantized-tile.{tq11YOyX,ZgvXz75O,h0JyBThq}/`.

On the 48-head M128 recurrence benchmark, native BF16 RMS products with FP32 accumulation take 12.031 ms in HRX with the same L2 errors. Double-buffering prepared Q/K at the producer fails L1 allocation for the fourth lane, where the second object requires 20,480 bytes.

Sur ce même banc, avec récurrence active, `--route-block-steps 4` ramène les objets de sortie Q/K et X/Z à 11 264 octets et permet `--route-qk-depth 2`. La comparaison sur la capture M128 donne 13,50 ms HRX avec deux tampons, 13,44 ms avec un tampon, et 12,04 ms pour le contrôle à huit tokens. Les sorties de projection sont exactes et l’erreur L2 relative maximale reste inférieure à 0,38 % pour l’état et la lecture à quatre tokens. Les mesures couvrent une projection et la récurrence associée. Journaux `.work/results/quantized-tile.{IPhbKJrD,HT6vWvNN,8GWNOxyG}/`.

The four-token design fits two Q/K producer buffers and runs all 48 heads on Krackan. On the captured M128 input, its HRX time is 13.50 ms with two buffers and 13.44 ms with one, versus 12.04 ms with eight-token blocks. The shorter blocks increase host sidecar traffic from 5,996,544 to 7,667,712 bytes.

### Partage RMS et réduction du nombre de colonnes de projection

Sur les 48 têtes et 128 tokens, un cœur AIE calcule les 64 facteurs RMS FP32 de chaque bloc B/C pour quatre têtes. Avec B/C copiés par ce cœur, le HRX mesure 12,07 ms et la préparation hôte 1,38 ms. En routant les B/C BF16 séparément et en ne copiant depuis le cœur que les 256 octets de facteurs, le HRX donne 12,03 ms et la préparation hôte 1,34 ms. Les résultats restent exacts sur dix soumissions et les écarts FP32 du contrôle sont conservés. Le contrôle quatre voies avec DMA groupés mesure 12,01 ms HRX. Journaux `.work/results/quantized-tile.{VwUej0Ys,bKo2481b,wOLjCwUQ}/`.

Le placement de la projection et de RMS sur le même cœur impose trois DMA entrants au cœur (3,2), pour deux canaux. Le partage explicite du canal 0 par paquets franchit le placement. Le compilateur refuse ensuite le reblocage FastFlowLM de 32 Kio côté tuile mémoire vers 8 Kio côté cœur avec la sélection du descripteur par en-tête, qui exige une taille identique aux deux extrémités. Journaux `.work/results/quantized-tile.{JSoUqLw7,5wYMY2ku}/`.

La projection sur deux colonnes et deux rangées donne le même résultat BF16 que le bundle de référence et valide 786 432 sentinelles. Le plancher de transport passe de 1,13 à 1,83 ms face aux quatre colonnes. À 24 têtes et avec la récurrence réelle, HRX mesure 7,13 ms et la préparation hôte 0,79 ms. L’erreur L2 relative maximale est de 0,373 % en lecture et 0,385 % sur l’état. Le doublage des groupes seul ne franchit pas le budget de 4 ms, même si deux groupes de 24 têtes se recouvraient intégralement. Journaux `.work/results/quantized-tile.{RXUEvNlr,V4BCshxf}/`.

Réutiliser le tableau `args` du diagnostic M128 ci-dessus en retirant l’option `--route-floor` pour ces mesures de récurrence.

```bash
bash scripts/quantized-tile-job.sh "${args[@]}" --route-shared-rms
bash scripts/quantized-tile-job.sh "${args[@]}" --route-shared-rms --route-compact-rms
bash scripts/quantized-tile-job.sh "${args[@]}" --route-shared-rms --route-compact-rms \
  --route-reuse-projection-tile --route-packet-rms
```

Pour la demi-charge, passer `--route-heads 24` à la place de `--route-heads 48` et ajouter `--route-projection-columns 2`.

Les diagnostics appariés à 24 têtes en deux colonnes donnent 4,57 ms avec Q/K et sans récurrence, et 1,82 ms en retirant aussi la préparation Q/K. Chacun vérifie 393 216 sentinelles. Avec la récurrence réelle et X/Z copiés par l’hôte, produire V/SiLU–MIMO sur les cœurs consommateurs donne 7,12 ms HRX et 2,18 ms de préparation hôte. Les pré-empaqueter sur l’hôte réduit le HRX à 4,50 ms et porte la préparation hôte à 15,46 ms (banc Python). Dans les deux cas, les écarts L2 restent sous 0,385 %. Les temps HRX de la variante pré-empaquetée dépassent déjà le budget CPU, même dans le scénario de deux groupes sans contention. Journaux `.work/results/quantized-tile.{cpUvUG2O,l5n7B0j6,T0W7MVOy,zHfgT2yX}/`.

### Décision sur la récurrence par partition statique

Sur M128, 48 têtes, quatre voies, blocs de huit tokens et X/Z directs, le rejeu expose 12,044 ms HRX et 1,319 ms de préparation hôte. Les contrôles sentinelles ABBA distinguent les postes par ablation. Les écarts incluent les interactions du pipeline et ne représentent pas des durées de noyaux isolés.

| Poste à l’échelle de la couche | Temps |
| --- | ---: |
| Projection, transport, synchronisation et sentinelles | 1,146 ms HRX |
| Ajout de RMS, biais, rotation et empaquetage Q/K | +5,468 ms HRX |
| Remplacement des sentinelles par la préparation privée et la récurrence | +5,430 ms HRX |
| Fabrication des opérandes auxiliaires sur l’hôte | +1,319 ms |
| Somme des postes mesurés | 13,363 ms |

Une collecte locale des opérandes de projection supprimerait au plus 6,72 MB logiques par couche dans le banc, en créditant toute la vidange de projection (1,97 MB), les douze relectures B/C (3,15 MB) et la relecture X/Z (1,61 MB). Cela représente 0,11 à 0,45 ms à 61–15 GB/s de débit effectif supposé, sans recouvrement. Le repère haut provient de la lecture CPU séquentielle. La bande passante DDR réellement vue par le NPU reste inconnue. Créditer également tous les paramètres Q/K (3,46 MB), les auxiliaires (6,00 MB) et le retour état/lecture (3,15 MB) monte à 19,32 MB, soit 0,32 à 1,29 ms dans les mêmes scénarios. Ce second calcul suppose des changements de résidence et de production qui dépassent la simple suppression du détour. [Mesure mémoire Krackan](cpu-zen5.md#topologie-et-lecture-mémoire) · [DMA IRON](https://xilinx.github.io/mlir-aie/dev/programming_guide/section-2/section-2d/DMATasks/)

Il faudrait enlever **9,36 ms** du chemin CPU + HRX pour atteindre 4 ms. Dans un scénario volontairement favorable, créditer tout le plancher sentinelle de 1,146 ms et toute la préparation hôte laisse encore **10,90 ms** pour la chaîne actuelle. Ce scénario constitue une estimation sur les contrôles observés, sans garantir que ces termes puissent être soustraits indépendamment. Le contrôle historique à V/SiLU–MIMO pré-empaquetés prend déjà 6,40 ms HRX avant le coût hôte. La partition statique est suspendue. La reprise du calcul récurrent sur AIE exigerait une autre contraction ou une autre stratégie de répartition de l’état, avec un budget calculé qui couvre le travail exposé et la capacité mémoire des tuiles. [Archives du 7 et 8 décembre](history/status-2026-12-08.md) · [Mémoire locale IRON/AIE2P](https://xilinx.github.io/mlir-aie/dev/programming_guide/core_data_memory/) · [Mamba-3](https://arxiv.org/abs/2603.15569)

**English.** The current M128 recurrence design spends 12.044 ms in HRX plus 1.319 ms of host preparation. Transport-only controls take 1.146 ms. Adding Q/K takes another 5.468 ms before recurrence and private preparation. Avoiding the projection round trip saves at most 6.72 MB of logical traffic, an estimated 0.11–0.45 ms at 61–15 GB/s without overlap. The static partition is suspended against the 4 ms layer budget.
