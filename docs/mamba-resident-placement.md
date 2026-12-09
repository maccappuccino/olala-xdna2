# Placement et taille de graphe du PDI résident

Le [raccordement au moteur complet](mamba-resident-projections.md) compare séparément les tailles de graphes et de projections natives dans le PDI 8/24.

## Comparaison des répartitions sur Olala complet

Le banc 512+32 utilise Olala v1.0-mini-7A1B BF16, six cœurs physiques et un microbatch GGML de 128. Chaque répartition charge une image unique avec Wi, Wo et la récurrence. Les trois variantes utilisent le même objet Peano de récurrence 2×2 EBS8, les mêmes poids, la correction FP32 des 80 sorties sensibles à la phase et la même politique d'attente. Après contrôle causal, deux séries ABBA comparent chaque candidat au 16/16. Les intervalles de préremplissage sont estimés à partir des marqueurs de début de génération et l'énergie provient de la télémétrie SoC de la charge 512+32 complète.

| Série | Placement projection / récurrence | Préremplissage (s) | Décodage (s) | Débit (t/s) | Tokens/J SoC |
|---|---|---:|---:|---:|---:|
| 8/24 | 16/16 | 2,267 | 1,441 | 146,78 | 6,31 |
| 8/24 | **8/24** | **2,086** | **1,439** | **154,30** | **6,92** |
| 24/8 | 16/16 | 2,158 | 1,442 | 151,11 | 6,62 |
| 24/8 | **24/8** | **2,546** | **1,439** | **136,50** | **5,42** |

Le 8/24 gagne 88 et 273 ms de préremplissage dans les deux paires, et environ 9,7 % de tokens/J en moyenne. La dispersion du témoin impose de conserver les résultats par paire. Le 24/8 ajoute 391 et 385 ms et coûte environ 18 % de tokens/J. Chaque placement concorde bit à bit avec son 16/16 apparié sur les logits et six instantanés d'état, à 257 tokens par séquence, deux séquences intercalées sur 29 couches.

| Placement | Wi HRX (ms) | Q/K et récurrence HRX (ms) | Wo attente (ms) | Service du mixer (ms) | Préparation CPU recouverte (ms) |
|---|---:|---:|---:|---:|---:|
| 16/16, contrôle du 8/24 | 0,643 | 4,081 | 0,287 | 7,353 | 1,038 |
| 8/24 | 0,874 | 2,764 | 0,372 | 6,581 | 0,592 |
| 16/16, contrôle du 24/8 | 0,639 | 4,077 | 0,290 | 7,318 | 0,995 |
| 24/8 | 0,543 | 7,849 | 0,243 | 10,920 | 1,210 |

Moyennes des médianes par bras, sur les 116 dernières fenêtres par passage. Le 8/24 réduit les commandes de récurrence de trois à deux par fenêtre. Dans ce placement, l'attente de préparation du premier groupe augmente d'environ 0,27 ms et la récurrence plus courte laisse moins de temps au recouvrement CPU. Les commandes Wi, récurrence et Wo restent synchrones entre les deux partitions. Le gain total de 8/24 vient de la répartition des ressources et du nombre de commandes. Les durées Q/K et récurrence partagent une commande, ce qui empêche leur séparation via HRX.

## Budget physique

| Placement réservé | Cœurs configurés | Voies de têtes | Vagues totales / groupes | Cœur projection maximal | Cœur récurrence maximal | MemTile maximal |
|---|---:|---:|---:|---:|---:|---:|
| 16/16 | 29 | 4 | 12 / 3 | 46 172 octets | 53 568 octets | 204 Kio |
| 8/24 | 27 | 6 | 8 / 2 | 46 172 octets | 53 568 octets | 204 Kio |
| 24/8 | 31 | 2 | 24 / 4 | 46 236 octets | 53 568 octets | 204 Kio |

Sommes des buffers alloués aux tuiles dans le MLIR abaissé et de la réserve de pile dans les scripts du linker. Cette mesure statique exclut les trous d'alignement et distingue les 64 Kio L1 par cœur des 512 Kio par MemTile. Le noyau de récurrence a la même empreinte d'objet `cf2da599…` dans les trois images et conserve 4 416 octets de pile réservée sur le chemin concerné. Le résultat hérite du réemploi des quatre accumulateurs et des deux panneaux K/V de la microtuile 2×2. [Analyse Peano de la microtuile](mamba-bc-local-aie.md#registres-et-cycles), [mémoire AIE-ML](https://docs.amd.com/r/2025.2-English/ug1603-ai-engine-ml-kernel-graph/AI-Engine-Data-Memory)

Le plan 8/24 conserve quatre rangées de projection sur deux colonnes. Empiler les deux flux A sur chaque MemTile de projection demandait sept entrées DMA pour six disponibles. Le candidat validé diffuse A depuis les colonnes 0, 5, 1 et 7. Les deux MemTiles de projection combinent quatre entrées de collecte C, une entrée A et une entrée B. Les colonnes 5 et 7 hébergent chacune un double tampon A de 64 Kio. Les deux dernières têtes par vague partagent un canal shim privé et un canal de sortie via un MemTile de 31,25 Kio. L'entrelacement contigu des deux fragments par tête conserve les mêmes opérandes et le même ordre de sortie dans les BO.

Douze fragments V32 sont actifs sur les six voies du 8/24. Arriver à douze **têtes** par vague exigerait 24 consommateurs V32, douze producteurs Q/K et un RMS partagé dans le graphe actuel. Les 24 tuiles de la partition ne couvrent que les 24 consommateurs. Une fusion directe Q/K et V32 dépasserait le budget L1 de l'organisation actuelle, qui doit encore conserver le panneau Q/K pour le second fragment, l'état FP32 du premier et son panneau privé. Douze voies nécessitent donc un autre contrat de distribution, avec fusion ou partage temporel et une réduction des routes DMA. Le placement testé fournit huit vagues physiques sur 48 têtes, à raison de quatre vagues par commande.

## Découpage du graphe à architecture constante

L'option `OLALA_XDNA2_EXPERIMENTAL_MAMBA_LARGE_BATCH=512` laisse GGML construire ses nœuds à 128, 256 ou 512 tokens. Le nœud Mamba soumet toujours les mêmes fenêtres M128, dans le même PDI, puis engage l'état GGML à la dernière fenêtre. Les 232 requêtes par passage incluent la chauffe, soit 116 fenêtres chacune pour la chauffe et la mesure. L'architecture, la correction et le nombre de fenêtres NPU restent appariés.

| PDI | Graphe GGML | Préremplissage (s) | Décodage (s) | Débit (t/s) | Tokens/J SoC |
|---|---:|---:|---:|---:|---:|
| 16/16 | 128 | 2,156 | 1,440 | 151,27 | 6,44 |
| 16/16 | 256 | 1,967 | 1,440 | 159,68 | 6,20 |
| 16/16 | 512 | 1,894 | 1,438 | 163,29 | 5,98 |
| 8/24 | 128 | 2,068 | 1,439 | 155,10 | 7,07 |
| 8/24 | 512 | 1,785 | 1,443 | 168,48 | 6,10 |

Sur 8/24, conserver le graphe M512 retire 282 ms de préremplissage, augmente le débit de 8,6 % et réduit les tokens/J de 13,7 %. La puissance SoC moyenne passe de 21,94 à 27,63 W. Sur deux séquences de 513 tokens et la même taille de lot applicative, M128 et M512 produisent les mêmes six rangées de logits FP32 et quatre instantanés d'état bit à bit. La perplexité vaut 14,65717070790853 dans les deux bras.

L'ABBA de préremplissage avec profil GGML sur 8/24 donne **2 119,25 → 1 792,71 ms**, soit **326,54 ms** récupérées. Les produits des experts routés passent de **573,75 à 377,40 ms** (144 → 36 appels par produit, **196,35 ms** récupérées). La branche partagée gagne 9,65 ms, la sélection top-k 13,35 ms et les nœuds de mixer 54,30 ms. Dans ces nœuds, le service du worker baisse d'environ 30,75 ms. Le reste du gain comprend l'ordonnancement, les autres opérations et l'instrumentation. Le profil établit la baisse du coût MoE à plus grande forme. Il ne contient pas de compteurs de trafic des poids permettant d'attribuer ce gain aux seules relectures.

## Projections natives M256/M512 et compteurs

Une variante du 8/24 ajoute Wi et Wo M256 et M512 au même PDI, avec les mêmes cœurs GEMM et le même format de poids. Chaque bras projette les mêmes 512 activations Olala, en quatre, deux ou une commande. Wo reçoit les lectures causales produites à partir des quatre fenêtres. BO préalloués et publiés avant mesure, six observations par bloc après deux répétitions de chauffe. NumPy compare les sorties BF16 après le dernier dispatch. Tous les bras reproduisent les mots du témoin bit à bit.

| Commandes par projection de 512 tokens | Wi (ms) | Wo (ms) |
|---|---:|---:|
| 4 × M128 | 3,117 | 1,333 |
| 2 × M256 | 2,536 | 1,145 |
| 1 × M512 | 2,487 | 1,090 |

La baisse cumulée est de 0,87 ms par couche et 512 activations en passant de quatre M128 à un M512, soit environ 25 ms sur les 29 couches à titre de plafond brut avant raccordement. La variante utilise `m_chunk=1`. Les panneaux B sont relus lorsque les poids d'une bande ne tiennent pas dans les trois emplacements MemTile. La baisse mesurée comprend la suppression des commandes et une séquence DMA plus groupée. Le contrôle final exige la publication initiale des BO de sortie, comme le chemin HRX de référence. Les premiers témoins avec sous-vues puis BO distincts non publiés produisaient des zones C nulles et ont été écartés. Les grandes transactions de projection sont un acquis de microbanc, distinct du comparatif GGML complet qui conserve M128 sur le NPU. [Striking the Balance](https://arxiv.org/abs/2512.13282), [FastTPS](https://arxiv.org/abs/2607.11211), [FastFlowLM](https://github.com/ROCm/FastFlowLM), [HeteroMosaic](https://arxiv.org/abs/2607.12839)

L'instrumentation légère réserve 33 mots du paquet `carry_out` existant, au-delà des 320 mots de phase et clés. Elle place quatre points de mesure pour les acquisitions FIFO et le calcul Q/K et récurrence sur une voie, sans paquet de trace ni DMA supplémentaire. Le contrôle `--cycles transport` remplace les lectures du timer par des incréments entiers et reproduit les 24 paires d'échantillons prévues sur deux fenêtres, avec sorties et état terminal bit à bit. Ce contrôle valide le transport et la synchronisation du paquet.

Peano ne légalise pas `readcyclecounter`. L'appel via l'API C++ du SDK donne une référence externe `get_cycles` dont l'implémentation est absente des archives du compilateur local. Le lecteur local `read_tm` du compteur AIE2P `0x340f8` produit une instruction `lda.tm`, mais la commande atteint sa limite d'attente matérielle, y compris en profilant Q/K seul sans verrou supplémentaire. Le créneau suivant rétablit l'exécution normale sur le PDI sans ces lectures. Les temps Q/K distincts, cycles matriciels utiles, attentes FIFO et occupation réelle restent indisponibles pour ces placements. [API AMD de profilage](https://docs.amd.com/r/2026.1-English/ug1603-ai-engine-ml-kernel-graph/Profiling-Kernel-Code)

## Reproduction

Construire les images avec [mamba-resident-image.py](../scripts/mamba-resident-image.py) et les chemins modèle et poids du [PDI de référence](mamba-mixer-resident-image.md#reproduction), vers un dossier distinct sous `.work/mamba-live`. Options `--projection-columns 2 --waves 4` pour 8/24 et `--projection-columns 6 --waves 6` pour 24/8. Ajouter `--projection-batch 256 --projection-batch 512` pour le microbanc natif. L'option `--cycles` appartient aux images de diagnostic.

| Exécution | Journaux sous `.work/mamba-live/runs/` |
|---|---|
| `mamba-live-job.sh --resident-partition "$PWD/.work/mamba-live/resident-2x6"` | `38bXDldc` |
| `mamba-live-job.sh --resident-partition "$PWD/.work/mamba-live/resident-6x2"` | `7BajJAA7` |
| `mamba-live-job.sh --resident-shape` | `IPjsGAut` |
| `mamba-live-job.sh --resident-shape-combined` | `CvsDQBfw` |
| `mamba-live-job.sh --resident-shape-profile` | `c3oT9nxY` |
| `mamba-resident-trace.py --projection-batches` | `proj.3awEDv9M` |
| `mamba-resident-trace.py --cycles` | `cycles.qCWfU6yh`, `diag.cl9GiEnz`, `transport.L3JTkICn` |

Le script de diagnostic réutilise les bibliothèques et bundles du mixer, avec l'activation capturée `.work/results/flm-shared-expert/routes-m512/m_00_00_in.bin`. Réserver le verrou `.work/results/decode-state.lock` à chaque exécution matérielle. L'ABBA combiné a écrit et terminé ses quatre mesures avant une erreur de lecture Bash causée par une édition concurrente du script. Les armements, requêtes, télémétries et sorties des quatre passages sont présents. Le profil ABBA suivant s'est terminé sans erreur.

**English summary.** The 8/24 one-PDI placement improves both throughput and tokens/J versus its matched 16/16 control. The 24/8 placement regresses. At a fixed 8/24 PDI, M512 GGML graph batching removes 282 ms from prefill with bitwise-identical logits and causal state, trading energy efficiency for speed. Native M256/M512 projections are bitwise-validated in the same resident image on real Olala activations. On-core timestamp reads are still blocked on this toolchain and hardware path.
