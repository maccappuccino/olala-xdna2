# Références natives pour les bancs Olala

NumPy sert à fabriquer les fixtures, contrôler les formats et vérifier les résultats. Pour chiffrer un coût hôte, utiliser d'abord le chemin GGML ou une primitive native qui reproduit son format, sa précision, sa disposition et ses threads. Pour une boucle déjà instrumentée, conserver trois périmètres séparés : l'activité NPU observée sur l'appareil, le service HRX et les transformations hôte, puis le service Olala complet. Les octets déduits d'un format sont des octets logiques. La télémétrie du cache CPU ou le temps d'attente HRX seuls ne mesurent pas le trafic DDR.

## Audit ciblé

| Banc | NumPy dans le temps mis en avant | Référence à employer |
| --- | --- | --- |
| [Préremplissage causal](../scripts/causal-prefill-replay.py) | L'ancien ABBA chronométrait le cast dans le BO, l'élargissement de la projection et la récurrence FP32 NumPy complète. | Cast GGML dans le BO, vues BF16 du kernel natif Mamba, allocations hors mesure et même pool GGML dans les deux modes. NumPy reste après le chrono. |
| [Projection EBS8](../scripts/xdna-hardware-bench.py) | Les 5,72 ms chronométraient le codage EBS8 et l'entrelacement NumPy à partir de panneaux déjà ordonnés. Le cast et la transposition de A précèdent ce chrono. Le réordonnancement de B est hors ligne. Les dispatchs réutilisent des BO préparés. | Mesurer FP32 et BF16 natifs vers chacune des dispositions finales, au même point de départ. Conserver séparément les mesures de projection à BO préchargés. |
| [Récurrence corrélée](../scripts/mamba-block-correlation.py) et [préparation Q/K](../scripts/mamba-prepare-qk.py) | L'élargissement BF16 vers FP32, la disposition de panneaux, les normalisations, portes, casts et copies de sidecars figurent dans les phases hôte instrumentées. La comparaison d'état résident couvre aussi un chemin de copie et de publication hôte. | Traiter les timings NumPy comme coûts du prototype. La partition AIE à plusieurs vagues conserve son coût HRX mesuré. Réexaminer la préparation uniquement si une disposition native supprime un poste exposé sur le chemin critique. |
| [Expert partagé](../scripts/flm-shared-expert-replay.py) | Le contrôle de recouvrement calcule routeur et projection latente avec deux `np.matmul`. Le cast et le pack initiaux sont hors de cet intervalle. | Les mesures Olala sur le vrai routeur et le MoE GGML ont déjà tranché l'intégration. La régression serveur reste valide. |

Le BF16 par instruction dédiée et le VNNI sont utiles aux produits denses et aux produits entiers GGML appropriés. La récurrence FP32 d'Olala réutilisée ici contient des FMA AVX-512, vérifiées dans le binaire. L'AVX2 convient aux groupes de huit de l'encodeur EBS8, dont l'essentiel est le choix d'exposant, l'arrondi et le rangement d'octets. Des produits scalaires VNNI ne remplacent pas ces opérations. Un chemin de conversion BF16 matériel doit conserver les cas d'arrondi et de sous-normaux vérifiés par l'oracle. [Audit ISA Olala](cpu-zen5.md)

## Contrôle causal avec le noyau d'Olala

Le [bridge natif](../src/causal_prefill_native.cc) inclut le `models/olala.cpp` de la construction expérimentale BF16, base `7c8d1e7` et SHA-256 du fichier `52d634144e1b1c1f0c0721f297f22ff3889a2bc6424ce26640737f44917925e0`. Il appelle `olala_mamba3_mimo_kernel` par le même op custom GGML. Il sépare en C++ les deux champs BF16 de la projection N7680 dans des tampons réutilisés et conserve l'état FP32 avec ses auxiliaires. Le cast FP32 → BF16 de A écrit dans le BO via GGML. Le témoin et le pipeline utilisent un seul plan et une configuration GGML permanente avec six workers OpenMP explicitement placés sur CPU0–5, sans frère SMT. Le BLAS NumPy est monothread et ne tourne que pour l'oracle hors mesure. Les graphes voisins, le KV, le MoE et la projection de sortie sont hors de cette brique.

Krackan, Balanced/Default. Même image, poids et deux dispatchs M128 par rejeu. Vingt blocs ABBA et 40 observations par mode après échauffement.

| Statistique locale | Série | Pipeline |
| --- | ---: | ---: |
| Temps mural médian | 12,857 ms | 12,629 ms |
| Récurrence du premier fragment, préparation native comprise | 5,878 ms | 6,118 ms |
| Attente HRX à la deuxième jointure | 427,52 µs | 0,62 µs |
| Collecte avec invalidation | 447,59 µs | 19,29 µs |

Les **20 blocs sur 20** favorisent le pipeline. Le gain apparié médian est de **290 µs**. Le rapport des médianes de temps est −1,77 %. HRX confirme un travail en vol au début de la récurrence et terminé à sa fin dans 40 passages sur 40. Le surcoût de la première récurrence est compatible avec un effet de concurrence ou d'ordre, sans attribution certaine à la DDR. Les sondes du pipeline ne donnent pas la durée exacte de l'activité simultanée. Le chemin sériel donne 5,85 TFLOPS utiles du A publié au C exploitable à la seconde projection et environ 69 µs pour préparer et publier A. Il s'agit d'un taux de service incluant la soumission et l'invalidation, distinct du rendement intrinsèque calcul/DMA. L'achèvement du pipeline n'est pas horodaté côté appareil.

Les résultats et états sont identiques bit à bit entre les deux ordres. La lecture native donne une erreur L2 relative de 2,92 × 10⁻⁷ face à l'oracle sur les mêmes projections, et 0,344 % face à la lecture GGML précédemment capturée. Le contrôle indépendant confirme un effet local reproductible. Il ne valide aucun gain sur Olala complet. Pour chiffrer un moteur complet, les entrées rendues prêtes par le graphe doivent être observées plutôt que fournies par la capture. L'objectif de 60–70 % du potentiel de XDNA 2 reste ouvert. [Mesures historiques du rejeu et frontière d'intégration](prefill-causal-krackan.md)

## Préparation EBS8 native

L'[encodeur AVX2](../src/ebs8-host.cpp) parcourt l'entrée dans l'ordre de consommation AIE et écrit directement les paires EBS8. Il conserve l'arrondi FP32 → BF16 quand requis sans matérialiser l'intermédiaire ni les panneaux transposés. Le [banc hôte](../scripts/bench-ebs8-host.py) confronte les octets à l'oracle sur des activations réelles M512 et des cas limites. Les quatre sorties sont exactes pour ces entrées. Le chrono couvre seulement le producteur natif à destination préallouée. Les accès au BO, le flush, le DMA et le recouvrement sont hors mesure.

| Source et destination | Zen 5 CPU0, médiane | Zen 5c CPU1, médiane |
| --- | ---: | ---: |
| FP32 → BF16 ordonné | 72 µs | 122 µs |
| FP32 → EBS8 apparié | 492 µs | 703 µs |
| BF16 → BF16 ordonné | 53 µs | 80 µs |
| BF16 → EBS8 apparié | 394 µs | 577 µs |

80 itérations par chemin et par cœur, un seul thread, l'autre frère SMT hors du banc. Le surcoût natif EBS8 est donc **420 µs depuis FP32** ou **341 µs depuis BF16** sur Zen 5, et **581 ou 497 µs** sur Zen 5c. Les 5,72 ms historiques ne représentent pas le producteur natif. Le surcoût positif reste très supérieur aux ~6 µs de gain de la projection N64 historique à BO préparés. Ne pas intégrer une préparation EBS8 hôte autonome pour accélérer cette projection. Conserver la capacité libérée dans les MemTiles et l'encodeur vérifié pour un producteur fusionné ou un consommateur résident capable de retirer un coût exposé. [Résultats de projection appariés](projection-ebs8.md)

Résumé des chronos recopié depuis la sortie du banc sous `.work/ebs8-host/observed-summary.json`. La comparaison indépendante contrôle le code et les écarts calculés sur ces résumés, sans échantillons bruts EBS8. Le producteur expérimental requiert des entrées finies.

```bash
mkdir -p .work/ebs8-host/tmp
TMPDIR="$PWD/.work/ebs8-host/tmp" c++ -std=c++17 -O3 -fPIC -shared \
  src/ebs8-host.cpp -o .work/ebs8-host/libolala-ebs8-host.so
flock -w 180 .work/results/decode-state.lock taskset -c 0 \
  env OPENBLAS_NUM_THREADS=1 .work/iron/bin/python -B scripts/bench-ebs8-host.py \
  .work/ebs8-host/libolala-ebs8-host.so \
  .work/results/flm-shared-expert/routes-m512/m_00_00_in.bin --samples 80
```

CPU1 reproduit le placement Zen 5c. Le [rejeu causal natif](prefill-causal-krackan.md#reproduction) conserve son journal détaillé sous `.work/results/causal-prefill.jhPccbsN/`.

## AOCL-DLP

AOCL-DLP propose des GEMM et GEMM groupés BF16, INT8 et INT4 sur AVX2, AVX-512 BF16 et VNNI, avec réordonnancement destiné à ses noyaux et des épilogues fusionnés. Son réordonnancement FP32 → BF16 ne produit pas la disposition EBS8. Les API GEMM ne remplacent pas la récurrence Mamba fusionnée qui porte l'état à chaque token. Un usage plausible serait une projection CPU dense ou un lot de GEMM qui apparaîtrait sur le chemin critique, avec la conversion, le réordonnancement et un budget OpenMP unique inclus face à GGML. Aucun tel appel ne justifie une installation ou un benchmark dans ces deux contrôles. [Dépôt et API AMD AOCL-DLP](https://github.com/amd/aocl-dlp#supported-data-types)

**English summary.** Use NumPy for fixtures and numerical validation only. The native GGML causal replay shows consistent local wait hiding, but still does not exercise the full model. Direct AVX2 EBS8 production costs substantially less than the earlier NumPy prototype, although its incremental CPU cost still exceeds the projection-only gain.
