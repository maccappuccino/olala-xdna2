# Consommation des projections INT8 dans Olala

La référence Wi à 32 tuiles produit des codes INT16 à **20,81 TOPS utiles dans HRX**. Le retour jusqu’au panneau BF16 ordonné descend à **10,42 TOPS utiles** quand le CPU le matérialise et applique les échelles. Les deux expériences ci-dessous portent sur les frontières de consommation de la projection Wi et de l’expert partagé. La récurrence du mixer résident 8/24 M512 reste suspendue. [Référence et périmètre des chronos](mamba-int8-precision-sortie.md)

## Wi, lecture des opérandes au point de consommation

Sur la capture M512 de la couche 0 et les images Wi à 32 tuiles précédemment validées, quatre threads Zen 5 produisent V et les portes SiLU–MIMO en BF16, B/C normalisés avec gains appris, et les opérandes de phase et de récurrence en FP32. La correction native FP32 des 32 angles et des 48 pas intervient dans chaque bras. Les lectures INT16 appliquent les échelles et font l’arrondi BF16 en registres, au même point numérique que la reconstruction séparée. Le chronométrage part de A empaqueté et s’arrête aux sorties des consommateurs, avant assemblage final des paquets et récurrence.

| Moyenne des médianes de quatre blocs, µs | BF16 | INT16 reconstruit en BF16 | INT16 lu depuis le BO |
|---|---:|---:|---:|
| Soumission et attente HRX | 762 | 583 | 581 |
| Correction FP32 | 285 | 287 | 263 |
| Reconstruction du panneau BF16 | 413 | 501 | 0 |
| Consommation CPU | 2 473 | 2 476 | 4 271 |
| Jusqu’aux sorties des consommateurs | 4 012 | 3 969 | 5 195 |

La lecture directe du BO bloqué par token et par tête exige plusieurs petits accès pour reconstruire chaque vecteur de 16 valeurs. Elle produit les mêmes V, portes, B/C et coefficients que le chemin INT16 avec panneau BF16. Son coût dépasse le passage intermédiaire dans toutes les comparaisons. Face au témoin BF16, l’écart L2 additionnel est de **0,092 % pour V**, **0,138 % pour les portes**, **0,139 % pour B/C normalisés** et **0,00142 % pour les angles et coefficients corrigés**. Les 80 coordonnées FP32 corrigées concordent. Les trois bras drainent chacun 7,86 Mo de C. Le journal de cette comparaison est `.work/int8-consumer/fused-consumer.json`.

Le second contrôle lit les blocs 8×8 dans l’ordre du producteur et rassemble huit lignes de **codes INT16**, dans un espace L2 de **122 880 octets par thread**. Les échelles sont ensuite appliquées en registres, avec le même arrondi. Ce chemin élimine le panneau BF16 global de 7,86 Mo et conserve le même volume C au Shim. Le coût de rassemblement est inclus dans la consommation.

| ABBA ×2, moyenne des quatre médianes de bloc, µs | INT16 reconstruit en BF16 | INT16 par bandes M8 |
|---|---:|---:|
| Soumission et attente HRX | 581,4 | 564,7 |
| Correction FP32 | 286,4 | 261,4 |
| Reconstruction du panneau BF16 | 605,8 | 0,1 |
| Consommation CPU, rassemblement inclus | 2 457,5 | 2 826,3 |
| Jusqu’aux sorties des consommateurs | 4 015,2 | 3 726,5 |
| TOPS utiles Wi jusqu’aux sorties | 2,88 | 3,10 |

Le gain total de **289 µs (7,19 %)** se retrouve dans les quatre paires. V et les portes concordent bit à bit, et B/C et les coefficients FP32 concordent exactement, avec correction des 80 sorties FP32 dans chaque appel. Le débit HRX équivaut à **19,87 et 20,46 TOPS utiles**. Les deux bras emploient la même image INT16 et l’écart HRX ne mesure pas un gain du consommateur hôte. Le bras BF16 n’appartient pas à ce second appariement. Les 29 appels par lot M512 donneraient 8,4 ms de temps de service Wi économisé si le gain se reproduisait sur toutes les couches, avant recouvrement et assemblage. Journal `.work/int8-consumer/fused-consumer-tiled.json`.

## Choix des échelles pour l’expert partagé

L’expert partagé de la couche projette 1 536 canaux vers 1 536, applique ReLU² puis projette de nouveau vers 1 536. L’oracle numérique utilise les trois captures Olala M128 post-mixer des couches 0, 17 et 35 ainsi que les poids BF16 du GGUF. Après quantification de UP, il compare une échelle intermédiaire adaptée par token sur tout K à une échelle par token et par groupe K128. DOWN conserve les poids d’origine quantifiés par canal de sortie. L’échelle de l’intermédiaire est la plus petite puissance de deux qui couvre le maximum positif avec 127 codes.

| Écart L2 relatif après DOWN face à la branche FP32 | Couche 0 | Couche 17 | Couche 35 |
|---|---:|---:|---:|
| Échelle par token sur K1536 | 0,626 % | 3,248 % | 2,269 % |
| Échelle par token et groupe K128 | 0,533 % | 1,667 % | 1,617 % |

Aucune saturation sur ces captures. Une autre factorisation exploite l’homogénéité de ReLU² pour absorber le carré des échelles de UP dans les lignes correspondantes du poids DOWN avant quantification. Avec K128 et 127 codes positifs, cette factorisation donne **5,629 / 2,270 / 2,317 %**. Elle élargit la distribution des poids de descente et est écartée pour cette expérience. Le choix K128 vise surtout les deux couches sensibles dont la répartition des activations ne se prête pas à une échelle commune. [Striking the Balance](https://arxiv.org/html/2512.13282v1#S5.SS3) · [FastTPS](https://arxiv.org/html/2607.11211v1#S3.SS2) · [FastFlowLM dans IRON](https://rocm.github.io/FastFlow-SDK/reference/operators/#fastflowlm-ports-ironoperatorsflm) · [Quantification sélective Unsloth](https://unsloth.ai/blog/dynamic-v2)

L’[oracle](../scripts/olala-shared-expert-quantization-oracle.py) écrit des résultats JSON. Ceux de ce contrôle sont dans `.work/int8-consumer/shared-expert-group-oracle.json`. Les valeurs qualifient les formats au niveau d’une branche, avant intégration au modèle.

## Chaîne matérielle UP, carré du ReLU, INT8 et DOWN

Huit cœurs AIE2P, un par colonne, traitent chacun huit tokens par vague. UP accumule en INT32 sur K1536. Chaque groupe de 128 résultats est mis à l’échelle et transformé par ReLU². Le maximum par token sélectionne l’exposant qui couvre le groupe de codes INT8. DOWN lit ces codes et leurs échelles directement en L1 et agrège les partiels K128 en FP32. Les poids préparés hors ligne sont diffusés depuis une MemTile. Le témoin exécute les mêmes opérations dans une soumission HRX et réutilise le canal Shim d’entrée après le jeton de fin d’écriture de l’intermédiaire. Le candidat garde localement les 12 672 octets d’activations et d’échelles par cœur. Sur M128, il supprime **405 504 octets logiques** d’écriture et de relecture.

| ABBA M128 couche 0, 60 appels par bras | Intermédiaire DDR | Intermédiaire L1 |
|---|---:|---:|
| Latence HRX | 1 093,346 µs | 1 058,488 µs |
| Sortie FP32 bloquée lisible hôte | 1 103,126 µs | 1 068,222 µs |
| TOPS utiles HRX | 1,105 | 1,141 |
| TOPS utiles jusqu’à la sortie lisible | 1,095 | 1,131 |

Les deux paires gagnent environ 34–39 µs côté HRX. Les sorties FP32 concordent exactement entre les deux bras. L’écart L2 vaut **0,53345 %** face à la branche FP32 et **6,05×10⁻⁹** face à l’oracle INT8 de la chaîne. L’oracle ne trouve aucune saturation d’intermédiaire. Le chrono inclut ReLU², la requantification, DOWN et la synchronisation de sortie. Il exclut la préparation de A, la conversion hors ligne des poids et la remise en ordre du résultat FP32. Les transferts MM2S font l’objet d’avertissements du compilateur. Les drains et le contrôle de sortie réussissent sur les deux bras. Le résultat établit la résidence locale sur huit cœurs. La diffusion des poids et le placement de DOWN demandent un autre contrôle avant extrapolation à 32 tuiles.

Le journal ABBA est `.work/int8-consumer/shared-expert/layer00-abba.json`. L’expert partagé reçoit une capture post-mixer et ne calcule aucun des 80 canaux sensibles de la projection Wi.

Les deux placements utilisent **55 304 octets de L1 par cœur avec la pile**. Les noyaux Peano UP, DOWN et requantification ont les mêmes empreintes dans les deux bras. Les instructions matricielles INT8 apparaissent au désassemblage. Un seul flux Shim/MemTile distribue les poids aux huit cœurs et les deux vagues relisent **9,49 Mo logiques de B**. Le débit mesuré est celui de cette topologie.

## Reproduction

```bash
mkdir -p .work/int8-consumer
export TMPDIR="$PWD/.work/tmp" XDG_CACHE_HOME="$PWD/.work/cache"
export NPU_CACHE_HOME="$PWD/.work/cache/npu"
export PYTHONPATH="$PWD/.work/bf16-boundary/llama.cpp/gguf-py"
export OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=close OMP_PLACES=cores
model=.work/models/Olala-v1.0-mini-7A1B-bf16.gguf
lib=.work/int8-consumer/libolala-int16-fused-consumer.so
g++ -std=c++20 -mavx512f -mavx512bw -mavx512vl -O3 -fopenmp -fPIC -shared \
  src/mamba_int16_fused_consumer.cc -o "$lib" -lmvec
flock -w 120 .work/results/decode-state.lock taskset -c 0-5 .work/iron/bin/python -B \
  scripts/mamba-int16-fused-consumer.py --tiled --threads 4 --phase-cpus 0 1 2 3 \
  --model "$model" --olala-weights .work/native-int8-layer0 \
  --olala-capture .work/results/flm-shared-expert/routes-m512/m_00_00_in.bin \
  --reference .work/results/quantized-tile.fcdYNyFC \
  --unpack-library .work/int8-consumer/libolala-int8-consumer.so --fused-library "$lib" \
  --phase-library .work/mamba-phase-selective/libmamba-phase-selective.so
flock -w 120 .work/results/decode-state.lock .work/iron/bin/python -B \
  scripts/olala-shared-expert-int8.py --compare-ddr --cores 8 --tokens 128 --calls 30 \
  --model "$model" --capture .work/results/flm-shared-expert/post_mixer_00.bin
flock -w 120 .work/results/decode-state.lock .work/iron/bin/python -B \
  scripts/olala-shared-expert-quantization-oracle.py --model "$model" \
  --capture .work/results/flm-shared-expert
```

Le banc Wi utilise les bibliothèques de [reconstruction INT16](mamba-int8-precision-sortie.md) et de [projection FP32 sélective](mamba-mixer-integration.md) déjà compilées. Les mesures portent sur des captures d’Olala et restent isolées de l’inférence complète.

**English summary.** Reading eight-token INT16 bands in producer order removes the full BF16 Wi intermediate and reduces the matched time to all measured consumers by 7.19%, including the 80-channel FP32 correction. An eight-core Olala shared-expert prototype keeps the adaptive K128 INT8 intermediate in L1 and saves 405,504 logical bytes and 35 µs versus the matched DDR round trip, with identical FP32 output.
