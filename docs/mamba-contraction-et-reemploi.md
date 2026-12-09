# Contraction locale B/C et réutilisation des poids sur Krackan

Les trois contrôles partent de poids Olala préparés hors inférence et de captures réelles. L'arène HRX reste opt-in. Les essais ne comparent aucun mode de chargement. NumPy reste hors des fenêtres chronométrées. Les jobs ont utilisé le verrou du dépôt.

## Projection et contraction partielle sur AIE

Sur M128 K1536 N1024, la projection FastFlowLM produit B/C des quatre rangs. Le consommateur appliqué à la tête 0 calcule, pour chaque rang, une composante de la contribution V × K à l'état et une composante de lecture Q × S. Il replie la rotation transposée, le gain RMS appris et le biais dans ses coefficients. L'état et la phase proviennent du fragment précédent et restent figés pour les 128 tokens du rejeu. L'opérateur n'écrit ni ne matérialise les panneaux Q/K élargis. Il restitue 1 024 scalaires FP32. La mise à jour causale complète de l'état, les autres têtes et la projection N7680 restent à couvrir.

À calcul identique dans les deux bras, la FIFO transmet le panneau de projection directement à la contraction. Le témoin écrit puis relit C brut par DDR dans le même dispatch. Le MLIR abaissé établit **512 Kio DDR logiques évités**. Les deux bras écrivent **4 Kio de scalaires FP32**. Le précédent banc normalisé émettait 256 Kio BF16 pour une sortie différente. Les 4 Kio sont le volume des drains générés, indépendamment de la capacité du BO hôte.

| Service M128/N1024 | Transit DDR | FIFO locale |
| --- | ---: | ---: |
| Médiane HRX | 424,556 µs | **375,593 µs** |
| Médiane appel hôte, hors oracle | 577,258 µs | **516,807 µs** |
| Médianes HRX des deux blocs | 425,891 / 423,981 µs | 376,143 / 374,853 µs |

La FIFO réduit le temps HRX de **48,96 µs (11,53 %)**. Les deux sorties sont identiques bit à bit. L'écart L2 relatif est de **7,48 × 10⁻⁸** face à la contraction explicite sur la projection BF16. La projection brute a une erreur L2 de **0,243 %** face à la référence FP32. Les **0,403 GOP utiles** de GEMM donnent **1,07 TFLOPS** rapportés au temps HRX de la chaîne locale, qui n'utilise que quatre tuiles de projection. Le premier lancement a été arrêté après identification d'un mauvais drain généré. La version mesurée corrige la portée du patch SDK et vérifie le drain scalaire dans le MLIR. [Rejeu et architecture de base](mamba-bc-local-aie.md)

## Poids partagés par deux fragments prêts

Deux fragments contigus de 256 tokens de la même capture utilisent la même tranche B de l'arène. Le témoin soumet deux M256. Le candidat soumet un M512 avec les mêmes activations. Un bloc ABBA de 10 mesures chaudes par passage, après trois échauffements, confirme **3 932 160 mots BF16 identiques**. Les médianes de soumission et attente HRX sont **1 062,791 µs et 847,736 µs**, soit **−20,23 %** et **10,87 → 13,63 TFLOPS utiles** selon les 7 344 canaux valides. À forme et poids identiques entre fragments, le plan résident N64 charge B une fois par groupe pour M512. Les plages B logiques passent de **26,54 à 13,27 Mo** pour les mêmes 512 tokens. La réduction inclut aussi un dispatch de moins.

Ce contrôle mesure le débit lorsque les deux entrées sont déjà prêtes. Le chemin M512 actuel boucle sur N avant de terminer les fragments M. La mesure ne donne donc pas la date de disponibilité d'un fragment complet ni le gain sur Olala complet. Des crédits de sortie indépendants et un consommateur de fenêtres peuvent utiliser les panneaux locaux avant la dernière vidange, à vérifier sur le graphe causal. Le retour CPU du BO reste soumis à la synchronisation HRX.

## INT8 avec données Olala, 32 tuiles

Le nouveau chemin du [banc INT8](../scripts/mamba-int8-projection.py) lie la vue INT8 persistante de la couche 0 et rejoue A et B. Les activations M512 ont été quantifiées hors chrono pour ce diagnostic. La sortie complète BF16 est validée sur **48 lignes échantillonnées**, face à l'oracle des codes et échelles quantifiés. Sur N7344 utile, la mesure donne **15,83 TOPS** sur la fenêtre HRX de 729,696 µs et **11,15 TOPS** sur l'appel hôte de 1 036,003 µs. Les poids liés occupent 12,17 Mo, les activations empaquetées 0,81 Mo et la sortie physique 7,86 Mo. Ce sont des volumes logiques. La qualité face au GGUF BF16 complet et le coût de production dynamique native de A INT8 sont hors de ce contrôle.

## Décision de reprise

Conserver la contraction comme consommateur réel de fenêtres compactes et le M512 groupé comme témoin d'amortissement B. L'étape suivante doit faire évoluer l'état au fil des tokens ou consommer une fenêtre utile du N7680 complet. Le premier seuil à démontrer est la disponibilité d'une fenêtre locale pendant le travail du reste de l'image. Le coût DDR évité ne suffit pas à lui seul à ramener la projection complète aux **653–561 µs** du repère BFP16. Réserver quatre ou huit tuiles au consommateur augmente le plancher arithmétique, donc privilégier un placement temporel ou un épilogue local. Les cibles **30–35 TOPS INT8 utiles** et **17,7–20,6 TFLOPS BFP16** restent ouvertes. [Budgets matériels](rendement-xdna2.md)

Journaux `.work/results/quantized-tile.vtZW3SaW/`, `.work/native-weight-arena/coalesced.json` et `.work/results/quantized-tile.8GnSpKnC/`. Pour reproduire la contraction, ajouter `--compact-contract --compact-weights .work/native-compact-bc/layer00 --compact-native-a .work/causal-prefill-native/libcausal-prefill-strided.so` à la commande appariée B/C, avec `OPENBLAS_NUM_THREADS=2`. Pour le groupement des fragments, utiliser `scripts/replay-weight-arena.py --coalesced` avec l'arène et la capture M512. Le contrôle INT8 utilise K128, `--replay-a --replay-b --cursor-k --early-release --unroll-k --epilogue-probe wider --init-panel` et les options `--olala-weights` et `--olala-capture`.

**English summary.** Local AIE projection-to-contraction removes the raw DDR round trip with identical outputs and frozen carried state. Combining two ready M256 inputs into one M512 halves the logical B read footprint for the pair and preserves every BF16 output. The 32-tile INT8 replay now uses real Olala operands and remains below the useful throughput target.
