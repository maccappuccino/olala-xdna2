# Frontière native du pipeline Mamba sur Krackan

Les deux comparaisons réutilisent l'image FastFlowLM M128, les poids BFP16, les deux fragments contigus d'une capture Olala et la récurrence FP32 native. NumPy vérifie les sorties après chronométrage. Les essais gardent six cœurs physiques, Ubuntu Balanced et NPU Default. Chaque comparaison compte 20 blocs ABBA et 40 passages par mode. Chaque passage réalise deux projections, deux récurrences et les mêmes publications de tampons.

| Changement isolé | Temps médian témoin → variante | Gain médian par bloc | Blocs favorables |
| --- | ---: | ---: | ---: |
| Écrire la seconde activation BF16 directement dans son BO pendant la première projection | 12,640 → 12,592 ms | 54,7 µs | 17/20 |
| Lire C dans le BO HRX invalidé avec les vues BF16 N7680 du noyau GGML in-place, à préparation avancée fixée | 8,099 → 8,024 ms | 91,2 µs | 16/20 |

## Conversion et consommation natives

Le recouvrement rapproche la production du format du moment où FastFlowLM le consomme. Le CPU convertit A1 directement dans son BO et le publie pendant P0. La durée médiane de cette préparation reste ~64 µs. L'attente à la première collecte passe de 409,9 à 347,2 µs. Dans les 40 passages, le stream est inachevé de part et d'autre de la préparation. Cela établit l'intersection des fenêtres exposées au runtime. Cela ne date pas les MAC et DMA individuellement. La seconde récurrence attend toujours l'état de la première.

Le second contrôle utilise la même primitive GGML `ggml_mamba3_mimo_inplace` dans les deux modes. Le témoin copie tout N7680 après invalidation. La variante prête les vues du BO au même plan. Les BO C0 et C1 restent indépendants et en vie jusqu'au retour du dernier lecteur. La variante retire **1,966 Mo de copie par projection**, soit 3,932 Mo logiques de lecture et écriture de copie. Elle conserve l'écriture C du NPU, la synchronisation et l'invalidation. Ce mouvement évité est une propriété du graphe hôte, sans compteur DDR. Les deux lignes du tableau utilisent deux variantes du noyau CPU. Leurs gains ne s'additionnent pas.

Les projections, les lectures et les états sont identiques bit à bit entre les deux modes de chaque contrôle. Dans le contrôle direct, l'écart L2 des lectures est de 3,09 × 10⁻⁷ face à l'oracle appliqué aux mêmes projections et de 0,344 % face à la capture GGML du prompt. Les entrées étaient déjà disponibles au début du rejeu. Aucun effet sur le débit ou les tokens/J d'Olala complet n'a été établi.

## Décision pour le moteur

Conserver le chemin de préparation avancée et la vue directe comme briques du rejeu. Le gain mesuré se trouve sur la frontière hôte. Une disponibilité réelle des fragments au niveau couche reste à établir avant intégration au graphe. Les journaux n'établissent aucune hausse du rendement intrinsèque NPU.

Le changement AIE qui justifie un nouveau budget est un consommateur de C sur la même image. Réserver seulement une fenêtre de C de 32 lignes, soit **~60 Kio par colonne** pour N7680 réparti uniformément. Reprendre le principe FastTPS de production dans l'ordre de consommation et le groupement de FastFlowLM sans matérialiser Q/K élargi pour les 48 têtes. Normaliser B/C sous forme compacte, puis appliquer le biais, la rotation et les coefficients MIMO au consommateur. L'état FP32 occupe déjà **1,5 Mio** pour une couche et une séquence, hors clés, valeurs et angles. Le plan doit garder l'état de la fenêtre active en L1 et attribuer clairement le reste par couche et slot. Les 168 Kio EBS8 mesurés concernent chaque MemTile propriétaire de A dans l'image M512 et ne sont pas un budget acquis pour l'image M128.

Le crible est un coût projection + préparation Q/K **≤2 ms** à M128, puis un coût projection + préparation + récurrence **≤3,5 ms** au périmètre d'un contrôle CPU voisin de 4 ms. Les limites s'entendent avec transport et synchronisation. La partition AIE précédente dépassait déjà le premier seuil avant la récurrence. Supprimer uniquement l'écriture de C ne ferme pas cet écart. Au-delà d'une couche, l'entrée suivante dépend aussi du résidu et du MoE. Leur placement doit être chiffré avant de promettre une chaîne multicouche. [Budgets matériels et variantes antérieures](budget-aie2p-olala.md#décision-sur-la-récurrence-par-partition-statique) · [Dépendances causales](heteromosaic-olala.md)

## Reproduction

La [commande du rejeu natif](prefill-causal-krackan.md#reproduction) accepte `--overlap-input` pour la première comparaison, avec le build `--historical`. Pour la seconde, construire le bridge par défaut, remplacer la bibliothèque par `.work/causal-prefill-native/libcausal-prefill-strided.so` et ajouter `--overlap-input --direct-output`. Les rapports sont sous `.work/results/causal-prefill.kWB1yZeB/` et `.work/results/causal-prefill.gMGbcekr/`.

**English summary.** Early BF16 preparation hides most of the second input conversion at the first device join. The same in-place GGML kernel can also consume the invalidated output BO directly, avoiding a host copy. These paired replays validate one Mamba layer and two ready fragments. Array utilization and full-model throughput or energy remain separate validation targets.
