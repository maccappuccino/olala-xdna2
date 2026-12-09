# Budget du préremplissage dans le PDI Mamba résident

Les comparaisons 8/24 et 24/8 et le contrôle du découpage à PDI constant sont détaillés dans le [suivi du placement et de la taille de graphe](mamba-resident-placement.md).

## Comparaison sur Olala complet

Le PDI Wi–récurrence–Wo reste la référence expérimentale. Le banc historique 512+32 donnait 1 447,193 ms de préremplissage pour IRON HIGHEST et 2 152,865 ms pour le résident, soit 705,672 ms d'écart. Le résident délivrait environ 16,4 % de tokens/J SoC de plus, sur la charge complète. [Mesures de référence](mamba-mixer-resident-image.md)

Le nouvel ABBA instrumente le préremplissage de 512 tokens sur le même GGUF Olala v1.0-mini-7A1B BF16 et les mêmes six cœurs physiques. Chaque processus effectue sa chauffe avant la section agrégée. IRON garde M512 et le résident exécute quatre M128. Le rendez-vous local GGML et l'attente passive limitée au worker restent actifs dans le bras résident. Les temps de préremplissage sont 1 491,559 / 2 161,129 / 2 157,951 / 1 449,439 ms dans l'ordre ABBA.

| Poste GGML | IRON HIGHEST (ms) | Résident (ms) | Écart (ms) |
|---|---:|---:|---:|
| Mixer Mamba sur 29 couches | 581,90 | 938,85 | +356,95 |
| Experts routés (montée et descente) | 360,15 | 563,70 | +203,55 |
| Autres nœuds, ordonnancement et résidu mural | 528,45 | 656,99 | +128,54 |
| **Préremplissage** | **1 470,50** | **2 159,54** | **+689,04** |

IRON répartit ses 581,90 ms de mixer entre Wi (191,95 ms), la récurrence (288,75 ms) et Wo (101,20 ms). Les experts routés ajoutent 107,70 ms en montée et 95,85 ms en descente. Sur les 128,54 ms restants, les autres opérations MoE nommées (routage, pondération, branche partagée et projections auxiliaires) ajoutent 69,75 ms, les projections Q/V et l'attention 23,45 ms, les produits matriciels sans nom 22,85 ms. Les autres opérations et le résidu mural cumulent 12,49 ms. L'écart de 16,63 ms entre les deux campagnes ne peut être ventilé. Les 332,09 ms d'écart hors mixer comprennent l'effet du passage de M512 à quatre M128 sur le moteur complet. Ce protocole ne sépare pas les contributions de la forme, du contexte et de l'ordonnancement par nœud.

### Chemin critique du résident

Les moyennes ci-dessous additionnent les 116 appels par passage retenu. Les événements du worker et ceux du client GGML sont appariés par couche, emplacement de séquence et position. Le pipeline inclut la préparation privée en parallèle avec la récurrence.

| Poste du mixer résident | Temps cumulé (ms) | Détail |
|---|---:|---|
| Pipeline Wi, préparation privée et récurrence | 707,91 | Wi mural 96,58, récurrence murale 521,26, attente de préparation privée 75,23, conversion BF16 2,22, attente de correction sélective 0,19, fin de récurrence 3,81, reste 8,62 |
| Copie de l'activation et import d'état | 39,44 | 4,04 + 35,40 |
| Préparation de Wo et commande | 52,22 | 15,62 de mise en forme + 1,72 de publication + 0,91 de soumission + 33,39 d'attente + 0,59 d'invalidation |
| Export de l'état et élargissement de la sortie | 49,86 | |
| Frais d'appel et résidus | 89,42 | 22,25 avant service, 28,05 après service, 22,09 pour la mémoire partagée, 17,03 pour le transport, le client GGML et le résidu interne |
| **Total des nœuds mixer** | **938,85** | |

La récurrence cumule 474,99 ms de temps HRX dans les 521,26 ms murales. Wi cumule 74,78 ms de temps HRX dans les 96,58 ms murales. La correction sélective calcule 21,52 ms en parallèle, avec 0,19 ms d'attente exposée. La préparation privée par groupes prend 189,91 ms, dont 120,39 ms se superposent à la récurrence. L'attente de préparation est presque entièrement exposée au premier groupe (75,04 ms, contre 0,19 ms pour les suivants). Ce recouvrement implique le CPU et le NPU. L'ordonnanceur résident de référence soumet Wi, les groupes de récurrence et Wo en série sur le NPU, sans recouvrement entre les deux partitions.

### Mesure des tuiles

L'image place 16 cœurs de projection et 13 de récurrence sur les 32 cœurs disponibles. Les durées de commande rapportées à la forme logique donnent environ 4,5 TFLOPS pour Wi en comptant les 7 344 sorties utiles et environ 3,8 TFLOPS pour Wo en incluant le chemin de commande. Ces débits par projection incluent les frais de commande et de transfert. Les cycles matriciels utiles, les cycles d'attente FIFO et la proportion d'activité réelle des tuiles n'ont pas été résolus.

- La compilation de la trace sur les 29 cœurs configurés échoue. Le routeur ne peut ajouter le trafic de trace sur le lien (0,2) → (0,1).
- Sur les quatre cœurs échantillonnés (3,4), (5,2), (5,3), (5,5), l'image compile avec une sortie de trace sur le shim 7. Le tampon reste vide après synchronisation explicite dans les dix dispatchs de deux fenêtres. Remplacer le déclenchement diffusé par des événements locaux sur ces cœurs donne le même résultat. Les sorties et l'état terminal restent exacts face au PDI de référence. Une trace vide ne permet pas de déduire une absence d'activité.
- Le placement de diagnostic avec des colonnes libres échoue au MemTile (0,1). Le compilateur demande sept canaux DMA d'entrée alors que la tuile en offre six.

## Entrelacement des partitions dans le même PDI

Les tuiles GEMM et le placement des panneaux EBS8 sont réutilisés. Deux activations indépendantes capturées sur Olala alimentent Wi et un groupe causal de récurrence. Les BO sont prêts avant la soumission. Le témoin concatène Wi puis récurrence dans une seule transaction. Le candidat entrelace leurs segments de commandes en conservant l'ordre, les attentes et les dépendances à l'intérieur de chaque partition. Les deux bras utilisent les mêmes instructions, BO, PDI et contexte. Ce test transpose le tuilage GEMM et le principe d'ordonnancement par disponibilité, avec une commande en vol et des descripteurs des deux partitions. [Striking the Balance](https://arxiv.org/abs/2512.13282), [FastTPS](https://arxiv.org/abs/2607.11211), [FastFlowLM](https://github.com/ROCm/FastFlowLM), [HeteroMosaic](https://arxiv.org/abs/2607.12839)

Sur Krackan, dix observations par bloc après deux soumissions de chauffe. Médianes ABBA en ms : sériel **1,804**, entrelacé **1,791**, entrelacé **1,791**, sériel **1,898**. Les deux paires gagnent 13 et 107 µs. La moyenne des médianes baisse de **3,2 %**, avec une dispersion importante du témoin. Les résultats Wi, les états FP32 et les données de continuité du groupe sont bit à bit identiques aux commandes séparées. NumPy contrôle les données après chronométrage. La mesure porte sur la durée d'une commande pour deux activations déjà disponibles. Sur une seule séquence, la fenêtre suivante dépend de la propagation des états et de la sortie des couches précédentes. Aucun gain sur Olala complet n'a été mesuré pour cet ordonnancement.

## Avertissements DMA et robustesse causale

Pour les trois séquences du PDI de référence, l'abaissement avertit que des transferts DMA peuvent sortir sans attente explicite ni libération. Le décodage des transactions abouties relève huit TCT de fin pour Wi et huit pour Wo, couvrant les deux canaux S2MM par colonne gauche. La récurrence comporte 24 TCT sur les quatre vagues. Ces attentes établissent les fins de sortie que le runtime doit observer. Elles ne constituent pas une preuve générale de la libération de tous les transferts producteurs pour toutes les géométries.

Après les validations à 257 et 516 tokens, un contrôle apparié compare le PDI résident au mixer à images séparées à **1 025 tokens par séquence, deux séquences intercalées**, avec une capacité de 1 280 et alternance de fenêtres M128 et de pas GGML. Chaque bras couvre les 29 couches Mamba et 406 appels, dont 348 reprises après GGML. Les 30 états sérialisés et les 46 rangées de logits FP32 sont identiques octet pour octet. La perplexité avec les mêmes cibles est **10,03638289066387** dans les deux bras. Aucun échec HRX n'a été observé pour ces charges.

## Reproduction et journaux

- Budget ABBA avec `bash scripts/mamba-live-job.sh --resident-budget`, journaux `.work/mamba-live/runs/38BE3MAK`.
- Contrôle long avec `bash scripts/mamba-live-job.sh --resident-dma`, journaux `.work/mamba-live/runs/jjNn6ntp`.
- Entrelacement avec [mamba-resident-overlap.py](../scripts/mamba-resident-overlap.py) et trace avec [mamba-resident-trace.py](../scripts/mamba-resident-trace.py). Journaux `.work/mamba-live/runs/VNc6CSW7`. Les scripts réutilisent les bibliothèques et les bundles du mixer, avec l'activation `.work/results/flm-shared-expert/routes-m512/m_00_00_in.bin`. Réserver le verrou `.work/results/decode-state.lock` à chaque exécution matérielle.
- Trace compilée à part avec [mamba-resident-image.py](../scripts/mamba-resident-image.py) et les options de construction de la [référence](mamba-mixer-resident-image.md), `--trace-size 4194304 --trace-tile 3 4 --trace-tile 5 2 --trace-tile 5 3 --trace-tile 5 5`. Les variantes de diagnostic sont dans `.work/mamba-live/resident-trace*`. L'empreinte SHA-256 du PDI de référence est `a2fb6b85470f47ef640009ba0e497e242be413f970bce35f1726643f18b86082`.

**English summary.** A paired 512-token ABBA reproduced 689 ms of the historical 706 ms prefill gap. The integrated mixer accounts for 357 ms, routed expert projections for 204 ms, and the rest of the graph and scheduling for 129 ms. Interleaving Wi and recurrence command segments for independent, ready activations cuts a single-command microbenchmark by 3.2% on this resident image. Tile-level occupancy, matrix issue cycles and FIFO stalls remain unmeasured because full trace routing failed and sampled traces returned no packets. At 1,025 tokens per sequence on two interleaved sequences, logits and serialized states match the separate-image mixer bit for bit.
