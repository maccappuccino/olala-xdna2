# Projections natives dans le moteur Olala

## Raccordement causal

Sur Krackan, le moteur expérimental conserve le PDI 8/24, les six voies de récurrence, la microtuile EBS8 2×2 et la correction FP32 des 32 angles et 48 pas. Le même PDI contient Wi et Wo M128, M256 et M512. Un nœud GGML peut envoyer 128, 256 ou 512 activations dans un seul appel au worker. Le plafond de projection est indépendant de la forme du nœud. Un nœud M512 peut ainsi lancer quatre M128, deux M256 ou un M512 pour chaque projection. La récurrence conserve ses fenêtres M128, avec deux commandes NPU par fenêtre pour les 48 têtes.

Le worker convertit directement les activations FP32 dans le BO BF16 d'entrée Wi. Il calcule la correction sélective pendant la projection Wi et découpe sa sortie en panneaux M128 pour la préparation privée. Les lectures causales alimentent chacune leur tranche du BO Wo, qui est projeté une fois par lot. Les panneaux Wi sont encore copiés dans les BO M128 existants et l'état FP32 est converti au format GGML entre fenêtres pour préserver exactement l'arrondi de référence de la phase. La dernière fenêtre engage l'état dans le cache de GGML. La politique de recouvrement par groupes de récurrence et le traitement GGML au décodage sont conservés.

Les panneaux B de Wi occupent exactement les trois emplacements par MemTile. Le DMA remplit une fois la bande et le MemTile la rejoue pour les deux ou quatre unités M128 du lot. Les descripteurs du MLIR abaissé confirment 13 271 040 octets logiques transférés pour les poids Wi par commande aux trois tailles. Wo en demande 5 308 416 par unité M128 et relit les bandes du fait de sa profondeur K. Comparé à quatre M128, Wi M512 retire donc **39,81 Mo logiques par couche**, soit **1,155 Go** sur les 29 couches pour un préremplissage de 512 tokens. Ce décompte porte sur les descripteurs, et le trafic physique DDR n'est pas mesuré. [Striking the Balance](https://arxiv.org/abs/2512.13282), [HeteroMosaic](https://arxiv.org/abs/2607.12839)

## Comparaison des tailles de projection

La campagne 512+32 utilise le même GGUF Olala v1.0-mini-7A1B BF16, le même matériel, les mêmes six cœurs physiques et un graphe GGML M512. Les bras partagent le même PDI et la même boîte d'échange agrandie. Les paires en miroir M128, M256, M512, M512, M256, M128 comparent les seules tailles de projection. Le préremplissage est estimé via le marqueur de lancement du décodage. La télémétrie SoC englobe la charge complète.

| Projection Wi/Wo | Préremplissage (s) | Décodage (s) | Débit (t/s) | Tokens/J SoC |
|---|---:|---:|---:|---:|
| M128 | 1,800 | 1,438 | 168,03 | 6,01 |
| M256 | 1,762 | 1,449 | 169,42 | 6,09 |
| M512 | **1,743** | 1,436 | **171,10** | **6,16** |

M512 retire 98 et 15 ms de préremplissage dans les deux paires face à M128, soit 56,5 ms en moyenne. Le débit progresse de 1,8 % et les tokens/J de 2,4 %. Les deux paires favorisent aussi M512 face à M256 de 18 à 20 ms de préremplissage. Deux passages par bras bornent la précision.

| Par couche, pour 512 activations | Projections M128 | Projections M256 | Projections M512 |
|---|---:|---:|---:|
| Service du worker (ms) | 25,381 | 25,649 | 24,993 |
| Wi HRX (ms) | 3,317 | 2,729 | 2,687 |
| Attente Wo (ms) | 1,463 | 1,201 | 1,123 |
| Récurrence HRX (ms) | 10,956 | 11,000 | 11,114 |
| Préparation privée recouverte avec la récurrence (ms) | 2,567 | 2,549 | 2,563 |
| Copie des activations ou panneaux préparés (ms) | 0,111 | 0,376 | 0,353 |

Moyennes des médianes de chaque passage, sur les 29 couches chronométrées. À M512, la correction sélective prend environ 0,55 ms par couche et n'expose qu'environ 0,002 ms d'attente. La commande Wi en masque l'essentiel. Le regroupement réduit les durées des commandes de projection. Les copies de panneaux absorbent environ 0,24 ms par couche, et l'écart de récurrence absorbe environ 0,16 ms. Aucun parallélisme d'exécution n'est attribué entre partitions AIE2P.

La validation à **1 025 tokens par séquence, deux séquences intercalées** exerce les 29 couches. Chaque bras exécute 116 appels au worker et 464 fenêtres causales, avec 58 départs et 58 reprises après GGML. Les 10 rangées de logits FP32 et les six instantanés d'état correspondent bit à bit entre les trois tailles. La perplexité vaut **10,01651674093076**.

## Choix de la taille du graphe

Un ABBA supplémentaire compare deux graphes GGML à projections Wi/Wo M256 et à PDI strictement identiques. Les graphes M256 et M512 exécutent chacun deux projections M256 et quatre fenêtres causales M128 par couche pour le préremplissage de 512 tokens. Le graphe M256 appelle le worker deux fois par couche et le graphe M512 regroupe les deux étapes dans un appel. Les programmes des experts et de l'attention suivent la taille du graphe.

| Graphe GGML, projections M256 | Préremplissage (s) | Décodage (s) | Débit (t/s) | Tokens/J SoC |
|---|---:|---:|---:|---:|
| M256 | 1,847 | 1,445 | 165,26 | **6,48** |
| M512 | **1,760** | 1,436 | **170,22** | 6,12 |

M512 retire 87 ms de préremplissage et augmente le débit de 3,0 %. M256 gagne 5,9 % en tokens/J face à M512 dans cette comparaison. La référence du [banc précédent](mamba-resident-placement.md#découpage-du-graphe-à-architecture-constante) établit le point plus économe M128 avec des commandes M128, dans une campagne distincte. Le nouveau contrôle à 1 025 tokens par séquence conserve les 10 rangées de logits et les six états bit à bit face au bras M512/M256 précédent. Il donne 232 appels au worker et 464 fenêtres causales.

## Transfert direct de Wi M512

Deux variantes conservent le PDI résident 8/24 et le graphe GGML M512. La variante `direct` transmet aux DMA de récurrence la sous-plage du BO Wi qui contient les 128 lignes du bloc courant. La préparation privée et la dernière ligne utilisée pour V lisent la même plage. Elle évite quatre copies BF16 totalisant 7 864 320 octets par couche et préremplissage. La variante `publish` garde la copie M128 mais publie les poids Wi et le BO de sortie une fois à leur création. Seul A est resynchronisé avant chaque Wi. La sortie Wi est invalidée après le calcul dans les deux cas.

| Variante | Préremplissage (s) | Débit (t/s) | Tokens/J SoC | Service par couche (ms) | Copie des panneaux (ms) | Wi mural (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Copie et publication habituelles | 1,746 | 170,95 | 6,13 | 25,016 | 0,361 | 3,001 |
| Sous-plage directe | 1,733 | 171,52 | 6,17 | 24,717 | **0,024** | 3,014 |
| Publication réduite | 1,729 | 171,83 | 6,18 | 24,652 | 0,361 | **2,849** |

La campagne est organisée en deux paires miroir par variante. L'accès direct retire 28,6 ms dans une paire et ajoute 2,9 ms dans l'autre. La publication réduite retire 32,7 et 1,1 ms. Les variations sur Olala complet restent donc modestes. La mesure par couche confirme la suppression de la copie et la réduction du coût de publication, avec une microtuile et des temps de récurrence HRX comparables. Sur deux séquences intercalées à 1 025 tokens, les deux variantes reproduisent les dix rangées de logits FP32 et les six états bit à bit.

L'ABBA de la combinaison `both` donne un service médian par couche de **24,945 → 24,277 ms**. Les deux appariements économisent 0,475 et 0,861 ms par couche. Le temps mural Wi passe de **3,014 à 2,853 ms** et la copie des panneaux de **0,360 à 0,024 ms**. Sur Olala complet, le préremplissage passe de **1,807 à 1,720 s**, le débit de **167,78 à 171,73 t/s** et le rendement de **6,04 à 6,23 tokens/J SoC**. Les deux paires gagnent 11,7 et 161,7 ms de préremplissage. Le second contrôle est plus lent hors du service mesuré. La moyenne de préremplissage reflète donc cette dispersion. Les logits FP32 et les états restent exacts sur les mêmes deux séquences de 1 025 tokens.

## Reproduction

Le générateur et l'image `.work/mamba-live/resident-large` sont décrits dans le [banc de placement](mamba-resident-placement.md#projections-natives-m256m512-et-compteurs). Le hook C++ isolé est construit avec `scripts/build-mamba-live.py`. Le worker accepte `--projection-batch 128|256|512` en mode résident. Le client active cette boîte d'échange avec `OLALA_XDNA2_EXPERIMENTAL_MAMBA_NATIVE_PROJECTIONS=1` et garde le plafond de forme GGML dans `OLALA_XDNA2_EXPERIMENTAL_MAMBA_LARGE_BATCH`. Le client envoie chaque fenêtre séparément si les débuts de fenêtres ne sont pas consécutifs.

La campagne `bash scripts/mamba-live-job.sh --resident-native-projections` est dans `.work/mamba-live/runs/3alFZUbU`. Le contrôle `bash scripts/mamba-live-job.sh --resident-native-graph .work/mamba-live/runs/3alFZUbU` est dans `.work/mamba-live/runs/L7h9MrMc`. Préserver le verrou matériel existant et utiliser un seul job à la fois.

Les variantes de transfert utilisent `bash scripts/mamba-live-job.sh --resident-native-transfer .work/mamba-live/runs/3alFZUbU` avec journaux `.work/mamba-live/runs/bydCqUTt`.
La combinaison utilise `bash scripts/mamba-live-job.sh --resident-native-transfer-combined .work/mamba-live/runs/3alFZUbU` et les journaux `.work/mamba-live/runs/xOVztgMh`.

**English summary.** Olala now uses native M256/M512 Wi and Wo projections in the resident 8/24 PDI with independent GGML and Mamba recurrence batch sizes. At a fixed M512 GGML graph, native M512 projections improve throughput and tokens/J versus four M128 projections. Two interleaved sequences at 1,025 tokens preserve logits and recurrent state bit for bit.
