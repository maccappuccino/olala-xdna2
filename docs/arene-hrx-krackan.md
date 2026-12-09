# Arène de poids commune HRX sur Krackan

Le chemin expérimental charge `weights.bin` directement dans un BO HRX mappé lors de la première projection compatible. Le BO appartient au runtime et reste vivant jusqu'à la fin du processus. Chaque projection BFP16 FastFlowLM standard lie la tranche de sa couche par `(BO, offset, longueur)`. M128, M256 et M512 gardent les mêmes images, transactions et panneaux. Le serveur requiert le manifeste des images et vérifie l'index avant de lancer le plugin. Les profils stables continuent de charger leurs fichiers par couche. Les vérifications d'intégrité côté lanceur constituent un parcours hôte distinct du chargement unique dans le BO.

## Rejeu matériel apparié

Sur une capture Olala M512, les sorties des **29 couches × 3 formes** concordent bit à bit entre BO séparés et BO commun. Les deux modes utilisent le même format B, les mêmes activations et le même ordre de calcul. Chaque couche est passée une fois par mode et par forme, avec alternance de l'ordre. Les chronos du tableau couvrent la soumission, l'attente et l'invalidation de la sortie.

| Forme | BO séparés | BO commun | TFLOPS utiles BO séparés → commun |
| --- | ---: | ---: | ---: |
| M128 | 434,410 µs | 427,131 µs | 6,65 → 6,76 |
| M256 | 589,933 µs | 587,453 µs | 9,79 → 9,83 |
| M512 | 968,797 µs | 972,607 µs | 11,92 → 11,88 |

Le numérateur compte deux opérations par MAC, K1536 et N7344 utiles. Ces chiffres sont des taux de service, hors préparation de A et hors chargement des poids. Ils ne mesurent pas l'occupation ou les cycles intrinsèques de l'array. Ils n'établissent aucun gain à chaud reproductible.

| Préparation de B, rejeu | BO séparés | BO commun |
| --- | ---: | ---: |
| Nombre d'allocations HRX | 29 | 1 |
| Allocation et mappage | 68,526 ms | 63,429 ms |
| Lecture de fichiers | 24,598 ms | 27,466 ms |
| Copie explicite du tampon hôte vers le BO | 22,071 ms | 0 ms |
| Publication des écritures | 3,755 ms | 3,652 ms |
| Total | 118,950 ms | 94,547 ms |

L'ordre de chargement est fixe et les effets de cache ne sont pas isolés. Le BO commun évite la copie intermédiaire de **384 860 160 octets**, qui aurait lu puis réécrit **769 720 320 octets logiques**. La lecture initiale du fichier et le flush restent nécessaires. Le BO commun et les BO séparés contiennent tous deux **367,03 Mio**. Chaque projection lie **13 271 040 octets de B** et les descripteurs du NPU restent identiques. Aucun allègement du trafic DDR des projections ni aucune résidence SRAM supplémentaire n'est attribué à l'arène. [Rejeu](../scripts/replay-weight-arena.py)

## Olala complet

Les quatre rafales WikiText-2 utilisent le même binaire et le même GGUF, en ABBA sur six cœurs. Les **16 sorties gloutonnes** concordent avec le témoin. Le premier contrôle a exécuté un lot M128 de plus. Les trois autres passages comptent chacun 348 dispatchs M128 et 29 M512, échauffement inclus. M256 est validé dans le rejeu de projection.

| Rafale | t/s | Tokens/J SoC | TTFT tardif | Pauses P95 | Dispatchs M128 / M512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A, BO séparés | 198,48 | 7,270 | 4 439 ms | 507 ms | 377 / 29 |
| B, BO commun | 194,82 | 7,180 | 4 511 ms | 512 ms | 348 / 29 |
| C, BO commun | 194,75 | 7,205 | 4 478 ms | 509 ms | 348 / 29 |
| D, BO séparés | 195,53 | 7,258 | 4 463 ms | 505 ms | 348 / 29 |

Les deux processus avec arène rapportent **une allocation**, **377 dispatchs**, soit 13 par tranche, et **zéro copie intermédiaire**. Le contrôle D rapporte 29 allocations et 22,08 ms de copie explicite sur le même nombre de dispatchs. Le RSS maximal baisse de 7,15 Mio en moyenne face à D. Le poids lié total vaut 5,003 Go logiques dans les trois passages à dispatchs égaux. Les compteurs de chargement du serveur diffèrent de ceux du rejeu, notamment par la lecture par itérateur du témoin C++. Les médianes de débit et d'énergie n'établissent aucun progrès d'Olala complet. Les sorties gloutonnes valident cette charge et ne remplacent pas une comparaison exhaustive des logits.

## Intégration progressive

Le rejeu causal M128 accepte la même arène en option, avec préparation de A avancée et vues C directes. Les empreintes de l'image, des poids et des sorties et états concordent avec le rejeu natif antérieur à BO séparé. Le chemin AIE B/C compact utilise une disposition différente, avec une sélection et un entrelacement de panneaux N128. Les tranches FastFlowLM N7680 ne sont pas des vues contiguës compatibles avec ce prototype. Celui-ci garde son archive hors ligne existante. Pour une chaîne C locale partant de N7680, le consommateur doit accepter le flux sortant de cette projection. Aucune nouvelle variante de format n'est nécessaire pour l'étudier.

Conserver l'arène opt-in comme simplification du chargement et du partage de B. L'objectif de 60–70 % du potentiel de XDNA 2 reste lié au rendement AIE et à la circulation des données entre opérateurs. Éviter une campagne supplémentaire sur l'offset seul.

## Reproduction et journaux

```bash
python3 -B scripts/olala-weight-arena.py verify .work/native-weight-arena \
  --reference .work/olala-native-mamba.json --index .work/native-weight-arena/weights.idx
```

Le lanceur Flm accepte `SERVER_FLM_WEIGHT_ARENA=.work/native-weight-arena` avec `SERVER_FLM_NATIVE_MANIFEST=.work/olala-native-mamba.json` et le plugin isolé `SERVER_FLM_NATIVE_LIBRARY=.work/native-weight-arena/libolala-native-shared.so`. `SERVER_FLM_WEIGHT_PROFILE=1` expose les compteurs. Rapports locaux sous `.work/native-weight-arena/replay.json`, `.work/results/xdna-server.{63q6p3vi,9ttqv6rq,buyou7nb,y06puirj}/` et `.work/results/causal-prefill.gEuNFBZA/`. Les jobs matériels ont utilisé le verrou du dépôt.

**English summary.** One HRX buffer served all 29 weight slices on M128, M256 and M512 with bit-exact results. Direct loading removes the explicit host staging copy. Server and causal replay checks confirm offset-based consumption. The logical device weight traffic remains unchanged and full-model throughput or energy gains were not established.
