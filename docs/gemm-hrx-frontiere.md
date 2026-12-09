# Frontière HRX de Wi M512 et descripteurs de poids

## Près de 265 µs entre retour de l’appel et durée HRX

La transaction N64 à trois panneaux K512 a la même empreinte que celle du [banc précédent](gemm-ebs8-banques.md). Le contrôle utilise les 32 tuiles, les 7 344 sorties utiles et les poids réels de la couche 0. Le producteur natif écrit A directement dans le BO mappé. Il alterne la capture M512 originale et ses lignes en ordre inverse pour vérifier que A est republié à chaque appel. B est immuable et C est entièrement écrit par le NPU. Les deux sorties de 3 932 160 mots BF16 concordent bit à bit entre les chemins. La sortie du premier ordre a la même empreinte que le résultat historique. NumPy vérifie le pack avant les séries et ne participe pas aux chronos.

Le chemin IRON générique appelle `_prepare_bindings` avant de démarrer le chrono HRX. Il publie A, B et C. Le candidat reprend les liaisons et le handle du même exécutable. Il publie B et C à l’initialisation, publie A à chaque appel puis invalide C pour le CPU comme le témoin. Les opérations portent sur un mapping partagé. Le périmètre « C lisible » s’arrête après invalidation, avant réorganisation ou expansion FP32.

| Moyenne des deux médianes de bloc, µs | IRON générique | HRX selon le rôle du BO |
|---|---:|---:|
| Publication A | 15,6 | 16,2 |
| Publications B et C | 170,9 | 0 |
| Autre coût d’appel hors HRX et publications | 74,9 | 0,4 |
| Soumission et attente HRX | 758,6 | 749,6 |
| Retour d’appel à partir de A empaqueté | 1 023,2 | 766,3 |
| Invalidation de C | 64,6 | 64,2 |
| C lisible à partir de A empaqueté | 1 087,7 | 830,6 |
| Source FP32 jusqu’à C lisible | 1 453,6 | 1 190,1 |

Ce contrôle garde le thread d’attente HRX dans les deux bras, comme dans la série historique qui donnait 15,46 TFLOPS HRX et 11,62 TFLOPS au retour d’appel. Chaque bras couvre deux blocs de 40 appels, avec ordre inversé. Le chronométrage instrumenté reproduit **264,6 µs** entre ces deux bornes dans le témoin. Les publications de B et C représentent environ **171 µs**, soit 65 % de l’écart. La validation et la préparation courantes d’IRON sont incluses dans les 75 µs résiduelles. L’enlèvement des publications inutiles et la réutilisation des liaisons économisent ensemble **257 µs** jusqu’à C lisible. Le débit dans ce périmètre passe de **10,62 à 13,91 TFLOPS utiles**. La production native de A et l’invalidation de C restent exposées.

Sans thread d’attente, le périmètre C lisible passe de 1 040,6 à 829,5 µs en moyenne. Le gain avant production A se retrouve dans les deux paires. Un bloc de production native et d’invalidation a subi une forte hausse de latence sans thread d’attente. Le résultat de bout en bout avec ce réglage reste sensible à cette dispersion. Les durées HRX incluent la soumission et l’attente hôte, tandis que le temps des unités matricielles reste à mesurer. La publication selon l’usage du BO existe déjà pour Wi M512 dans le mixer 8/24. Le gain du microbanc face au chemin générique ne s’ajoute donc pas au débit Olala du mixer de référence.

## Chaîner un groupe K entier dans chaque descripteur MemTile

*Striking the Balance* recycle au Shim cinq triplets A/B/C, soit 15 des 16 descripteurs. La fin de C confirme que les entrées du triplet peuvent être retirées. Dans FastFlowLM 0.1.0, l’allocation locale épinglée et les crédits du pool B permettent un autre réemploi. Le MLIR adressé N64 préarme les seize drains C, programme quatre remplissages A et 120 remplissages B au Shim, puis attend les seize jetons C. Chaque MemTile programme six descripteurs dynamiques de poids. Une chaîne de trois remplit K512 par K512 sur 15 passages et l’autre répète les trois relectures sur 30 passages. Chaque slot B redevient libre après ses deux usages M. Ces descripteurs sont réutilisés pendant une transaction. La résidence de l’exécutable ou d’un BO HRX préserve la liaison entre appels. [Striking the Balance, §4.4 et §5.3.3](https://arxiv.org/html/2512.13282v1#S4.SS4) · [Opérateurs FastFlowLM dans IRON](https://rocm.github.io/FastFlow-SDK/reference/operators/#fastflowlm-ports-ironoperatorsflm)

Le nouveau contrôle de double banque regroupe les trois plages contiguës K512 en un descripteur K1536, soit **110 592 octets**. Il garde les mêmes descripteurs Shim et le même ordre de données B. La granularité de chargement en L1 et les MMAC restent identiques. Deux descripteurs S2MM et quatre MM2S font circuler une paire de groupes N. Après sept paires, le quinzième groupe emploie trois descripteurs dédiés. Cela fait **neuf descripteurs dynamiques B par MemTile**, contre 27 pour le découpage historique en K512 à double banque. Le budget nominal du MemTile portant A atteint 448 Kio. Le crédit est désormais rendu à la fin de la banque entière, alors que le témoin peut commencer à recharger un slot avant la fin des deux autres.

| ABBA à 400 appels par bras | N64 à trois panneaux | Deux banques K1536 |
|---|---:|---:|
| Médiane murale | 991,751 µs | 994,447 µs |
| Médianes HRX des deux passages | 742,972 / 743,347 µs | 744,647 / 747,027 µs |
| Taille de transaction | 29 968 octets | 31 984 octets |

Les 3 932 160 mots concordent bit à bit à pleine largeur. Les deux banques compilent et terminent la chauffe ainsi que les 400 appels. Les deux paires ne montrent aucun gain de latence. Conserver la variante comme preuve de faisabilité du chaînage MemTile. Le témoin à trois panneaux reste préférable dans cette configuration.

## Reproduction

```bash
export PYTHONPATH="$PWD/.work/bf16-boundary/llama.cpp/gguf-py"
capture=.work/results/flm-shared-expert/routes-m512/m_00_00_in.bin
model=.work/models/Olala-v1.0-mini-7A1B-bf16.gguf
bash scripts/xdna-hardware-audit-job.sh --flm-native-a --pair-streams \
  --host-boundary .work/ebs8-host/libolala-ebs8-host.so --capture "$capture" --model "$model"
IRON_HRX_TIMEOUT=8 bash scripts/xdna-hardware-audit-job.sh --flm-native-a --pair-streams \
  --grouped-banks --capture "$capture" --model "$model"
```

Le banc utilise le verrou matériel du dépôt, HRX et FastFlow SDK 0.1.0. Les journaux sont dans `.work/results/xdna-hardware.9h2R0JZg` et `.work/results/xdna-hardware.HWeiGEVA`. Le second dossier conserve les images, transactions et MLIR adressés des deux bras. Son JSON initial affiche le nombre de slots du chemin de référence dans le champ `b_slots_used` également pour le candidat. Le MLIR confirme six panneaux physiques dans deux banques et le code du banc corrige ce champ.

**English summary.** Direction-aware HRX synchronization saves 257 µs from packed input to CPU-readable output on Olala Wi M512. The common PDI and BO bindings give bit-identical outputs. Grouping each weight bank into a full-K MemTile DMA descriptor makes the double bank work with nine dynamic descriptors per MemTile, but leaves it slightly slower than the three-panel reference.
