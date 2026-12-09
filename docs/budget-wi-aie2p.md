# Budget temporel de Wi M512 sur AIE2P

Sur le cœur (7,2), les **38,99 %** de cycles sans `vmac` observés initialement s’expliquent par des paquets émis et des stagnations. La nouvelle mesure ferme le budget sur les 16 appels du bras groupé. Le PDI historique dépasse **30 TOPS utiles** en lot de 20 projections indépendantes lorsque les 20 transactions sont chaînées dans une seule commande. Le jalon de **30 TOPS pour une projection isolée jusqu’à la synchronisation HRX** reste ouvert. [Protocole TileControl et plateforme](profilage-aie2p-krackan.md) · [Wi historique et périmètre TOPS](int8-wi-reemploi.md#un-curseur-pour-les-deux-vecteurs-de-poids)

## Partage des cycles du cœur (7,2)

Le compteur de durée démarre avant les 76 opérations Wi. Le 30ᵉ marqueur, émis après le dernier épilogue et avant la publication de C, stoppe ce compteur. Deux compteurs du même événement sont lus par le Worker via TileControl dans 11 mots du panneau de padding. Le second est remis à zéro au marqueur terminal. La différence des deux comptes retire les événements survenus entre le marqueur et le relevé. Le seuil 1 vérifie le mécanisme en mesurant les 12 288 `vmac` du premier fragment et en rejetant les 356 352 suivants dans les 16 appels du bras vectoriel. Au seuil 30, les 16 appels donnent exactement 368 640 `vmac`, par analogie avec le mélange d’instructions du binaire. Les masques nuls de stagnations et de conflits donnent zéro. [Harnais](../scripts/aie2p-wi-stalls.py) · [Registres et logique d’événements AMD](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AIE-ML-v2-Events)

| Composante de la fenêtre cœur | Cycles | Statut |
|---|---:|---|
| Fenêtre de la commande jusqu’au 30ᵉ marqueur | 604 955,5 | Médiane mesurée dans le bras `GROUP_STALL` |
| Paquets avec `vmac` | 368 640 | Décompte dynamique, recoupé avec le désassemblage |
| Noyaux, paquets sans `vmac` | 109 440 | Décompte statique du binaire lié et des itérations |
| Worker, paquets sans `vmac` | 20 234 | Décompte statique, marqueurs et délais de branchement inclus |
| Stagnations groupées mémoire, flux, cascade et verrous | 106 641,5 | Médiane mesurée, 105 809 à 107 743 cycles |
| Reste inexpliqué dans cette fenêtre | 0 | Durée − stagnations − 498 314 vaut zéro dans chacun des 16 appels groupés |

Dans cette campagne, le résidu sans émission matricielle représente 236 315,5 cycles. **54,9 %** sont des paquets non matriciels et **45,1 %** des stagnations. Le désassemblage utilise `llvm-objdump -dz` pour conserver les NOP. Les noyaux comptent 67 200 paquets liés à C32, 17 760 autres paquets mémoire, 3 840 paquets SRS, 6 240 NOP purs et 14 400 autres. Le Worker compte 2 578 paquets d’acquisition ou restitution, 3 089 de contrôle, 2 450 NOP purs, 30 événements et 12 087 autres. Un paquet coémis avec une `vmac` reste matriciel. Ces nombres décrivent le code exécuté. Ils n’évaluent ni le nombre de paquets évitables ni une durée de stagnation mémoire. [Audit des paquets du binaire lié](../scripts/aie2p-wi-packets.py) · Journal du budget (journal local `../.work/aie2p-wi-stalls/krackan.jsonl`)

Dans le bras simultané, le masque union mémoire/verrou et les deux compteurs individuels donnent **36 574 cycles mémoire** et **70 931,5 cycles verrou** en médiane. L’intersection, calculée comme mémoire + verrou − union, vaut zéro sur les **16 appels**. L’union médiane est 107 519,5 cycles. Les médianes marginales ne sont pas additionnées pour reconstruire celle de l’union. Le bras séparé confirme que la queue de mesure de ces événements vaut zéro au marqueur 30. Les bras flux et cascade donnent zéro. Le contrôle au premier fragment compte **56 053,5 cycles verrou** jusqu’au premier marqueur et **13 721,5 cycles** entre le premier et le dernier dans les mêmes appels. Le premier intervalle inclut l’amorçage du Worker. Aucune conclusion sur la récupération de ces cycles ni nouvelle expérience sur l’amorçage A ne découle de cet inventaire. Union mesurée (journal local `../.work/aie2p-wi-stalls/joint.jsonl`) · Contrôle par phase (journal local `../.work/aie2p-wi-stalls/first-fragment.jsonl`)

## Conflits de banques et contrôle de placement

Les **85 505,5 événements** du module mémoire local proviennent d’un signal différent de `CORE_MEMORY_STALL`. Leur instruction ou leur demandeur ne sont pas encodés. Les événements par demi-banque peuvent se produire simultanément, et le module mémoire peut arbitrer des accès DMA sans bloquer le cœur. Le groupe de conflits ne s’ajoute à aucune ligne du budget. [AM027, module mémoire AIE-ML v2](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AIE-ML-v2-Memory-Module)

L’ancien échange physique des deux slots A/B a été **instrumenté pour la première fois**, en ordre A–B–B–A. On garde le même graphe Wi, la même transaction, les mêmes captures et le même ordre de calcul. Sur (7,2), les médianes des quatre passages montrent le changement suivant.

| Signal | Référence, deux passages | Échange A/B, deux passages |
|---|---:|---:|
| Stagnations mémoire cœur, bras simultané | 36 506 / 36 569 | 16 597 / 16 611,5 |
| Stagnations verrou cœur, même bras | 70 990,5 / 70 228 | 75 235,5 / 76 414,5 |
| Conflits du module mémoire, groupe | 85 413 / 85 650 | 61 946,5 / 61 805 |
| Conflits physiques banque 2 | 24 099,5 / 24 008 | 6 603,5 / 6 556 |
| Conflits physiques banque 3 | 24 132,5 / 24 047 | 6 661 / 6 671 |

Le changement déplace des attentes. Le bras archivé non instrumenté avait ajouté 24,048 µs HRX. Le profil de (7,2) ne représente donc pas une mesure de gain global. Une combinaison nouvelle a éloigné C16 de la banque qui accueille les deux slots B déplacés, en réemployant le chevauchement C16/C32 et en vérifiant les 136 paires de lecture/écriture finales. Les cinq crédits B et la transaction historique restent identiques. Les sorties INT16 et BF16 sont exactes. Face au témoin avec le même chevauchement, les paires HRX changent de signe (**−17,274 et +3,290 µs**). Face au PDI historique, les paires donnent **+11,510 et −4,730 µs**. Garder la référence de placement. [Acquis de placement](hgemm-ascend-wi-xdna2.md) · [Générateur des placements](../scripts/derive-aie2p-wi-placement.py) · Relevés par banque et contrôles (journal local `../.work/aie2p-wi-stalls/`)

La charge C32 représente 67 200 paquets sur cinq frontières K256. Une frontière supprimée représente environ 13 440 paquets, soit 7,5 µs d’émission à 1,8 GHz en supposant une économie entièrement visible. Supprimer plusieurs frontières impose de changer la résidence des opérandes et le calendrier des crédits. Le placement de référence n’a que 3 328 octets libres dans le groupe 0 et une bande A ou B demande 4 096 octets. L’essai cascade K384 qui a éliminé C32 a déjà ajouté 70,232 µs HRX. Un nouveau candidat doit indiquer quelles frontières disparaissent et quelle contre-pression les remplace. [Budget L1 et cascade K384](wi-int8-circulation-32.md)

## Horloge effective et frontière hôte/firmware

L’horloge hôte `CLOCK_MONOTONIC_RAW` sert de référence indépendante. La transaction contient 1, 4, 12 ou 20 copies exactes des 76 opérations Wi et garde les huit attentes C entre projections. Dans le bras chaîné, START et STOP sont dans la commande. Le rapport cycles / intervalle hôte total est une borne basse pour la cadence moyenne du compteur dans la fenêtre. Dans le bras encadré, START et STOP ont chacun leur dispatch, avec la même charge Wi entre les deux et des horodatages avant et après chaque commande frontière. Pour C cycles, les bornes par appel sont C/(STOP_après − START_avant) et C/(STOP_avant − START_après). Les 96 relevés chaînés et les 80 encadrés vérifient 30 fins de BD B par projection, une occurrence de chaque marqueur, deux relevés stables et la sortie INT16. Cette approche maintient la charge Wi au lieu de changer le nombre d’écritures firmware de délai. [Harnais d’horloge](../scripts/aie2p-wi-clock.py) · Journaux (journal local `../.work/aie2p-wi-clock/`)

Sur 20 Wi encadrés, les médianes des bornes sont **1,734650 et 1,794255 GHz**. L’enveloppe des intervalles individuels vaut **1,707765–1,800177 GHz** et la largeur médiane est **59,541 MHz**. Le maximum de la borne basse du bras chaîné atteint 1,748637 GHz. Les intervalles courts sont trop dépendants des frontières pour fournir un taux de conversion du Wi isolé. Le témoin à deux diffusions relie le départ du compteur cœur et son seuil à la MemTile. Les **12 appels par seuil** donnent exactement **100 001** et **400 001** cycles MemTile pour **100 000** et **400 000** cycles cœur. Le témoin à 2 000 000 n’arrête pas la fenêtre et n’émet aucun seuil. Le rapport des deux domaines est donc de 1 sur les fenêtres testées, après retrait du décalage d’un cycle. Ce rapport et le nominal de 1,8 GHz ne démontrent pas la cadence instantanée du Wi isolé. [Domaines d’horloge AMD](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/Performance) · Contrôle cœur/MemTile (journal local `../.work/aie2p-wi-clock/cross-domain.jsonl`)

La sonde de frontière date dans le **même dispatch** la fin d’épilogue de (7,2), la fin du descripteur C du Shim 7 et le marqueur juste après les huit attentes TCT. Vingt appels avec le marqueur terminal actif et vingt avec le relais désarmé conservent l’empreinte INT16. Pour les 20 appels actifs, les médianes sont les suivantes.

| Segment | Mesure | Conclusions et trous du budget |
|---|---:|---|
| Origine visible dans le dispositif → fin de l’épilogue (7,2) | 606 291 cycles | Contient le chemin local. La légère différence avec le bras instrumenté dans C provient de campagnes et images distinctes. |
| Fin de l’épilogue → notification C du Shim 7 | 7 312 cycles | Drain de sortie et propagation du marqueur. |
| Notification Shim 7 → marqueur après les huit TCT | 8 613 cycles | Inclut les autres transferts éventuellement encore actifs, le traitement firmware et la propagation de l’écriture. Les données ne séparent pas ce partage. |
| Origine visible → après les huit TCT | 621 981,5 cycles | Mesuré directement. Les médianes des segments ne sont pas additives. |
| Appel hôte `dispatch` | 10,785 µs | Mesuré. Sa frontière peut se recouvrir avec le travail du dispositif. |
| `dispatch` → retour de `synchronize` | 525,306 µs | Mesuré, avec le chemin TileControl de diagnostic actif. |
| Invalidation de C après la synchronisation | 79,720 µs | Mesuré séparément, hors HRX. |

À titre de **scénario**, appliquer les deux médianes de bornes à 621 981,5 cycles donne environ **347–359 µs** pour la fenêtre interne et un solde d’environ **167–179 µs** dans le HRX de la sonde. Ce solde recouvre débuts et fins hors marqueurs, soumission, pilote, ordonnanceur firmware, transport des deux réponses et notification de synchronisation. Leur attribution individuelle exige de nouveaux jalons ou une horloge dispositif corrélée à l’hôte pendant un Wi isolé. Le taux du lot long et cette différence ne suffisent pas à les identifier. Journal des frontières (journal local `../.work/aie2p-wi-clock/boundaries.jsonl`)

## Optimisation qualifiée des commandes indépendantes

La transaction chaînée a été validée séparément **sans sonde**, sur le **PDI historique intact**, avec la capture Olala et sa permutation circulaire de 64 rangées. Elles écrivent dans deux plages C alternées des mêmes BO. Les trois bras gardent l’ordre des 20 Wi, les 76 opérations et les huit attentes internes par Wi. Les 96 lots mesurés comparent les deux plages finales à un oracle entier, soit **7 864 320 codes INT16** par lot vérifié. Les horodatages excluent la construction de la commande et l’invalidation finale, qui sont communes ou hors périmètre. [Harnais de lots](../scripts/aie2p-wi-batch.py) · Première campagne (journal local `../.work/aie2p-wi-clock/batch.jsonl`) · Ordre inverse (journal local `../.work/aie2p-wi-clock/batch-reversed.jsonl`)

| Interface HRX, 20 Wi | Première campagne, TOPS utiles | Ordre inverse, TOPS utiles |
|---|---:|---:|
| Une synchronisation par projection | 26,278 | 26,733 |
| 20 dispatchs en file, une synchronisation | 29,202 | 29,212 |
| Une commande chaînée, une synchronisation | **30,091** | **30,102** |

Sur les 32 lots chaînés, 25 passent 30 TOPS et le minimum individuel est 29,517 TOPS. Le débit chaîné correspond à **383,88 et 383,74 µs équivalentes par projection**. La file explique l’essentiel du gain. Le chaînage retire encore environ 11,7 µs par projection face à la file dans chacune des deux campagnes. L’expérience mesure un débit de projections indépendantes et reporte la disponibilité hôte au retour du lot. Elle ne modifie ni l’émission matricielle, ni la dimension des tenseurs, ni le graphe séquentiel d’Olala. Pour le jalon de la projection isolée, les priorités scientifiques sont de mesurer les coûts fixes de soumission/fin en conditions identiques et de réduire les frontières K256 avec un placement et un calendrier de crédits capables de tenir sans recréer de contre-pression. La référence historique de **454,174 µs** reste le repère à dépasser. L’occupation globale des 32 cœurs, les causes individuelles du reliquat firmware et l’effet de cette interface en charge concurrente applicative restent ouverts.

## Reproduction

FastFlow SDK 0.1.0, firmware 1.1.2.64 et Linux 7.0.0-44-generic sur Krackan, Ubuntu Balanced et NPU Default. Le graphe d’entrée est l’IR placé K256 avec curseur B commun et ses trois objets Peano. Les valeurs d’échelle et les poids quantifiés proviennent de l’archive INT8 couche 0 et de la capture M512 utilisées dans le [banc Wi de référence](banc-reference-wi25.md). Le manifeste de chaque reconstruction identifie l’IR, les objets, la transaction et le XCLBIN. Un XCLBIN reconstruit peut avoir des métadonnées différentes avec un code machine et une transaction identiques. La campagne utilise l’empreinte Wi `4dbd6694d8e00229476a4e64aeefd61f3c120a927c7e00eca2410ca6bcd91061`, l’empreinte C INT16 `ebbe44bca91120a12a29ccb90a43f9ec06b47e82d133210330fc4264abcac2a4` et compare les 76 opérations octet pour octet. Les artefacts binaires, les poids et la capture restent des entrées locales.

```bash
export TMPDIR="$PWD/.work/tmp" NPU_CACHE_HOME="$PWD/.work/cache/npu"
export XDG_CACHE_HOME="$PWD/.work/cache" XDG_CONFIG_HOME="$PWD/.work/config"
export XDG_DATA_HOME="$PWD/.work/data" XDG_STATE_HOME="$PWD/.work/state"
export OPENBLAS_NUM_THREADS=1
py=.work/iron/bin/python
"$py" -B scripts/build-aie2p-wi-probe.py core .work/aie2p-wi-stalls/rebuilt-core
"$py" -B scripts/build-aie2p-wi-probe.py memtile .work/aie2p-wi-stalls/rebuilt-memtile
"$py" -B scripts/build-aie2p-wi-probe.py boundaries .work/aie2p-wi-clock/rebuilt-boundaries
"$py" -B scripts/aie2p-wi-packets.py
flock -w 120 .work/results/decode-state.lock "$py" -B scripts/aie2p-wi-stalls.py \
  --probe .work/aie2p-wi-stalls/rebuilt-core
flock -w 120 .work/results/decode-state.lock "$py" -B scripts/aie2p-wi-stalls.py \
  --kinds joint stall-memory stall-lock
flock -w 120 .work/results/decode-state.lock "$py" -B scripts/aie2p-wi-stalls.py \
  --ordinal 1 --kinds vector stall memory lock
flock -w 120 .work/results/decode-state.lock "$py" -B scripts/aie2p-wi-clock.py --bracket --calls 5
flock -w 120 .work/results/decode-state.lock "$py" -B scripts/aie2p-wi-clock.py --cross-domain
flock -w 120 .work/results/decode-state.lock "$py" -B scripts/aie2p-wi-clock.py \
  --boundaries --probe .work/aie2p-wi-clock/rebuilt-boundaries --calls 10
flock -w 120 .work/results/decode-state.lock "$py" -B scripts/aie2p-wi-batch.py
flock -w 120 .work/results/decode-state.lock "$py" -B scripts/aie2p-wi-batch.py --reverse-order
```

Utiliser le mode sans option de `aie2p-wi-clock.py` pour la campagne chaînée et son option `--probe` pour préciser l’archive MemTile reconstruite. Les trois bancs proposent `--check-only` pour vérifier la préparation des transactions sans matériel. Les journaux sont en JSONL. Les masques et les tests négatifs font partie du protocole.

**English summary.** We closed the local cycle ledger on tile (7,2) for 16 dispatches. Each had exactly 498,314 issue cycles, comprising 368,640 matrix packets and 129,674 other packets. Grouped stalls had a median of 106,641.5 cycles. Simultaneous memory and lock counts showed zero overlap. The memory module’s bank-conflict signal is a separate observation. Host-bracketed runs of 20 Wi gave median bounds of 1.734650–1.794255 GHz on the effective MemTile rate. Core thresholds of 100,000 and 400,000 cycles took 100,001 and 400,001 MemTile cycles. These observations do not calibrate the instantaneous clock of a single run. The bank-placement variant failed to improve both paired isolated-Wi measurements. Twenty independent projections chained in one HRX command reached 30.091 and 30.102 useful TOPS in two orders while preserving both output regions bitwise. The isolated-command 30 TOPS target remains open.
