# Profilage matériel AIE2P sur Krackan

Cette qualification documentaire vise le Sapphire Edge IA de Krackan avec Ryzen AI 5 340 (NPU6, 32 cœurs), le noyau Ubuntu `7.0.0-44-generic`, le pilote `amdxdna`, le firmware NPU `1.1.2.64` et FastFlow SDK `0.1.0`. L’objectif est de séparer, sur le PDI résident et le Wi M512 de référence, l’émission matricielle, les attentes FIFO/DMA et les transferts de cascade. La durée HRX couvre une commande et sa synchronisation. Les volumes des BD sont déduits des descripteurs. Une affectation IR ou un volume programmé ne mesure pas un taux d’occupation ou un débit de lien. [Configuration et télémétrie](audit-materiel-xdna2.md) · [Dernier banc](banc-reference-wi25.md)

Le [budget temporel consolidé](budget-wi-aie2p.md) rassemble le partage cycles d’émission/stagnation, l’étalonnage indépendant, les mesures hôte/firmware et le contrôle de débit en lot. Les sondes qu’il décrit sont reconstructibles à partir de l’IR placé.

## Contrôles conservés

- Les tentatives de lecture de cycles ont déjà couvert l’intrinsic refusé par Peano, le symbole `get_cycles` absent de l’édition de liens et la lecture `read_tm` qui a atteint la limite d’attente matérielle. Les marqueurs synthétiques ont validé le transport des valeurs par le paquet causal. Le compteur lui-même reste non validé. [Contrôles du timer](mamba-resident-placement.md#projections-natives-m256m512-et-compteurs)
- Sur le PDI résident, le routeur n’a pas placé la trace de 29 cœurs. La version à quatre cœurs a compilé, avec un tampon vide après synchronisation sous deux modes de déclenchement. La variante à colonnes libres a dépassé le nombre de canaux MemTile. [Contrôles de routage et de trace](mamba-resident-budget.md#mesure-des-tuiles)
- La trace historique Q/K et récurrence sur deux tuiles d’un graphe réduit a réellement distingué les attentes de verrou et le calcul. L’image avait retiré trois drains C. Ses mesures restent valides pour cette topologie de diagnostic. [Trace Q/K validée](mamba-bc-local-aie.md#débit-du-consommateur-face-aux-crédits)

## Accès disponibles sur la pile actuelle

L’identifiant PCI lu est `1022:17f0` révision `0x20` et le pilote identifie la cible comme RyzenAI-npu6. Le module en service est intégré au noyau, avec `srcversion=2AA7392A3D81D77FCF935F4`. L’inventaire sysfs ne montre aucun PMU AIE. Le PMU `amd_iommu_0` concerne les traductions mémoire. La session ne dispose pas de tracefs et `perf_event_paranoid` vaut 4. Les compteurs de traduction IOMMU ne séparent pas la pression DMA, les cascades et les attentes locales des cœurs.

Dans le `libhrx.so` du SDK 0.1.0, le désassemblage de `hrx_event_record` confirme un timestamp de l’horloge monotone hôte pris avant vidage du flux. Le calcul du temps écoulé soustrait deux timestamps hôte. Les points d’entrée de profilage de file IREE amdxdna renvoient `UNIMPLEMENTED` dans cette bibliothèque. Cette voie permet de marquer des frontières de soumission. Elle ne contient pas de cycles AIE ou de durées d’attente locales.

Les outils AMD vérifiés ont les périmètres suivants.

- [Xilinx Debug Platform](https://github.com/Xilinx/XDP) publie le client VAIML sous Windows. La présence d’un serveur Linux dans sa documentation ne qualifie pas un client Linux associé à HRX.
- [MLDebugger](https://github.com/Xilinx/MLDebugger) documente Phoenix, Strix et Telluride avec son client Windows. Sa configuration Linux vise Telluride et nécessite des réglages et privilèges système. Cette chaîne ne qualifie pas NPU6 sous la pile actuelle.
- [Ryzen AI Analyzer](https://ryzenai.docs.amd.com/en/latest/ai_analyzer.html) cible un parcours ONNX Runtime BF16. Son support publié ne couvre pas l’INT8. Ses mesures ne qualifient pas un PDI IRON/HRX avec les BO et les transactions de Wi.

## Compteurs et événements AIE2P

Le manuel AM027 décrit le principe des compteurs de la famille AIE-ML v2. Les tables des cibles Ryzen AIE2P reprises par ROCm indiquent **4 compteurs cœur, 2 pour la mémoire de tuile de calcul, 4 par MemTile et 2 par Shim**, de 32 bits. Les en-têtes `xaie_events_aie2p.h` livrés avec le SDK donnent les identifiants. La programmation, l’échantillonnage et l’export sont trois opérations distinctes. [ROCm, compteurs des cibles XDNA](https://github.com/ROCm/hrx-system/blob/main/docs/reference/amd/xdna/observability.md#event-counters)

| Périmètre | Événements pertinents du SDK | Interprétation et limite |
|---|---|---|
| Cœur | `ACTIVE` 28, `MEMORY_STALL` 23, `STREAM_STALL` 24, `LOCK_STALL` 26, `INSTR_VECTOR` 37 | Le vectoriel couvre plus que les instructions matricielles utiles. Distinguer une occurrence, la durée de l’événement et un intervalle entre deux événements. |
| Cascade | `CASCADE_STALL` 25 | Une stagnation côté cœur est observable si le compteur est accessible. L’événement seul ne donne ni les octets véhiculés ni la cause aval ou amont. |
| DMA de tuile de calcul | Début de tâche 19–22, BD terminé 23–26, tâche terminée 27–30, attente de verrou 31–34, contre-pression MM2S 37–38 et S2MM 39–40 | Une intégration ou une paire d’événements doit être calibrée pour identifier la disponibilité de B1. Un BD programmé indique une quantité prévue, avec une date de livraison inconnue. |
| MemTile | Sélecteurs S2MM/MM2S SEL0/1 pour début 21–24, BD terminé 25–28, fin 29–32, verrou 33–36, contre-pression 39–42 | Il faut configurer la sélection du canal et associer la capture à la partition et à la durée du dispatch. |

[AM027, compteurs de performance](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/Profiling-Performance-Counters) · [AM027, événements](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AIE-ML-v2-Events) · [AM027, interfaces et cascade](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AIE-ML-v2-Interfaces)

## Limites du pilote et décision

Le code Linux v7.0 relie NPU6 aux opérations `aie2_ops`. `GET_INFO` expose notamment des snapshots d’état, les métadonnées AIE, les horloges, les contextes et la télémétrie firmware. Aucun sélecteur n’expose une lecture générale des registres des compteurs AIE. Les entrées d’écriture AIE réservées dans l’UAPI ne sont pas implémentées dans le chemin `SET_STATE` de ce pilote. L’attachement d’un BO de diagnostic fournit un tampon et sa synchronisation. Il ne rend pas les compteurs lisibles. Dans l’UAPI AMD courante, le type de télémétrie doit rester nul pour NPU6. Les rapports SMI publics de télémétrie de commandes et de temps MERT/ERT ont un périmètre distinct des compteurs de tuiles. [NPU6](https://github.com/torvalds/linux/blob/v7.0/drivers/accel/amdxdna/npu6_regs.c#L102-L116) · [GET_INFO](https://github.com/torvalds/linux/blob/v7.0/drivers/accel/amdxdna/aie2_pci.c#L984-L1019) · [SET_STATE](https://github.com/torvalds/linux/blob/v7.0/drivers/accel/amdxdna/aie2_pci.c#L1154-L1179) · [BO de diagnostic](https://github.com/torvalds/linux/blob/v7.0/drivers/accel/amdxdna/aie2_ctx.c#L825-L866) · [UAPI AMD](https://github.com/amd/xdna-driver/blob/main/src/include/uapi/drm_local/amdxdna_accel.h)

## Nouvelle voie à qualifier

ROCm documente une lecture des registres de compteurs par **paquet de contrôle TileControl**, puis le retour de la réponse par un **S2MM Shim ordinaire**. Il s’agit d’un relevé ponctuel de compteurs configurés dans le programme, sans lecture de timer dans le noyau ni flux de trace événementielle. La réponse de quatre compteurs occupe **20 octets, en-tête compris**. La fin de paquet et le jeton de fin DMA définissent ensemble la frontière d’observation. Les sources d’événements doivent être arrêtées pour lire un état stable. Il faut une route aller-retour et un canal de réception compatibles avec le placement. La documentation établit le mécanisme AIE2P. IRON utilise déjà localement une route TileControl pour des écritures de contrôle dans Gather. Le retour des lectures reste à qualifier avec notre image NPU6, son compilateur et HRX 0.1.0. [ROCm, retour des compteurs par les flux de la grille](https://github.com/ROCm/hrx-system/blob/main/docs/reference/amd/xdna/observability.md#returning-counters-through-array-streams)

Un éventuel contrôle minimal armerait un seul compteur sur un événement émis exactement N fois par un Worker, arrêterait la source avant la lecture, puis vérifierait le nombre, l’en-tête du paquet, la longueur et le jeton DMA. Deux commandes avec des N distincts contrôleraient la remise à zéro, et la sortie applicative devrait rester exacte. Le retour de compteurs compte ensuite comme candidat au profilage de verrous, DMA et cascade, après contrôle de la signification de chaque événement. Aucune modification du PDI résident ni exécution de ce contrôle n’a été effectuée dans cette revue.

ROCm documente aussi `READ_REGS` vers un BO de diagnostic firmware. Le pilote actuel sait associer et synchroniser un BO, mais le SDK HRX installé ne fournit pas d’API publique pour ce parcours de collecte. Les observations publiques portent sur Linux NPU5 avec firmware 1.1.2.65 et noyau 7.1.12, ainsi que sur Windows NPU4. La prise en charge de cet opcode n’est pas établie sur NPU6 avec firmware 1.1.2.64. L’activation de la trace de diagnostic firmware DPT relève de l’ABI 0.15 du pilote SDK, d’une version de protocole mailbox compatible et de privilèges système. Le pilote Linux amont v7.1 n’expose encore que l’ABI 0.8. Même disponible, DPT décrit l’activité firmware et son calendrier de commandes. [ROCm, lectures et résultats firmware](https://github.com/ROCm/hrx-system/blob/main/docs/reference/amd/xdna/observability.md#firmware-instrumentation) · [ROCm, DPT](https://github.com/ROCm/hrx-system/blob/main/docs/reference/amd/xdna/observability.md#firmware-diagnostic-trace)

Les branches de timer et de trace événementielle déjà essayées restent closes. Les seules mesures actuellement établies pour le PDI de référence sont les durées HRX, les sorties numériques et les volumes programmés. La nouvelle voie par paquets reste une qualification de transport à réaliser sur Krackan avant toute attribution de cycles actifs, de durées de stagnation, de cadence DMA ou de transfert de cascade.

## Qualification matérielle sur NPU6

Le test minimal arme un seul compteur sur `INSTR_EVENT_0` du cœur (0,2). Un transfert de sortie ordinaire confirme que le Worker a émis tous les événements avant l’envoi de la requête TileControl. Le Shim reçoit deux mots par un S2MM à longueur fixe, en-tête compris, puis le contrôleur attend le jeton de fin DMA. Le même contexte et les mêmes BO servent aux valeurs successives. Le firmware `1.1.2.64`, amdxdna sous `7.0.0-44-generic` et FastFlow SDK `0.1.0` exécutent ce test en utilisateur courant. Protocole (journal local `../.work/aie2p-counter-probe/graph.py`) · [Encodeur ROCm](https://github.com/ROCm/hrx-system/blob/e71fc45bd6557ff1938b0e313344ecc44274d489/loom/src/loom/target/arch/amd/xdna/aie2p/pipeline/control_packet.c#L13-L29)

Les **110 dispatchs**, dont 100 après chauffe, restituent exactement la série répétée **0, 7, 19, 7, 257**. L’en-tête vaut `0x0002000a`, les mots après la réponse gardent leur canari et la sortie applicative est exacte. L’ABBA de 30 appels par bloc utilise le même PDI, les mêmes BO et le même préfixe de transaction jusqu’au drain applicatif. Les écarts appariés imputables au chemin de lecture ajouté sont **+0,025 et +7,990 µs**. La dispersion empêche de donner un coût HRX précis. Répétabilité (journal local `../.work/aie2p-counter-probe/krackan-repeat.jsonl`) · Coût apparié (journal local `../.work/aie2p-counter-probe/krackan-overhead.jsonl`)

L’étalon sur une tuile donne **0, 7 et 19** événements `INSTR_VECTOR` à la fois pour les boucles `vadd.32` et `vmac`. Les résultats applicatifs, respectivement 3N et 72N, confirment les deux chemins. L’événement caractérise les instructions vectorielles. Les seuls MAC d’un noyau se dénombrent par son mélange réel d’instructions et ses nombres d’itérations. Contrôle vectoriel (journal local `../.work/aie2p-counter-probe/krackan-vector.jsonl`)

### Première tuile Wi INT8

L’audit du PDI de référence confirme l’occupation des quatre voies sud de la coupure calcul–MemTile sur les huit colonnes. Pour la tuile **(7,2)**, la branche expérimentale emploie la boucle locale Core–TileControl documentée par ROCm. Le Worker lit les quatre valeurs après la dernière microtuile et dépose en-tête, compteurs et statut dans 11 mots INT16 du bloc de sortie entièrement paddé. Le DMA C existant les restitue au Shim. Le placement, les chemins DMA applicatifs et les 31 autres Workers et ELF sont conservés. Audit de la coupure (journal local `../.work/aie2p-counter-wi/route-audit.py`) · [Lecture de retour locale ROCm](https://github.com/ROCm/hrx-system/blob/e71fc45bd6557ff1938b0e313344ecc44274d489/loom/src/loom/target/arch/amd/xdna/aie2p/pipeline/worker.c#L276-L303)

| Compteur brut sur (7,2) | Minimum | Médiane | Maximum |
|---|---:|---:|---:|
| Marqueur des blocs de sortie | 30 | 30 | 30 |
| Instructions vectorielles | 368 640 | 368 640 | 368 640 |
| Événement de stagnation de verrou | 66 750 | 68 469,5 | 70 319 |
| Événement de stagnation mémoire | 36 175 | 36 526,5 | 36 992 |

Les 60 appels instrumentés donnent les marqueurs et instructions vectorielles attendus. Le décompte vectoriel coïncide avec les vmac du désassemblage de ce noyau. La calibration séparée montre que cette égalité tient au mélange d’instructions de Wi. Les événements de stagnation sont présentés en unités brutes en attendant une calibration de leur durée. Ils ne sont pas additionnés ni extrapolés aux 32 tuiles. Après remise à zéro des 11 mots de padding, les **3 932 160 codes INT16** restituent le hachage de la référence à la fin de chaque bloc. L’ABBA de coût donne **455,290 → 452,625 µs HRX** à médiane regroupée, avec des écarts appariés **−37,154 et +0,841 µs**. Ces paires ne permettent pas d’attribuer un gain ou un coût à l’instrumentation. ABBA Wi (journal local `../.work/aie2p-counter-wi/krackan-abba.jsonl`)

### MemTile de diffusion B sur Wi INT8

La MemTile **(7,1)** reçoit B sur S2MM1 et le diffuse sur MM2S0. Le sélecteur DMA 0 est associé à ces deux canaux. L’ABBA partage le même XCLBIN, le même contexte et les mêmes BO. Les 76 opérations de transaction de Wi et le code des 32 cœurs sont identiques à l’archive. La transaction instrumentée configure quatre compteurs avant Wi, puis ajoute une requête de deux mots depuis le Shim (7,0) et un retour de cinq mots par S2MM1 après les huit fins de transfert de C. Le jeton S2MM1 termine la transaction. La réponse dépend de l’achèvement physique de la requête MM2S1, qui n’a pas son propre jeton de fin dans cette transaction. Générateur (journal local `../.work/aie2p-counter-wi-dma/build.py`) · Harnais (journal local `../.work/aie2p-counter-wi-dma/run.py`)

| Événement MemTile (7,1) | Minimum | Médiane | Maximum |
|---|---:|---:|---:|
| B en entrée, S2MM1, BD terminés (25) | 15 | 15 | 15 |
| B en sortie, MM2S0, BD terminés (27) | 30 | 30 | 30 |
| B en sortie, MM2S0, stagnation de verrou (35) | 50 408 | 51 335 | 52 594 |
| B en sortie, MM2S0, contre-pression du flux (39) | 202 551 | 204 003,5 | 205 343 |

Les **60 relevés après chauffe** confirment 15 panneaux reçus et deux descripteurs de diffusion terminés par panneau. Le harnais vérifie les **3 932 160 codes INT16 à chacun des 132 dispatchs**, chauffe comprise, ainsi que l’en-tête et les canaris de la réponse. Les médianes regroupées sont **477,059 → 488,128 µs HRX**, avec écarts appariés **+59,852 et −11,425 µs**. Le coût de mesure reste indéterminé avec cet ABBA. La boucle des descripteurs reste armée jusqu’au relevé. Une attente de verrou peut donc continuer entre la dernière diffusion et la lecture. Les valeurs d’attente sont brutes et peuvent se recouvrir. Elles ne donnent pas la part exposée sur le chemin critique. Contrôle initial (journal local `../.work/aie2p-counter-wi-dma/krackan-smoke.jsonl`) · ABBA DMA (journal local `../.work/aie2p-counter-wi-dma/krackan-abba.jsonl`)

### Sensibilité au délai de lecture hôte

L’image instrumentée précédente est réutilisée. La transaction est divisée immédiatement après les 76 opérations applicatives, avec parité binaire des opérations. Le premier dispatch configure les compteurs puis exécute Wi. Le second lance uniquement la lecture TileControl. Six séries alternent trois délais hôte après synchronisation, soit 18 dispatchs Wi et 18 lectures.

| Délai hôte demandé | Délai mesuré médian | Stagnation de verrou, médiane | Contre-pression, médiane |
|---|---:|---:|---:|
| 0 ms | 0,145 µs | 97 263,5 | 203 199 |
| 1 ms | 1 052,902 µs | 97 402 | 202 958,5 |
| 5 ms | 5 053,568 µs | 97 199 | 203 003 |

Les 18 lectures retrouvent **30 BD sortants et 15 entrants**. La sortie INT16 complète et les canaris sont exacts. Le délai hôte ajouté ne se reflète pas dans les valeurs. La fenêtre active du NPU pendant une pause entre deux commandes n’est pas observée. La médiane de verrou avoisine 97 000 dans la transaction divisée contre 51 335 lors de l’ABBA monolithique précédent. Ces campagnes n’isolent pas le coût de la séparation ni la part située après le dernier descripteur. Un seuil d’événements interne fournit une frontière observable. AMD documente le chaînage d’un compteur de débit à seuil vers l’arrêt d’un compteur de cycles. Harnais (journal local `../.work/aie2p-counter-wi-late/run.py`) · Données (journal local `../.work/aie2p-counter-wi-late/krackan-delays.jsonl`) · [AMD UG1076](https://docs.amd.com/r/en-US/ug1076-ai-engine-environment/Profiling-Graph-Throughput)

### Arrêt matériel sur un descripteur B

Sur la MemTile (7,1), le compteur PC0 dénombre les `FINISHED_BD` du canal B MM2S0. PC1 démarre sur un événement utilisateur envoyé juste avant les 76 opérations Wi. L’événement émis au seuil de PC0 arrête PC1. PC2 et PC3 essaient de compter les événements de verrou et de contre-pression filtrés par `COMBO(event & !événement_de_seuil)`. Le PDI, les BO, la transaction applicative et les données restent identiques. Seule la valeur du seuil change. Après les drains C, le harnais effectue deux relevés TileControl dans le même dispatch, séparés par 64 écritures de l’événement neutre. Le seuil 31, jamais atteint par les 30 descripteurs de B, sert de témoin.

| Seuil | Cycles au premier relevé, médiane | Variation entre relevés, médiane |
|---|---:|---:|
| 1 | 70 796 | 0 |
| 15 | 327 314 | 0 |
| 30 | 602 336 | 0 |
| 31 | 623 621 | 11 707 |

Sur **32 dispatchs**, les deux relevés retrouvent les 30 BD et les sorties INT16 sont exactes. Les seuils 1, 15 et 30 immobilisent PC1 dans chacun des huit appels par seuil. Au seuil 31, PC1 avance de **11 298 à 11 790 cycles** entre les deux lectures. Le verrou avance d’exactement le même nombre dans chacun de ces huit appels. Cette égalité étalonne le comptage du verrou dans cet intervalle de fin de commande où le canal attend. Pour les seuils atteints, le compteur de verrou avance toujours entre les deux lectures. La combinaison testée ne fournit donc pas de porte persistante. La contre-pression reste constante entre les deux lectures, réalisées après les drains C. La somme de ces deux compteurs n’est pas une durée de blocage exposée. Générateur (journal local `../.work/aie2p-counter-wi-window/build.py`) · Harnais (journal local `../.work/aie2p-counter-wi-window/run.py`) · Contrôle par seuils (journal local `../.work/aie2p-counter-wi-window/krackan-thresholds.jsonl`)

Deux compteurs de durée armés sur le même événement mesurent ensuite les intervalles au sein d’un seul dispatch. PC3 s’arrête au 30ᵉ BD dans tous les bras. PC1 s’arrête au premier ou au 15ᵉ BD, ou continue avec un seuil à 31. Le harnais calcule la différence des deux comptes à chaque appel.

| Intervalle sur MM2S0 | Minimum | Médiane | Maximum |
|---|---:|---:|---:|
| 1ᵉʳ → 30ᵉ BD | 530 891 | 530 904 | 530 937 |
| 15ᵉ → 30ᵉ BD | 274 542 | 274 558 | 276 466 |
| 30ᵉ BD → première lecture de PC1 | 20 606 | 21 077 | 25 886 |

Le Validateur indépendant confirme les 30 descripteurs sur les deux compteurs et l’intégralité de C16 aux **24 dispatchs**, ainsi que les écarts recalculés appel par appel. Le dernier intervalle comprend la fin de Wi et l’acheminement de la requête TileControl jusqu’à la lecture locale, en amont du retour en DDR et de la synchronisation hôte. Il borne le temps local jusqu’au relevé et ne mesure pas à lui seul combien de cycles sont récupérables sur le chemin critique. Les cycles des autres intervalles englobent des transferts et du calcul recouverts. Le harnais utilise le même PDI et les mêmes 76 opérations applicatives. Harnais à deux seuils (journal local `../.work/aie2p-counter-wi-dual/run.py`) · Mesures appariées dans le dispatch (journal local `../.work/aie2p-counter-wi-dual/krackan-intervals.jsonl`)

### Fin locale des transferts C

Le même PDI et le même retour TileControl servent à comparer en un dispatch la fin des deux canaux MM2S de la MemTile (7,1). Le canal 0 diffuse B, avec **30 descripteurs terminés**. Le canal 1 expédie C vers le Shim, avec **120 descripteurs terminés**, soit 30 sorties de 4 096 valeurs INT16 pour chacun des quatre cœurs de la colonne. Les compteurs de durée partagent l’origine `USER_EVENT0`. La transaction Wi reste identique. Un seuil C de 121, jamais atteint, sert de témoin.

Aux huit appels au seuil C de 120, les deux compteurs de durée sont figés aux deux lectures. Le dernier descripteur C suit le dernier B de **8 613 cycles en médiane** (8 409 à 15 644). Au seuil 121, le compteur de durée C reste actif entre les deux lectures. Les 16 appels conservent les 30 descripteurs B, les 120 C et l’intégralité de la sortie INT16. La borne C se trouve au départ de la MemTile de la colonne 7. Elle inclut la production et le drainage de C encore en cours et précède la confirmation du transfert en DDR. Harnais B/C (journal local `../.work/aie2p-counter-wi-drain/run.py`) · Mesures (journal local `../.work/aie2p-counter-wi-drain/krackan.jsonl`)

### Repère commun entre la MemTile et le cœur

Le 30ᵉ descripteur B clôt le second rejeu du dernier panneau N64 de la colonne 7. Le cœur (7,2) termine l’itération 29 sur ce panneau de padding. Il émet un seul `INSTR_EVENT0` après son dernier épilogue INT16 et avant la libération de C. Le canal d’événements BC11 le relaie à la MemTile (7,1). Deux compteurs de durée démarrent sur le même `USER_EVENT0` de la MemTile. Le premier s’arrête au dernier descripteur B et le second à l’arrivée du marqueur. L’événement voisin `INSTR_EVENT1`, jamais émis, sert de témoin sur le même PDI. Cet essai utilise la diffusion des événements individuels sans flux de trace. Générateur (journal local `../.work/aie2p-counter-wi-overlap/build.py`) · [AMD, diffusion d’événements](https://docs.amd.com/r/en-US/am020-versal-aie-ml/AIE-ML-Events)

Les **12 appels instrumentés** donnent exactement un marqueur et les deux compteurs de durée sont figés aux deux lectures. Le marqueur arrive **2 335 à 2 336 cycles** après la dernière émission B. Dans les 12 témoins, aucun marqueur n’est reçu et la durée associée continue entre les deux lectures. Les 24 appels préservent les 76 opérations Wi et la sortie INT16 intégrale. Seul l’ELF du cœur (7,2) est modifié. L’écart contient la propagation du marqueur et se rapporte à ce cœur et à ce panneau. Il ne suffit pas à attribuer au DMA B une attente du consommateur. Les mesures de sortie C et du marqueur ont été faites dans des images différentes. Harnais (journal local `../.work/aie2p-counter-wi-overlap/run.py`) · Mesures (journal local `../.work/aie2p-counter-wi-overlap/krackan.jsonl`)

### Dernière acquisition locale de B

L’acquisition mesurée prend le quatrième et dernier crédit B du dernier groupe K256 dans l’itération 29 de (7,2). C’est la **720ᵉ acquisition B** du cœur. Le désassemblage confirme l’ordre `event #0`, `acq #0x35`, `event #1`. BC11 et BC12 propagent les deux marqueurs à (7,1). Les trois durées jusqu’à B30, au marqueur avant et au marqueur après partagent la même origine dans la MemTile. Le témoin place les deux événements l’un à la suite de l’autre, puis exécute la même acquisition. Les deux images diffèrent par le code du cœur (7,2), avec les mêmes transactions, CDO init, CDO enable et chemins DMA.

| Bloc ABBA | Appels | Intervalle entre marqueurs, médiane |
|---|---:|---:|
| A, marqueurs adjacents | 6 | 2 cycles |
| B, acquisition encadrée | 6 | 4 cycles |
| B, acquisition encadrée | 6 | 4 cycles |
| A, marqueurs adjacents | 6 | 2 cycles |

Le Validateur indépendant confirme que les **24 dispatchs** restituent exactement la sortie INT16, 30 BD B, et les mêmes compteurs de durée aux deux lectures. Le marqueur avant acquisition est observé **17 à 31 cycles** après la dernière émission B dans les deux blocs qui encadrent le verrou. L’écart entre marqueurs vaut quatre cycles sur chacun des douze appels, avec deux cycles dans chacun des douze témoins adjacents. La différence de deux cycles inclut l’exécution ordinaire de l’instruction de verrou et la différence d’ordonnancement des marqueurs. Le dernier verrou observé n’expose pas de bulle mesurable à cette résolution. La sonde couvre uniquement cette acquisition et laisse ouvertes les autres acquisitions B et les attentes A ou C. Générateur (journal local `../.work/aie2p-counter-wi-acquire/build.py`) · Harnais (journal local `../.work/aie2p-counter-wi-acquire/run.py`) · Blocs A/B/B/A (journal local `../.work/aie2p-counter-wi-acquire/`)

### Acquisition et réception locale de B1 en régime établi

Sur le cœur (7,2), le garde sélectionne le **fragment 14** et le **groupe K256 d’indice 2**, indices partant de zéro. Ce fragment est le premier rejeu du huitième panneau N64 de la colonne 7. Le verrou B1 précède le chargement du pointeur et l’appel `mamba_int8_band_update2` pour l’offset 128. L’ABBA avec les marqueurs adjacents donne **2 / 4 / 4 / 2 cycles**, six appels par bloc, sans variation. Les deux images ont la même transaction, incluant les 76 opérations Wi de l’archive. Les **24 sorties INT16** sont exactes et les compteurs stables aux deux lectures. Aucune attente supplémentaire n’est mesurable sur cette acquisition précise. Harnais B1 (journal local `../.work/aie2p-counter-wi-b1/run.py`) · Blocs ABBA (journal local `../.work/aie2p-counter-wi-b1/`)

Le module mémoire du cœur S2MM1 émet `FINISHED_BD` à chaque bande B reçue de 4 096 octets. L’essai par diffusion directe de ce module vers la MemTile a donné zéro événement. La liaison interne module mémoire → module cœur, suivie d’une rediffusion vers la MemTile via BC13 et BC14, restitue **720 fins de transfert**. Le seuil 720 immobilise le compteur de durée et le seuil 721 le laisse actif. Les quatre sorties INT16 de cette qualification sont exactes. Le jalon local 720 est observé **43 cycles** après B30 dans les deux appels qui atteignent ce seuil. Cet écart combine la fin du transfert et la propagation des événements. [Diffusion d’événements AMD](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AIE-ML-v2-Events) · Qualification du relais (journal local `../.work/aie2p-counter-wi-b-arrival/krackan-relay-smoke.jsonl`)

Le relais est ensuite activé dans l’image nominale de l’ABBA B1. Un compteur s’arrête au rang local programmé et les deux marqueurs du cœur gardent la même origine temporelle dans la MemTile. Le rang de B1 est **346** sur S2MM1, soit `24 × 14 + 4 × 2 + 2`. Il correspond au descripteur physique 4 de l’anneau à cinq slots. Les seuils 345 et 347 encadrent ce rang. Le seuil 721 reste le témoin jamais atteint.

| Événement DMA local observé | Avance sur le marqueur pré-acquisition de B1, médiane | Min–max |
|---|---:|---:|
| 345, B0 | 2 103,5 cycles | 2 102–2 106 |
| 346, B1 | 1 303 cycles | 1 301–1 305 |
| 347, B2 | 82 cycles | 73–83 |

Le Validateur confirme les **32 dispatchs**, les 720 réceptions locales, les sorties INT16 exactes et le passage du verrou B1 en quatre cycles entre les marqueurs. Le chemin de propagation du DMA est distinct de celui des marqueurs du cœur. L’avance est donc celle des événements tels qu’observés dans la MemTile. Elle établit que B1 est déjà livré à cette frontière instrumentée. L’avance de B2 se réfère au marqueur de **B1**, avant l’usage de B1 puis l’acquisition de B2. Le gain possible d’augmenter les crédits sur l’ensemble de la projection reste ouvert. Harnais du relais (journal local `../.work/aie2p-counter-wi-b-arrival/run.py`) · Mesures conjointes (journal local `../.work/aie2p-counter-wi-b-arrival/krackan-b1.jsonl`)

Le même contrôle est réutilisé pour **A**, en sélectionnant `FINISHED_BD` du S2MM0. Sur 16 dispatchs, le relais restitue **720 réceptions A**, avec sortie INT16 exacte partout. Pour le même groupe K256, `A0` au rang 345 précède le marqueur pré-B1 de **1 896 cycles** en médiane (1 878–1 901), et `A3` au rang 348 le suit de **326 cycles** (321–338). Le verrou qui exige A1–A3 est placé ensuite, après le traitement des quatre bandes B de la première bande A. L’arrivée après le marqueur pré-B1 ne démontre donc pas une attente sur A3. Contrôle A (journal local `../.work/aie2p-counter-wi-b-arrival/krackan-a.jsonl`)

### Verrou groupé A1–A3 en régime établi

Sur le même fragment 14 et groupe K256 d’indice 2, le cœur (7,2) acquiert trois crédits A après les quatre produits A0×B et la restitution d’A0. Le désassemblage du bras nominal encadre le même `acq #0x33` à trois crédits que l’ELF historique. Le témoin exécute les deux marqueurs avant ce verrou. L’ABBA de 24 dispatchs donne **2 / 4 / 4 / 2 cycles** entre les marqueurs. Les transactions sont identiques, les 76 opérations Wi sont conservées et les 3 932 160 codes INT16 concordent à chaque dispatch. Le Validateur indépendant confirme l’absence de blocage mesurable au verrou testé. Harnais et blocs ABBA (journal local `../.work/aie2p-counter-wi-a3/`)

En reprenant le relais S2MM local et la même origine dans la MemTile, la réception d’**A3** au rang 348 précède le marqueur pré-acquisition de **326 cycles** sur les huit appels à ce seuil. A2, au rang 347, le précède de **884 cycles**, tandis que l’A0 du groupe suivant, au rang 349, arrive **502 cycles après**. Le contrôle complémentaire situe **B3** de ce groupe **195 cycles avant** le même marqueur. Ces écarts portent sur les arrivées des événements dans la MemTile. Le témoin A au seuil 721 confirme que le compteur de durée continue au-delà des 720 BD. La sortie INT16 est exacte sur les 40 dispatchs de mesure des réceptions. Relais A (journal local `../.work/aie2p-counter-wi-b-arrival/krackan-a3.jsonl`) · Relais B3 (journal local `../.work/aie2p-counter-wi-b-arrival/krackan-a3-b3.jsonl`)

### Cumul des acquisitions intermédiaires

L’étalon émet des événements utilisateur pour ouvrir et fermer une ou deux fenêtres dans la même transaction. Une série d’écritures de l’événement neutre donne une durée mesurable pendant chaque fenêtre. Les compteurs de durée partagent les mêmes déclencheurs. L’un reste cumulatif et l’autre est remis à zéro entre les deux fenêtres. Sur 12 appels, une ouverture donne **6 716 à 6 717 cycles** sans intervalle antérieur. Avec deux fenêtres de 64 écritures, l’écart entre le cumul et le dernier intervalle restitue **6 716 à 6 717 cycles**. Avec 128 écritures dans la première fenêtre et 64 dans la seconde, l’écart passe à **13 353 à 13 354 cycles**. Les deux lectures sont stables et les sorties INT16 exactes. AMD documente les déclencheurs d’ouverture et de fermeture. Ce contrôle vérifie la conservation du cumul entre ouvertures sur NPU6. Protocole et résultats (journal local `../.work/aie2p-counter-wi-accumulation/`) · [Compteurs AMD](https://docs.amd.com/r/en-US/am020-versal-aie-ml/Profiling-Performance-Counters)

Le cumul est ensuite appliqué aux **120 acquisitions groupées A1–A3** des quatre groupes intermédiaires de chacun des 30 fragments de (7,2). Une campagne distincte applique la même mesure aux **120 acquisitions B1** de ces groupes. Deux compteurs vérifient les 120 marqueurs avant et les 120 après. Un troisième conserve la durée cumulée et le quatrième est réinitialisé à chaque marqueur avant. Le Validateur indépendant confirme que chacun des deux ABBA de 24 dispatchs donne **240 / 480 / 480 / 240 cycles** cumulés, sans variation. Le compteur réinitialisé donne **1 / 3 / 3 / 1** au dernier intervalle. Sa convention de remise à zéro sur le marqueur avant diffère du comptage cumulatif.

Le delta de **240 cycles**, soit deux par acquisition, concorde avec le coût d’instruction et d’ordonnancement observé sur le marqueur unique. La sonde ne détecte pas de blocage supplémentaire aux acquisitions intermédiaires instrumentées d’A1–A3 ou B1. Les 31 autres cœurs, les opérations Wi et les sorties INT16 sont conservés. L’ajout de 120 paires de marqueurs modifie la cadence du cœur observé et le cumul ne décrit pas la distribution des attentes. Les groupes initial et final et les autres tuiles restent hors de ce contrôle. Les mesures ne justifient pas de rouvrir l’augmentation des crédits pour ces deux points. Harnais et résultats A (journal local `../.work/aie2p-counter-wi-a3-aggregate/`) · Harnais et résultats B1 (journal local `../.work/aie2p-counter-wi-b1-aggregate/`)

### Premiers crédits des groupes K256 intermédiaires

Deux ABBA distincts encadrent l’acquisition d’A0 puis celle de B0 au début du corps des quatre groupes intermédiaires. Le verrou A (`acq #0x33`) précède le chargement du pointeur A. Le verrou B (`acq #0x35`) précède le chargement du pointeur B et le premier appel matriciel du groupe. Les témoins placent les deux marqueurs avant le même verrou. Le cumul matériel vérifie **120 paires** de marqueurs par projection sur le cœur (7,2).

Le Validateur confirme **240 / 480 / 480 / 240 cycles** sur les deux ABBA, sans variation, avec **48 dispatchs** au total et parité intégrale INT16. Les 76 opérations Wi, la transaction de mesure et les 31 autres ELF sont conservés. Les deux cycles d’écart par acquisition concordent avec les contrôles d’instruction et d’ordonnancement. Aucune attente supplémentaire n’est mesurable sur ces acquisitions intermédiaires. Cette mesure exclut les acquisitions au début et à la fin de chaque fragment. Harnais et résultats A0/B0 (journal local `../.work/aie2p-counter-wi-first-aggregate/`)

### Crédit de sortie C et débuts de fragment

Chaque ABBA encadre 30 acquisitions du cœur (7,2). Les deux sondes d’entrée passent respectivement par le premier crédit A et B avant le premier calcul du fragment. La sonde C encadre l’acquisition du crédit de sortie local avant le groupe final. Ce crédit est restitué par le MM2S du cœur lors du transfert vers la MemTile. Le témoin exécute les mêmes verrous après deux événements adjacents.

| Site | Médianes des blocs A/B/B/A, cycles | Écarts appariés B−A, cycles |
|---|---:|---:|
| Entrée A du fragment | 68,5 / 126,5 / 127,5 / 69 | +58 / +58,5 |
| Entrée B du fragment | 65,5 / 125,5 / 127,5 / 66,5 | +60 / +61 |
| Crédit de sortie C | 60 / 120 / 120 / 60 | +60 / +60 |

Les **72 dispatchs** vérifiés indépendamment conservent les codes INT16 et les transactions sont identiques dans les six images. Les écarts appariés sont proches du coût observé de passage de 2 cycles par acquisition. On ne résout pas de blocage supplémentaire à ces trois frontières sur le cœur instrumenté. Le crédit C local laisse notamment la place au calcul avant le groupe final. Cette mesure complète la fin d’émission C120 de la colonne, qui observe un autre point de la chaîne. Harnais et résultats aux frontières (journal local `../.work/aie2p-counter-wi-fragment-locks/`)

### Budget du cœur dans le même dispatch

La sonde du cœur (7,2) est réutilisée avec le même XCLBIN et les mêmes 76 opérations Wi. La transaction lance la durée avec un événement utilisateur juste avant Wi. Le compteur s’arrête quand le compteur des marqueurs de sortie atteint le seuil. Deux compteurs supplémentaires relèvent, selon le bras, les instructions vectorielles et le signal de verrou ou les signaux de verrou et de mémoire. Les seuils 1, 15 et 30 donnent les durées médianes de **73 752,5**, **330 252** et **604 830,5 cycles** dans le bras verrou/mémoire. Au seuil 31, le compteur continue jusqu’au relevé. Les bras sont successifs et la comparaison de leurs médianes n’isole pas le coût de relevé.

Dans les huit appels qui mesurent conjointement la durée jusqu’au dernier marqueur et les instructions vectorielles, les **368 640 vmac** Wi sont confirmées. La fenêtre mesure **604 181,5 cycles** en médiane (603 275–604 774). La fraction d’émission matricielle, calculée appel par appel à partir du désassemblage qui dénombre un vmac par paquet matriciel, est **61,01 %** en médiane (60,96–61,11 %). Elle s’applique à la fenêtre du cœur instrumenté, y compris l’amorçage, avec un panneau final de padding. Le dénominateur exclut le reste du drain et la synchronisation hôte. Cette fraction locale ne donne ni l’occupation de la grille ni les TOPS utiles de bout en bout.

Le bras vectoriel relève aussi **69 406,5 événements de verrou** en médiane. Le bras verrou/mémoire au seuil 30 rapporte **69 988,5 événements de verrou** et **36 527 événements mémoire**. Les compteurs de ces événements restent armés jusqu’au relevé, quel que soit le seuil de durée. Ces valeurs brutes ne partitionnent pas les cycles et ne désignent pas les acquisitions qui bloquent. Les **40 dispatchs retenus** préservent les 3 932 160 codes INT16 après normalisation des 11 mots de padding qui transportent la sonde, avec contrôle d’empreinte à chaque appel, chauffe comprise. Harnais et résultats couplés (journal local `../.work/aie2p-counter-wi-core-budget/`)

### Comparaison spatiale des fins de calcul et des drains C

Quatre cœurs envoient le même marqueur après le dernier épilogue et avant la publication de C au fragment 29. Les quatre compteurs démarrent sur le même `USER_EVENT0` dans la MemTile (7,1). Les marqueurs des cœurs (7,2), (7,3) et (7,5) descendent sur BC9, BC10 et BC11. Celui du cœur (6,2) traverse vers (7,2) et redescend via BC12. Les quatre cœurs exécutent les mêmes boucles matricielles. Les 28 autres ELF et les 76 opérations Wi sont identiques à l’archive. La parité INT16 est intégrale sur les 24 dispatchs. Les deux contrôles à trois et zéro marqueur confirment que les compteurs sans marqueur continuent entre les deux relevés. Harnais et résultats spatiaux (journal local `../.work/aie2p-counter-wi-spatial/`) · [AMD, diffusion d’événements](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AIE-ML-v2-Events)

Sur huit dispatchs à quatre marqueurs, la dispersion au sein d’un appel est de **20,5 cycles en médiane**, de **18 à 243 cycles**. Par rapport à (7,2), les marqueurs de (7,3) et de (7,5) arrivent respectivement **6 à 7** et **18 à 19 cycles** plus tard. Le marqueur de (6,2) varie entre **−224 et +237 cycles**. Les chemins de propagation différents empêchent de départager les fins d’épilogue à quelques cycles près. Aucun des quatre cœurs ne ressort comme retardataire significatif. Le maximum de 243 cycles représente environ **0,04 %** de la fenêtre complète de cet échantillon.

Le second contrôle réemploie le XCLBIN de la sonde de la MemTile, avec les **32 ELF de Wi d’origine**. Une seule MemTile distante émet chacune de ses fins MM2S C via BC13. Sa 120ᵉ émission et celle de C dans la colonne 7 déclenchent les deux arrêts sur la MemTile (7,1), avec le même départ. Les paires couvrent les sept colonnes distantes. Le contrôle initial de changement de colonne a relevé 240 événements, car deux sélecteurs de source restaient actifs dans le PDI résident. La transaction neutralise désormais tous les sélecteurs BC13 avant d’en activer un. Sur les **56 dispatchs qualifiés**, les deux compteurs retrouvent exactement **120 fins de descripteur** à chacun des relevés. Les six témoins au seuil distant 121 restent actifs. La sortie INT16 complète est exacte dans tous ces appels. Harnais du drain spatial (journal local `../.work/aie2p-counter-wi-column-drain/run.py`) · Journaux C120 (journal local `../.work/aie2p-counter-wi-column-drain/krackan-cols-qualified.jsonl`) · Témoins (journal local `../.work/aie2p-counter-wi-column-drain/krackan-negative.jsonl`)

| Colonne | Médiane C120 − colonne 7 | Min–max, cycles |
|---|---:|---:|
| 0 | +38 | −19 à +343 |
| 1 | +3,5 | −44 à +34 |
| 2 | −92,5 | −369 à +379 |
| 3 | −38,5 | −99 à +44 |
| 4 | −88,5 | −316 à +142 |
| 5 | −9 | −117 à +392 |
| 6 | −31 | −62 à −31 |

Les contrôles C4 et C60 sur les colonnes 0, 3 et 6, appariées à 7, donnent des médianes de **−33 à +53 cycles** et un plus grand écart absolu de **678 cycles** sur 36 dispatchs supplémentaires, avec parité INT16. Ces jalons de sortie MemTile précèdent la fin DDR. Ils n’établissent pas l’ordre exact entre les colonnes à la résolution de quelques dizaines de cycles. L’impulsion d’étalonnage aller-retour n’a pas donné de retour sur BC13 et aucune correction de propagation n’est appliquée. C4 (journal local `../.work/aie2p-counter-wi-column-drain/krackan-c4.jsonl`) · C60 (journal local `../.work/aie2p-counter-wi-column-drain/krackan-c60.jsonl`) · Contrôle aller-retour (journal local `../.work/aie2p-counter-wi-column-drain/krackan-calibration.log`)

### Fin DDR du Shim et fin de la transaction Wi

Le marqueur `FINISHED_BD` du S2MM0 du Shim 7 est relayé par BC13 vers la MemTile (7,1). Le descripteur écrit **491 520 codes INT16** de C. Le retour TileControl passe par S2MM1. Entre C120 dans la MemTile et l’arrivée de la notification du descripteur Shim, huit appels donnent **1 064,5 cycles** en médiane (954–1 929). Le seuil 1 immobilise le compteur. Le seuil 2 le laisse actif avec exactement un événement observé sur quatre témoins. Journaux Shim 7 (journal local `../.work/aie2p-counter-wi-column-drain/krackan-shim7.jsonl`) · Témoin (journal local `../.work/aie2p-counter-wi-column-drain/krackan-shim7-negative.jsonl`)

Une écriture de `USER_EVENT1` est insérée dans la transaction immédiatement après ses **76 opérations Wi**, après les huit attentes des jetons de fin de transfert, et avant la requête TileControl. Deux bras distincts datent ce marqueur dans le même dispatch que C120 ou la fin du descripteur du Shim 7. Le premier intervalle vaut **9 499 cycles** en médiane (9 384–10 650), le second **8 543 cycles** (8 435–9 030). Les témoins au seuil 2 continuent entre relevés. Les 32 dispatchs conservent la sortie INT16 exacte. Ces intervalles incluent l’exécution des opérations restantes dans le firmware et l’acheminement de l’écriture de l’événement. Ils n’isolent pas le coût de consommation des jetons et s’arrêtent avant le retour de la sonde, la synchronisation hôte et l’invalidation. Les médianes de bras distincts ne sont pas soustraites. Harnais (journal local `../.work/aie2p-counter-wi-terminal/run.py`) · Depuis la MemTile (journal local `../.work/aie2p-counter-wi-terminal/krackan.jsonl`) · Depuis le Shim (journal local `../.work/aie2p-counter-wi-terminal/krackan-from-shim.jsonl`)

### Amorçage des opérandes et temps HRX apparié

L’origine `USER_EVENT0` précède la première des 76 opérations Wi. L’archive configure et lance les quatre DMA A, puis les huit DMA B, puis les huit DMA C et leurs huit attentes TCT. Cet ordre décrit l’envoi des commandes. Les quatre compteurs d’observation utilisent la même horloge dans la MemTile (7,1). Le dernier s’arrête sur `USER_EVENT1` juste après les huit attentes, avant la requête TileControl.

| Jalon sur la colonne 7 | Cycles depuis l’origine, médiane |
|---|---:|
| Début de tâche MM2S0 B au Shim | 3 112 |
| Premier panneau B de 98 304 octets reçu dans la MemTile | 30 914,5 |
| Première bande B de 4 096 octets reçue en L1 sur (7,2) | 31 456,5 |
| Marqueur après les huit attentes TCT | 621 380,5 |

Sur les 20 dispatchs de chronologie, les différences calculées appel par appel donnent **27 802,5 cycles** entre le début de tâche Shim et la réception du panneau, puis **541 cycles** entre le panneau B complet et la première bande locale. Le premier jalon date l’activation de la tâche Shim. Les intervalles incluent la propagation des événements. Les deux autres bras comptent **1 début de tâche, 15 panneaux reçus, 720 bandes locales et 1 fin** ou bloquent la source du premier jalon. Les **60 dispatchs** conservent les codes INT16. Sur les mêmes 20 appels de chronologie, les médianes de temps hôte sont **533,081 µs** entre entrée dans `dispatch` et retour de `synchronize`, **10,579 µs** dans l’appel de soumission et **78,7515 µs** dans l’appel d’invalidation de C. `synchronize` inclut l’exécution du dispositif. Les médianes des appels d’API ne constituent pas une décomposition additive. Jalons et chronométrage appariés (journal local `../.work/aie2p-counter-wi-host-boundary/krackan-startup-timed.jsonl`)

Le relais des réceptions S2MM0 d’A et S2MM1 de B permet de comparer leurs premiers descripteurs sur (7,2) dans le même dispatch. B précède A de **22 731 cycles** en médiane (22 308–25 410). Un second contrôle remplace le jalon de panneau B par la réception de la **fenêtre A complète de 196 608 octets** à la MemTile (0,1), relayée vers le même observateur. Dans ce contrôle, A0 arrive après B0 de **24 082,5 cycles** en médiane (22 904–25 346), et seulement **541 cycles** après l’événement de fin de la fenêtre A (540–542). Les deux campagnes conservent la parité sur **48 dispatchs** et retrouvent les 720 réceptions locales des deux opérandes. Le dernier des deux opérandes requis sur ce cœur est donc A. L’écart d’environ 23 à 24 milliers de cycles place le potentiel lié à cette jonction dans les quelques pour cent de la fenêtre de commande. Il ne chiffre pas un gain récupérable et ne s’extrapole pas aux autres lignes. Paire A/B (journal local `../.work/aie2p-counter-wi-input-pair/krackan.jsonl`) · Fenêtre A source et L1 (journal local `../.work/aie2p-counter-wi-input-pair/krackan-a-source.jsonl`)

### Réception simultanée des quatre fenêtres source A

Sur Krackan, les MemTiles (0,1), (2,1), (4,1) et (6,1) reçoivent chacune une fenêtre A de **196 608 octets** sur S2MM0. Les quatre événements de fin sont relayés vers les quatre compteurs de (7,1) par BC10 à BC13. Le même événement utilisateur lance les compteurs avant les 76 opérations Wi. Les 32 ELF, le XCLBIN de la sonde, les opérations Wi et les BO Olala de couche 0 sont communs aux bras.

| Colonne source | Fin de fenêtre depuis l’origine, médiane en cycles | Retard médian apparié sur la colonne 0 |
|---|---:|---:|
| 0 | 51 981,5 | 0 |
| 2 | 52 470 | 571 |
| 4 | 53 083 | 896 |
| 6 | 53 374 | 1 168 |

Les **12 appels de chronologie** retrouvent l’ordre 0, 2, 4, 6 et un écart premier–dernier de **672 à 1 499 cycles**. Les deux relevés concordent. Les 12 appels de comptage retrouvent un événement par source. Dans les 24 appels de désactivation, une seule source est désarmée à la fois. Seul son compteur d’événements reste à zéro, et seul son compteur temporel continue entre les deux relevés. Un premier ordonnancement entrelaçait comptage et chronologie négative. Un compteur temporel encore actif a pollué le comptage suivant. La série retenue place les comptages avant les chronologies. Les **48 dispatchs retenus** reproduisent tous les **3 932 160 codes INT16**. Le chemin de relais varie selon la colonne. L’écart d’environ 1 200 cycles est celui observé dans la MemTile commune. Harnais (journal local `../.work/aie2p-counter-wi-a-windows/run.py`) · Journaux (journal local `../.work/aie2p-counter-wi-a-windows/krackan.jsonl`)

### Budget d’une amorce K256 à trafic A constant

Découper chaque fenêtre existante en **16 Kio** (les quatre bandes du premier K256) et **176 Kio**. Les deux BD d’entrée remplissent le même tampon de 192 Kio, sur le même canal. Les deux BD de sortie diffusent les mêmes plages pour chacun des 15 rejeux sur la route existante. Le schéma garde **786 432 octets de lecture DDR A** et **11 796 480 octets de lecture A en MemTile**. Il ajoute deux BD résidents par MemTile source (24 → 26, slots candidats 14 et 15), un verrou et **64 exécutions de BD MemTile** par projection. Il demande aussi un BD Shim supplémentaire sur chacune des quatre sources.

Le premier BD d’entrée prend les 15 crédits producteurs et rend 15 crédits de préfixe. Le second rend 15 crédits de suffixe. Chaque suffixe diffusé rend un crédit producteur. Le témoin segmenté échange les acquisitions de préfixe et de suffixe à la sortie, donc attend la fenêtre complète avant d’amorcer le premier rejeu. Le candidat conserve les mêmes BD, volumes et acquisitions et peut diffuser le préfixe pendant la réception du suffixe. Le modèle parcourt tous les entrelacements de deux fenêtres successives et vérifie que les crédits reviennent à leur valeur initiale. Il suppose des transferts qui terminent dès que leurs dépendances sont prêtes. Le chaînage Shim et les frontières TLAST côté MemTile et cœur restent à vérifier sur matériel. Audit des BD, crédits et octets (journal local `../.work/aie2p-counter-wi-a-windows/budget.json`)

Sur le cœur (7,2), le scénario favorable rapproche A0 de B0, soit environ **24 083 cycles observés** au jalon instrumenté. Cela représente environ 4 % de la fenêtre Wi observée et laisse ouvertes la cadence du suffixe et l’incidence sur la fin du dispatch. Le retard spatial entre les quatre fenêtres est environ vingt fois plus petit que cet écart local A0–B0. La mesure HRX à établir compare le candidat au témoin segmenté, puis le meilleur bras au PDI historique pour inclure le coût de la segmentation. En préremplissage Olala M512, un gain de **Δ µs** par Wi économiserait au plus **29 × Δ µs** sur les 29 couches si le gain était entièrement exposé. Les profils stables et le PDI de référence à 25,433 TOPS restent en service.

**English summary.** In 12 simultaneous measurements, the four 192 KiB A ingress windows completed in column order 0, 2, 4, 6 with a median first-to-last spread of 1,168 cycles. The 48 dispatches, including source-by-source negative controls, preserved the full INT16 output. A static paired design splits a window into a 16 KiB K256 prefix and a 176 KiB suffix, with unchanged A traffic and multicast. The startup benefit requires a hardware test against an equally segmented delayed-prefix control.

### Amorçage K256 chaîné sur Krackan

Les deux versions segmentent les quatre sources et gardent les 32 ELF, les canaux, le multicast et les volumes A, B et C. Les deux images de chaque taille utilisent la même transaction Shim à **84 opérations**. Les huit opérations ajoutées configurent et lient les quatre BD de suffixe. Sur les quatre Shims source, IRON décale d’un slot les BD B et C. Dans les deux images de même taille, l’inversion des acquisitions des crédits de préfixe et de suffixe change seulement **huit mots CDO**. La parité du rejeu complet qualifie les frontières TLAST sur ce chemin matériel. Générateur (journal local `../.work/int8-wi-a-prefix/derive.py`) · Audit 16 Kio (journal local `../.work/int8-wi-a-prefix/check.json`) · Audit 64 Kio (journal local `../.work/int8-wi-a-prefix/check-4k256.json`)

Chaque comparaison réutilise les mêmes BO de couche 0 et comporte quatre blocs de 40 appels, après trois chauffes par bloc. Les sorties de fin de bloc donnent les mêmes **3 932 160 codes INT16** et les mêmes mots BF16 reconstruits dans les huit comparaisons. Les écarts appariés comparent chaque bloc d’un bras au bloc voisin de l’autre. Les médianes globales regroupent les 80 appels par bras.

| Wi M512 INT8 → INT16 | Médiane HRX témoin → candidat | Écarts appariés candidat − témoin |
|---|---:|---:|
| 16 Kio, préfixe retardé → précoce | 448,700 → 445,800 µs | −2,170 / −2,845 µs |
| Historique → 16 Kio précoce, premier ABBA | 465,080 → 454,310 µs | −12,730 / −6,579 µs |
| Historique → 16 Kio précoce, répétition | 442,895 → 439,986 µs | −20,664 / +0,510 µs |
| 64 Kio, préfixe retardé → précoce, ABBA | 474,674 → 445,235 µs | −28,964 / −29,044 µs |
| 64 Kio, préfixe retardé → précoce, BAAB | 457,139 → 446,295 µs | −10,259 / −11,905 µs |
| Précoce 16 → 64 Kio, ABBA | 443,485 → 449,245 µs | −1,401 / +2,495 µs |
| Précoce 16 → 64 Kio, BAAB | 439,760 → 435,836 µs | −0,880 / −5,815 µs |
| Historique → 64 Kio précoce | 447,800 → 459,274 µs | +12,700 / +9,835 µs |

Les contrôles instrumentés totalisent **96 dispatchs INT16 exacts**. Les comptages retrouvent 720 bandes A, 720 bandes B et 15 panneaux B. Avec 16 Kio, A0 passe d’un retard de **21 681–22 030 cycles** à une avance de **27 569–27 748 cycles** sur B0 en L1. La fin de transaction avance de **1 793 à 2 707 cycles** dans les blocs voisins. Avec 64 Kio, A0 passe d’un retard de **21 734–22 244 cycles** à une avance de **13 429–13 577 cycles** sur B0. La fin de transaction avance de **11 319 à 12 579 cycles**. L’amélioration à segmentation égale augmente donc avec le nombre de groupes prêts au démarrage. Sur HRX, le coût net dépend aussi de la segmentation et le duel des deux préfixes ne départage pas leur débit. Mesures 16 Kio (journal local `../.work/int8-wi-a-prefix/arrival.jsonl`) · Mesures 64 Kio (journal local `../.work/int8-wi-a-prefix/arrival-4k256.jsonl`) · Résultats HRX (journal local `../.work/int8-wi-a-prefix/`)

Garder le chaînage et l’amorce de 16 Kio comme prototype. Les médianes appariées à l’historique correspondent à **0,08–0,31 ms** sur 29 Wi si le gain est entièrement exposé. Ces valeurs extrapolent Wi isolé. Le débit, l’énergie et la qualité sur Olala complet restent à mesurer pour ce prototype. Le premier rejeu est le seul à pouvoir recouvrir une partie de l’arrivée DDR d’A. L’inventaire élimine le déroulage d’un premier rejeu segmenté suivi de 14 copies distinctes du BD plein. Ce déroulage utiliserait **30 descripteurs du banc bas** par MemTile pour 24 accessibles. Le chaînage de deux tâches finies sur le même canal tient avec un seul BD de plus. Le contrôle historique ci-dessous mesure son coût complet. Inventaire (journal local `../.work/int8-wi-a-prefix/replay-budget.json`)

**English summary.** A chained 16 KiB K256 prefix advanced local A0 ahead of B0 and reduced median HRX by 2.900 µs against the identically segmented control. Against the historical image, the two campaign medians improved by 2.910–10.770 µs, with one neighboring block pair reversing sign. A 64 KiB prefix provided more device-side overlap, yet the matched comparison against the historical image ran 11.474 µs slower. All end-of-block INT16 and reconstructed BF16 outputs matched.

### Une amorce segmentée et quatorze rejeux entiers

Le MM2S0 de chacune des quatre MemTiles source reçoit deux tâches finies à chaque dispatch. La première exécute une fois le couple préfixe/suffixe. La seconde rejoue 14 fois le BD plein. La variante ajoute le BD 16, porte le budget à **27 BD par MemTile source** et introduit **huit écritures** dans la transaction. La publication du préfixe passe de 15 à un crédit. Chaque suffixe ou rejeu entier rend un crédit producteur. Le témoin à deux tâches exécute aussi 1 + 14 rejeux, tous segmentés. Le candidat supprime **56 exécutions de BD MemTile** sur les quatre sorties, avec les mêmes volumes et le même multicast. Le reconditionnement du PDI garde les ELF et les opérations Shim A/B/C. Le banc utilise les captures Olala couche 0. Générateur et audit (journal local `../.work/int8-wi-a-finite/build.py`)

Les huit ABBA comportent **1 280 appels chronométrés**. Les sorties de fin de bloc INT16 et BF16 reconstruites concordent bit à bit. Pour vérifier le réarmement, chaque variante précoce a aussi exécuté 12 appels avec deux activations alternées, sur les mêmes BO et le même PDI dans chaque bloc. Les **24 sorties** retrouvent chacune les **3 932 160 codes** de l’oracle entier. Contrôle alterné (journal local `../.work/int8-wi-a-finite/alternate.jsonl`)

| Comparaison Wi M512 | HRX témoin → candidat | Écarts appariés candidat − témoin |
|---|---:|---:|
| 16 Kio précoce, segmenté à chaque rejeu → une fois, deux tâches | 466,039 → 452,194 µs | −8,519 / −15,239 µs |
| 16 Kio segmenté une fois, retardé → précoce | 453,330 → 455,635 µs | +2,585 / +0,781 µs |
| Historique → 16 Kio précoce segmenté une fois | 442,205 → 454,464 µs | +11,505 / +12,295 µs |
| 64 Kio précoce, segmenté à chaque rejeu → une fois, deux tâches | 443,650 → 448,735 µs | +5,075 / +4,220 µs |
| Même comparaison 64 Kio, ordre inversé | 442,231 → 434,116 µs | −12,660 / −3,755 µs |
| 64 Kio segmenté une fois, retardé → précoce | 453,595 → 458,725 µs | +4,760 / −5,700 µs |
| Historique → 64 Kio précoce segmenté une fois | 438,941 → 448,440 µs | +8,740 / +10,395 µs |
| 64 Kio précoce, segmentation résidente des 15 rejeux → une fois | 453,145 → 439,676 µs | −12,674 / −12,810 µs |

À 16 Kio, le gain face au témoin à deux tâches ne se retrouve pas face à l’historique. À 64 Kio, le signe s’inverse selon l’ordre des bras. Les deux tailles ajoutent environ **10 à 12 µs HRX** face à l’historique. Archiver cette voie. Le chaînage fini reste une preuve de réarmement. Sur la référence Wi à 454,174 µs, gagner les **69,174 µs** jusqu’à 385 µs représenterait au plus **2,006 ms** sur les 29 Wi d’un préremplissage M512 si tout le gain était exposé. L’impact sur Olala complet dépend aussi du contrat de sortie et des consommateurs. Journaux des comparaisons (journal local `../.work/int8-wi-a-finite/`)

**English summary.** One segmented transfer followed by 14 full replays worked on the same MemTile DMA channel. Two rotating activations verified the re-arm on every dispatch. The matched historical PDI was faster by 12.259 µs at 16 KiB and 9.500 µs at 64 KiB. Keep finite task chaining as a functional experiment and retain the historical Wi performance reference.

### Contrôle de conversion temps hôte et cycles

Un premier étalon utilisait l’événement 161 hors de la liste des événements utilisateur MemTile du SDK. Il rapportait un cycle pour tous les délais et a été écarté. L’étalon corrigé réutilise USER0 et USER1 dans deux fenêtres consécutives, puis compare un compteur cumulatif et un compteur remis à zéro au début de la deuxième fenêtre. Il ajoute 0, 192 ou 768 écritures firmware de l’événement neutre après Wi, dans un ordre symétrique de six blocs. Les **180 sorties INT16** sont exactes et les 76 opérations Wi sont conservées. À 768 écritures, l’intervalle ajouté est de **81 510 cycles** par rapport au témoin à zéro écriture, pour **60,16 et 66,31 µs HRX** supplémentaires dans les deux paires. Les pentes apparentes calculées avec la fenêtre totale sont **1,35 et 1,23 cycle/ns**. Le contrôle court à 192 écritures donne des pentes plus dispersées.

Le contrôle modifie aussi la taille de la transaction et sollicite le firmware dans une phase différente du calcul. Les pentes ne suffisent pas à convertir en temps la fenêtre Wi ni à attribuer un résidu au pilote ou au CPU. Dans les bras à zéro écriture, les médianes HRX sont **476,284 et 480,354 µs**, avec environ **622 000 cycles** dans la fenêtre Wi observée. Le rapport cycles de la fenêtre sur temps HRX du même appel n’est qu’une borne inférieure du taux effectif pendant la fenêtre. Aucune valeur n’est reportée sur le PDI historique. Étalon et temps hôte (journal local `../.work/aie2p-counter-wi-host-boundary/krackan.jsonl`)

L’occupation globale des 32 tuiles et l’activité de cascade restent sans mesure. Le PDI historique à **25,433 TOPS INT8 utiles** reste la référence.

**English summary.** TileControl readback through ordinary Shim S2MM works on Krackan NPU6 with firmware 1.1.2.64 and FastFlow SDK 0.1.0. DMA milestones and core instruction markers can be timed on the same memory tile. At the sampled steady-state boundary, A3 completed 326 observed cycles before the grouped acquire marker. In separate matched experiments, the 120 intermediate A1–A3 acquires and the 120 B1 acquires each measured 480 cycles in total between markers versus 240 for adjacent-marker controls. All INT16 outputs were exact. The two-cycle difference per acquire matches the single-acquire controls. Additional matched tests found comparable marker costs at the first intermediate A/B acquires, at fragment entry, and at the output credit. The instrumented core issued 368,640 vector MAC instructions over a median 604,181.5-cycle window (61.01% local matrix instruction issue). Four paired core markers differed by a median 20.5 cycles. Final C emission was paired across each column against column 7, with differences from −369 to +392 cycles. Separate paired controls measured 1,064.5 cycles from final column-7 MemTile emission to the Shim descriptor completion event, and 8,543 cycles from that event to a marker after the transaction waits. At startup, the first A band arrived about 23–24 thousand observable cycles after B on core (7,2), and about 541 cycles after the full 192 KiB A window was received in its source memory tile. The host-delay comparison did not support a reliable conversion of Wi cycles to wall time. Array-wide utilization and recoverable end-to-end time remain open.
