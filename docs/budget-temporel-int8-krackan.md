# Budget temporel INT8 de Wi et de l’expert partagé sur Krackan

L’analyse réutilise les transactions, objets Peano, ABBA et captures Olala existants. HRX mesure la soumission et l’attente côté hôte. Les paquets VLIW et les descripteurs donnent des comptes statiques et des planchers conditionnels. Le DMA, le calcul et les attentes peuvent se recouvrir, donc leurs planchers ne s’additionnent pas.

## Wi M512, passage de 20,81 à 30–35 TOPS utiles

La forme M512 × K1536 × N7680 effectue 12 079 595 520 opérations dont 11 551 113 216 utiles sur 7 344 sorties. La médiane INT16 est de **555,201 µs HRX**. Pour 30 ou 35 TOPS utiles, il faut terminer en **385,037 ou 330,032 µs**, soit retirer **170,164 ou 225,169 µs**. [ABBA de référence](mamba-int8-precision-sortie.md)

| Poste | Budget quantifié | Portée |
|---|---:|---|
| MAC, arithmétique seule | 205 µs à 1,8 GHz et 512 MAC/cycle sur 32 cœurs | Plafond analytique, opérations physiques |
| MAC, repère résident | 315 µs à 38,32 TOPS | Pente mesurée avec des panneaux répétés en L1, transposée au compte d’opérations physiques |
| Initialisation et mises à jour K128 du code chargé | Environ 355–357 µs à 1,8 GHz | Émission statique des paquets, mouvements L1 et pile compris |
| Réception A et B côté cœurs | 97,321 Mo par opérande, 3,041 Mo par cœur et par entrée | 422,4 µs par entrée à 4 octets/cycle et 1,8 GHz, ou 211,2 µs à 8 octets/cycle |
| A, B et C au Shim | 0,811 + 12,165 + 7,864 Mo | 54,13 / 63,15 Go/s utiles cumulés requis pour 30 / 35 TOPS |
| Épilogue et conservation des échelles INT16 | Environ 8 µs d’émission à 1,8 GHz | Lecture des sommes et décalage SRS compris, attente de crédit C hors estimation |
| Épilogue BF16 → INT16 | **−158,738 µs HRX** | Effet net apparié, mêmes MAC et transaction, mêmes 7,864 Mo de C |
| Publication A et invalidation C | 10,250 et 67,563 µs | Mesurées côté hôte sur le même ABBA INT16 |

Chaque cœur produit 30 tuiles C64×64 et les met à jour sur douze panneaux K128. Dans `mamba_int8_update.o`, 64 instructions `vmac` occupent 99 paquets du corps répété seize fois par appel. L’initialisation a 94 paquets dans la boucle correspondante. Le dépliage des boucles spatiales et des appels K donne environ **642 000 paquets par cœur** pour initialiser et mettre à jour. L’épilogue et la copie des échelles portent l’estimation à **environ 657 000**, soit **365 µs à 1,8 GHz** sans blocage. Cette fréquence est le HCLK rapporté par le pilote. Avec les mêmes objets, 35 TOPS dépasse déjà ce budget d’émission et 30 TOPS ne laisse qu’environ **20 µs** aux attentes exposées. Le comptage ne dépend d’aucun compteur de cycles. [Repère matériel](budget-aie2p-olala.md#mesure-sur-32-tuiles-et-panneaux-en-flux)

Les 23 écritures vectorielles de pile répétées par groupe M et les 23 relectures répétées par microtuile N représentent, avec l’initialisation, **environ 331 Mo d’accès L1 logiques** par projection. Le cadre de pile de la mise à jour vaut 1 472 octets. L’accumulateur INT32 apporte en plus 12 écritures, 11 lectures de mise à jour et une lecture SRS, soit **377,487 Mo**. Ces octets sont internes à L1. La pression de planification et de registres s’ajoute à l’écart d’alimentation externe.

A est chargé au Shim une fois puis repasse 15 fois par les MemTiles, avec diffusion à huit colonnes. B est chargé une fois puis dessert deux blocs M et quatre rangées. Cette topologie donne les mêmes 97,321 Mo à recevoir pour A et B. Pour chacune des deux entrées par cœur, les cibles exigent **7,90 / 9,22 Go/s**, contre 5,70 Go/s logiques rapportés à la durée HRX actuelle. À 4 octets/cycle, le plancher de 422,4 µs implique de retirer au minimum **8,9 % / 21,9 % des réceptions de chacun des opérandes**. La largeur effective du chemin sur Krackan reste à établir, d’où le scénario alternatif à 8 octets/cycle. À volume constant, la sortie C seule exige **20,42 / 23,83 Go/s** sur ses huit drains. Les 20,840 Mo exposés au Shim demanderaient 416,8 µs dans un scénario à 50 Go/s utiles cumulés. Le débit publié de 50 Go/s provient d’un autre système Krackan. [Modèle CompTile et MemTile](https://arxiv.org/html/2609.21264v1#S5.SS2) · [GEMM et accès DDR](https://arxiv.org/html/2512.13282v1#S4.SS4)

L’IR adressé confirme quatre remplissages A, huit B, huit drains C et huit jetons de fin C. Il ne date pas la fin de chaque DMA ni les acquisitions FIFO. La différence d’environ 190 µs entre 555 µs HRX et 365 µs d’émission estimée reste une enveloppe qui inclut pipeline, transferts exposés, verrous, fréquence effective et hôte. Les diagnostics K128 à sortie mince et la vidange seule emploient d’autres drains ou d’autres noyaux. Le contrôle historique à deux domaines A augmente le trafic DDR tout en gardant les réceptions aux cœurs. [Contrôles existants K128](history/status-2026-12-08.md#projection-mamba-int8-à-sortie-bf16) · [Vidange seule](bfp16-fastflowlm.md#sortie-segmentée-à-n64)

Le banc de référence part de A INT8 empaqueté. Il donne **633,228 µs** jusqu’à C lisible et **476,305 µs** pour sa remise à l’échelle et son déblocage CPU séparés. Le candidat INT16 M8 garde le même exécutable et déplace la remise à l’échelle dans les consommateurs, avec la correction FP32 des 80 sorties. Le budget apparié est **4 015,221 → 3 726,530 µs** jusqu’aux opérandes prêts. Dans le candidat, la correction FP32 vaut **261,397 µs** et la consommation CPU avec rassemblement **2 826,309 µs** en moyenne des médianes de bloc. La production de A, la conversion hors ligne de B et la récurrence restent hors chrono. [Banc des consommateurs](olala-int8-consommation-locale.md#wi-lecture-des-opérandes-au-point-de-consommation)

**Contrôle à départager.** Une variante de planification M64/N64/K128 identique doit d’abord réduire les paquets et les passages par la pile au désassemblage. Un objectif de criblage de **550 000 paquets par cœur** donne 306 µs d’émission à 1,8 GHz et laisse 24 µs à la cible 35. L’ABBA la comparerait à transaction, A/B/C et sorties INT16 identiques. Un remplissage INT16 sans MAC à mêmes acquisitions, volume et huit drains serait le contrôle de transport discriminant. Les bras minces historiques n’ont pas ce contrat. Avant un changement de placement, vérifier que les deux entrées de cœur bénéficient d’une baisse des octets reçus ou d’une hausse démontrée du débit effectif.

## Expert partagé local M128 sur huit cœurs

La chaîne UP–ReLU²–requantification INT8–DOWN exécute **1,208 Gop** utiles et atteint **1 058,488 µs HRX**, soit **0,143 TOPS par cœur**. Le repère résident d’environ 1,20 TOPS par cœur est un calcul sur panneaux répétés. Le prototype lit des panneaux différents, parcourt deux vagues M64 et traite des petits blocs M8×N8. Chaque groupe K128 de DOWN requiert une conversion en FP32 et une accumulation mise à l’échelle.

| Poste | Volume ou temps quantifié |
|---|---:|
| Arithmétique seule sur huit cœurs | 81,9 µs à 512 MAC/cycle et 1,8 GHz, repère résident 126 µs |
| Émission statique UP + DOWN | Environ **567 µs** à 1,8 GHz, ~136 UP et ~431 DOWN |
| Poids B | **9,486 Mo** au même Shim, 75,891 Mo aux huit destinations L1, 6 144 acquisitions |
| Activations A et résultat C au Shim | 202 752 et 786 432 octets |
| Accès locaux hors poids | 37,75 Mo de lectures de A dans UP et autant de H dans DOWN |
| Requantification | 192 groupes M8×K128, 196 608 codes, 1 536 échelles |
| DOWN, conversion des partiels | 36 864 vecteurs de 64 sommes INT32, puis remise à l’échelle par groupe |
| Détour DDR de l’intermédiaire | **+34,858 µs HRX** appariés, **405 504 octets** logiques et jetons d’écriture supplémentaires |
| Publication A et invalidation C | 2,41 et 7,40 µs, **1 068,222 µs** jusqu’à C FP32 bloqué lisible |

Le comptage des objets de l’ABBA donne environ 637 paquets pour UP et 2 022 pour DOWN par bloc M8×N8 et par cœur, à raison de 384 passages de chaque noyau. L’estimation exclut la requantification séparée, les acquisitions, le trafic DMA et les délais de branche omis du décompte. DOWN fait donc apparaître une contrainte d’émission FP32 même avec B alimenté idéalement. Le débit logique du flux B sur le temps observé vaut **8,96 Go/s**. Cette valeur moyenne ne mesure pas un débit de bus ni la part du temps passée à attendre les poids. Le delta DDR inclut les jetons de visibilité nécessaires à la relecture. Le temps hôte de préparation INT8 de A, de préparation des poids et de remise en ordre du résultat n’est pas ventilé par le contrôle existant. [Preuve locale et ABBA](olala-int8-consommation-locale.md#chaîne-matérielle-up-carré-du-relu-int8-et-down)

### Faire servir chaque panneau B à deux blocs M8

Conserver huit cœurs actifs et traiter M16 par cœur. Le consommateur utilise chaque panneau B pour deux M8 avant de libérer le crédit. Sur un M128, B est lu sur une vague au lieu de deux. Le volume au Shim passe de **9,486 à 4,743 Mo**, et celui aux huit réceptions de **75,891 à 37,945 Mo**. À 8,96 Go/s logiques inchangés, le temps correspondant au poids serait de 529 µs. Avec environ 567 µs d’émission pour les deux GEMM actuelles, l’économie d’octets dépend du recouvrement et n’établit aucun gain de latence à elle seule. Les groupes K128 et leurs échelles restent associés aux mêmes tokens.

| Ressource par cœur | Budget de conception |
|---|---:|
| A16 dans la L1 passive adjacente | 25 344 octets |
| H16 et échelles dans la L1 active | 25 344 octets |
| Deux tampons B sur la L1 active | 24 704 octets |
| Scratch ReLU², double C, pile et positions sur la L1 active | Environ 9 864 octets |
| L1 active totale | **Environ 59 912 sur 65 536 octets**, avant placement final des banques |
| MemTile source de B | Deux tampons, 24 704 octets. Un S2MM Shim et un MM2S de diffusion |

La route candidate garde deux entrées au Shim source, A et B, et une sortie C. Le DMA A aboutit à la tuile passive et le cœur actif lit la mémoire voisine. Ce placement et les banques doivent être vérifiés au routage. Répartir seulement N sur huit cœurs avec M8 augmente le nombre de vagues et impose une redistribution de H. La résidence simultanée de UP et DOWN à N192 par colonne demanderait **592 896 octets par MemTile**, contre 524 288 disponibles. Une résidence par phase seule impliquerait de stocker et redistribuer H entre les deux phases et de résoudre les coupures de groupes K128. Le réemploi de B sur M16 préserve H local et donne un contrôle plus direct. [Tuilage et diffusion](https://arxiv.org/html/2512.13282v1#S4.SS2) · [Ordonnancement des panneaux](https://arxiv.org/html/2607.11211v1#S3.SS2)

Le contrôle significatif compare deux ordonnancements M16 à huit cœurs, même sortie FP32, même arithmétique et mêmes octets A/C. Le témoin reçoit deux copies du panneau B. Le candidat conserve la première jusqu’au deuxième usage. Seuil proposé **≤0,80 ms HRX** et résultat concordant, soit un gain d’au moins 24 % face au local actuel. Même à ce seuil, le plafond brut est d’environ **9,3 ms sur 36 couches** par M128 sérialisé. L’ancien déport BF16 de l’expert partagé a régressé en débit Olala malgré une jointure déjà prête et un gain en tokens/J. Le nouveau plafond doit être confirmé avant une intégration. [Contrôle historique Olala](bfp16-fastflowlm.md#branche-dexpert-partagé)

**English summary.** Static issue counts and compiled DMA traffic explain why the current INT16 Wi projection cannot reach the 35 TOPS latency budget at the reported HCLK. The eight-core shared expert has both a serialized weight route and a costly per-K128 FP32 reduction. Reusing the same weight tile across two independent M8 blocks would halve weight traffic on the current eight active cores. The proposed matched control isolates that reuse before any full-model or 32-tile integration.
