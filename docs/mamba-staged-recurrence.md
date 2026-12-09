# Réaffectation temporelle pour 8, 12 et 16 voies de récurrence

La référence Olala reste le PDI résident 8/24 et sa récurrence à six voies. Le prototype de largeur réaffecte les tuiles dans deux phases successives. Une image prépare les Q/K des 48 têtes avec huit producteurs, un RMS partagé et des panneaux B/C diffusés. Une autre image consomme les Q/K préparés et alloue deux fragments V32 par tête. À seize voies la seconde phase utilise les 32 cœurs, deux têtes par colonne. Elle traite les 48 têtes en trois vagues. Les variantes partagent la mise à jour d'état 2×2 EBS8, les artefacts Olala et la même préparation Q/K.

Le MemTile envoie un panneau Q/K par tête au premier fragment. Le second le lit dans la mémoire L1 adjacente. Deux verrous de disponibilité distincts empêchent un fragment de consommer deux fois le même panneau. Les deux fragments rendent leur crédit avant la réécriture du tampon. Le premier placement des deux têtes par colonne demandait sept sorties DMA au MemTile pour six disponibles. Partager deux flux Q/K sur un canal à paquets résolvait le nombre de canaux mais le compilateur détectait un cycle de dépendances. La variante testée agrège les sorties de chaque tête sur sa première tuile et les draine directement au shim depuis deux zones L1 lues dans l'ordre des fragments, avec un canal S2MM par tête. Le MemTile réserve ses six canaux sortants à deux flux Q/K et quatre flux privés. Les avertissements DMA du compilateur subsistent.

| Phase | Cœurs configurés | L1 maximal avec pile | MemTile maximal |
|---|---:|---:|---:|
| Q/K et RMS mutualisés | 9 | 53 568 octets | 0 octet |
| État, 8 voies | 16 | 48 256 octets | 32 384 octets |
| État, 12 voies | 24 | 48 256 octets | 64 768 octets |
| État, 16 voies | 32 | 48 256 octets | 64 768 octets |

Les allocations proviennent du MLIR abaissé et des scripts du linker. Le prototype valide la réaffectation des tuiles entre images. L'assemblage de ces phases dans un PDI commun demanderait un noyau compatible avec les deux rôles et des tampons réutilisables entre eux. La somme naïve des deux placements demanderait 41 cœurs pour les 16 voies. Les projections Wi/Wo n'interviennent pas dans ces mesures.

## Comparaison appariée sur Krackan

Une couche Olala est rejouée sur trois fenêtres contiguës. Les deux fenêtres mesurées reçoivent les états, K, V et la phase produits par le pipeline résident et ses corrections sélectives. Sur chacune, les bras 8, 12, 16, 16, 12, 8 exécutent les mêmes deux phases, avec deux répétitions de chauffe et six observations par bloc. La synchronisation HRX inclut les transitions entre images. Les contrôles NumPy comparent après chronométrage les lectures, l'état FP32 et le paquet causal. Tous sont identiques bit à bit au pipeline résident pour les 48 têtes dans les deux fenêtres.

| Voies | Vagues d'état | Q/K et RMS HRX (ms) | État et lectures HRX (ms) | Deux phases HRX (ms) |
|---|---:|---:|---:|---:|
| 8 | 6 | 2,591 | 2,967 | 5,565 |
| 12 | 4 | 2,606 | **2,830** | **5,432** |
| 16 | **3** | 2,596 | 2,990 | 5,585 |

Moyennes des médianes de quatre blocs à chaque largeur. La médiane totale est calculée sur la somme par observation. Passer de 12 à 16 voies retire une vague mais ajoute environ 161 µs à la phase d'état. Dans les deux fenêtres, 12 voies sont devant les deux autres à topologie à deux phases constante. La phase préparatoire passe 14 155 776 octets de Q/K dans le BO, puis les mêmes octets sont relus. Ce sont **27 Mio de trafic logique** pour 48 têtes sur M128. Le partage L1 évite la duplication de la distribution finale du Q/K aux deux fragments. Le nouveau graphe valide la géométrie à 16 voies et reste plus lent que la récurrence intégrée du PDI résident. Aucune mesure de débit, d'énergie ou de cycles matriciels sur Olala complet n'est attribuée à ces trois graphes séparés.

## Liaison locale à douze voies

Le candidat place deux têtes par colonne sur six colonnes. Pour chaque fenêtre de huit tokens, le premier fragment V32 produit Q/K, rend le crédit B/C, publie le panneau de 18 Kio dans sa mémoire L1 et exécute la microtuile EBS8 2×2. Le second fragment lit le même panneau via la mémoire adjacente. Son crédit interdit la réécriture avant consommation. Le RMS partagé est diffusé à l'ensemble des douze têtes. Les descripteurs du nouveau runtime ne contiennent aucun argument de BO Q/K. Ce chemin retire les **27 Mio logiques** de l'aller-retour DDR du prototype à deux phases et réutilise temporellement le premier fragment pour produire puis consommer Q/K dans le même PDI. Le découpage conserve l'ordre causal et le noyau de mise à jour 2×2. [FastTPS](https://arxiv.org/abs/2607.11211), [FastFlowLM Dev Kit](https://github.com/ROCm/FastFlowLM/blob/main/flm-dev-kit/README.md), [Striking the Balance](https://arxiv.org/abs/2512.13282)

Les variantes à optimisation générale du compilateur dépassaient de 832 à 864 octets les 16 Kio d'instructions sur le cœur fusionné. Éviter la duplication de deux sous-routines internes répétées ramène le texte lié du cœur (2,2) à **15 232 octets**. Les mêmes fonctions vectorielles et le même ordre de MAC sont conservés. Le maximum L1 est de **62 464 octets pile comprise** sur un cœur de calcul, et le maximum déclaré par MemTile est de **33 024 octets**. Le RMS dédié porte le placement à 25 cœurs.

Sur Krackan, le contrôle apparié réutilise les panneaux Wi, les données privées et les états de départ du 8/24 sur deux fenêtres Olala, avec parité bit à bit des lectures, de l'état FP32, des clés et de la phase. Les bras exécutent les 48 têtes et incluent leurs commandes restantes, hors Wi et Wo. Deux répétitions de chauffe, puis six mesures par bloc.

| Campagne | 8/24 résident | 12 voies, RMS dédié | 12 voies, RMS et V32 sur la même tuile |
|---|---:|---:|---:|
| ABBA initial (ms HRX par M128) | 2,723 | **2,495** | |
| Trois bras, ordre miroir (ms HRX par M128) | 2,836 | **2,560** | 3,347 |

Le RMS dédié gagne **203 à 251 µs** par paire dans la première campagne et **265 à 293 µs** dans la seconde. La moyenne des médianes baisse respectivement de **8,4 %** et **9,7 %** face au 8/24. Le témoin 8/24 consomme déjà Q/K localement. Son écart avec le candidat mesure les effets de la nouvelle répartition et du passage de deux commandes à une commande pour les 48 têtes.

Placer le RMS sur un fragment V32 libère une tuile et conserve la parité, mais ajoute **787 µs** au 12 voies à RMS dédié. Le bloc suivant attend la progression de ce fragment avant la diffusion commune des nouvelles données B/C. Conserver le RMS dédié pour le banc de récurrence. L'ajout des huit cœurs GEMM actuels à ce placement demanderait 33 cœurs. Réaffecter une tuile seule ne suffirait pas à composer Wi/Wo, car les routes actuelles déclarent 13 canaux shim d'entrée pour la récurrence et six pour les projections, avec seize disponibles. Le point d'intégration reste la réutilisation temporelle d'au moins une place de calcul et trois canaux d'entrée, ou une réduction des routes de préparation. Le PDI Wi M512 validé est conservé. Aucune mesure énergétique ou de débit Olala complet n'est attribuée au nouveau 12 voies.

## Reproduction

Le générateur et le rejeu sont dans [mamba-staged-recurrence.py](../scripts/mamba-staged-recurrence.py). Générer les quatre images avec `--compile-only --output .work/mamba-live/staged-recurrence`. Fournir ensuite les bibliothèques et les bundles du mixer, le PDI `.work/mamba-live/resident-2x6` comme référence et l'activation réelle `.work/results/flm-shared-expert/routes-m512/m_00_00_in.bin`. Réserver le verrou `.work/results/decode-state.lock` à chaque exécution matérielle. Journaux `.work/mamba-live/staged-recurrence/{build.log,build-shared.log,build-packet.log,build-drain.log,replay.jsonl}`.

Pour le graphe local, utiliser `--local-lanes 12 --output .work/mamba-live/local-qk`. Ajouter `--rms-on-peer` pour compiler le second placement et l'inclure dans l'appariement. Les journaux sont `.work/mamba-live/local-qk/{build-12*,replay-12*.jsonl}`.

**English summary.** A separate AIE Q/K phase and a shared-L1 state phase make 16-way, three-wave Mamba recurrence functional. The newer 12-way local pipeline removes 27 MiB of logical Q/K transfers and reduces recurrence-only HRX latency by 8.4–9.7% against the resident 8/24 graph with bitwise-identical results. Sharing an RMS core with a V32 fragment saves one tile but adds 0.79 ms. The Wi/Wo projection remains in the established resident profile.
