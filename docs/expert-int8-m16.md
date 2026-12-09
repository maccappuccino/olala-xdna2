# Réemploi des poids de l’expert partagé INT8 à M16

Chaque cœur de calcul traite deux blocs M8 sur la capture M128 post-mixer de la couche 0. UP–ReLU²–requantification INT8 par token et groupe K128–DOWN conserve l’intermédiaire dans la L1 active. Les deux ordonnancements exécutent les mêmes noyaux et les mêmes contractions. Dans le témoin, chaque panneau de poids est copié deux fois dans le BO DDR puis acquis deux fois. Dans le candidat, les deux blocs utilisent le même panneau avant que le cœur rende le crédit. Les poids préempaquetés suivent exactement l’ordre des appels UP puis DOWN. [Budget de décision M16](budget-temporel-int8-krackan.md#faire-servir-chaque-panneau-b-à-deux-blocs-m8) · [Expert local M8](olala-int8-consommation-locale.md#chaîne-matérielle-up-carré-du-relu-int8-et-down)

Le placement route A16 vers la rangée 3 passive, qui héberge également le scratch ReLU². Le cœur actif de rangée 2 lit ces objets dans la L1 voisine. L’IR adressé et le script d’édition des liens donnent **51 080 octets de données + 1 024 de pile** en L1 active. L’adresse de fin exclusive est **61 508** sur 65 536, alignements et trous d’adressage compris. En L1 passive, A16 et le scratch occupent **33 536 octets** jusqu’à l’adresse de fin exclusive **40 960**. La MemTile source utilise deux tampons B totalisant 24 704 octets. Ce placement emploie huit cœurs actifs.

| ABBA M128, 60 appels par bras | B relu pour le deuxième M8 | B conservé |
|---|---:|---:|
| Latence HRX | 1 020,469 µs | **876,860 µs** |
| Jusqu’à C FP32 bloqué lisible | 1 029,919 µs | **886,465 µs** |
| TOPS utiles HRX | 1,184 | **1,378** |
| Poids programmés au Shim | 9,486 Mo | **4,743 Mo** |
| Poids reçus par les huit cœurs | 75,891 Mo | **37,945 Mo** |

Les deux paires réduisent le temps HRX de **142,738 et 145,443 µs**, soit 14,07 % sur la médiane agrégée. A et C ont les mêmes tailles entre les bras et aucun BO ne transporte H. Les résultats FP32 concordent bit à bit, y compris face au hachage du M8 historique. L’erreur L2 face à la branche FP32 est de **0,53345 %** et l’oracle ne relève aucune saturation. Le temps hôte couvre publication de A et invalidation de C. La préparation initiale de A, la conversion hors ligne des poids et la remise en ordre de C restent hors chrono. L’objectif de **0,80 ms HRX** reste à 76,9 µs de la médiane.

Le journal est `.work/int8-consumer/shared-expert/layer00-m16-abba.json`. Les octets DDR et les réceptions aux cœurs sont comptés à partir des transferts et du placement. La variante qui charge B une seule fois dans la boucle K pour deux blocs M8 a compilé. Peano émet toujours deux paquets matriciels par paire de mises à jour K8. Dans le témoin, les lectures A/B sont coémises avec le calcul. Avec partage en registres, le cadre UP passe de 0 à 320 octets et le cadre DOWN de 512 à 1 280 octets, avec déversement de l’accumulation FP32. Le coût d’émission observé au désassemblage ne justifie pas un nouvel ABBA. Les objets désassemblés et les sources de la variante sont archivés dans `.work/int8-consumer/shared-expert/m16-artifacts`.

## Reproduction

```bash
flock -w 120 .work/results/decode-state.lock .work/iron/bin/python -B \
  scripts/olala-shared-expert-int8.py --compare-reuse-m16 --cores 8 --tokens 128 --calls 30 \
  --model .work/models/Olala-v1.0-mini-7A1B-bf16.gguf \
  --capture .work/results/flm-shared-expert/post_mixer_00.bin
```

## Échelles DOWN préconstruites en L1

La quantification construit une fois les vecteurs d’échelles FP32 pour les douze groupes K128 et les deux blocs M8. DOWN lit ces vecteurs dans la L1 passive et conserve les mêmes conversions et le même ordre de sommation. Le scratch passif gagne 6 144 octets et sa fin d’allocation exclusive passe de 40 960 à 47 104 octets. La fin d’allocation active reste à 61 508. Les deux bras gardent **4 743 168 octets de poids au Shim** et **37 945 344 octets reçus aux cœurs**. L’intermédiaire H reste en L1.

| ABBA M128, 60 appels par bras | Réemploi M16 | Avec cache d’échelles |
|---|---:|---:|
| Latence HRX | 855,272 µs | **837,977 µs** |
| Jusqu’à C FP32 bloqué lisible | 864,931 µs | **847,667 µs** |
| TOPS utiles HRX | 1,412 | **1,442** |

Les deux paires gagnent 16,130 et 17,804 µs. La médiane gagne **2,02 %** et reste à **37,977 µs** du seuil de 0,80 ms. Les 196 608 sorties FP32 concordent bit à bit et le hachage du résultat est celui de la campagne M16 précédente. Les deux bras ont la même transaction. NumPy et la préparation initiale restent hors chronométrage.

Le compte statique de DOWN passe de 2 086 à 1 907 paquets par appel, avec les mêmes 192 instructions matricielles et un cadre de pile de 512 octets. Les 179 paquets retirés pour 384 appels par cœur correspondent à environ 38,2 µs à 1,8 GHz, avant le coût de préparation des échelles et les effets de recouvrement. Le gain mesuré est de 17,3 µs. La variante à deux chaînes d’accumulation et pointeurs progressifs augmente le compte à 2 159 paquets et reste archivée au désassemblage.

Les journaux, objets et script de comptage sont dans `.work/int8-consumer/shared-expert/down-schedules/`. Utiliser les mêmes paramètres de reproduction avec `--compare-m16-down cached` à la place de `--compare-reuse-m16`.

**English summary.** At equal work on eight AIE2P cores, reusing each INT8 weight panel across two M8 blocks lowers matched HRX latency from 1.020 to 0.877 ms. A separate ABBA with the same M16 schedule shows a reduction from 0.855 to 0.838 ms when DOWN reads pre-expanded scales from adjacent L1. The FP32 outputs are bit-identical in both comparisons.
