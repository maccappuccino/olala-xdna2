# Instrumenter AIE2P par TileControl

Ce chapitre explique comment programmer un compteur, transporter sa lecture et vérifier que la fenêtre mesurée correspond au travail exécuté. Les exemples fonctionnent sur Krackan NPU6 avec FastFlow SDK 0.1.0, amdxdna sous Linux 7.0.0-44-generic et firmware 1.1.2.64. Les mesures de Wi concernent le PDI Olala M512. Le mini-exemple ne charge aucun modèle. [Budget scientifique Wi](budget-wi-aie2p.md) · [AMD, événements AIE2P](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AIE-ML-v2-Events)

## Chemin de lecture

1. Programmer les sélections d’événements et la remise à zéro dans le module observé. Un événement de départ et un événement d’arrêt forment une durée. Un même événement utilisé comme départ et arrêt permet de compter les occurrences ou cycles d’assertion, selon sa sémantique matérielle.
2. Amener la requête du Shim vers le port TileControl sur une route à paquets. Le paquet de lecture contient un en-tête puis un mot de contrôle. Le champ d’adresse est local à la tuile. Entre un et quatre mots sont lus en une requête.
3. Renvoyer l’en-tête et les mots de réponse par le S2MM Shim. La réception est armée avant l’envoi. Attendre son jeton de fin, synchroniser puis invalider la plage de réponse avant de la lire côté hôte.
4. Vérifier le nombre de mots, la parité, l’identifiant et les canaris après la réponse. Vérifier aussi la sortie de travail et une condition négative. Pour dater la fin d’un calcul, arrêter le compteur au marqueur matériel et relire deux fois, ou mesurer et retirer les événements postérieurs avec un second compteur remis à zéro au marqueur.

Le chemin par Shim lit les registres de la MemTile avec les ELF de Wi d’origine. La variante sur (7,2) utilise une boucle locale cœur–TileControl et exporte le relevé via un panneau de padding réel dans C16. À cet emplacement précis, les 11 mots de sonde remplacent des zéros de padding. Le harnais normalise ces mots avant de vérifier l’empreinte de tout le résultat. Cette méthode préserve le trafic applicatif, avec une légère modification du Worker instrumenté. [ROCm, retour par flux](https://github.com/ROCm/hrx-system/blob/main/docs/reference/amd/xdna/observability.md#returning-counters-through-array-streams) · [Implémentation de la sonde](../src/aie2p-wi-counter-probe.cc)

## Exemple minimal avec oracle

Le Worker émet exactement N événements `INSTR_EVENT_0`. La transaction attend l’écriture du témoin applicatif, lit le compteur et attend le jeton du canal de réponse. Dans le mini-exemple le registre compteur 0 cœur est `0x31520`, la requête est au paquet 9 et la réponse au paquet 10. Cinq dispatchs successifs utilisent N = **0, 7, 19, 257, 7**. Le témoin à 0 vérifie le zéro et le retour à 7 vérifie la remise à zéro après un nombre plus grand. Les sorties annexes et les canaris doivent rester exacts. [Graphe du mini-exemple](../examples/tilecontrol/graph.py) · [Compilation et exécution](../examples/tilecontrol/minimal.py)

```bash
# Avec le Python du SDK local 0.1.0.
export TMPDIR="$PWD/.work/tmp" NPU_CACHE_HOME="$PWD/.work/npu-cache"
export XDG_CACHE_HOME="$PWD/.work/cache" XDG_CONFIG_HOME="$PWD/.work/config"
export XDG_DATA_HOME="$PWD/.work/data" XDG_STATE_HOME="$PWD/.work/state"
mkdir -p "$TMPDIR" "$NPU_CACHE_HOME" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" \
  "$XDG_DATA_HOME" "$XDG_STATE_HOME" .work/results
sdk=.work/iron/bin/python
"$sdk" -B examples/tilecontrol/minimal.py build .work/tilecontrol-minimal
flock -w 120 .work/results/decode-state.lock "$sdk" -B \
  examples/tilecontrol/minimal.py run .work/tilecontrol-minimal
```

Le [module de paquets](../scripts/tilecontrol_packet.py) fournit `read_request(address, words, request_id=…, reply_id=…)` et `decode_reply(payload, words, reply_id=…, canary=…)`. Il vérifie l’alignement et la portée de l’adresse, la taille, l’identifiant, la parité et le dépassement détectable de la réponse. Les routes, les registres du module et les frontières DMA restent dans le graphe pour que le périmètre de mesure soit explicite.

## Étalonner dans les cycles puis dans le temps

- **Événements.** Vérifier des comptes d’occurrences connus avant de traiter un signal comme un nombre de cycles. `INSTR_VECTOR` compte aussi des instructions sans multiplication. Dans Wi, le code machine lié permet de vérifier que le signal correspond aux `vmac`. La période après l’événement final est contrôlée par deux compteurs homologues et par des masques nuls.
- **Horloges locales.** Un compteur cœur à seuil déclenche une diffusion vers la MemTile après 100 000 puis 400 000 cycles. La même origine est relayée dans les deux domaines. Les valeurs MemTile sont 100 001 et 400 001. La pente unitaire élimine le décalage d’un cycle. Le témoin hors fenêtre vérifie l’absence d’arrêt.
- **Temps hôte indépendant.** Encadrer START et STOP avec `CLOCK_MONOTONIC_RAW`, avec 1, 4, 12 ou 20 projections Wi dans la fenêtre. À 20 Wi, les médianes de bornes de la MemTile sont **1,734650 et 1,794255 GHz**. La fenêtre inclut des passages entre commandes. Le taux instantané d’un Wi isolé reste inconnu.

La qualification ne dépend ni d’une lecture de timer Peano ni d’un nombre d’écritures firmware de délai. Un seuil d’événements qui ne se fige pas, un colis de longueur inattendue ou un changement de l’oracle applicatif invalident le relevé. [Harnais d’horloge et frontières](../scripts/aie2p-wi-clock.py) · [Protocole détaillé](budget-wi-aie2p.md#horloge-effective-et-frontière-hôtefirmware)

## Décomposition mesurée

| Observé sur (7,2) | Mesure |
|---|---:|
| Jusqu’à la dernière sortie | 604 955,5 cycles médians |
| Paquets avec émission matricielle | 368 640 |
| Paquets émis sans `vmac` | 129 674 |
| Stagnations groupées | 106 641,5 cycles médians |

La durée moins la stagnation groupée vaut exactement 498 314 cycles sur les 16 appels de ce bras. La mesure simultanée donne 36 574 cycles mémoire et 70 931,5 cycles verrou en médiane, sans intersection observée. Le module mémoire donne 85 505,5 événements de conflit de banques dans sa campagne séparée. Les accès DMA et cœur peuvent produire ce signal. On ne l’ajoute pas aux attentes du cœur. Le [compteur de paquets](../scripts/aie2p-wi-packets.py) contrôle les nombres de paquets dans le binaire lié et le [harnais de stagnations](../scripts/aie2p-wi-stalls.py) qualifie les masques et les fenêtres.

Le drain de C, les huit attentes TCT et les réponses de diagnostic s’étendent au-delà du dernier marqueur du cœur. Le relevé apparié mesure 7 312 cycles de la fin de l’épilogue au Shim 7 et 8 613 cycles supplémentaires jusqu’au marqueur après les huit TCT. La notification Shim 7 ne localise pas la fin DDR des sept autres colonnes. La durée HRX couvre aussi la soumission et le retour de synchronisation. L’invalidation CPU et la reconstruction BF16 sont des frontières séparées. [Données et inconnues](budget-wi-aie2p.md)

## English guide

The minimal probe builds from source without model inputs. It checks a finite event count, application output, reply parity, ID and canaries. The Wi probes share the historical 76-operation workload and use either ordinary Shim S2MM readback or a local core packet route with response words carried in the padded C16 region.

Keep counts, durations and clock estimates separate. A 20-Wi bracket gives an effective MemTile rate against `CLOCK_MONOTONIC_RAW`. Two core thresholds establish a unit slope between the local core and MemTile clocks. A bank conflict can involve DMA without stalling the sampled core. Count it independently from core stalls. The local ledger closes to the exact issue-packet count, while the firmware-side remainder still contains overlapping effects. The [release dossier](v0.1.0-alpha.md) records the clean-checkout build and the performance boundaries.
