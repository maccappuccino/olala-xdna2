# Disposition physique des poids Olala pour Krackan

L'arène v1 regroupe les panneaux BFP16 EBS8 déjà validés des 29 projections d'entrée Mamba. Elle est dérivée du GGUF officiel via le manifeste scellé. Les formes M128, M256 et M512 partagent chaque tranche de couche. Le fichier contient les poids seuls. Le manifeste décrit leurs offsets HRX et référence les images et transactions vérifiées par empreinte.

## Ordre et transfert

- **Fichier**. Une tranche de couche débute sur 4 Kio et contient les octets FastFlowLM sans modification. Une tranche identique à une autre partage son offset. Les noms de couche restent dans l'index. Le fichier ne matérialise aucune répétition d'un panneau par rangée, bloc M ou taille de préremplissage.
- **Dans une tranche**. L'ordre est bloc N64, bloc K512, tranche K128, sous-blocs de la contraction 8×8, puis groupe EBS8 de neuf octets pour huit valeurs K contiguës du même canal de sortie. L'entrelacement est déjà réalisé au moment du pack FastFlowLM. Il pose B dans l'ordre lu par le noyau, sans transpose au lancement.
- **Fabrication des bursts**. Pour la colonne logique `c` et la vague `g`, le bloc N vaut `8*g+c`. Son offset dans la tranche vaut `(8*g+c)*110592` octets. Le burst contient trois panneaux K512 contigus de 36 864 octets. La MemTile de la colonne peut ensuite diffuser vers les quatre rangées de calcul. Le manifeste indique les plages uniques et leurs destinations logiques. La transaction compilée reste l'autorité pour la sélection des canaux physiques, les répétitions, les crédits et les attentes.
- **Liaison**. Pour un BO chargé une fois depuis l'arène, l'argument B peut reprendre l'offset de la tranche et sa longueur. L'alignement 4 Kio est un choix de format pour les tranches, pas une preuve d'import direct d'un fichier par HRX. Le chargement du BO et la durée de vie de ses tranches doivent être gérés par le runtime. Les profils existants continuent d'utiliser leurs fichiers par couche.

L'ordre par vague permet de réutiliser les descripteurs compilés. Une arène regroupée d'abord par colonne donnerait un run plus long par shim, mais changerait la formule d'adressage de la transaction. Elle ne vaut la peine que si une mesure appariée établit un gain net. Des accès locaux répétitifs peuvent rester nécessaires même si les octets correspondants ne figurent qu'une fois dans l'arène.

Cette disposition applique la préparation hors ligne étudiée avec Unsloth, conserve le pack et la diffusion FastFlowLM, et maintient les frontières de consommation nécessaires au pipeline FastTPS. La précision et le placement de l'opérateur restent des paramètres du plan. L'export INT8 K128/N64 existant utilise son propre ordre et ses échelles FP32. Il reste une vue distincte. Les activations dynamiques sont produites directement dans le format de l'opérateur suivant lorsque la frontière le permet. [Sélection de précision](quantification-selective-olala.md) · [Format et provenance](format-natif-olala.md) · [Transposition FastTPS](transposition-fasttps-xdna2.md)

## Vérification hors ligne

L'arène générée contient **384 860 160 octets**, soit **367,03 Mio** et 29 tranches uniques. Chaque tranche fait 13 271 040 octets, un multiple de 4 Kio. Aucun octet de padding inter-couches n'est nécessaire pour cette géométrie. Le vérificateur compare toutes les tranches aux empreintes du bundle scellé. Il rejette aussi des offsets non alignés, hors limites et un plan modifié. La génération n'a converti aucun poids et n'a recompilé aucune image.

```bash
python3 -B scripts/olala-weight-arena.py build .work/native-weight-arena \
  --reference .work/olala-native-mamba.json \
  --bundle .work/results/bf16-boundary.k9sofr3A/shared
python3 -B scripts/olala-weight-arena.py verify .work/native-weight-arena \
  --reference .work/olala-native-mamba.json
```

La [validation matérielle du BO commun](arene-hrx-krackan.md) confirme la liaison des 29 tranches et les limites du gain mesuré. Les transferts DDR physiques restent à instrumenter.

**English summary.** One aligned, versioned arena stores the existing FastFlowLM EBS8 weight slices. Its plan maps byte ranges to the logical DMA columns and the MemTile broadcast without duplicating B across shapes or compute rows. The executable transaction remains authoritative for physical channels and synchronization. Offline checks cover all payloads and ranges.

## Ordre B/C par colonne

La vue expérimentale de la couche 0 place les huit vecteurs dans l’ordre B0, C0, B1, C1, B2, C2, B3, C3, à raison d’un vecteur par colonne. La première vague N64 contient les moitiés basses et la suivante les moitiés hautes. Les autres sorties conservent leur ordre relatif, y compris les angles et le padding. Le script déplace chaque groupe EBS8 avec son exposant, puis exige que la permutation inverse restitue les 13 271 040 octets de la tranche d’origine.

Sur Krackan, le contrôle apparié utilise l’image et la transaction FastFlowLM M128 scellées, ainsi que deux tranches du même BO HRX pour les poids. Deux fenêtres de 128 tokens d’une capture Olala donnent 1 966 080 mots BF16 exacts après application de la correspondance des colonnes. Les médianes dispatch + synchronisation sont de 383,258 µs pour l’ordre historique et 379,908 µs pour l’ordre B/C. Après invalidation elles sont de 400,082 et 397,052 µs. Les 36 appels par bras suivent l’ordre ABBA sur chaque fenêtre. La préparation BF16 native et la comparaison s’exécutent hors chronométrage.

La correspondance garantit l’ordre logique à la sortie du GEMM. Cette image conserve son drain DDR complet. Le prochain graphe doit capter localement les deux vagues, assembler les moitiés par fenêtre et alimenter un consommateur qui porte l’état FP32, les anciennes clés et valeurs et la phase. Les mesures de ce graphe établiront le coût du routage et du recouvrement.

```bash
flock -w 60 .work/results/decode-state.lock timeout 50 \
  .work/iron/bin/python -B scripts/replay-mamba-permutation.py \
  .work/native-weight-arena .work/mamba-permutation \
  --bundle .work/results/bf16-boundary.k9sofr3A/shared \
  --capture .work/results/flm-shared-expert/routes-m512/m_00_00_in.bin \
  --native-library .work/causal-prefill-native/libcausal-prefill-strided.so
```

Le journal brut est dans `.work/mamba-permutation/replay.log`. Le fichier `permutation.json` associe les colonnes nouvelles aux anciennes et donne les empreintes des deux tranches.

**English summary.** The offline EBS8 permutation puts each full B/C vector on one logical projection column across two N64 waves. Two real M128 Olala windows match exactly after applying the column map, using the original IRON program. This verifies the weight layout. The present program drains the entire projection to DDR and does not execute the causal consumer.

### Assemblage des panneaux par DMA

L’option `--compile-panel-drain` génère un programme IRON M128 à partir du GEMM FastFlowLM à quatre rangées. Elle remplace les motifs d’adressage C des deux premières vagues par des motifs de pas 128 éléments qui écrivent les moitiés basse et haute dans le même panneau. Les huit panneaux occupent les premiers 256 Kio du BO. Les 6 656 autres canaux conservent une disposition en lignes. A, B, l’arithmétique et le volume de sortie de projection sont identiques dans les deux bras.

Pour reproduire, utiliser le même script et les mêmes entrées que ci-dessus. Générer d’abord les artefacts en passant l’arène et le dossier `.work/mamba-panel-drain` avec `--compile-panel-drain`. Ajouter ensuite `--panel-drain` à la commande matérielle et pointer vers ce dossier. Le témoin utilise la même tranche de poids réordonnés. Deux fenêtres Olala M128 sur Krackan donnent 1 966 080 mots exacts, dont 262 144 dans les panneaux B/C. Les médianes de 36 appels par bras donnent 392,518 → 394,342 µs jusqu’à la synchronisation et 409,137 → 410,882 µs jusqu’à l’invalidation. Les médianes par bloc varient de 378 à 459 µs pour dispatch et synchronisation. Les écarts ne justifient pas de gain de latence. La compilation avertit que certains transferts DMA ne sont pas explicitement attendus ou libérés. Le graphe attend les derniers drains C, et les vérifications couvrent la publication entière. Journaux `.work/mamba-panel-drain/{compile,replay}.log`.

L’assemblage validé utilise un BO DDR. Pour porter l’assemblage dans la MemTile, la première vague demande 16 Kio par colonne jusqu’à l’arrivée de la seconde. Côté consommateur, une fenêtre de huit tokens contient 16 Kio B/C pour les quatre rangs et un état FP32 complet par tête occupe 32 Kio. Deux fenêtres en L1 atteignent donc déjà 64 Kio avec l’état, avant clés, valeurs, phase, coefficients et pile. Le placement doit séparer ces durées de vie ou garder le second panneau dans la MemTile. Ce budget statique dépend également de la coexistence avec les canaux et buffers du GEMM.

**English summary.** The generated IRON program uses strided output DMA to assemble each B/C panel directly into the published BO. All output words match the paired control on Krackan. Median time is effectively unchanged within block variation. The local Mamba consumer remains a separate integration step.

### Consommation locale des deux vagues

Le graphe IRON à deux rangées réserve les rangées 4 et 5 aux consommateurs, un par colonne et demi-lot de 64 tokens. Le candidat copie la première vague de chaque demi-lot dans 8 Kio de L1. À la seconde vague, chaque tuile calcule le facteur RMS sur 128 canaux et publie la moitié haute normalisée. L’image témoin passe par les mêmes FIFOs et relaie les sorties brutes. Les deux transactions HRX ont la même empreinte. Les deux images publient la moitié basse et le reste de C sans transformation.

Sur Krackan, le relais reproduit le résultat brut de l’image scellée à quatre rangées sur 1 966 080 mots BF16. Le candidat vérifie 131 072 mots normalisés avec une erreur L2 relative de 0,410–0,411 % contre l’oracle BF16. Le reste de C concorde bit à bit. NumPy évalue l’oracle hors chronométrage. Sur 36 appels par bras, les médianes dispatch + synchronisation sont de 443,880 µs pour le RMS et 489,638 µs pour le relais. Les médianes des blocs du relais s’étendent de 460,960 à 563,464 µs. L’avantage brut du RMS reste sensible à l’ordre des blocs. Le contrôle qualifie la rétention locale et l’arithmétique, avec une vidange de taille identique dans les deux bras.

Compiler avec `.work/iron/bin/python -B scripts/compile-mamba-bc-waves.py .work/mamba-bc-waves`. Reprendre ensuite la commande matérielle de la section précédente avec le dossier `.work/mamba-bc-waves` et l’option `--local-waves`. Journaux `.work/mamba-bc-waves/{compile,replay}.log`. L’exécution utilise le verrou commun des expériences matérielles.

Pour le graphe causal, l’étape validée fournit la rétention des deux moitiés. Une consommation complète doit appliquer la pondération apprise, propager la phase et porter l’état FP32 ainsi que les clés et valeurs entre fenêtres. Le RMS isolé ne mesure pas ce budget.

**English summary.** A two-row IRON projection feeds sixteen AIE consumers. Each retains the lower half locally and combines it with the upper half to normalize the upper output. Hardware confirms parity for all forwarded projection words and a relative L2 error below 0.412% on the normalized words. Both paths still publish the full projection.

### Publication de la seule vague haute B/C

L’image `rms-pruned` conserve la copie de la vague basse vers le tampon L1 du consommateur et retire sa copie vers la FIFO de sortie. La transaction saute les 16 drains de cette vague. Les sorties B/C hautes normalisées et les autres sorties conservent leurs offsets. La taille du BO hôte reste identique pour ce contrôle.

Les deux images exécutent le même RMS et partagent les mêmes poids EBS8. Sur deux fenêtres Olala successives de 128 tokens, **1 835 008 mots BF16 publiés concordent bit à bit**. Les **131 072 mots canaris** de la zone basse restent intacts. Ce contrôle confirme **128 Kio d’écriture logique évitée** par dispatch, soit 6,67 % de la publication C physique. Les octets DDR physiques et l’énergie n’ont pas été mesurés.

| Bras | Dispatch + synchronisation | Sortie visible après invalidation |
|---|---:|---:|
| RMS avec drain complet | 443,586 µs | 461,774 µs |
| RMS avec drain B/C bas supprimé | 440,410 µs | 457,265 µs |

Chaque condition compte 36 appels en ABBA sur deux fenêtres, avec une dispersion supérieure au gain médian. Le quotient de `2 × 128 × 1536 × 7344` opérations par 440,410 µs donne **6,56 TFLOPS utiles de projection** à la frontière dispatch + synchronisation, RMS compris. Le Validateur indépendant a revu la comparaison. Les seize tuiles hors GEMM interviennent toutes dans ce placement, chacune avec 8 Kio de rétention basse. Le parallélisme du consommateur MIMO devra réutiliser ces tuiles ou déplacer le relais des sorties qui n’ont pas besoin de calcul local.

Produire l’image dans le même dossier que le témoin RMS avec `compile-mamba-bc-waves.py .work/mamba-bc-waves --prune-low`, puis reprendre la commande de rejeu sous verrou avec `--pruned-waves`. Journaux `.work/mamba-bc-waves/{prune-compile,prune-replay}.log`. Les fenêtres de projection sont contiguës. Le noyau RMS ne porte aucun état Mamba entre elles.

**English summary.** Dropping the lower B/C wave from the host drain saves 128 KiB of logical output writes per M128 dispatch. Every remaining BF16 word matches the full-drain RMS control, and output canaries remain intact. Median latency changes by less than one percent. The experiment does not exercise Mamba phase or state propagation.
