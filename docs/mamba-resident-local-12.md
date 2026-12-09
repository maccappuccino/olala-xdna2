# Wi/Wo et récurrence locale à douze voies dans un seul PDI

## Placement et budget compilé

Sur Krackan, un PDI IRON rassemble quatre tuiles de projection partagées entre Wi et Wo, 24 tuiles de récurrence et une tuile RMS dédiée. Les douze voies locales conservent la microtuile EBS8 2×2 et traitent les 48 têtes en quatre vagues. La tuile primaire produit Q/K par bloc de huit tokens et partage le panneau en L1 avec le second fragment. Les sept transactions couvrent la récurrence M128 et les projections natives M128, M256 et M512.

| Ressource | Allocation |
|---|---:|
| Tuiles de calcul | 29 sur 32 |
| L1 maximale, buffers et pile incluse | 59 904 sur 65 536 octets |
| L1 par tuile de projection, pile incluse | 54 364 octets |
| L1 sur la tuile RMS, pile incluse | 34 052 octets |
| MemTile la plus chargée, somme des buffers | 274 432 sur 524 288 octets |
| Canaux Shim MM2S | 16 canaux physiques pour 17 routes |
| Canaux Shim S2MM | 16 canaux physiques |

Le canal Shim (1,0) MM2S 1 transporte l'activation A1 de Wi/Wo avec l'ID de paquet 1 et les B/C bruts du RMS avec l'ID 2. Les commandes sont successives sur ce canal. En sortie, quatre paquets FP32 suivent l'état sur le même DMA de chaque tête. Deux paquets utiles portent la phase et la clé. Les deux autres conservent l'alternance des fragments. Le pas de sortie du carry passe de 640 à 1 024 mots, soit 72 Kio logiques supplémentaires par M128, tandis que le transfert Q/K de 27 Mio du prototype à deux PDI est supprimé. Ce dernier chiffre est relatif au prototype à deux phases. Le témoin résident 8/24 évitait lui aussi cet aller-retour Q/K.

Le réemploi des GEMM et de leurs panneaux EBS8 reprend le découpage de FastFlowLM et les contraintes de tuilage et d'allocation de *Striking the Balance*. La réutilisation des canaux entre commandes et l'enchaînement Q/K–état à petits panneaux appliquent le principe de pipeline local étudié par FastTPS. [FastFlowLM Dev Kit](https://github.com/ROCm/FastFlowLM/blob/main/flm-dev-kit/README.md), [Striking the Balance](https://arxiv.org/abs/2512.13282), [FastTPS](https://arxiv.org/abs/2607.11211)

## Olala complet sur Krackan

Même GGUF Olala BF16, six cœurs physiques, graphe GGML M512, projections natives M512, récurrence M128, coordination locale GGML et optimisations Wi directes et de publication actives dans les deux bras. L'ABBA de 512 tokens de préremplissage et 32 tokens de décodage est sérialisé par le verrou matériel du dépôt. Les valeurs sont les moyennes des deux passages par bras.

| Mesure | 8/24, Wi/Wo sur 8 tuiles | Douze voies locales, Wi/Wo sur 4 tuiles |
|---|---:|---:|
| Préremplissage estimé | 1,737 s | 1,929 s |
| Décodage estimé | 1,440 s | 1,438 s |
| Débit mixte | 171,22 tokens/s | 161,55 tokens/s |
| Énergie SoC | 87,97 J | 89,90 J |
| Efficacité SoC | 6,18 tokens/J | 6,05 tokens/J |
| Service mixer, 29 couches | 718,9 ms | 906,2 ms |
| Wi mural, 29 couches | 83,8 ms | 151,4 ms |
| Wi HRX, 29 couches | 79,3 ms | 145,5 ms |
| Attente Wo, 29 couches | 32,6 ms | 57,2 ms |
| Récurrence HRX, 116 fenêtres | 320,8 ms | 317,8 ms |
| Attente de la préparation privée | 96,8 ms | 175,4 ms |
| Préparation privée recouverte avec la récurrence | 72,1 ms | 0 ms |

Les deux paires perdent respectivement 209 et 176 ms de préremplissage, soit +192 ms en moyenne. La récurrence gagne seulement 3,0 ms sur les 29 couches, contre +92,1 ms pour Wi mural et l'attente Wo, et +78,5 ms d'attente de préparation privée. Le groupe unique de 48 têtes attend ses opérandes d'un seul bloc à chaque fenêtre M128. Le calcul du débit matriciel utile Wi, avec 7 344 sorties réelles et deux opérations par MAC, donne 4,22 puis 2,30 TFLOPS rapportés au temps HRX. Il inclut les attentes et transferts observés par HRX. Les cycles actifs et l'occupation matricielle des tuiles n'ont pas été mesurés dans cet essai.

Le contrôle sur deux séquences intercalées de 1 025 tokens chacune compare dix rangées de logits FP32 et six instantanés de l'état sérialisé au témoin 8/24. Tout est identique bit à bit, aux positions 512, 513 et 1 025 pour les états. La perplexité vaut 10,01651674 dans les deux bras. Ce contrôle couvre le passage M512 vers GGML pour un token, puis la reprise M512 avec les états et les phases conservés.

Le compilateur signale des transferts sans attente explicite sur les entrées de projection et des relais MemTile. Le runtime attend les drains de sortie. L'ABBA et le contrôle causal ont abouti sous ces dépendances. Leur présence reste consignée pour les changements d'ordonnancement. La campagne établit un chemin fonctionnel opt-in. Le 8/24 natif M512 conserve l'avantage en débit et en énergie.

## Reproduction

Utiliser la [commande de compilation du PDI résident](mamba-mixer-resident-image.md#reproduction) avec `--projection-columns 2 --local-recurrence --waves 4 --projection-batch 256 --projection-batch 512` et le dossier `.work/mamba-live/resident-local-12`. Recompiler la bibliothèque d'états expérimentale, qui conserve l'ancien symbole d'export et ajoute l'export à pas configurable.

```bash
g++ -std=c++20 -O3 -fPIC -shared src/mamba_live_state.cc \
  -o .work/mamba-live/libmamba-live-state.so
bash scripts/mamba-live-job.sh --resident-local-12 "$PWD/.work/mamba-live/runs/xOVztgMh"
```

Le PDI candidat a l'empreinte SHA-256 `ea77dd086e7d672ec0cc31beac58e75f8cb3dfe32a2770747261943ef13f8423`. La comparaison et les journaux sont dans `.work/mamba-live/runs/vvFcj9ty`. Le MLIR adressé et le journal de compilation sont dans `.work/mamba-live/resident-local-12`.

**English summary.** One IRON PDI runs native Wi/Wo and twelve local recurrent lanes with dedicated RMS on 29 compute tiles. Wi/Wo and RMS time-share one shim DMA. The candidate matches full Olala logits and serialized states bit for bit over two 1,025-token sequences. In the 512+32 ABBA, slower projections and loss of private-operand preparation overlap add 192 ms to prefill versus the resident 8/24 M512 reference.
