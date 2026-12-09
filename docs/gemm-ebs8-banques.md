# Regroupement K et banques de poids EBS8 sur Krackan

Le banc utilise les 32 tuiles pour la projection Wi de la première couche d’Olala BF16. La capture réelle contient 512 activations sur K1536. Les tenseurs `ssm_in` et `ssm_in_dyn` donnent 7 344 sorties utiles sur N7680. Les deux opérandes utilisent les panneaux EBS8 dans l’ordre consommé par les deux lecteurs FIFO du noyau. La sortie complète reste BF16.

Le budget logique minimal pour une projection est de 884 736 octets de A, 13 271 040 octets de B et 7 864 320 octets de C. Les 11,551 milliards d’opérations utiles exigent de terminer en 652,6 à 560,7 µs pour atteindre 17,7 à 20,6 TFLOPS, soit 33,74 à 39,27 Go/s sur ces seuls octets. Les budgets logiques ne mesurent pas la DDR physique. Le plafond de calcul BFP16 reste analytique. [Striking the Balance](https://arxiv.org/html/2512.13282v1#S4) · [FastTPS](https://arxiv.org/html/2607.11211v1#S3.SS2) · [Opérateurs FastFlow](https://rocm.github.io/FastFlow-SDK/reference/operators/)

## Comparaison N64 et N96 sur 32 tuiles

Chaque géométrie conserve les trois panneaux K512 de B en MemTile et un double tampon de B en L1. N96 réduit de 15 à 10 les groupes sur les huit colonnes. La tranche K de L1 passe de 128 à 64 et la bande M de 32 à 16 pour tenir le budget. Le contrôle porte sur l’ensemble de la géométrie. Il ne permet pas de séparer les effets de largeur N, des tranches K et de la bande M.

| Mesure | N64 | N96 |
|---|---:|---:|
| Mémoire nominale de la MemTile avec A | 340 Kio | 402 Kio |
| L1 maximale adressée, buffers et pile | 47 196 octets | 43 868 octets |
| Descripteurs de chargement B au Shim | 120 | 80 |
| Taille de transaction | 29 968 octets | 24 048 octets |
| Médiane murale, 400 appels par bras | 994,442 µs | 1 139,480 µs |
| P95 mural | 1 067,603 µs | 1 167,875 µs |
| Médianes HRX des deux passages | 743,493 / 750,787 µs | 891,056 / 896,406 µs |
| TFLOPS utiles, moyenne des deux médianes HRX | 15,46 | 12,92 |
| TFLOPS utiles, temps mural | 11,62 | 10,14 |

N96 ajoute 145 µs au temps mural médian. Les 3 932 160 mots BF16, y compris les sorties paddées, concordent après remise en ordre. La L2 relative face au produit FP32 des opérandes BF16 vaut 0,22687 %. Les packs, le contrôle NumPy et la remise en ordre restent hors du chronométrage. Résultat de projection sur une capture. Aucun débit d’Olala complet ni cycle AIE2P actif n’en est déduit.

```bash
IRON_HRX_TIMEOUT=8 bash scripts/xdna-hardware-audit-job.sh --flm-native-a --pair-streams --n96 \
  --capture .work/results/flm-shared-expert/routes-m512/m_00_00_in.bin \
  --model .work/models/Olala-v1.0-mini-7A1B-bf16.gguf
```

Le journal de la comparaison est `.work/results/xdna-hardware.RzwXXxVB`. Le délai HRX de huit secondes active un thread d’attente dans les deux bras. Le temps HRX couvre la soumission et l’attente côté hôte. Le JSON d’origine répète sur les deux lignes le coût de préparation du candidat. Le banc mesure désormais ces coûts séparément. `kernels.jsonl` consigne les empreintes des artefacts au moment des mesures. Une compilation ultérieure a réécrit le chemin de cache du XCLBIN N64. L’empreinte au moment du banc reste celle du journal. Les empreintes des deux transactions et de l’image N96 ont été revérifiées.

## Anticiper le groupe suivant avec deux banques B

Le contrôle à trois panneaux K512 recharge chaque slot après le dernier M qui le consomme. Six slots permettent d’amorcer la lecture du groupe N suivant avant la libération du premier slot courant. Le budget nominal par MemTile avec A est de **448 Kio**. Les deux images compilées conservent les mêmes instructions de calcul Peano après normalisation des noms de symboles.

Un premier essai avec les poids regroupés en un flux contigu par colonne ne termine pas la chauffe. Avec le transfert par groupe du témoin historique, le contrôle à trois slots termine ses 200 appels, puis le candidat à six slots dépasse le délai HRX dès sa première chauffe. Pour traiter 15 groupes, une chaîne unique couvrant des triples de groupes demande 27 descripteurs dynamiques par MemTile et l’abaissement n’en dispose que de 24. La variante qui émet la chaîne du groupe impair à la fin compile. Le témoin termine et le candidat bloque encore à la première chauffe. Le dépassement du budget statique est établi pour la chaîne triple. La cause du blocage après abaissement reste ouverte.

Les journaux sont conservés dans `.work/results/xdna-hardware.QDPY9Z8Y`, `RABerCC0`, `bKDQJGap` et `pANPNpWF` avec le même préfixe. La double banque ne fournit aucun résultat chronométrable. Ses sources sont archivées sous `.work/results/xdna-hardware.pANPNpWF/source`. N64 à trois slots conserve la référence de ce banc et le PDI résident 8/24 natif M512 conserve la référence du mixer Olala.

**English summary.** On the real Olala Wi M512 projection using all 32 compute tiles, the N96 EBS8 layout cuts the number of N groups from 15 to 10 but takes 145 µs longer than N64 in the matched ABBA. All BF16 output words match. The six-slot weight-bank candidate fits the nominal MemTile capacity. One DMA schedule exceeded the dynamic descriptor budget and the compiled alternatives timed out in warm-up.
