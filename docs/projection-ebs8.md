# Production anticipée de A en BFP16 EBS8

Le [contrôle hôte natif](methodologie-bancs-natifs.md#préparation-ebs8-native) remplace le coût NumPy comme référence de préparation. Les mesures de projection à BO préparés restent applicables à leur périmètre.

## Vérification de la progression de C

Le contrôle N64 groupé conservé dans `.work/cache/npu/a424749d33d4645d400a1a6f/` arme les 16 voies de sortie avant le premier A/B. Une tâche shim par voie parcourt les 15 groupes N, puis les attentes de C terminent la transaction. Le placement abaissé montre des descripteurs circulaires en MemTile et des verrous de production et de consommation propres à C. Sur la première voie, le MM2S enchaîne les descripteurs 28, 29, 30, 31 puis revient à 28. Cette progression est indépendante à l’échelle des crédits locaux. Les ports et le service DDR restent partagés. Le contrôle historique prend 816,874 µs sans MAC et 967,107 µs avec calcul. La reproduction de cet anneau seule est écartée. [Générateur du contrôle](../scripts/flm-pack-a-l1.py) · [Mesures historiques](bfp16-fastflowlm.md#sortie-segmentée-à-n64)

## Hypothèse EBS8

Produire les groupes de huit valeurs EBS8 avant l’entrée dans le graphe, les rejouer en MemTile et les livrer au noyau sans matérialisation BF16 ni conversion A dans la boucle matricielle. Le modèle public FastFlowLM encode A en ordre de consommation et utilise un flux de chargement pour A et un pour B. Le prototype reprend cette organisation et l’arrondi au pair avec report d’exposant du packer Gemma3 public. Les octets de poids B doivent rester identiques modulo permutation. Les groupes et les résultats sont comparés au chemin témoin avant d’interpréter un changement de cadence.

À M512, A représente 1 572 864 octets BF16 et 884 736 octets EBS8. La différence de 688 128 octets explique à elle seule une économie théorique de 11 à 23 µs à 60–30 Go/s. La capacité nominale libérée sur chaque MemTile propriétaire de A est de 168 Kio. Une amélioration d’environ 100 µs par projection serait utile au criblage matériel. Répliquée sur les 29 projections d’un préremplissage de 512 tokens, elle retirerait au maximum 2,9 ms si elle était entièrement exposée, avant le coût du packer. Le contrôle préserve la forme et l’arithmétique et chronomètre séparément la préparation hôte.

## Première variante à quatre lecteurs

Sur Krackan, le contrôle ABBA M512/N64 recharge une capture réelle de couche 0 et les poids Olala BF16 empaquetés avec la recette BFP16 de référence. Les deux chemins produisent les mêmes 3 932 160 mots BF16 bit à bit. Le contrôle utilise 1 024,279 µs contre 2 551,145 µs avec quatre lecteurs de flux, soit 11,277 contre 4,528 TFLOPS utiles. Les trois slots B restent utilisés. Le packer NumPy ajoute 5,685 ms depuis une entrée BF16 déjà réordonnée, hors publication du BO. Ce coût documente le prototype hôte. Le désassemblage du noyau à quatre lecteurs montre des sauvegardes et rechargements des registres FIFO sur la pile dans la boucle interne. Le chemin AIE2P dispose de deux FIFO matériels. La variante à quatre lecteurs est écartée. Journal `.work/results/xdna-hardware.hpjvf96L/`.

## Deux flux interlacés

L’interlacement des paires A et B dans l’ordre des pops conserve tous les octets de poids. Le noyau utilise un lecteur pour A et un pour B, sur le modèle du FastFlowLM public. Sur un cœur désassemblé, les sauvegardes et rechargements de registres FIFO vers la pile disparaissent du corps de `k_step`. La comparaison appariée sur la capture réelle conserve tous les mots de sortie bit à bit. N64 utilise toujours trois slots B et 16 Kio de sortie par colonne.

| M512/N64 | Latence médiane | P95 | TFLOPS utiles | Débit de service logique |
|---|---:|---:|---:|---:|
| A BF16 | 958,112 µs | 1 431,85 µs | 12,056 | 23,70 Go/s |
| A EBS8, deux flux | 952,103 µs | 979,39 µs | 12,132 | 23,13 Go/s |

La médiane gagne 0,63 % avec A pré-empaqueté. Le P95 s’améliore dans cette série avec dispersion du témoin. Le service logique divise les octets minimaux A+B+C par la durée. Il ne mesure pas les transactions DDR ni le chevauchement effectif. La préparation NumPy ajoute 5,716 ms et la permutation de B coûte 2,377 ms hors ligne. Cette géométrie ne passe pas au banc Olala complet. L’acquis est une liaison EBS8 exacte à deux flux, avec réduction de la résidence A. Journal `.work/results/xdna-hardware.jkKFc9kE/`.

## Utilisation de la capacité libérée à N128

L’image M512/N128 utilise une tranche CT_K64, une bande M16 et deux tampons B en L1. Les MemTiles qui portent A allouent nominalement 216 Kio pour A, 216 Kio pour trois panneaux B et 32 Kio pour C. Le nombre de groupes N passe de 15 à 8. Les 3 932 160 mots BF16, y compris les canaux paddés, sont identiques après remise en ordre. La médiane donne **1 154,634 µs contre 955,702 µs** au témoin BF16/N64 apparié, soit **10,004 contre 12,087 TFLOPS utiles**. Le P95 de 1 200,958 µs reste derrière les 973,898 µs du témoin. Le packer ajoute 6,007 ms avant publication. Le réordonnancement de sortie est hors chronométrage. Ce contrôle tranche sur la combinaison largeur, tranche K et bande M testée. Il ne sépare pas leurs effets. Le P95 BF16 de cette série est également proche des 979,39 µs N64 EBS8 de la série précédente. Le gain de queue attribuable au format reste donc à établir. Journal `.work/results/xdna-hardware.FLkLmuqK/`.

## Contrôle du chemin de données

En M512/N64 sans MAC, les deux images transfèrent et valident la sortie nulle entière. La médiane est de **803,144 µs pour BF16** et **985,301 µs pour EBS8**. Les débits logiques correspondants sont 28,27 et 22,35 Go/s. Les mêmes séquences A/B/C et les trois slots B restent en place dans chaque géométrie. Le passage sans MAC change le rythme des producteurs et le trafic en L1. L’écart avec la projection complète ne peut pas être imputé à une phase de calcul additionnelle. En particulier, le diagnostic EBS8 est plus lent que la projection EBS8 complète de l’autre série. Le recouvrement individuel des DMA et des MAC reste à mesurer par événements, au-delà de la progression par crédits établie statiquement. Journal `.work/results/xdna-hardware.V8GAS0Xs/`.

Le dernier contrôle EBS8 sans MAC compare **704,529 µs avec B et 603,328 µs sans B**, avec sortie nulle intégrale dans les deux cas. Le TXN décodé garde quatre descripteurs A portant 884 736 octets, seize descripteurs C portant 7 864 320 octets et seize attentes. L’option sans B supprime les 120 descripteurs externes B et les descripteurs internes de poids. L’écart de 101,201 µs concerne deux chemins de cadence différents. Il ne chiffre pas le coût propre de B. Le témoin plein partage l’empreinte TXN de la série à 985,301 µs, avec une autre image et un autre passage. Cette dispersion interdit de créditer une économie de temps au seul volume transféré. Journal `.work/results/xdna-hardware.9gJ5pBVO/`.

## Décision validée

Conserver l’encodeur, l’interlacement et la preuve de capacité EBS8 exacte sur Krackan. Écarter les trois géométries mesurées pour l’intégration serveur. Le contrôle sans B permet ponctuellement de passer sous le repère bas de 653 µs en l’absence de MAC. Une intégration Q4_1 garderait un flux B, ajouterait le décompactage partagé et changerait la précision des poids. Le budget actuel ne montre ni un gain assez stable à transporter dans Olala, ni une marge démontrée pour ces deux coûts. Différer le portage Q4_1 jusqu’à un chemin de données stable et un budget apparié du producteur et du consommateur. Aucun résultat de débit, d’énergie ou de qualité sur Olala complet n’est attribué à ces variantes.

## Reproduction

Les contrôles utilisent Ubuntu Balanced et NPU Default et réemploient le verrou de `xdna-hardware-audit-job.sh`. Le modèle officiel et la capture M512 restent dans le dépôt. Les cinq modes se sélectionnent par aucun argument supplémentaire, `--pair-streams`, `--pair-streams --wide`, `--pair-streams --floor` ou `--pair-streams --floor-no-b`.

```bash
export PYTHONPATH="$PWD/.work/llama.cpp/gguf-py"
bash scripts/xdna-hardware-audit-job.sh --flm-native-a --pair-streams \
  --capture .work/results/flm-shared-expert/routes-m512/m_00_00_in.bin \
  --model .work/models/Olala-v1.0-mini-7A1B-bf16.gguf
```

**English summary.** The cached group-drain design already advances C using local credits. Packing A as EBS8 removes 168 KiB per A MemTile and preserves every output word. Pairing A and B into two load streams removes the FIFO spills of the four-stream implementation, but the paired N64 kernel improves median device time by only 0.63% before host packing. N128 fits in SRAM and regresses. Q4_1 and model-level promotion remain deferred.
