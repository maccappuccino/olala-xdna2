# Précision de sortie de Wi INT8 à 32 tuiles

## Conversion sur AIE2P ou à la lecture

Le banc utilise la capture M512 de la couche 0 et l’archive INT8 Olala à échelles FP32 par colonne. La forme est M512 × K1536 × N7680, dont 7 344 sorties utiles. Les deux bras utilisent 32 tuiles M64/N64, K128 en L1 et les mêmes flux A/B. Le poids préparé hors ligne arrive par colonne dans l’ordre des douze panneaux K128. La MemTile conserve et rejoue la fenêtre K1536. Le nouveau contrôle change l’épilogue C et garde ce regroupement DMA acquis.

Le témoin produit BF16 en appliquant les échelles du token et du canal sur AIE2P. Le candidat publie des codes INT16 signés avec décalage de huit bits, arrondi au pair et saturation. Le désassemblage du candidat montre une écriture `vst.srs.2x`. Les objets de mise à jour matricielle, d’initialisation et de conservation des échelles et la transaction ont des empreintes identiques aux témoins. Le format bloqué 8×8 et les 7 864 320 octets de C sont communs. La conversion AVX2 du candidat lit directement ce format, applique les échelles et écrit le panneau BF16 dans l’ordre du mixer. Le témoin débloque C vers le même ordre.

| ABBA, médiane sur 80 appels par bras | Épilogue BF16 | Épilogue INT16, décalage 8 |
|---|---:|---:|
| HRX, soumission et attente | 713,939 µs | 555,201 µs |
| C lisible en mémoire hôte | 790,140 µs | 633,228 µs |
| Déblocage et conversion CPU | 205,111 µs | 476,305 µs |
| Panneau BF16 dans l’ordre du mixer | 996,207 µs | 1 108,616 µs |
| TOPS utiles HRX | 16,18 | 20,81 |
| TOPS utiles jusqu’à C lisible | 14,62 | 18,24 |
| TOPS utiles jusqu’au panneau dans l’ordre du mixer | 11,60 | 10,42 |

La réduction HRX de 159 µs apparaît dans les deux paires. Le coût CPU supplémentaire de 271 µs inverse le gain dans les deux paires. La régression jusqu’au panneau BF16 est de 112 µs (11,3 %). Le contrôle part d’opérandes INT8 préparés. Il inclut la publication de A et l’invalidation de C. La production de A, la correction FP32 des 80 sorties, le calcul du mixer, l’énergie et les cycles AIE2P actifs restent hors de ce périmètre. Les 3 932 160 codes INT16 concordent avec l’oracle d’accumulation et d’arrondi. Le maximum d’écart L2 additionnel sur les branches de projection est de 0,144 % avant RMS, avec zéro saturation. La projection complète représente 11,551 milliards d’opérations utiles. La cible de 30–35 TOPS impose 385–330 µs.

## Précision aux consommateurs

L’oracle hors chronométrage réutilise gains RMS, biais, poids MIMO et biais de pas du GGUF. Il applique à la référence et aux candidats la correction FP32 des 32 angles et des 48 pas. Les écarts ci-dessous isolent l’effet de la sortie compacte face à la même projection W8A8 publiée en BF16. Ils portent sur une capture de 512 tokens, avant mise à jour de la récurrence.

| L2 relative additionnelle | INT16 décalé de 8 | INT8 décalé de 14 |
|---|---:|---:|
| SiLU–MIMO Z | 0,135 % | 2,583 % |
| MIMO V | 0,086 % | 1,360 % |
| B après RMS et gain appris | 0,112 % | 2,381 % |
| C après RMS et gain appris | 0,155 % | 4,122 % |
| B / C après biais par tête | 0,074 / 0,122 % | 1,587 / 3,230 % |
| Coefficient de décroissance | 0,0016 % | 0,0341 % |
| Porte trap | 0,014 % | 0,278 % |
| Codes utiles saturés | 0 | 18 |

INT8 au décalage 13 sature 10 282 valeurs utiles et dégrade notamment V et B. Le décalage 15 supprime la saturation sur cette capture mais augmente l’écart de C après RMS à 8,25 %. La précision utile dépend du consommateur. Les écarts RMS et SiLU–MIMO écartent un décalage INT8 unique pour Wi dans les trois cas étudiés. INT8 intégral diviserait le drain par deux, mais reste un oracle numérique dans cette campagne. Avec les entrées empaquetées actuelles, son trafic logique minimal à 30–35 TOPS serait de 43,9–51,2 Go/s. Pour INT16, cette borne monte à 54,1–63,2 Go/s. Aucune mesure DDR physique n’est tirée de ce budget.

Le résultat INT16 justifie de mesurer la remise à l’échelle au point de consommation si elle évite le panneau BF16 complet et son déblocage. Un autre contrat réel est l’intermédiaire de l’expert partagé 1536→1536→1536. ReLU² est homogène pour les échelles positives. Le carré de l’échelle statique de sortie de la montée peut donc être absorbé dans les lignes correspondantes du poids de descente avant quantification. La requantification du panneau, le remappage N→K et la précision après descente restent à établir. Ce contrat cible deux GEMM réellement consommées et la suppression de leur aller-retour intermédiaire. [Striking the Balance, §4–5](https://arxiv.org/html/2512.13282v1#S5) · [FastTPS, §3.2](https://arxiv.org/html/2607.11211v1#S3.SS2) · [FastFlowLM dans IRON](https://rocm.github.io/FastFlow-SDK/reference/operators/#fastflowlm-ports-ironoperatorsflm) · [Expert partagé Olala](bfp16-fastflowlm.md#branche-dexpert-partagé)

## Reproduction

```bash
mkdir -p .work/int8-consumer
export TMPDIR="$PWD/.work/tmp" OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/.work/bf16-boundary/llama.cpp/gguf-py"
weights=.work/native-int8-layer0
capture=.work/results/flm-shared-expert/routes-m512/m_00_00_in.bin
library=.work/int8-consumer/libolala-int8-consumer.so
g++ -std=c++20 -mavx2 -O3 -fPIC -shared src/mamba_int8_consumer_host.cc -o "$library"
bash scripts/quantized-tile-job.sh --mamba-int8 \
  --olala-weights "$weights" --olala-capture "$capture" \
  --replay-a --replay-b --panel-k 128 --cursor-k --unroll-k --init-panel \
  --early-release --epilogue-probe wider --direct-hrx --publish-output \
  --compare-fixed-output 16 --fixed-shift 8 --consumer-library "$library"
flock -w 120 .work/results/decode-state.lock .work/iron/bin/python -B \
  scripts/mamba-int8-consumer-oracle.py --olala-weights "$weights" --olala-capture "$capture" \
  --model .work/models/Olala-v1.0-mini-7A1B-bf16.gguf
```

Le journal matériel est `.work/results/quantized-tile.fcdYNyFC/tile.json`. Le résultat de l’oracle est `.work/int8-consumer/consumer-oracle-learned.json`.

**English summary.** A fixed INT16 accumulator drain raises the full Olala Wi projection from 16.18 to 20.81 useful HRX TOPS on 32 Krackan tiles, with the same output byte count. Native CPU reconstruction makes the complete boundary slower. The learned consumer oracle rejects a uniform fixed INT8 shift on this capture, especially for RMS-normalized C.
