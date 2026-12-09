# Brique native des experts routés BF16

## Hypothèse et périmètre

La couche 0 d’Olala fournit un sous-graphe réel de six experts routés, de la montée à la descente en passant par ReLU². Le prototype reprend le noyau AIE `expert_ffn`, son intermédiaire BF16 en mémoire locale et le runtime HRX. La fusion était déjà acquise. La nouvelle hypothèse porte sur la liaison directe de six tranches d’une archive par couche, dans l’ordre exact de consommation, pour supprimer le rassemblement des poids par l’hôte à chaque pas.

L’export BF16 préserve tous les mots d’origine. Chaque expert occupe 192 enregistrements alignés, montée puis descente, avec en-tête de ligne et de phase. Le manifeste relie les dimensions et empreintes au GGUF source. Le packer vérifie le retour aux mots BF16 de chacun des 256 experts. L’archive pleine occupe 291 Mio et est chargée dans un BO HRX au démarrage. La comparaison porte sur la réutilisation de ce BO à chaud.

Le gain plausible avant mesure était un coût de copie et de publication de l’ordre de quelques centaines de microsecondes par pas par rapport à un chemin avec rassemblement. Le chemin AIE lit 7 151 616 octets logiques de poids par appel dans les deux conditions. Le CPU peut déjà adresser les experts directement, ce qui retire cette économie de la comparaison utile sur Olala complet.

## Krackan

Ubuntu Balanced, NPU Default, compte courant et verrou `.work/results/decode-state.lock`. Douze listes top-6 distinctes et leurs entrées post-mélangeur proviennent de la capture Olala de couche 0. Le banc reconstruit le latent et conserve la même image AIE, le même calcul et le même ordre de routes dans les deux conditions. Trois séquences ABBA donnent 72 mesures par mode NPU, en plus de 12 appels de vérification par mode. Le témoin CPU à un thread utilise le noyau dense BF16 existant sur les mêmes activations et poids, avec 36 mesures.

| Chemin | Médiane | P95 |
|---|---:|---:|
| NPU avec rassemblement et publication du tampon | 639,49 µs | 713,68 µs |
| NPU avec liaison directe | 242,38 µs | 270,90 µs |
| CPU BF16 dense | 148,31 µs | 177,77 µs |

La liaison directe réduit la médiane de **62,1 %** face au témoin avec copie. Les sorties NPU concordent bit à bit pour toutes les routes et exécutions. L’erreur L2 relative maximale face au témoin CPU est de **1,75 %**. La phase de préparation des poids passe de 386,44 à 1,14 µs en médiane. Le résultat démontre la disparition de 7,15 Mo de copie hôte logique par appel et de la publication correspondante. Le trafic DDR physique reste inconnu.

Le NPU direct reste **63,4 % plus lent** que le témoin CPU en médiane. Il devrait encore gagner 94 µs par appel pour l’égaler. Le périmètre chronométré exclut le chargement initial, le routeur, la projection latente amont, la réduction pondérée et l’expert partagé. Il ne représente ni la latence ni l’énergie d’Olala complet. **Abandonner ce déport dans sa forme actuelle.** Conserver la preuve de reconditionnement et de liaison par tranches HRX. Le format testé et exécuté est BF16. Le contrôle négatif arrête la piste avant toute variante Q8_0 ou BFP16 et avant mesure de rendement.

## Reproduction

Exporter le GGUF BF16 officiel, couche 0, puis rejouer la capture historique avec le binaire CPU dense déjà disponible. Utiliser l’accès non privilégié au NPU et les caches sous dépôt. Le journal de référence se trouve dans `.work/results/native-expert.32ZRrJCH/`.

```bash
work="$PWD/.work"
export PYTHONPATH="$work/llama.cpp/gguf-py" OPENBLAS_NUM_THREADS=1
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" NPU_CACHE_HOME="$work/cache/npu"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data" XDG_STATE_HOME="$work/state"
model="$work/models/Olala-v1.0-mini-7A1B-bf16.gguf"
bundle="$work/native-expert/bf16-layer00"
"$work/iron/bin/python" -B scripts/pack-native-expert.py "$model" "$bundle" --layer 0
flock -w 180 "$work/results/decode-state.lock" taskset -c 0 \
  "$work/iron/bin/python" -B scripts/native-expert-replay.py \
  --model "$model" --manifest "$bundle/manifest.json" \
  --capture "$work/results/flm-shared-expert" \
  --cpu-library "$work/results/moe-sparse-down.rhxKEhYS/bench.so"
```

**English summary.** One real Olala BF16 expert layer was repacked bit-for-bit. Direct HRX bindings saved a host staging copy and reduced warm median latency from 639.49 to 242.38 µs, with bit-identical NPU outputs. The matched single-thread CPU control took 148.31 µs. The offload is deferred and the weight archive and binding mechanism remain available for reuse.
