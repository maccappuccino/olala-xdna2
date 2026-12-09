# Qwen3 comme témoin Transformer

Une comparaison CPU sur Krackan situe Olala face à un modèle dense de même ordre de grandeur en paramètres actifs. Qwen3-1.7B a 28 couches et une attention GQA à 16 têtes Q et 8 têtes KV. Olala mini 7A1B a 36 couches, dont 29 Mamba-3 et 7 à attention, chacune suivie d’un MoE. Il compte 6,8 milliards de paramètres au total et environ 1 milliard actif par token. Cette différence motive le témoin et empêche d’isoler l’effet de l’architecture à elle seule. [Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B) · [Olala](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B)

## Protocole ciblé

- Même binaire CPU du fork OVH au commit `7c8d1e7d9b1fa76ec29b5cbe11db19c360a6007a`. Six cœurs physiques 0–5, Ubuntu Balanced, zéro couche hors CPU, reconditionnement des poids désactivé, batch et microbatch 512.
- Olala Q8_0 Safe2 officiel SHA-256 `0bb4560fa6800b41d16a15507ad1843ca17c0849ce0cc989bca337dcf55136d7`. Qwen3-1.7B Q8_0 officiel SHA-256 `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a`. Les deux fichiers portent l’étiquette Q8_0 et leurs recettes de quantification restent propres à chaque éditeur. [GGUF Olala](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF) · [GGUF Qwen épinglé](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/blob/90862c4b9d2787eaed51d12237eafdfe7c5f6077/Qwen3-1.7B-Q8_0.gguf)
- Ordre Olala–Qwen–Qwen–Olala. Trois répétitions par processus et par charge, six échantillons par modèle pour chaque ligne. Les charges sont les tokens générés par `llama-bench` pour chaque modèle. Un budget identique en tokens couvre des vocabulaires distincts.
- Les deux mesures sont 512 tokens de préremplissage seul et 512 + 32 tokens de débit combiné. Le protocole ne prélève pas d’énergie, de qualité de génération ou de latence par token de décodage. Aucun réglage propre à Qwen n’a été effectué. [Lanceur](../scripts/alpha-qwen-control.sh)

## Résultats

| Charge CPU | Olala Q8_0 Safe2, médiane (min–max) | Qwen3-1.7B Q8_0, médiane (min–max) |
|---|---:|---:|
| Préremplissage 512 | **270,42** (267,12–278,30) t/s | **232,17** (231,34–232,64) t/s |
| Préremplissage 512 + génération 32 | **188,03** (186,99–188,27) t/s | **165,92** (160,76–167,04) t/s |

Olala est plus rapide sur les deux charges CPU choisies. Les nombres caractérisent deux modèles et leurs chemins GGML concrets sur cette machine. Les formats internes, le routage, la taille et la composition des blocs empêchent d’attribuer l’écart à Mamba-3 ou à l’attention seule. La campagne laisse Qwen sans mesure NPU et sans mesure énergétique. Les métriques de Wi sur XDNA 2 restent celles du GEMM d’Olala et sont présentées dans le [dossier v0.1.0-alpha](v0.1.0-alpha.md).

```bash
bash scripts/alpha-qwen-control.sh /path/to/llama-bench /path/to/Qwen3-1.7B-Q8_0.gguf \
  /path/to/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf
```

**English summary.** We compared official Qwen3-1.7B Q8_0 and Olala Q8_0 Safe2 GGUFs with the same six-core CPU binary and an Olala–Qwen–Qwen–Olala order. Median prompt throughput was 270.42 versus 232.17 tokens/s. Combined 512+32 throughput was 188.03 versus 165.92 tokens/s. This fixed CPU workload provides a Transformer reference. It measures neither Qwen NPU performance nor the effect of architecture in isolation.
