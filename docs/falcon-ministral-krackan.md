# Falcon H1R 7B et Ministral 3 8B sur Krackan

Les deux poids officiels sont en GGUF Q8_0. Falcon-H1R combine des blocs Transformer et Mamba-2, avec 44 blocs et le pré-tokeniseur déclaré `falcon-h1`. Ministral 3 8B Instruct utilise le modèle de texte dense du GGUF `mistral3`, avec 34 blocs et le pré-tokeniseur Tekken. Le banc couvre le texte et n’emploie pas le projecteur vision. [Carte Falcon H1R](https://huggingface.co/tiiuae/Falcon-H1R-7B) · [Carte Ministral 3](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512)

## Poids mesurés

| Modèle | Révision du GGUF | SHA-256 | Taille |
|---|---|---|---:|
| Falcon-H1R-7B Q8_0 | `2dc053e015a9e3c5b954aa81e00aaed24bef830f` | `4c96b2ff690766257852dfd51044996521ba0bacaf9939953e5aaabdfd50898a` | 8 069 003 296 octets |
| Ministral-3-8B-Instruct-2512 Q8_0 | `0102285ad796bd99af90f58de616092e5630e970` | `bd0ca58473b64618df4d08c1410cc25c910ca84e647833ebaf099e0fc0523b45` | 9 029 392 800 octets |

Les fichiers contiennent 398 tenseurs Q8_0 et 353 F32 pour Falcon, 240 Q8_0 et 69 F32 pour Ministral. [GGUF TII](https://huggingface.co/tiiuae/Falcon-H1R-7B-GGUF) · [GGUF Mistral](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-GGUF)

## Protocole

Le serveur llama.cpp préparé pour Olala a exécuté un slot HTTP à la fois sur les six cœurs physiques 0 à 5. Le lot et le micro-lot CPU valent 512, le contexte 2 048. L’accélération de couches est désactivée, ainsi que le repacking et la réutilisation de prompt. Ubuntu Balanced et NPU Default ont été lus avant et après le lot. Une requête de chauffe est écartée, puis trois requêtes 512 + 32 sont retenues par modèle avec les mêmes textes synthétiques. Le harnais tronque avec le tokenizer de chaque modèle à 512 IDs. Le débit mixte, la latence et l’énergie couvrent la fenêtre HTTP. Le capteur SoC est intégré à partir des lectures Radeon toutes les 50 ms environ. [Harnais](../scripts/compare-krackan-stream.py) · [Frontières et références](comparaison-olala-qwen3-krackan.md)

Les références Olala et Qwen3 proviennent de leurs séries validées précédentes, avec le même protocole HTTP. La comparaison porte sur des configurations de modèles complètes, avec des architectures, des tokenizers et des budgets de paramètres actifs différents. FastFlowLM 1.0.14 ne déclare pas de paquet Falcon-H1R-7B ou Ministral-3-8B pour XDNA 2 dans le catalogue examiné. [Catalogue FastFlow](https://rocm.github.io/FastFlow-SDK/reference/models/)

## Résultats

| Profil | Prefill t/s | Decode t/s | Mixte HTTP t/s | Tokens/J SoC | J/token | SoC W | TTFT ms | TPOT ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Falcon H1R 7B Q8_0, CPU | 48,30 | 7,18 | 36,47 | 1,11 | 0,8986 | 32,77 | 10602,4 | 139,20 |
| Ministral 3 8B Instruct Q8_0, CPU | 47,36 | 6,86 | 35,48 | 1,08 | 0,9244 | 32,78 | 10811,5 | 145,76 |
| Qwen3 1.7B Q8_0, CPU | 232,60 | 30,62 | 169,18 | 5,65 | 0,1769 | 29,94 | 2202,6 | 32,64 |
| Qwen3 1.7B Q8_0, hybride corrigé | 257,29 | 30,58 | 181,06 | 6,11 | 0,1637 | 29,64 | 1991,6 | 32,67 |
| Olala Safe2, CPU | 263,02 | 32,72 | 187,75 | 6,85 | 0,1459 | 27,44 | 1948,4 | 30,56 |
| Olala Safe2, hybride | 303,10 | 32,72 | 206,01 | 8,23 | 0,1215 | 25,03 | 1690,7 | 30,55 |

Falcon H1R 7B Q8_0, CPU va de 36,46 à 36,47 t/s en mixte, avec Tctl de 53,125 à 56 °C au début des requêtes. Ministral 3 8B Instruct Q8_0, CPU va de 35,43 à 35,50 t/s en mixte, avec Tctl de 51,125 à 52,125 °C au début des requêtes.
Les relevés bruts et les téléchargements sont conservés dans le dossier ignoré `.work/falcon-ministral-control`. Les preuves compactes indiquent les trois requêtes retenues, la chauffe et la provenance exacte des modèles. [Données compactes](falcon-ministral-evidence.json)

## Déport Q/O CPU/NPU

Le contrôle local utilise les mêmes GGUF Q8_0 et le même binaire hôte isolé aux deux extrémités de chaque comparaison. Le greffon HRX convertit les poids et activations en BF16, produit C en BF16 et rend le résultat FP32 au graphe. Il réutilise le GEMM IRON HIGHEST et la publication préalable des 64 premiers octets de C validée sur Qwen3. Le chemin fixe M512 délègue les projections Q/O de l’attention. K, V, l’attention, les FFN, le chemin Mamba-2 de Falcon et le décodage restent sur le CPU. [Construction du greffon isolé](../scripts/build-falcon-ministral-hybrid-probe.py) · [Correction HRX](qwen3-hybride-xdna2.md)

| Modèle | Q (K × N) | O (K × N) |
|---|---:|---:|
| Falcon | 3 072 × 1 536 | 1 536 × 3 072 |
| Ministral | 4 096 × 4 096 | 4 096 × 4 096 |

Le lot CPU puis CPU/NPU par modèle utilise le même verrou, la même affinité et les mêmes règles de chauffe que les témoins historiques. Les passages de validation réutilisent les logits CPU du même modèle sur deux blocs WikiText-2 de 512 tokens, avec vérification de projection à 1 %. La divergence KL et l’accord top-1 se rapportent à cette fenêtre. Les résultats HTTP sont chronométrés sans ce vérificateur.

| Profil apparié | Prefill t/s | Decode t/s | Mixte HTTP t/s | Tokens/J SoC | J/token | SoC W | TTFT ms | TPOT ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Falcon H1R 7B Q8_0, CPU | 48,42 | 7,17 | 36,51 | 1,12 | 0,8965 | 32,76 | 10576,9 | 139,40 |
| Falcon H1R 7B Q8_0, CPU/NPU | 47,65 | 7,19 | 36,11 | 1,10 | 0,9062 | 32,73 | 10747,1 | 138,99 |
| Ministral 3 8B Instruct Q8_0, CPU | 47,32 | 6,87 | 35,48 | 1,08 | 0,9240 | 32,78 | 10820,2 | 145,61 |
| Ministral 3 8B Instruct Q8_0, CPU/NPU | 52,07 | 6,86 | 37,91 | 1,17 | 0,8558 | 32,44 | 9835,6 | 145,73 |

- **Falcon H1R 7B Q8_0**. 88 dispatchs M512 par requête avec la chauffe. Mixte -1,1 %, tokens/J -1,1 % et TTFT +1,6 % face au CPU. L2 échantillonnée maximale de 0,361 %, divergence KL de 0,000476 et accord top-1 de 98,039 %.
- **Ministral 3 8B Instruct Q8_0**. 68 dispatchs M512 par requête avec la chauffe. Mixte +6,9 %, tokens/J +8,0 % et TTFT -9,1 % face au CPU. L2 échantillonnée maximale de 0,395 %, divergence KL de 0,000226 et accord top-1 de 99,412 %.

Les commandes attestées représentent 212,6 milliards de MAC utiles pour Falcon et 584,1 milliards pour Ministral, soit environ 5,8 % et 14,8 % des MAC des projections linéaires sur 512 + 32. Le dénominateur inclut les projections SSM de Falcon et la tête de sortie. Il exclut les produits QK/AV, les récurrences, les conversions et le transport. L’ordre est Falcon CPU, Falcon hybride, Ministral CPU, Ministral hybride. Chaque profil utilise trois requêtes mesurées après chauffe. Les durées et puissances à faible écart sont descriptives.

Le greffon, le harnais et les empreintes des programmes sont documentés dans le [jeu de preuves](falcon-ministral-hybride-evidence.json). Pour reproduire, construire le [greffon isolé](../scripts/build-falcon-ministral-hybrid-probe.py), générer les images avec `--image-only` dans le Python IRON de Krackan, et pointer `LD_LIBRARY_PATH` d’abord sur `.work/falcon-ministral-hybrid/bin`. Le bras hybride fixe `OLALA_XDNA2_ATTN_PREFILL` à `falcon` ou `ministral`, `OLALA_XDNA2_NATIVE_LIBRARY` à la bibliothèque isolée `libolala-attn-control.so`, et `OLALA_XDNA2_NATIVE_PROGRAMS` au dossier `programs` du contrôle. Le bras CPU désactive le premier paramètre. Réserver `OLALA_XDNA2_NATIVE_VERIFY=1` au contrôle numérique et garder le verrou partagé pour les mesures.

**English summary.** Each Falcon H1R 7B and Ministral 3 8B Instruct Q8_0 GGUF was tested on six physical CPU cores with and without M512 Q/O offload. Falcon reached 36.11 mixed tokens/s and 1.10 SoC tokens/J with offload, compared with 36.51 and 1.12 on CPU. Ministral reached 37.91 and 1.17 with offload, compared with 35.48 and 1.08 on CPU. Both arms passed the 1% projection error gate. Decode stayed on CPU.
