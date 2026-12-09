# Qwen3 sur Krackan, contrôle NPU

Ce complément est postérieur au candidat v0.1.0-alpha accepté. L’archive et les résultats de ce candidat restent inchangés. Le [témoin CPU Qwen3](qwen3-temoin.md) reste une comparaison distincte sur les GGUF Q8_0.

La série comparative ultérieure mesure le débit, l’énergie SoC et les latences HTTP avec une chauffe commune et trois répétitions retenues. [Comparaison Olala et Qwen3](comparaison-olala-qwen3-krackan.md)

## Modèle complet dans FastFlowLM

FastFlowLM **1.0.14**, distribué par FastFlow SDK **0.1.0**, charge **qwen3:1.7b** sur Krackan NPU6 avec le backend **flm**. Le tag correspond au paquet **Qwen3-1.7B-NPU2 Q4_1**. Le SHA-256 du fichier model.q4nx est **b1c1fe9d6c4a6d0ceab667b4971dd22f372abc8d320b5b58f861ac74736cb157**. Le serveur journalise le chargement du paquet, le verrou NPU et les deux phases. Le mode Default est identique avant et après. L’avertissement de limite memlock n’a pas bloqué les requêtes. [Catalogue du SDK](https://rocm.github.io/FastFlow-SDK/reference/models/) · [Paquet NPU2](https://huggingface.co/FastFlowLM/Qwen3-1.7B-NPU2)

Une requête de chauffe de 20 + 2 tokens, puis deux prompts de synthèse distincts, utilisent /v1/completions, un contexte de 2 048 et une limite de 32 tokens générés. Les deux requêtes mesurées ont zéro token réutilisé depuis le cache.

| Charge | Préremplissage | Décodage | Requête complète | Débit HTTP combiné |
|---|---:|---:|---:|---:|
| 512 + 32 | 854,98 t/s | 47,06 t/s | 1,302 s | 417,82 t/s |
| 457 + 32 | 746,12 t/s | 47,11 t/s | 1,313 s | 372,47 t/s |

Chaque ligne correspond à une requête. Le témoin CPU à 165,92 t/s pour 512 + 32 utilise le GGUF Q8_0 avec llama-bench. Le paquet Q4_1, le frontend serveur et les frontières de chronométrage diffèrent. De même, les profils d’Olala sur NPU emploient leurs propres projections et leur propre contrat de calcul. Ces observations établissent deux comportements sur Krackan sans chiffrer un gain d’accélération apparié, l’énergie ou la qualité relative. [Profils Olala et frontières](v0.1.0-alpha.md) · Journaux locaux FLM (journal local `../.work/qwen-npu-review/flm-npu.jsonl`)

La recette qualifiée lance **flm serve qwen3:1.7b --host 127.0.0.1 --backend flm --pmode default --ctx-len 2048** après le téléchargement **flm pull qwen3:1.7b**. Configurer FLM_MODEL_PATH dans le dépôt et réserver le verrou matériel pour les requêtes. Le binaire livré rejette un mode d’alimentation vide et la valeur de backend flm_npu pour cette famille. Le harnais local (journal local `../.work/qwen-npu-review/flm-check.py`) lance le serveur sur la boucle locale, envoie les requêtes et l’arrête.

## Une projection Q réelle avec le noyau INT8 Olala

Le callback d’évaluation disponible dans le fork llama.cpp **7c8d1e7** capture **attn_norm-0** en FP32 sur le modèle Qwen3-1.7B Q8_0 officiel. La capture contient **256 vrais tokens** du début de WikiText-2 raw. Les poids sont le tenseur **blk.0.attn_q.weight** du même GGUF. Le harnais déquantifie le Q8_0 via le lecteur GGUF, puis quantifie A par token et B par canal de sortie, symétriquement sur [−127, 127], selon le contrat d’Olala. Le cas est **M256 × K2048 × N2048**. M256 limite la fenêtre A en MemTile avec K2048 et conserve les 2 048 entrées et sorties. [Configuration Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B/raw/main/config.json) · Capture et rejeu locaux (journal local `../.work/qwen-npu-review/`)

Le générateur IRON existant spécialise **bands-cursor** à cette forme. Les trois objets Peano init/update/final sont **identiques octet pour octet** à ceux de Wi M512. Le PDI de projection propre à la forme Qwen utilise 32 tuiles et produit un INT16 SRS décalé de 8.

| Mesure | Résultat |
|---|---:|
| Dispatch + synchronisation HRX, médiane de 12 appels après 4 chauffes | **188,097 µs** |
| Jusqu’à l’INT16 lisible par le CPU | **206,351 µs** |
| Débit HRX, 2 opérations par MAC, 2 147 483 648 opérations utiles | **11,417 TOPS** |
| Parité face à l’oracle INT8 + SRS | **524 288 codes exacts**, aucune saturation |
| Erreur L2 relative après remise à l’échelle | **1,563 %** face à la projection FP32 utilisant les poids GGUF déquantifiés |

Le résultat sépare le coût du GEMM du packing et de la remise à l’échelle CPU. Son périmètre s’arrête à la projection Q de la couche 0. La Wi d’Olala utilise une autre forme et un autre volume d’opérations. Les TOPS isolés ou groupés de Wi ne sont pas transférables à cette projection. Journal et oracle (journal local `../.work/qwen-npu-review/projection.jsonl`) · [Noyau retenu](../src/mamba_int8_bands.cc)

**English summary.** Qwen3-1.7B Q4_1 ran on Krackan with the FLM 1.0.14 NPU backend. A single uncached 512+32 request reported 854.98 prefill and 47.06 decoding tokens/s. Separately, a Qwen3 layer-0 Q projection used a real captured activation and a Q8_0 GGUF matrix re-quantized to the Olala INT8 contract. The unchanged Peano kernels achieved 11.417 useful TOPS at 256×2048×2048 with exact INT16 output against the integer oracle. The CPU Q8_0, NPU Q4_1 and isolated INT8 GEMM results have different boundaries.

## Compatibilité Q8_0 et témoin CPU Q4_1

**FastFlowLM 1.0.14 sur Krackan ne charge pas directement Qwen3-1.7B en Q8_0.** Le catalogue du SDK 0.1.0 déclare le paquet `qwen3:1.7b` pour AIE2P avec `model.q4nx` et la quantification Q4_1. Le catalogue amont à `ee538b4` garde cette entrée. Parmi 434 branches publiques recensées, les catalogues des branches ciblant Qwen3, les drapeaux Q4NX et MiniCPM Q8_0 ont été lus. Les branches `fix/issue1264-qwen3-think-prefill`, `pressure/issue1264-qwen3`, `fix/devkit-stack-check-q4nx-flags` et `minicpm-v4.7-q80` déclarent toutes Qwen3-1.7B Q4_1. [Catalogue SDK](https://rocm.github.io/FastFlow-SDK/reference/models/) · [Catalogue amont](https://github.com/ROCm/FastFlowLM/blob/ee538b4c8dc65676890bc4ebe9b7eff0d083a795/src/model_list.json)

Le contrôle `flm check <fichier-Q8_0.gguf> --backend flm --pmode default` rejette le fichier comme modèle inconnu. Dans les sources, le chargeur NPU identifie un dossier à partir de `model.q4nx`, `config.json` et du tokenizer. Les XCLBIN livrés pour Qwen3-1.7B NPU2 couvrent l’attention, la déquantification, la couche et le produit matriciel de ce paquet. Le kit source contient des kernels Q8_0 génériques de déquantification, ainsi que des usages Q8_0 pour d’autres familles. Ces kernels ne fournissent aucun graphe complet Qwen3-1.7B configuré en Q8_0 dans les chemins examinés. [Chargeur NPU](https://github.com/ROCm/FastFlowLM/blob/f2122e352775a3f995d644dcac3e6fc028586bcf/src/include/AutoModel/local_model_npu.hpp) · [Kernels du kit FastFlowLM](https://github.com/ROCm/FastFlowLM/tree/f2122e352775a3f995d644dcac3e6fc028586bcf/flm-dev-kit/FLM_Xclbin)

Le convertisseur officiel peut lire un GGUF Q8_0. Sa configuration Qwen3 fixe `default_tensor_type` à Q4_1 et un empaquetage par blocs 32 × 256. Les projections Q8_0 sont déquantifiées puis requantifiées vers le format cible. Le GGUF Q8_0 sert donc de source à une conversion Q4NX. Cette conversion ne conserve pas le Q8_0 à l’exécution. [Configuration Qwen3](https://github.com/ROCm/FLM_Q4NX_Converter/blob/19f74589ca6bf756f81eea1818f9aecaf70109c4/configs/qwen3.json) · [Conversion des formats GGUF](https://github.com/ROCm/FLM_Q4NX_Converter#converting-from-other-quantization-formats)

Le témoin CPU utilise `unsloth/Qwen3-1.7B-GGUF`, révision `d7f544eead698dbd1f15126ef60b45a1e1933222`, fichier `Qwen3-1.7B-Q4_1.gguf`, SHA-256 `3f6d4269abd6e61cda9962b0363f7ddc06f1186f27baa9c9e51d3dd309b02146`. Le GGUF contient 196 tenseurs Q4_1, 113 F32 et un embedding Q6_K. Le paquet NPU2 utilise notamment un embedding BF16 et des projections Q4_1 dans un empaquetage Q4NX distinct. Le type nominal des projections concorde. Le contenu des poids, les embeddings, les frontends et les conditions thermiques diffèrent. [GGUF Unsloth](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/blob/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q4_1.gguf)

Le CPU Q4_1 atteint **118,88 t/s** en préremplissage, **40,20 t/s** en décodage, **107,10 t/s** en mixte, **4 308 ms** de TTFT et **2,97 tokens/J** à **35,95 W** SoC. Le paquet FastFlowLM Q4_1 mesuré dans la série précédente atteint **3,84×** son débit mixte et **15,81×** ses tokens/J. Le contrôle utilise le même serveur GGML épinglé à six cœurs et les mêmes options que le Q8_0 CPU, dont `--no-repack`. Les ratios caractérisent les configurations effectivement testées. [Tableaux et protocole](comparaison-olala-qwen3-krackan.md) · [Mesures compactes](comparaison-krackan-evidence.json)
