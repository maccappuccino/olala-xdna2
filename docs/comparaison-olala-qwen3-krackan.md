# Olala et Qwen3 sur Krackan

Ce complément au candidat v0.1.0-alpha évalue le modèle complet sur une requête 512 + 32 à la fois. Les profils existants d’Olala sont mesurés face à leur CPU avec le même GGUF. Qwen3 est le témoin Transformer. Les deux moteurs chargent des paquets distincts, avec des témoins Q8_0 et Q4_1 sur CPU. [Candidat source](v0.1.0-alpha.md) · [Témoin CPU antérieur](qwen3-temoin.md)

Le [contrôle Qwen3 Q8_0 avec le moteur hybride Olala](qwen3-hybride-xdna2.md) ajoute une paire CPU/NPU sur le même GGUF. Il conserve les mesures FastFlowLM ci-dessous comme référence technique distincte.

Le [complément Falcon H1R et Ministral 3](falcon-ministral-krackan.md) donne deux témoins CPU Q8_0 supplémentaires dans le même protocole.

## Conditions et frontières de mesure

- Sapphire Edge IA, AMD Ryzen AI 5 340 Krackan, Radeon 840M, Ubuntu 26.04, noyau 7.0.0-44-generic, SDK 0.1.0. Balanced et NPU Default ont été lus avant et après le lot. Les processus sont épinglés aux six cœurs physiques 0 à 5. GGML utilise six threads pour chaque phase. FLM peut lancer davantage de threads internes dans ce même masque. Le worker résident est épinglé à 0, 1, 2 et 4, dans la même enveloppe.
- Des créneaux sériels sous `.work/results/decode-state.lock`, un serveur sur la boucle locale à la fois, un slot GGML, contexte 2 048, micro-lot GGML 512. Une requête de chauffe 512 + 32 est écartée pour chaque profil, puis trois requêtes sont retenues, avec deux secondes entre elles. Le capteur Tctl permet de documenter la dispersion thermique réelle. Les profils passent en blocs et leur ordre est conservé dans les résultats. Le nombre de répétitions couvre une comparaison ciblée sans mesurer les effets d’ordre.
- Les quatre prompts synthétiques partent de la même phrase avec un premier mot distinct. GGML reçoit les 512 premiers IDs de son tokenizer à partir d’une version prolongée du texte et désactive la réutilisation de prompt. Le texte brut envoyé à FLM donne 512 tokens dans ses compteurs. Le même texte brut donne 499 tokens dans le contrôle de tokenisation du serveur Qwen GGUF. Le budget de tokens est commun et les IDs et le format du prompt diffèrent entre moteurs. Tous les échantillons retenus comptent 512 tokens de prompt évalués et 32 tokens générés sans réutilisation.
- Préremplissage et décodage sont les débits de phase du serveur. Le débit mixte vaut 544 divisé par la durée HTTP jusqu’à la fin du flux. Le TTFT va de l’envoi à la première sortie de génération observée. TPOT vaut le temps entre première et dernière sorties divisé par 31. FastFlowLM expose des morceaux de texte UTF-8. Chaque requête retenue contient 32 morceaux non vides et son TPOT reflète leur cadence. Les débits de phase et les latences HTTP conservent leurs frontières propres.
- Le capteur SoC est `power1_input` du pilote Radeon pour `renderD128`. Il est lu toutes les 50 ms environ et intégré par trapèzes sur la fenêtre HTTP, avec interpolation aux bornes et sans soustraction du repos. Les 544 tokens sont comptés pour les ratios énergie. La puissance affichée est la moyenne temporelle sur la requête. Le capteur ne ventile pas les blocs du SoC et sa cadence matérielle interne est distincte de celle des lectures. Les résultats sont les médianes de trois requêtes, calculées sur chaque grandeur. Les gains sont des rapports de médianes.

## Profils et poids

| Modèle | Paramètres et tokenizer | Backend |
|---|---|---|
| Qwen3-1.7B Q8_0 ou Q4_1 GGUF | Transformer dense de 1,7 milliard de paramètres, 28 couches, BPE Qwen du GGUF | Serveur du fork llama.cpp sur CPU |
| Qwen3-1.7B NPU2 Q4_1 | Même famille dense et même échelle de paramètres, BPE du paquet NPU2 et traitement propre au frontend | FastFlowLM 1.0.14, backend `flm` sur XDNA 2, service hôte sur CPU |
| Olala mini 7A1B Safe2 | 6,8 milliards de paramètres, environ 1 milliard actif par token. 29 couches Mamba-3 et 7 à attention, MoE. Tokenizer BPE du GGUF Olala. Safe2 combine principalement Q8_0 et des tenseurs sensibles de précision supérieure. | CPU GGML, ou 29 projections d’entrée Mamba sur XDNA 2 en préremplissage, avec conversion des poids Q8_0 vers BF16 dans le greffon. Récurrence et génération sur CPU. |
| Olala mini 7A1B BF16 | Même architecture et tokenizer Olala. Même GGUF BF16 pour les profils CPU, IRON, FastFlowLM et résident. | GGML CPU, projections IRON HIGHEST, projections BFP16 FastFlowLM MEDIUM, ou mixer 8/24 avec Wi/Wo M512. Le décodage à un token reste sur CPU. |

[Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B) · [GGUF Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF) · [Qwen3 NPU2](https://huggingface.co/FastFlowLM/Qwen3-1.7B-NPU2) · [Olala](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B) · [Poids et variantes BF16](bfp16-fastflowlm.md)

Les quatre GGUF déclarent `gpt2/qwen2`, 151 936 entrées et les mêmes règles de fusion BPE. Les listes d’entrées et leurs types diffèrent entre Qwen3 et Olala. Au sein de chaque famille, les deux GGUF ont les mêmes listes, types et fusions. Le `tokenizer.json` NPU2 déclare 151 643 entrées BPE, 26 tokens ajoutés et une pré-tokenisation Split puis ByteLevel. Safe2 combine 231 tenseurs Q8_0, 108 BF16, 36 Q6_K et 614 F32. Les compteurs décrivent des tenseurs, avec des tailles différentes. Le GGUF Olala BF16 contient 375 tenseurs BF16 et 614 F32.


Le paquet Q4_1 `.q4nx` dispose du backend `flm` pour Qwen3. Le fork GGML charge les GGUF Q8_0 et Q4_1 sur CPU. La recherche dans les implémentations et les artefacts disponibles ne fournit aucun témoin CPU capable de charger le paquet Q4NX Q4_1 de FastFlowLM. La comparaison Q4_1 rapproche le type des projections, avec des poids empaquetés séparément, des embeddings différents et des entrées traitées par deux frontends. Les ratios historiques face à Q8_0, 2,43× en débit et 8,39× en tokens/J, incluent aussi la différence de quantification. [Compatibilité Q8_0 et provenance du GGUF Q4_1](qwen3-npu-controle.md#compatibilité-q8_0-et-témoin-cpu-q4_1)

AMD documente une variante Qwen3 hybride OGA pour Windows avec partage NPU/iGPU. Son guide Linux décrit le flux LLM NPU seul. [Catalogue AMD](https://ryzenai.docs.amd.com/en/main/llm_list.html) · [OGA](https://ryzenai.docs.amd.com/en/main/hybrid_oga.html) · [Flux Linux](https://ryzenai.docs.amd.com/en/main/linux.html)

## Résultats

† Écart entre deux paquets Qwen3 à projections Q4_1, Q4NX sur NPU et GGUF sur CPU. Les mesures proviennent de deux sessions avec le même protocole. Pour Olala, la référence est le CPU du même GGUF. Les débits, l’énergie et les températures par requête sont disponibles dans la [preuve compacte](comparaison-krackan-evidence.json).

| Profil | Prérempl. t/s | Décodage t/s | Mixte t/s | t/J | J/token | SoC W | TTFT ms | TPOT ms | Mixte/CPU | t/J vs CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 Q8_0 CPU | 232,71 | 30,52 | 169,08 | 5,60 | 0,1786 | 30,00 | 2201,3 | 32,77 | 1,00× | 1,00× |
| Qwen3 Q4_1 CPU | 118,88 | 40,20 | 107,10 | 2,97 | 0,3365 | 35,95 | 4308,1 | 24,86 | 1,00× | 1,00× |
| Qwen3 Q4_1 NPU FastFlowLM | 812,87 | 46,92 | 411,68 | 46,99 | 0,0213 | 8,76 | 633,1 | 22,29 | 3,84×† | 15,81×† |
| Olala Safe2 CPU | 263,02 | 32,72 | 187,75 | 6,85 | 0,1459 | 27,44 | 1948,4 | 30,56 | 1,00× | 1,00× |
| Olala Safe2 hybride | 303,10 | 32,72 | 206,01 | 8,23 | 0,1215 | 25,03 | 1690,7 | 30,55 | 1,10× | 1,20× |
| Olala BF16 CPU | 294,93 | 22,28 | 173,71 | 8,50 | 0,1177 | 20,43 | 1737,9 | 44,89 | 1,00× | 1,00× |
| Olala BF16 IRON HIGHEST | 297,75 | 22,02 | 173,85 | 8,65 | 0,1156 | 20,10 | 1721,6 | 45,37 | 1,00× | 1,02× |
| Olala BF16 FastFlowLM MEDIUM hybride | 343,51 | 22,09 | 188,07 | 9,45 | 0,1058 | 19,88 | 1491,8 | 45,27 | 1,08× | 1,11× |
| Olala BF16 mixer résident 8/24 M512 | 279,87 | 22,08 | 168,19 | 9,97 | 0,1003 | 16,73 | 1830,5 | 45,28 | 0,97× | 1,17× |

| Profil | Prérempl. vs CPU | Décodage vs CPU | Énergie par requête vs CPU | TTFT vs CPU |
|---|---:|---:|---:|---:|
| Qwen3 Q4_1 NPU FastFlowLM † | +583,8 % | +16,7 % | −93,7 % | −85,3 % |
| Olala Safe2 hybride | +15,2 % | +0,01 % | −16,8 % | −13,2 % |
| Olala BF16 IRON HIGHEST | +1,0 % | −1,1 % | −1,8 % | −0,9 % |
| Olala BF16 FastFlowLM MEDIUM hybride | +16,5 % | −0,8 % | −10,1 % | −14,2 % |
| Olala BF16 mixer résident 8/24 M512 | −5,1 % | −0,9 % | −14,8 % | +5,3 % |

Les dispatchs Safe2, IRON et MEDIUM recouvrent chacun 29 couches et 116 appels M512 sur quatre requêtes, chauffe comprise. Le worker résident confirme 116 demandes réussies et 464 fenêtres causales. Les journalisations Qwen attestent le backend et les temps de phase, avec une génération de 32 tokens et zéro préfixe réutilisé. Le Validateur indépendant a recalculé la série initiale de huit profils depuis les journaux bruts. Le témoin Q4_1 ajouté ensuite a été contrôlé par une seconde intégration de ses courbes SoC et par vérification des comptes et des timestamps.

Safe2 et MEDIUM améliorent le débit mixte et les tokens/J face à leur CPU. Le mixer résident consomme moins et perd 3,2 % en débit mixte. Les écarts IRON restent proches de la dispersion de cette série. Tctl au départ des requêtes retenues va de 46,0 à 56,5 °C dans la série initiale et de 61,625 à 62,875 °C dans la session du témoin CPU Q4_1. Sur Olala, la plage est de 46,0 à 52,25 °C. Les mêmes étapes de chauffe n’imposent pas une température isotherme. Ce lot mesure l’inférence et ne compare pas la qualité des textes. Les contrôles existants de qualité Olala restent documentés à part. [Contrôles BF16](bfp16-fastflowlm.md) · [Contrôles du mixer](mamba-resident-projections.md)

## Projection Q réelle et TileControl

La projection Q réelle de la couche 0 de Qwen3 a déjà utilisé le noyau INT8 Olala à M256 × K2048 × N2048. Les 524 288 codes INT16 concordent avec l’oracle. Le dispatch HRX médian est de 188,097 µs, soit 11,417 TOPS utiles. La sortie INT16 est lisible en 206,351 µs. Ce microbanc réutilise les objets Peano validés et une activation issue du modèle Q8_0. Le chemin FastFlowLM Q4_1 sert à la mesure du modèle complet.

Wi Olala reste à **25,433 TOPS utiles isolés** et **30,102 TOPS utiles sur le lot validé** de 20 projections. Les deux résultats utilisent une sortie INT16. La visibilité CPU et la reconstruction BF16 ont leurs propres frontières expérimentales. Les générateurs, l’étalonnage et les exemples TileControl conservent leur documentation dédiée. [Projection Qwen3](qwen3-npu-controle.md) · [Budget Wi](budget-wi-aie2p.md) · [Chapitre TileControl](tilecontrol-aie2p.md)

## Reproduction

Le [harnais HTTP](../scripts/compare-krackan-stream.py) réutilise le client GGML et l’intégration SoC existants. Exécuter depuis la racine du dépôt, avec un dossier de résultats sous `.work`, le verrou matériel acquis par le lanceur et tous les caches sous `.work`. Le serveur se lance avec un port local choisi par le harnais. Les arguments sont le dossier de résultats, le nom du profil, `llama` ou `flm`, puis la commande complète du serveur sans `--port`. Les bases GGUF utilisent `llama-server -t 6 -tb 6 -b 512 -ub 512 -c 2048 -np 1 --device none -ngl 0 -fa on --no-repack --no-warmup --no-context-shift --cache-ram 0 --ctx-checkpoints 0`. L’exécutable et les options sont partagés par les profils GGUF. Les poids et le déport Mamba diffèrent selon le profil.

Pour Qwen NPU, la commande est `taskset -c 0-5 flm serve qwen3:1.7b --host 127.0.0.1 --backend flm --pmode default --ctx-len 2048`. Positionner `FLM_MODEL_PATH` vers le modèle local identifié par l’empreinte du paquet. Pour Olala, reprendre les bibliothèques et PDI déjà préparés par les recettes Safe2, BF16 et mixer. Le profil résident utilise le PDI 8/24 avec projections natives M512, la sous-plage directe du BO Wi et sa publication une fois à la création. [Recette Safe2](../scripts/native-bench.sh) · [Recette BF16](../scripts/bf16-xdna-job.sh) · [Recette mixer](mamba-resident-projections.md) · [Empreintes et paquet Qwen](qwen3-npu-controle.md)
