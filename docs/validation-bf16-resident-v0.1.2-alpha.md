# Candidat portable v0.1.2-alpha — mixer BF16 résident 8/24 M512

Sur Krackan, le profil `bf16-resident` charge le GGUF officiel `olala:BF16` et délègue les projections Wi et Wo ainsi que la récurrence du mixer. Les lots GGML éligibles comptent 128, 256 ou 512 tokens. Le lot M512 exécute Wi et Wo à cette taille et avance la récurrence en quatre fenêtres causales M128. Il reprend la combinaison historique `both`, avec liaison directe de la sous-plage du tampon Wi et publication initiale des tampons réutilisés. La correction de phase FP32, l’import et la restitution de l’état récurrent passent par le worker historique et sa boîte d’échange. Les autres opérations et le décodage sont exécutés sur CPU. [Protocole historique](mamba-resident-projections.md)

## Utilisation

Le worker requiert Python 3, NumPy et `ml_dtypes`. Les contrôles utilisent Python 3.14, NumPy 2.5.3 et `ml_dtypes` 0.6.0. Ces deux bibliothèques Python sont des dépendances explicites du seul profil résident et peuvent être installées dans un environnement utilisateur. Les autres profils utilisent leur environnement habituel. [NumPy 2.5.3](https://pypi.org/project/numpy/2.5.3/) · [ml_dtypes 0.6.0](https://pypi.org/project/ml-dtypes/0.6.0/)

```bash
python3 -m venv "$HOME/.local/share/llama-xdna2/resident-venv"
"$HOME/.local/share/llama-xdna2/resident-venv/bin/python" -m pip install --only-binary=:all: numpy==2.5.3 ml_dtypes==0.6.0
export LLAMA_XDNA2_RESIDENT_PYTHON="$HOME/.local/share/llama-xdna2/resident-venv/bin/python"

llama-xdna2 chat olala:BF16 --backend hybrid --npu-profile bf16-resident
llama-xdna2 serve --model olala:BF16 --backend hybrid --npu-profile bf16-resident --port 8080
llama-xdna2 bench --model olala:BF16 --backend hybrid --npu-profile bf16-resident
```

Le préfixe fournit le worker, les liaisons Python et le runtime HRX, le lecteur GGUF, les bibliothèques Olala et l’image avec ses transactions. Le worker emploie les CPU 0, 1, 2 et 4 selon l’affinité historique. Il s’arrête avec le processus d’inférence. Son socket et sa boîte d’échange se trouvent dans un répertoire temporaire privé. Le profil utilise `--ctx-checkpoints 0` pour laisser passer les lots complets. Le contrôle `bench` exige des requêtes du mixer et les compteurs correspondants.

Le pré-empaquetage des poids Wi et Wo est obtenu en mémoire depuis le GGUF officiel avec le code de l’exportateur historique. Les 29 fichiers Wi et les 29 fichiers Wo ont été reproduits octet pour octet. Le démarrage de la première délégation comprend cet empaquetage et la mise en place des tampons.

## Provenance et redistribution

L’[inventaire AIE](portable-resident-aie-provenance.json) relève les huit empreintes des fichiers matériels de l’archive historique. Le PDI est présent une fois dans le XCLBIN et son réassemblage à partir des trois CDO archivés est exact. Les 27 ELF exécutables de tuile utilisent neuf objets déclarés par le compilateur. Les 27 ELF de sondage intermédiaires sont des artefacts de compilation distincts. L’audit a retrouvé les 959 dépendances, avec les copies sources archivées pour les trois fichiers du dépôt ayant évolué depuis la compilation.

La GEMM est compilée depuis `fused_mm_tile.cc` de MLIR-AIE, sous Apache-2.0 avec exception LLVM. Les huit objets Olala sont sous MIT et proviennent des quatre sources de récurrence, de préparation Q/K, de corrélation et de paramètres inventoriées. Les ELF incorporent les démarrages CRT de Peano, ainsi que trois membres compiler-rt de son archive `libclang_rt.builtins.a` (`comparesf2.c`, `muldi3.c` et `mulsf3.c`), sous Apache-2.0 avec exception LLVM. L’audit des sources et des liaisons ne relève aucun objet FastFlowLM propriétaire dans l’image. [Manifeste officiel du SDK 0.1.0](https://github.com/ROCm/FastFlow-SDK/blob/fastflow-sdk-v0.1.0/manifests/versions.toml) · [Conditions officielles des binaires FastFlowLM](https://github.com/ROCm/FastFlowLM)

Le paquet conserve les licences SDK et Olala et ajoute [la notice résidente](portable-resident-notices.txt). Les sources Python du runtime HRX conservent leurs identifiants SPDX Apache-2.0, avec ou sans exception LLVM selon le fichier. Le code d’empaquetage IRON relève d’Apache-2.0, et les sources du lecteur GGUF de MIT. Le paquet n’incorpore ni les distributions NumPy et `ml_dtypes` ni les poids du modèle.

## Contrôles sur Krackan

Les binaires ont été installés dans un préfixe utilisateur vierge sous Bubblewrap. Le réseau extérieur et le dépôt de recherche étaient absents. Seuls le lot, les GGUF et le corpus nécessaires, un environnement Python séparé contenant NumPy et `ml_dtypes`, et les entrées de validation ont été montés. Les vérifications ELF ont retrouvé des chemins relatifs à `$ORIGIN`. Les programmes et binaires n’exposent aucun chemin absolu vers le dépôt de recherche.

Le validateur historique a rejoué deux séquences intercalées de 1 025 tokens à partir de WikiText-2. Les dix rangées de logits FP32 et les six instantanés d’état à 512, 513 et 1 025 tokens sont identiques bit à bit à `.work/mamba-live/runs/xOVztgMh/both-check`. Les compteurs sont identiques, avec 116 appels réussis au mixer sur 29 couches, 464 fenêtres causales, 58 démarrages et 58 imports d’état.

`run` a retrouvé « Camille » au second tour. `chat` et le streaming SSE de `serve` ont répondu « Paris ». Un préremplissage HTTP exact de 512 tokens a généré deux tokens et enregistré 29 appels au mixer et 116 fenêtres causales. Le `bench` court a retrouvé les mêmes compteurs. Le serveur a quitté proprement sur SIGINT et le socket a été supprimé. Avec le NPU masqué, le CPU a répondu et la demande explicite du profil résident a été refusée.

Les contrôles ont retrouvé les compteurs attendus des profils antérieurs. Safe2 donne 29 dispatchs à chacune des capacités 128, 256 et 512. HIGHEST et MEDIUM donnent chacun 29 M512. Qwen3 et Ministral donnent respectivement 28 et 34 M512 pour chacune des projections Q et O.

Les passes sérialisées ont conservé Ubuntu Balanced et NPU Default. Les journaux du noyau n’ont enregistré aucune entrée pendant les contrôles et le taint est resté à zéro. La signature et les empreintes des trois artefacts de v0.1.1-alpha ont été revérifiées.

Le lot local et les journaux sont dans `.work/bf16-resident-v0.1.2-alpha/`. Les fichiers exécutables du lot final sont identiques à ceux de l’installation validée. SHA-256 de l’archive binaire locale `935ff113b84ab52e5d3c0a0954f2f955116d543e9104ceff75ea4f7f7f0d4ca4`.
