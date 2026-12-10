# Moteur portable v0.1.1-alpha pour Krackan

Le candidat local est sous `.work/portable-0.1.1-alpha/olala-xdna2-0.1.1-alpha-linux-x86_64-krackan/`. Il contient le CLI, le serveur, leurs bibliothèques communes, le greffon HRX, le runtime AMD et les trois images Safe2. Il attend un GGUF Safe2 fourni explicitement. Conserver les liens SONAME relatifs lors d’une copie du dossier. Le fichier `SHA256SUMS` permet de vérifier ses fichiers depuis la racine du dossier.

```bash
path=/chemin/vers/olala-xdna2-0.1.1-alpha-linux-x86_64-krackan
model=/chemin/vers/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf
"$path/bin/olala" chat --backend cpu --model "$model"
"$path/bin/olala" serve --backend npu --model "$model" -- --port 8080
```

Il est aussi possible de sélectionner `npu` pour le chat et `cpu` pour le serveur. Le serveur écoute sur `127.0.0.1` par défaut. Le modèle de référence, ses métadonnées et le périmètre de l’installation future figurent dans [l’architecture de distribution](distribution-v0.1.1-alpha.md). Le préremplissage Safe2 utilise le NPU sur les lots éligibles de 96 à 512 tokens. La récurrence et le décodage restent sur le CPU.

## Construction et dépendances

Sources du fork OVH au commit `7c8d1e7d9b1fa76ec29b5cbe11db19c360a6007a`. Le [patch figé](../scripts/portable-safe2-olala.patch) correspond au chemin historique `.work/llama.cpp`. Le greffon et ses en-têtes sont tirés de la révision du projet `fe7647125773509eaac76941f2f9c5bb85c49624`. Le CLI, le serveur et le greffon utilisent la même compilation de GGML. GCC 15.2 et CMake 4.2.3 ont construit le candidat. La [recette locale](../scripts/build-portable-safe2.sh) réutilise le fork et les entrées épinglées du dépôt pour la construction, puis assemble le dossier sans y conserver les chemins de ces entrées.

```bash
bash scripts/build-portable-safe2.sh .work/portable-safe2-rebuild
```

La cible est `-march=znver5 -mno-prefetchi -mshstk`, avec `-fcf-protection=full`. Les deux options de correction reproduisent les choix de fonctionnalités du GCC `-march=native` sur le Krackan de référence, y compris la désactivation de PREFETCHI. `GGML_NATIVE=OFF` écarte la sélection implicite à la compilation. Le désassemblage de `libggml-cpu.so.0` retrouve les mêmes nombres qu’avec le CLI historique, **1 307 instructions VNNI, 106 instructions BF16 et 19 845 instructions utilisant ZMM** selon le filtre de la campagne. Ce contrôle confirme leur présence et leur nombre dans la bibliothèque. La section `.text` CPU n’est pas identique et aucune comparaison de débit n’a été effectuée. Les images AIE et transactions sont conservées octet pour octet.

Les exécutables et les bibliothèques privées utilisent `$ORIGIN` et `$ORIGIN/../lib`. Le greffon utilise `$ORIGIN`. La fermeture ELF résolue sur Ubuntu 26.04 comprend le chargeur x86_64, glibc (`libc`, `libm`, `libdl`, `libpthread`), `libstdc++.so.6`, `libgcc_s.so.1` et `libgomp.so.1`. Les symboles requis vont jusqu’à `GLIBC_2.43`, `GLIBCXX_3.4.32` et `CXXABI_1.3.15`. Le lanceur utilise Bash et `realpath` de l’hôte. L’option NPU requiert `amdxdna`, le firmware compatible et l’accès en lecture/écriture au périphérique. HRX est inclus comme `libhrx.so.0`. L’audit de la fermeture des binaires et le contrôle isolé confirment l’exécution avec ces bibliothèques, sans SDK de compilation dans la vue du processus. OpenSSL est désactivé dans ce build du serveur local. Ni les poids ni le firmware ne font partie du dossier.

## Origine et droits des programmes Safe2

Les XCLBIN et transactions des formes M128, M256 et M512 correspondent exactement aux trois répertoires de compilation archivés `94bee5e40098b6ddc5a8bd26`, `7f0e9aa453a0569a4af15916` et `f7428b434892e1594975d7df` sous `.work/cache/npu/`. Leur section `AIE_PARTITION` porte une PDI embarquée. La réexécution hors matériel de Bootgen sur les trois CDO archivées (code, initialisation, activation) restitue chaque PDI à l’octet près. Aucune section de firmware de démarrage indépendant ni image FastFlowLM ne figure dans ces conteneurs. Les transactions sont celles générées par le graphe MLIR-AIE, et les sections restantes décrivent la topologie, l’interface et la connectivité. [Chaîne de compilation MLIR-AIE](https://github.com/Xilinx/mlir-aie/blob/main/programming_guide/compilation_stages.md)

Les 96 ELF de tuiles archivés, 32 par forme, ont été vérifiés avec leurs scripts de lien et leurs tables de symboles. Ils contiennent les trois objets issus de `mm.cc`, `zero.cc` et `cast_f32_bf16.cc`, le corps généré par MLIR-AIE et le démarrage Peano `crt0.o`/`crt1.o` (`__start` et `_main_init`). Les tables ne présentent aucun autre contributeur identifié ni symbole non résolu attribuable à une bibliothèque externe. Les 943 entrées de dépendances de chaque build, soit 2 829 vérifications dont des en-têtes communs, concordent avec les SHA-256 archivés. Le paquet inclut l’inventaire des objets, sources, CRT, CDO, PDI et ELF. [Inventaire](portable-safe2-aie-provenance.json) · [Sources de calcul MLIR-AIE](https://github.com/Xilinx/mlir-aie/tree/e5a3fa14879d2049295e2baff02fcc6a82697e73) · [Démarrage Peano `crt0`](https://github.com/Xilinx/llvm-aie/blob/4f5df13df8199bc73bd955e0ef9e966303f8f23a/libc/startup/baremetal/aie2/crt0.S) · [Démarrage Peano `crt1`](https://github.com/Xilinx/llvm-aie/blob/4f5df13df8199bc73bd955e0ef9e966303f8f23a/libc/startup/baremetal/aie2/crt1.cc)

Les sources GEMM MLIR-AIE et les deux sources de démarrage Peano épinglées déclarent **Apache-2.0 avec exception LLVM**. Les en-têtes AIE API et la bibliothèque aie-runtime qui génère les CDO portent des notices MIT. Le graphe d’opérateur IRON épinglé est sous Apache-2.0. Bootgen et xclbinutil sont des outils de production des conteneurs. Les notices fournies par les paquets exacts sont conservées dans `share/olala/licenses/`. Le projet et le fork conservent leurs licences MIT, avec la notice JSON du fork. Le `libhrx.so.0` est le fichier AMD intact, sous Apache-2.0 avec exception LLVM d’après sa notice SDK. La redistribution binaire est permise par les licences identifiées, avec conservation des licences et attributions applicables et indication des modifications. Aucun précompilé FastFlowLM soumis à sa licence binaire distincte n’est inclus. [Licence Apache](https://www.apache.org/licenses/LICENSE-2.0) · [Révisions du SDK 0.1.0](https://github.com/ROCm/FastFlow-SDK/blob/fastflow-sdk-v0.1.0/manifests/versions.toml)

## Contrôles fonctionnels

Deux copies exposées à des chemins distincts dans des espaces de montage et de réseau isolés. Chaque processus voyait uniquement le dossier candidat, le GGUF monté séparément, les bibliothèques système et le périphérique NPU. Le dépôt de recherche et les PATH de compilation étaient absents.

| Emplacement | Contrôle CPU | Contrôle NPU |
|---|---|---|
| `/release-a` | Le CLI répond « La capitale de la France est Paris. » | Le serveur termine trois requêtes de deux tokens. Les entrées ont exactement 128, 256 et 512 tokens. Le greffon compte 29 dispatchs dans chacune des trois formes. |
| `/opt/Olala B` | Le serveur HTTP termine la requête de sept tokens d’entrée en générant ` Paris.` | Le CLI hybride répond « La capitale de la France est Paris. ». Il compte 29 dispatchs M512 et 29 M256 sur l’historique rendu. |

Le verrou matériel a couvert la séquence. Ubuntu Balanced et NPU Default ont été vérifiés avant et après. Le taint noyau est resté à zéro et aucune nouvelle entrée noyau n’apparaît après le curseur initial au terme des contrôles. Les résultats sont dans `.work/portable-0.1.1-alpha/check/results/`. Les comparaisons de PDI sont dans `.work/portable-0.1.1-alpha/aie-audit/`. Le périmètre validé est Ubuntu 26.04 x86_64 sur Ryzen AI 5 340 Krackan, noyau `7.0.0-48-generic`. Il s’agit d’un contrôle ciblé et non d’une nouvelle campagne d’évaluation fonctionnelle.

**English summary.** The local candidate combines CLI, HTTP server and one matching Safe2 HRX plug-in. It uses a fixed Krackan CPU target and relative ELF lookup paths. Both frontends and both backends passed short checks across two isolated locations with no build tree visible. All three archived AIE images and transactions were kept unchanged, with the original PDIs reproduced from their CDO files and the linked AIE objects traced to their source and notices.
