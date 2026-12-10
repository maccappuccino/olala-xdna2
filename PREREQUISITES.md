# Prérequis et installation

## Distribution CPU générique v0.1.2-alpha

Le lot `linux-x86_64-generic` requiert Linux x86-64, glibc 2.39 ou plus récente, le chargeur ELF x86-64, un montage `/proc`, Python 3.12 vérifié, `libstdc++.so.6` avec `GLIBCXX_3.4.32`, `libgcc_s.so.1` et `libgomp.so.1`. GGML choisit le module CPU au démarrage. HRX, XDNA2, NumPy et `ml_dtypes` ne sont pas requis. [Installation et configurations testées](docs/validation-cpu-generic-v0.1.2-alpha.md)

**English.** The generic CPU bundle was tested with Ubuntu Base 24.04.5, glibc 2.39 and Python 3.12. It uses the system C++ and OpenMP runtimes and GGML CPU dispatch. The existing NPU profiles use the separate Krackan bundle.

Le lot CPU/NPU Krackan utilise Ubuntu 26.04, glibc 2.43 et le pilote `amdxdna`. Le profil résident requiert NumPy et `ml_dtypes` dans un environnement Python utilisateur. [Guide d’installation Krackan](README.md#choisir-une-distribution) · [English guide](README.en.md#choose-a-distribution)

Pour reproduire v0.1.0-alpha, commencer par le [dossier historique](docs/v0.1.0-alpha.md#reconstruction-à-partir-des-sources). La construction Wi et le mini-exemple TileControl utilisent le SDK 0.1.0 et ne chargent aucun modèle. Le test Wi historique demande ensuite le GGUF BF16 officiel, le corpus brut et le module GGUF Python du fork OVH. Le checkout de validation utilise Python 3.14.4, NumPy 2.5.3 et ml_dtypes 0.6.0 dans l’environnement SDK du dépôt. [Third-party notices](THIRD_PARTY_NOTICES.md)

## Socle déjà présent sur la cible

Ubuntu 26.04.1 LTS x86-64, GCC/G++ 15.2, GNU Make, Git, wget, tar, zstd, dpkg-deb et Python 3.14.4. Le profil CPU utilise le fork OVH et un fichier GGUF de 6,9 Go.

Le rejeu expérimental SiLU–MIMO AVX-512 utilise GCC 15.2, les extensions AVX512F/BW/VL de Krackan et `libmvec` de glibc 2.43. La dépendance s'active seulement à la compilation de cette variante. [Protocole AVX-512](docs/mamba-bc-local-aie.md#silumimo-en-avx-512-sur-zen-5)

Pour Vulkan, la cible possède déjà `amdgpu`, Mesa Vulkan `26.2.4-1ubuntu1~26.04.1` et le chargeur `libvulkan1 1.4.341.0-1`. Le NPU a été vérifié avec `amdxdna` et le firmware `1.1.2.64` sur les noyaux `7.0.0-30-generic` puis `7.0.0-44-generic`. AMD a qualifié Krackan avec ce firmware sous `7.0.0-34-generic`. [Qualification AMD](https://rocm.github.io/FastFlow-SDK/reference/hardware/)

## Accès aux accélérateurs sur l’hôte

Une session isolée peut voir `/sys/class/accel/accel0` alors que `/dev/accel/accel0` est absent. Le contrôle doit réussir dans la session qui lance le banc. Sur cet hôte, l’exécution autorisée hors sandbox a permis de lancer `fastflow doctor`, `fastflow self-test` et les bancs NPU avec le compte courant. Le self-test de FastFlow SDK 0.1.0 a vérifié la sortie attendue octet pour octet.

Le 8 décembre 2026 sur Krackan, les deux commandes ont renvoyé le code 1 dans la session isolée. HRX a renvoyé le statut 5 (`NOT_FOUND`) pour `/dev/accel/accel0`. La relance non privilégiée hors sandbox, après autorisation technique, a renvoyé le code 0 pour chaque commande. FastFlow a ouvert le nœud en lecture et écriture, les ioctls ont répondu et le self-test a confirmé la sortie exacte. Journaux locaux `.work/results/fastflow-access.2AdoeEaM/` et `.work/results/fastflow-access.l6NkNzvw/`.

**English.** Both diagnostics returned 1 in the sandbox because `/dev/accel/accel0` was absent. The authorized unprivileged host run returned 0 for both. The device opened read/write, diagnostic ioctls responded, and the self-test output matched byte for byte.

Exécuter les commandes avec un compte non privilégié dans une session hôte disposant des accès ci-dessus. Les caches et les fichiers temporaires restent dans le dépôt.

```bash
sdk="$PWD/.work/fastflow/fastflow-sdk-linux-x86_64"
export TMPDIR="$PWD/.work/tmp" XDG_CACHE_HOME="$PWD/.work/cache"
export XDG_CONFIG_HOME="$PWD/.work/config" XDG_DATA_HOME="$PWD/.work/data"
export XDG_STATE_HOME="$PWD/.work/state" NPU_CACHE_HOME="$PWD/.work/cache/npu"
export LD_LIBRARY_PATH="$sdk/lib"
id
ls -l /dev/accel/accel0
python3 -B -c 'import os; fd = os.open("/dev/accel/accel0", os.O_RDWR | os.O_CLOEXEC); os.close(fd)'
"$sdk/bin/fastflow" doctor
doctor_status=$?
"$sdk/bin/fastflow" self-test
self_test_status=$?
printf 'doctor=%s self-test=%s\n' "$doctor_status" "$self_test_status"
```

Le compte courant est membre de `render` (GID 990) sur Krackan. Le nœud `261:0` appartient à `root:render` et l’ouverture `O_RDWR` a réussi. Les deux diagnostics ont renvoyé 0. Journaux `.work/results/fastflow-access.W95sqlpJ/`.

**English.** Run this block in the same authorized host environment used for benchmarks. It records effective group membership, tests an actual read/write open, and collects both diagnostic exit codes.

Le compte qui lance Olala doit pouvoir ouvrir en lecture et écriture les nœuds de l’accélérateur utilisé. Sur le Sapphire Edge IA, le NPU est `/dev/accel/accel0` et la Radeon est `/dev/dri/renderD128`. Ubuntu les expose ici en `0660 root:render`. Une appartenance au groupe `render` prend effet dans une nouvelle session. Un processus déjà démarré conserve ses anciens groupes jusqu’à son redémarrage. Un autre mécanisme d’accès, comme une ACL de session, convient aussi si l’ouverture réussit.

```bash
python3 -B scripts/check-accelerators.py npu
python3 -B scripts/check-accelerators.py igpu
```

Le futur installateur réutilisera ce contrôle avant d’activer un profil accéléré. Il vérifie une ouverture `O_RDWR` réelle et renvoie un code non nul si le périphérique est absent ou inaccessible depuis la session courante. Sur une machine avec une autre numérotation, passer `--accel` ou `--render`. Le test ne modifie aucun groupe et ne nécessite aucun accès accélérateur pour un profil CPU seul.

## Référence CPU

Exécuter depuis la racine du dépôt. Les versions des paquets proviennent de l’index Ubuntu Resolute consulté sur la machine. `apt-get download` télécharge dans le répertoire courant. `dpkg-deb -x` extrait les fichiers sans exécuter les scripts de paquets ni enregistrer les paquets auprès du système. [Archives Ubuntu](https://archive.ubuntu.com/ubuntu/) · [Fork OVH](https://github.com/OVHai-LLM/llama.cpp) · [GGUF OVH](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF)

```bash
set -e
work="$PWD/.work"
mkdir -p "$work"/{apt,tools,tmp,home,cache,models,config,data,state}
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data"
export XDG_STATE_HOME="$work/state"
(
  cd "$work/apt"
  apt-get download cmake=4.2.3-2ubuntu2 cmake-data=4.2.3-2ubuntu2 \
    libjsoncpp26=1.9.6-5 librhash1=1.4.6-1.1 libuv1t64=1.51.0-2ubuntu1
  for package in *.deb; do dpkg-deb -x "$package" "$work/tools"; done
)
export PATH="$work/tools/usr/bin:$PATH"
export LD_LIBRARY_PATH="$work/tools/usr/lib/x86_64-linux-gnu"
cmake --version
git clone https://github.com/OVHai-LLM/llama.cpp.git "$work/llama.cpp"
git -C "$work/llama.cpp" checkout --detach 7c8d1e7d9b1fa76ec29b5cbe11db19c360a6007a
cmake -S "$work/llama.cpp" -B "$work/build-cpu" -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build "$work/build-cpu" -j 6 --target llama-cli llama-bench
model="$work/models/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf"
wget --no-config -c -O "$model" \
  "https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF/resolve/f0bade9a063e59c30c6418b1f1e38700a93fc6c9/${model##*/}"
printf '%s  %s\n' 0bb4560fa6800b41d16a15507ad1843ca17c0849ce0cc989bca337dcf55136d7 "$model" | sha256sum -c -
bash scripts/baseline.sh cpu
```

`llama-cli` démarre un service interne sur la boucle locale. Exécuter les tests de génération dans une session hôte qui permet d’ouvrir un port local. Le contrôle doit réussir dans la session de mesure.

## Dépendances des accélérateurs

### Radeon 840M via Vulkan

Dans le même environnement local, extraire les paquets Ubuntu suivants. `libvulkan-dev` fournit les en-têtes et le lien de développement. `glslc` et `libshaderc1` compilent les shaders. Construire dans un répertoire séparé. La présence d’un périphérique Vulkan matériel et le placement des opérations devront être vérifiés. [Archives Ubuntu](https://archive.ubuntu.com/ubuntu/) · [Backend Vulkan](https://github.com/OVHai-LLM/llama.cpp/tree/main/ggml/src/ggml-vulkan)

```bash
(
  cd "$work/apt"
  apt-get download libvulkan-dev=1.4.341.0-1 glslc=2026.1-1 libshaderc1=2026.1-1 \
    spirv-headers=1.6.1+1.4.341.0-1
  for package in *.deb; do dpkg-deb -x "$package" "$work/tools"; done
)
cmake -S "$work/llama.cpp" -B "$work/build-vulkan" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$work/tools/usr" \
  -DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so.1 \
  -DGGML_VULKAN=ON -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build "$work/build-vulkan" -j 6 --target llama-cli llama-bench
"$work/build-vulkan/bin/llama-cli" --list-devices
bash scripts/baseline.sh vulkan
```

### XDNA 2 via FastFlow SDK

Les bancs TileControl de Wi M512 utilisent le SDK 0.1.0, les outils Peano du SDK, l’IR placé K256 et les trois objets associés. Les entrées locales, empreintes et modes de reconstruction sans exécution figurent dans le [protocole de reproduction](docs/budget-wi-aie2p.md#reproduction).

L’archive autonome AMD 0.1.0 sert à vérifier l’accès et l’exécution d’un programme de test sur le NPU. Le retour de `probe` seul indique la détection. La rubrique NPU du test matériel doit confirmer un dispatch abouti. [Version AMD et sommes de contrôle](https://github.com/ROCm/FastFlow-SDK/releases/tag/fastflow-sdk-v0.1.0)

```bash
mkdir -p "$work/fastflow" "$work/downloads"
(
  cd "$work/downloads"
  release=https://github.com/ROCm/FastFlow-SDK/releases/download/fastflow-sdk-v0.1.0
  wget --no-config "$release/fastflow-sdk-linux-x86_64.tar.zst" "$release/SHA256SUMS"
  awk '$2 ~ /^([*])?fastflow-sdk-linux-x86_64\.tar\.zst$/ {print}' SHA256SUMS | sha256sum --strict -c -
  tar --zstd -xf fastflow-sdk-linux-x86_64.tar.zst -C "$work/fastflow"
)
(
  cd "$work/fastflow/fastflow-sdk-linux-x86_64"
  ./bin/fastflow probe --json
  ./bin/fastflow self-test
)
```

## Installation du profil Safe2 sur XDNA 2

Compiler le moteur hybride, le plugin HRX et les images Mamba en suivant les [étapes IRON](docs/protocoles-experimentaux.md#prototype-olala-hybride) et la [compilation multicouche](docs/protocoles-experimentaux.md#déport-natif-multicouche). Le lanceur utilise XDNA 2 pour les projections Mamba de 96 à 512 tokens, et le CPU pour la récurrence et la génération.

```bash
bash scripts/native-chat.sh --reasoning-effort low
```

## Reproduction des mesures

- [Safe2, qualité, récurrence et dispatchs](docs/protocoles-experimentaux.md#déport-natif-multicouche)
- [Radeon, Vulkan et HIP](docs/protocoles-experimentaux.md#campagne-radeon-expérimentale)
- [Microbancs XDNA 2 et énergie SoC](docs/protocoles-experimentaux.md#essais-xdna-2-isolés)
- [Serveur FastFlowLM et MoE](docs/protocoles-experimentaux.md#backend-serveur-fastflowlm-expérimental)

## Retour arrière de l’installation locale

Les téléchargements, les dépendances extraites et les binaires occupent uniquement `.work/`. Les compilations consomment du CPU et de la mémoire, et les premiers essais réservent de la mémoire pour le modèle. Le retour arrière consiste à supprimer les sous-répertoires locaux liés à l’essai ou `.work/` si aucun résultat ne doit être conservé. Aucune opération système n’est proposée à ce stade.
