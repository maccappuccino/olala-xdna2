# Candidat v0.1.2-alpha — CPU Linux x86-64 générique

Le lot `linux-x86_64-generic` fournit le backend CPU. Il utilise le fork llama.cpp épinglé à `7c8d1e7d9b1fa76ec29b5cbe11db19c360a6007a` et garde le chemin CPU Olala de ce fork. Le moteur commun est compilé avec `-march=x86-64 -mtune=generic` et `GGML_NATIVE=OFF`. `GGML_BACKEND_DL=ON` et `GGML_CPU_ALL_VARIANTS=ON` produisent les 14 modules x86 de la recette amont. Le score de GGML sélectionne le module selon les capacités détectées par le moteur. Le chargement par défaut est limité au répertoire des exécutables du lot. Le lanceur enlève aussi l’éventuel `GGML_BACKEND_PATH` hérité. [Source du fork](https://github.com/OVHai-LLM/llama.cpp)

Le minimum déclaré est Linux x86-64, un montage `/proc`, glibc 2.39, Python 3.12 et les bibliothèques système `libstdc++.so.6`, `libgcc_s.so.1` et `libgomp.so.1`. Le volume de RAM et de disque nécessaires dépend du GGUF et de la fenêtre de contexte. Le paquet générique ne contient ni HRX, ni image AIE, ni worker résident. NumPy et `ml_dtypes` ne sont pas requis. `doctor` indique le module CPU réellement chargé et signale l’indisponibilité du backend NPU. Une demande explicite d’hybride est refusée.

## Installation locale

Exécuter depuis le répertoire où les trois fichiers du lot ont été copiés.

```bash
sha256sum --strict -c SHA256SUMS
read -r digest archive < SHA256SUMS
python3 install-llama-xdna2.py install --archive "$archive" --sha256 "$digest"
export PATH="$HOME/.local/bin:$PATH"

llama-xdna2 doctor
llama-xdna2 model search qwen3
llama-xdna2 run --model /chemin/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf --backend cpu
```

Le même installateur accepte le lot Krackan et le lot générique. Il vérifie que le répertoire racine et le marqueur de distribution concordent avec le manifeste. Utiliser des préfixes différents si les deux variantes doivent rester actives simultanément.

## Réduction de la dépendance glibc

Le binaire et les modules ont été compilés avec GCC/G++ 13.3 dans un environnement utilisateur Ubuntu Base 24.04.5. Le SHA-256 de l’image de base a été vérifié avec le manifeste signé de Canonical. Les paquets de construction ont été téléchargés par APT depuis les index signés Noble, puis extraits dans une racine locale avec `dpkg-deb -x`. Bubblewrap a monté cette racine en lecture seule pour la compilation, avec le réseau isolé. Le paquet final utilise les bibliothèques système de l’hôte et ne distribue pas une copie de glibc. [Images officielles Ubuntu Base 24.04](https://cdimage.ubuntu.com/ubuntu-base/releases/24.04/release/) · [Archive de paquets Ubuntu](https://archive.ubuntu.com/ubuntu/)

L’environnement d’exécution de la validation est une deuxième racine Ubuntu Base avec glibc 2.39 et Python 3.12. Le système hôte reste Krackan, noyau Linux 7.0.0-48-generic. Les commandes de génération courtes sous QEMU utilisateur 8.2.2 emploient la même racine et les binaires installés. Ces essais bornent la qualification aux configurations et modèles effectivement exercés.

## Résultats

| Configuration effectivement exercée | Module sélectionné par GGML | Contrôle |
|---|---|---|
| Krackan physique, espace utilisateur Ubuntu Base 24.04.5, glibc 2.39, périphérique NPU masqué | `libggml-cpu-zen4.so` | Installation, `doctor`, gestionnaire GGUF, `run`, `chat`, `serve` et `bench` |
| QEMU utilisateur `qemu64`, sans AVX | `libggml-cpu-x64.so` | Préremplissage et génération courts sur le GGUF de test Stories15M Q4_0 |
| QEMU utilisateur `Haswell-noTSX`, AVX2, sans AVX-512 | `libggml-cpu-haswell.so` | Préremplissage et génération courts sur Stories15M Q4_0 et Olala Safe2 Q8_0 |

Qwen3 1.7B Q8_0 a conservé le prénom « Camille » au second tour. Olala Safe2 et BF16 ont répondu « Paris » en conversation interactive. Le serveur a fourni un flux SSE valide et appliqué une limite de génération à un token avec le motif d’arrêt `length`. Le `bench` court a restitué les deux mesures attendues. Le gestionnaire a exercé la consultation du catalogue, l’import, la liste et la suppression. Le test HTTP sur localhost a confirmé un téléchargement repris, la vérification d’intégrité et les erreurs de plage et d’empreinte sur un GGUF de test. L’environnement isolé ne contenait ni NumPy ni `ml_dtypes`.

L’audit ELF mesure une exigence de symboles maximale `GLIBC_2.38`, `GLIBCXX_3.4.32`, `CXXABI_1.3.13` et `GOMP_4.5`. Le seuil déclaré reste **glibc 2.39**, la plus ancienne version effectivement exercée, avec une `libstdc++.so.6` fournissant `GLIBCXX_3.4.32`. Les RUNPATH sont relatifs à `$ORIGIN`. Les profils matériels émulés correspondent aux deux lignes QEMU du tableau. Les autres variantes GGML de l’archive, les autres systèmes Linux et les noyaux plus anciens restent hors du périmètre des essais.

Le lot optimisé Krackan et le lot public signé v0.1.1-alpha passent la revérification de leurs empreintes. Le journal noyau n’a enregistré aucune entrée pendant les fenêtres de contrôle. Le nouveau lot et ses journaux sont stockés sous `.work/generic-v0.1.2-alpha/`. SHA-256 de l’archive générique `d5f87c9b13b54dc14a507dd97ba8c08b19b9f595e7f757daad84519dddb2ff0b`.
