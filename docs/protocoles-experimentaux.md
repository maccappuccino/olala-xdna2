# Protocoles de reproduction

Exécuter depuis la racine du dépôt. Préparer les dépendances, les chemins locaux et le GGUF de référence selon les [prérequis](../PREREQUISITES.md). Les mesures et décisions passées figurent dans les [archives](history/status-2026-12-08.md).

## Prototype Olala hybride

IRON/MLIR-AIE et Peano compilent le GEMV et HRX l’exécute. Le venv utilise Python 3.14.4. Sur cette installation Ubuntu, `ensurepip` est absent. Le paquet `python3-pip-whl` est extrait localement pour amorcer pip. Le prototype et le test matériel ont fonctionné avec le pilote et le firmware existants et sans paquets Ubuntu XRT. [Installation IRON](https://xilinx.github.io/mlir-aie/latest/installFastFlowSDK/) · [XRT XDNA](https://github.com/amd/xdna-driver)

```bash
(
  cd "$work/apt"
  apt-get download python3-pip-whl=25.1.1+dfsg-1ubuntu2
  dpkg-deb -x python3-pip-whl_25.1.1+dfsg-1ubuntu2_all.deb "$work/tools"
)
python3 -B -m venv --without-pip "$work/iron"
wheel=$(find "$work/tools/usr/share/python-wheels" -name 'pip-*.whl' -print -quit)
export PIP_CACHE_DIR="$work/cache/pip" PIP_CONFIG_FILE=/dev/null PYTHONNOUSERSITE=1
PYTHONPATH="$wheel" "$work/iron/bin/python" -B -m pip --disable-pip-version-check install \
  --only-binary=:all: --extra-index-url https://rocm.github.io/FastFlow-SDK/simple \
  fastflow-sdk-compiler==0.1.0 fastflow-sdk-runtime==0.1.0 fastflow-sdk-ops==0.1.0 \
  PyYAML==6.0.4 tqdm==4.70.1 requests==2.34.2 certifi==2026.11.20 \
  charset_normalizer==3.5.3 idna==3.21 urllib3==2.8.0
export NPU_CACHE_HOME="$work/cache/npu" PYTHONPATH="$work/llama.cpp/gguf-py"
OPENBLAS_NUM_THREADS=1 "$work/iron/bin/python" -B scripts/projection.py "$model"

python3 -B scripts/patch-fork.py
cmake -S "$work/llama.cpp" -B "$work/build-hybrid" -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build "$work/build-hybrid" -j 6 --target llama-cli llama-bench
"$work/iron/bin/python" -B scripts/hybrid.py "$work/build-hybrid/bin/llama-cli" "$model" \
  -t 6 -fa on -nr -c 4096 --reasoning-effort disabled --temp 0 --seed 42 -n 64 -st \
  -p "Quelle est la capitale de la France ?"
```

Le wrapper affiche le nombre de projections terminées. Pour le contrôle CPU apparié, exécuter le même moteur et les mêmes options directement, avec `OLALA_NO_FUSED_MOE=1`, `-m "$model"` et `-ngl 0`. L’extraction du tenseur suppose le GGUF vérifié ci-dessus.

Le chemin expérimental HRX persistant utilise les interfaces Python internes du SDK 0.1.0. Il réutilise le programme compilé et garde les poids BF16 dans un tampon HRX. Le test numérique compare ses sorties à celles de l’opérateur IRON avec des activations différentes, puis mesure la latence. Pour reproduire la comparaison appariée de bout en bout avec huit colonnes AIE, lancer les commandes suivantes depuis une session hôte.

```bash
OPENBLAS_NUM_THREADS=1 "$work/iron/bin/python" -B scripts/projection.py "$model" \
  --columns 8 --persistent-hrx
NPU_COLUMNS=8 NPU_PERSISTENT_HRX=1 bash scripts/hybrid-bench.sh
```

Le profil expérimental de préremplissage envoie uniquement des lots de 128 ou 512 activations de la projection BF16 de la couche 0. Le moteur conserve le calcul CPU pour les autres tailles et pour le décodage.

```bash
OPENBLAS_NUM_THREADS=1 "$work/iron/bin/python" -B scripts/prefill-projection.py "$model" --tokens 128
OPENBLAS_NUM_THREADS=1 "$work/iron/bin/python" -B scripts/prefill-projection.py "$model" --tokens 512
bash scripts/hybrid-bench.sh prefill
```

## Déport natif multicouche

Le plugin C++ charge les programmes compilés par IRON et appelle HRX depuis le moteur. Il utilise un tampon de poids BF16 par couche et réutilise les tampons d’activation et de sortie. Lancer chaque profil avec un seul GGUF par processus. La première utilisation prépare les poids. Pour Mamba, le plugin convertit les poids Q8_0 au chargement du tampon, complète les dimensions pour l’AIE et restitue les dimensions d’origine au graphe.

```bash
sdk="$work/fastflow/fastflow-sdk-linux-x86_64"
g++ -std=c++17 -Wall -Wextra -Werror -O3 -fPIC -shared src/native_hrx.cpp \
  -I"$sdk/include" -I"$work/llama.cpp/ggml/include" \
  -L"$sdk/lib" -L"$work/build-hybrid/bin" \
  -Wl,-rpath,"$sdk/lib:$work/build-hybrid/bin" \
  -lhrx -lggml-base -lggml-cpu -o "$work/libolala-native-mamba.so"
"$work/iron/bin/python" -B scripts/export-projections.py "$work/native-programs-v2"
bash scripts/native-bench.sh latent-decode 0 1 4 12 36
bash scripts/native-bench.sh mamba 0 4 12 36
bash scripts/native-bench.sh mamba-fused 0 4 12 36
OPENBLAS_NUM_THREADS=1 "$work/iron/bin/python" -B scripts/moe-projection.py "$model"
```

Le choix Mamba fusionné réunit les entrées statiques et dynamiques en une seule GEMM. L’état récurrent continue d’être mis à jour par le moteur CPU. Pour une vérification numérique hors chronométrage, lancer le moteur avec les mêmes variables que le profil et `OLALA_XDNA2_NATIVE_VERIFY=1`. Le plugin compare alors des éléments de la projection NPU à une référence en virgule flottante calculée à partir des poids GGUF.

Le lanceur suivant utilise le profil fusionné adaptatif. Le moteur appelle le NPU pour les lots de 96 à 512 tokens et exécute les lots plus courts et le décodage sur CPU.

```bash
bash scripts/native-chat.sh --reasoning-effort low
bash scripts/native-bench.sh mamba-adaptive 0 36
OPENBLAS_NUM_THREADS=1 "$work/iron/bin/python" -B scripts/moe-projection.py --chain "$model"
```

Le profil `combined-prefill` ajoute la projection MoE latente au profil Mamba, avec `combined-reference` comme contrôle apparié. Le plugin permet aussi l’essai `OLALA_XDNA2_ACT_Q8=1 NATIVE_RESULT_SUFFIX=-q8 bash scripts/native-bench.sh mamba-fused 0 36`. Ces deux variantes sont expérimentales. Les résultats sont dans [archive des mesures](history/status-2026-12-08.md).

Le contrôle de qualité compare les logits du même GGUF sur CPU et en hybride avec `llama-perplexity`. Il utilise les huit premiers blocs de 512 tokens de WikiText-2 et conserve les logits CPU encodés dans `.work/results/`. [Corpus utilisé par le script llama.cpp](https://huggingface.co/datasets/ggml-org/ci/blob/main/wikitext-2-raw-v1.zip)

```bash
mkdir -p "$work/corpus"
wget --no-config -O "$work/corpus/wikitext-2-raw-v1.zip" \
  https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
python3 -B -c 'from pathlib import Path; from zipfile import ZipFile; import sys
root = Path(sys.argv[1])
with ZipFile(root / "wikitext-2-raw-v1.zip") as archive:
    (root / "wiki.test.raw").write_bytes(archive.read("wikitext-2-raw/wiki.test.raw"))' "$work/corpus"
cmake --build "$work/build-hybrid" -j 6 --target llama-perplexity
bash scripts/native-quality.sh
```

Les expériences de mouvement des données et de résidence d’état réutilisent FastFlow SDK 0.1.0, les programmes natifs exportés et le même environnement projet. Le banc de tranche Mamba compile son kernel AIE à la première exécution. Le code tiers d’xdna-engine n’est pas requis pour les reproduire. L’option `OLALA_XDNA2_NATIVE_PROFILE=1` affiche quatre temps moyens par dispatch hors chargement des poids. `OLALA_XDNA2_SINGLE_IMAGE=1` force le programme de 512 lignes du profil Mamba fusionné.

```bash
OPENBLAS_NUM_THREADS=1 "$work/iron/bin/python" -B scripts/movement-bench.py \
  "$model" "$work/native-programs-v2"
"$work/iron/bin/python" -B scripts/mamba-state-bench.py
OLALA_XDNA2_NATIVE_PROFILE=1 bash scripts/native-bench.sh mamba-fused 36
```

## Décodage Mamba NPU expérimental

Le décodage Mamba NPU est expérimental et séparé du lanceur de préremplissage validé. Après recompilation du fork patché, compiler le même `src/native_hrx.cpp` avec la commande C++ ci-dessus, en remplaçant le nom du fichier de sortie par `$work/libolala-native-decode.so`. Exporter les programmes et lancer le job depuis l’hôte.

```bash
"$work/iron/bin/python" -B scripts/export-decode-state.py "$work/decode-state-program" --workers 8
"$work/iron/bin/python" -B scripts/export-decode-state.py "$work/decode-state-fanout-16" --workers 16
bash scripts/decode-state-job.sh 0 1 4 36
OLALA_XDNA2_DECODE_PROGRAMS="$work/decode-state-fanout-16" bash scripts/decode-state-job.sh 0 1 4 36
```

Le job sérialise les essais via un verrou local, crée un répertoire de résultats distinct et exige des dispatchs terminés et des réutilisations d’état avant de chronométrer. Il utilise le contrôle d’ouverture du NPU décrit ci-dessus. L’option `OLALA_XDNA2_DECODE_PROFILE=1` affiche en plus les durées moyennes de préparation, d’enregistrement, de soumission, d’attente, d’invalidation et de copie de l’état vers le cache CPU.

Après compilation des profils natif et Vulkan, `bash scripts/accelerator-audit-job.sh` lance les contrôles FastFlow et Vulkan puis rejoue les charges de préremplissage et de génération appariées. Le job exige les compteurs HRX attendus dans les deux journaux Olala. Les mesures et journaux sont conservés dans un nouveau sous-répertoire de `.work/results/`.

### Diagnostic des dispatchs et variantes expérimentales

Depuis le même environnement projet, exporter le contrôle de mouvement avec 16 cœurs et 16 lignes par tranche. Ce contrôle conserve les tailles des tampons et sert uniquement au banc direct. Lancer les mesures depuis une session hôte avec accès aux périphériques, en série avec les autres jobs.

```bash
"$work/iron/bin/python" -B scripts/export-decode-state.py "$work/decode-state-transfer" --workers 16 --movement-only
"$work/iron/bin/python" -B scripts/decode-dispatch-bench.py \
  "$work/decode-state-fanout-16" "$work/decode-state-transfer"
```

Pour tester 32 lignes, associer `--tile-rows 32` à `-DOLALA_DECODE_TILE_ROWS=32` lors de la compilation C++ du plugin. Pour prépondérer les valeurs V côté hôte, associer `--external-gates` à `-DOLALA_DECODE_EXTERNAL_GATES`. L’option `--direct-state` évite la copie de l’état à l’intérieur de la tuile. Elle conserve le format des tampons. Utiliser un répertoire d’export et un nom de plugin distincts par combinaison. Les options de format doivent correspondre entre plugin et export IRON.

```bash
g++ -std=c++17 -Wall -Wextra -Werror -O3 -fPIC -shared -DOLALA_DECODE_EXTERNAL_GATES src/native_hrx.cpp \
  -I"$sdk/include" -I"$work/llama.cpp/ggml/include" \
  -L"$sdk/lib" -L"$work/build-hybrid/bin" \
  -Wl,-rpath,"$sdk/lib:$work/build-hybrid/bin" \
  -lhrx -lggml-base -lggml-cpu -o "$work/libolala-decode-host-gates.so"
"$work/iron/bin/python" -B scripts/export-decode-state.py "$work/decode-state-host-gates" --workers 16 --external-gates
OLALA_XDNA2_NATIVE_LIBRARY="$work/libolala-decode-host-gates.so" \
  OLALA_XDNA2_DECODE_PROGRAMS="$work/decode-state-host-gates" \
  OLALA_XDNA2_DECODE_PROFILE=1 DECODE_TOKENS=12 REPEATS=3 \
  bash scripts/decode-state-job.sh 0 36
```

Pour la comparaison Radeon, relancer `python3 -B scripts/patch-fork.py` puis recompiler `llama-bench` dans `$work/build-vulkan`. Le job `bash scripts/mixed-device-job.sh` compare le placement de couches sur CPU et Vulkan avec et sans préremplissage NPU sur les couches CPU. Il vérifie les deux périphériques et exige des dispatchs NPU terminés. Les sources, le SDK et les programmes sont les mêmes que pour les profils CPU, Vulkan et NPU ci-dessus. `VULKAN_NO_HOST=1 bash scripts/mixed-device-job.sh 4 12 24` teste le placement avec désactivation du tampon hôte fourni par Vulkan.

Pour reproduire le contrôle des logits du décodeur sur un bloc WikiText-2, utiliser le corpus et le binaire `llama-perplexity` préparés plus haut. Compiler le plugin avec les deux macros `-DOLALA_DECODE_EXTERNAL_GATES -DOLALA_DECODE_TILE_ROWS=32` et exporter le graphe avec `--workers 16 --external-gates --direct-state --tile-rows 32`. Les chemins ci-dessous supposent les noms de fichier indiqués. Lancer les deux commandes dans la même session hôte en série avec les autres jobs.

```bash
quality=$(mktemp -d "$work/results/decode-quality.XXXXXXXX")
tool="$work/build-hybrid/bin/llama-perplexity"
corpus="$work/corpus/wiki.test.raw"
flags=(-m "$model" -f "$corpus" -t 6 -fa on -nr -ngl 0 -c 128 -b 1 -ub 1 -np 1 --chunks 1)
unset OLALA_XDNA2_NATIVE_LAYERS OLALA_XDNA2_DECODE_LAYERS OLALA_XDNA2_NATIVE_MAMBA_FUSED
"$tool" "${flags[@]}" --kl-divergence-base "$quality/cpu.kld" > "$quality/cpu.log" 2>&1
OLALA_XDNA2_NATIVE_LIBRARY="$work/libolala-decode-host-gates-32.so" \
  OLALA_XDNA2_DECODE_PROGRAMS="$work/decode-state-host-gates-32" \
  OLALA_XDNA2_DECODE_LAYERS=36 OLALA_XDNA2_KEEP_DECODE_STATE=1 \
  "$tool" "${flags[@]}" --kl-divergence --kl-divergence-base "$quality/cpu.kld" > "$quality/npu.log" 2>&1
grep 'Native XDNA 2 recurrence' "$quality/npu.log"
```

### XRT facultatif pour les expériences de runtime

Le profil HRX n’exige ni XRT ni modification de la limite de mémoire verrouillée. Pour reproduire le diagnostic XRT sur Ubuntu 26.04, les paquets suivants peuvent être extraits dans le projet. `apt-get download` et `dpkg-deb -x` ne les enregistrent pas dans le système.

```bash
mkdir -p "$work/xrt/packages" "$work/xrt/root"
(
  cd "$work/xrt/packages"
  apt-get download python3-xrt=1:2.21.75+dfsg-4 libxrt2=1:2.21.75+dfsg-4 libxrt-npu2=1:2.21.75+dfsg-4
  for package in *.deb; do dpkg-deb -x "$package" "$work/xrt/root"; done
)
(
  export XILINX_XRT="$work/xrt/root/usr"
  export LD_LIBRARY_PATH="$XILINX_XRT/lib/x86_64-linux-gnu"
  export PYTHONPATH="$XILINX_XRT/lib/python3/dist-packages"
  ulimit -Sl
  ulimit -Hl
  python3 -B -c 'import pyxrt; print(pyxrt.device(0))'
)
```

Sur l’hôte, les limites souple et dure sont à 8 Mio. L’ouverture XRT demande un mapping verrouillé de 64 Mio et échoue avec `EAGAIN`. La limite est laissée en l’état. Le déport HRX reste opérationnel. [Shim XRT AMD](https://github.com/amd/xdna-driver)

## Campagne Radeon expérimentale

Le profil stable ne dépend pas des compilations communautaires ni de ROCm. Le job met en concurrence le fork OVH et le port Vulkan à révision épinglée. Les mesures CPU et NPU conservent leurs binaires et programmes existants. Lancer les commandes depuis le même environnement local que les compilations précédentes.

```bash
radeon="$work/radeon"
src="$radeon/olala-ovh-amd-vulkan"
mkdir -p "$src"
git -C "$src" init
git -C "$src" fetch --depth 1 https://github.com/kiki67100/olala-ovh-amd-vulkan \
  208ffddc9db483b64475d0ac90c4059e56b9aead
git -C "$src" checkout --detach FETCH_HEAD
cmake -S "$src" -B "$radeon/build-kiki" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$work/tools/usr" -DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so.1 \
  -DGGML_VULKAN=ON -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build "$radeon/build-kiki" -j 6 --target llama-bench llama-perplexity test-backend-ops
REPEATS=2 bash scripts/radeon-bench-job.sh
```

Le job trace les deux produits indexés du MoE sur Vulkan et Mamba sur CPU avec le placement par tenseurs. Il contrôle également le nombre de projections NPU terminées. Les rapports locaux sont écrits sous `.work/results/radeon.*`.

### ROCm et HIP facultatifs

L’accès à `/dev/kfd` et à `/dev/dri/renderD128` est requis pour le chemin HIP. Vérifier les ouvertures dans la session hôte. Sur Krackan, le même groupe `render` donne accès aux deux nœuds.

```bash
python3 -B scripts/check-accelerators.py hip
```

Le runtime HIP 7.1 des archives Ubuntu fonctionne sur `gfx1152` pour des kernels natifs. Le `librocblas5` Ubuntu `7.1.0-1ubuntu4` échoue lors de la création du handle rocBLAS car son catalogue Tensile ne couvre pas `gfx1152`. La pile AMD expérimentale 7.14 `7.14.0~pre3-29052710811` du canal Radeon 26.13 pour Resolute fournit un catalogue natif via `amdrocm-blas7.14-gfx1152`. Extrait dans le projet, cet ensemble a donné le résultat attendu pour un SGEMM FP32. Vérifier les versions et l’origine des dépendances avant de mesurer le modèle. [Index des paquets AMD pour Resolute](https://repo.radeon.com/rocmradeon/apt/26.13/dists/resolute/) · [Documentation de la nouvelle distribution ROCm](https://rocm.docs.amd.com/en/7.13.0-preview/about/transition-guide-TheRock.html)

Le SDK AMD embarque son compilateur HIP. L’extracteur vérifie les SHA-256 des paquets épinglés et place les bibliothèques et les catalogues sous `.work/radeon/amd-rocm/`. Une fois le SDK extrait, réserver ses variables au sous-shell de construction et de test.

```bash
radeon="$work/radeon"
src="$radeon/olala-amd"
mkdir -p "$src"
git -C "$src" init
git -C "$src" fetch --depth 1 https://github.com/maccappuccino/olala-amd \
  4c5348b71b85b2a3ada3b915d45c060bd8b769ae
git -C "$src" checkout --detach FETCH_HEAD
amd=$(python3 -B scripts/extract-radeon-rocm.py)
mkdir -p "$radeon/amd-rocm/addons"
(
  cd "$radeon/amd-rocm/addons"
  apt-get download librocprim-dev=7.1.0-0ubuntu5 libhipcub-dev=7.1.0-0ubuntu3
  for package in *.deb; do dpkg-deb -x "$package" unpacked; done
  cp -a unpacked/usr/include/{rocprim,hipcub} "$amd/include/"
)
(
  export ROCM_PATH="$amd"
  export PATH="$amd/bin:$amd/llvm/bin:$work/tools/usr/bin:$PATH"
  export LD_LIBRARY_PATH="$amd/lib:$amd/lib/host-math:$amd/llvm/lib:$work/tools/usr/lib/x86_64-linux-gnu"
  cmake -S "$src" -B "$radeon/build-hip-amd" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$amd;$work/tools/usr" -DGGML_HIP=ON \
    -DCMAKE_HIP_COMPILER="$amd/bin/amdclang++" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$amd" \
    -DCMAKE_HIP_ARCHITECTURES=gfx1152 -DCMAKE_HIP_FLAGS="--rocm-path=$amd" \
    -DGGML_HIP_GRAPHS=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
  cmake --build "$radeon/build-hip-amd" -j 8 --target llama-bench llama-perplexity
  "$radeon/build-hip-amd/bin/llama-bench" --list-devices
)
```

Depuis l’hôte, `bash scripts/hip-decode-job.sh` compare le décodeur générique du port HIP au noyau Mamba spécialisé à un token, sur la cible HSA détectée et avec HIP Graphs désactivé dans la compilation indiquée. Le job exige la trace du noyau spécialisé sur la Radeon, puis compare les logits à ceux du CPU du même fork sur le premier bloc WikiText-2 de 128 tokens traité un token à la fois. Préparer le corpus avec les commandes de contrôle de qualité ci-dessus. Le mode `quality` rejoue la trace et les logits. Le mode `tune` mesure la génération seule pour deux tailles de bloc et encadre les variantes par deux mesures de contrôle à 128 threads et deux partitions. Les journaux, les logits de référence et les JSON sont enregistrés sous `.work/results/hip-decode.*`.

Pour instrumenter les frontières CPU/Radeon, `python3 -B scripts/build-ggml-sched-profile.py` produit une bibliothèque à partir de la compilation Makefiles `.work/build-vulkan`. La charger uniquement pour un diagnostic avec `LD_LIBRARY_PATH="$work/radeon/sched-profile${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" OLALA_GGML_SCHED_PROFILE=1`. Une règle `-ot '^output\.weight$=Vulkan0'` avec `--device Vulkan0 -ngl 0 --no-op-offload 1` isole la tête de sortie. Le même réglage appliqué à `-ot 'ffn_(up|down)_exps\.weight=Vulkan0'` requiert `OLALA_NO_FUSED_MOE=1` pour exposer les deux produits indexés. Les compteurs décrivent les transferts demandés par l’ordonnanceur.

## Essais XDNA 2 isolés

`bash scripts/quantized-tile-job.sh` compile et exécute deux tuiles entières AIE2P avec FastFlow SDK 0.1.0. Le banc exige une égalité bit à bit avec NumPy INT32 pour trois couples d’entrées par format. Il conserve les mesures sous `.work/results/quantized-tile.*`. Le contrôle des six experts GGUF s’exécute sur CPU avec le même environnement Python que le banc MoE.

```bash
OPENBLAS_NUM_THREADS=1 "$work/iron/bin/python" -B scripts/moe-projection.py --quantization-only "$model"
```

La lecture Mamba fusionnée garde le format du programme à 16 cœurs, 32 lignes, portes CPU et lecture directe. Elle utilise le plugin `libolala-decode-host-gates-32.so` déjà décrit. Exécuter les deux programmes avec les mêmes options et conserver le contrôle CPU de la première série.

```bash
"$work/iron/bin/python" -B scripts/export-decode-state.py "$work/decode-state-fused-readout" \
  --workers 16 --tile-rows 32 --external-gates --direct-state --fused-readout
for image in decode-state-host-gates-32 decode-state-fused-readout; do
  OLALA_XDNA2_NATIVE_LIBRARY="$work/libolala-decode-host-gates-32.so" \
    OLALA_XDNA2_DECODE_PROGRAMS="$work/$image" OLALA_XDNA2_DECODE_PROFILE=1 DECODE_TOKENS=12 \
    bash scripts/decode-state-job.sh 0 36
done
```

## Mesure énergétique sur l’hôte

`bash scripts/xdna-energy-job.sh` alterne CPU, XDNA 2, XDNA 2 et CPU. Chaque passage traite 512 tokens de prompt et 32 tokens générés, sur six threads, avec un échauffement et quatre répétitions par défaut. Le job exige 29 projections HRX terminées par prompt dans les séries NPU et zéro dispatch pour les lots d’un token. Il échantillonne `amdgpu` (`power1_input`) environ toutes les 100 ms et conserve les horodatages et les échantillons bruts sous `.work/results/xdna-energy.*`.

L’énergie SoC est l’intégrale trapézoïdale sur la fenêtre de chaque répétition, dont le début est estimé par la réception de la ligne de progression et la durée provient de `llama-bench`. Le chargement et l’échauffement sont hors fenêtre. Pour comparer à l’énergie totale, employer en complément un wattmètre à la prise qui enregistre les Wh et horodater les mêmes fenêtres. Si sa résolution temporelle ne suffit pas, mesurer des blocs de durée identique avec échauffement préalable, puis rapporter séparément l’énergie brute à la prise et le débit du bloc. Consigner le modèle de wattmètre, la fréquence d’échantillonnage, le réglage secteur et les charges d’arrière-plan.

## Reproduire la comparaison CPU Zen 5

`bash scripts/cpu-isa-job.sh` construit trois variantes de `ggml-cpu` sous `.work/cpu-isa/` avec GCC 15.2 et le CMake local. Il les charge dans le `llama-bench` hybride existant en mode CPU, puis vérifie la bibliothèque chargée. Les traces du chargeur, configurations et résultats sont dans `.work/results/cpu-isa.*`. Les masques correspondent à la numérotation des cœurs du Sapphire Edge IA de référence. Vérifier `lscpu -e=CPU,CORE,MAXMHZ,ONLINE` et les frères SMT avant de reprendre les masques sur une autre machine.

`bash scripts/cpu-runtime-audit.sh` ajoute un audit séparé des appels SIMD et un banc OpenMP de lecture séquentielle de 512 Mio. Il requiert `objdump` et `taskset` et conserve les données sous `.work/results/cpu-runtime.*`. L’audit injecte une bibliothèque de trace uniquement pour son court décodage de diagnostic. Les mesures de débit Olala n’utilisent pas cette instrumentation.

## Quantification directement depuis le BF16

Télécharger la conversion BF16 officielle dans `$work/models` et vérifier son empreinte avant de l’utiliser. Cette étape ajoute 13,6 GB au dépôt local.

```bash
bf16="$work/models/Olala-v1.0-mini-7A1B-bf16.gguf"
wget --no-config -c -O "$bf16.partial" \
  'https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF/resolve/f0bade9a063e59c30c6418b1f1e38700a93fc6c9/Olala-v1.0-mini-7A1B-bf16.gguf'
printf '%s  %s\n' b266da8e292fb502b161ef0af413242f40c3d5736ebbcb5153fbf9c16bef5747 "$bf16.partial" | sha256sum -c -
mv "$bf16.partial" "$bf16"
```

`bash scripts/quantized-expert-job.sh` exporte les experts de la couche 0 et exécute les projections INT8 et BF16 sur le NPU. Il utilise FastFlow SDK 0.1.0 et sonde la géométrie du périphérique avant le balayage. Pour limiter le banc à certains nombres de colonnes disponibles, ajouter par exemple `--columns 4 --columns 8`. Le manifeste relie chaque plage alignée aux poids BF16 d’origine. Les résultats restent sous `.work/results/quantized-expert.*`.

Pour le contrôle du modèle complet, construire `llama-quantize` avec `cmake --build "$work/cpu-isa/znver5" -j 8 --target llama-quantize` dans le même environnement local que les essais CPU. Lancer `bash scripts/bf16-mixed-job.sh`. Le job produit un GGUF expérimental avec la montée des experts routés en Q8_0 et la descente en Q6_K. Il vérifie que les autres poids restent identiques octet pour octet et compare la qualité à BF16 sur quatre blocs de WikiText-2 de 512 tokens. Passer un répertoire `.work/results/bf16-mixed.*` issu des mêmes réglages pour réutiliser ses logits BF16 et mesurer seulement le candidat. Les comparaisons de débit et d’énergie SoC utilisent le même moteur CPU et la même affinité, configurable par `CPU_SET` et `CPU_THREADS`. Le job exige le corpus WikiText-2 et un capteur `amdgpu` lisible. Les chemins AIE et CPU ont chacun leur format documenté dans [l’étude des poids et de la quantification](quantification-xdna2.md).

## Préremplissage BF16 et chevauchement CPU/NPU

Avec le GGUF BF16 officiel vérifié, construire le moteur isolé depuis le même fork préparé que le profil stable. Le lancer ensuite depuis une session hôte disposant de l’accès au NPU. Le banc complet alterne CPU et XDNA 2, mesure la télémétrie SoC et compare les logits WikiText-2. Le mode de profilage des poids compare la préparation initiale Safe2 et BF16 avec le même programme AIE.

```bash
bash scripts/bf16-xdna-job.sh --build-only
bash scripts/bf16-xdna-job.sh
bash scripts/bf16-xdna-job.sh --profile-weights
bash scripts/async-experts-job.sh
bash scripts/async-experts-job.sh --fused-relu2
bash scripts/async-experts-job.sh --fused-ffn
MEMORY_MIB=32 bash scripts/async-experts-job.sh --fused-ffn
GGML_CPU=1 bash scripts/async-experts-job.sh --fused-ffn
```

Le banc MoE utilise deux activations synthétiques et les poids Safe2 de la couche 0. Ajuster `FAST_CPU` et `COMPACT_CPU` d’après la topologie de l’hôte. Les mesures sont conservées sous `.work/results/bf16-xdna.*` et `.work/results/async-experts.*`. Voir [les fenêtres et le périmètre des mesures](asynchronisme-xdna2.md).

## Préremplissage et décodage de requêtes indépendantes

Après `bash scripts/bf16-xdna-job.sh --build-only`, lancer le banc concurrent sur l’hôte. Il utilise un modèle BF16 partagé, deux contextes et les programmes AIE déjà validés. Il vérifie les compteurs HRX et conserve les horodatages par phase, les pas de décodage, les logits de contrôle, le RSS et les échantillons SoC sous `.work/results/request-overlap.*`. Les listes CPU prennent des numéros séparés par des virgules. Les valeurs ci-dessous correspondent aux cœurs physiques de la machine Krackan.

```bash
bash scripts/request-overlap-job.sh
bash scripts/request-overlap-job.sh --profile overlap-npu-b2 \
  --prefill-cpus 0,2,4 --decode-cpus 1,3,5
bash scripts/request-overlap-job.sh --prefill-pair \
  --prefill-cpus 0,2,4 --decode-cpus 1,3,5
```

`--reference` accepte le répertoire d’une série de même modèle et même nombre de pas qui contient le contrôle séquentiel CPU. Il permet de comparer un essai ciblé aux mêmes logits sans rejouer toute la série. L’énergie SoC est disponible lorsque `power1_input` est lisible. Ce banc s’exécute dans le même processus et ne démarre aucun serveur réseau. [Mesures et protocole](debit-concurrent.md)

## Serveur BF16 expérimental

Préparer le GGUF BF16 officiel et le moteur isolé selon les sections précédentes. Compiler la cible serveur, puis lancer un serveur de test lié à la boucle locale. Le profil de lancement `adaptive` sépare les graphes de décodage et de préremplissage et limite la taille des fragments de prompt selon le nombre de slots en génération.

```bash
bash scripts/bf16-xdna-job.sh --build-only
bash scripts/xdna-server.sh --build-only
bash scripts/xdna-server.sh npu adaptive
```

Le chemin CPU se lance avec `bash scripts/xdna-server.sh cpu stock`. Les autres politiques sont `throughput` et `latency`. Le port est configurable via `SERVER_PORT`, le nombre de slots via `SERVER_SLOTS` et les cœurs via `SERVER_THREADS` ou un masque `taskset`. Le serveur reste lié à `127.0.0.1`. Le banc de rafales démarre et arrête ses propres instances, choisit leurs ports et conserve les données brutes. Il faut l’exécuter depuis l’hôte avec accès à la boucle locale et au NPU.

```bash
bash scripts/xdna-server-bench-job.sh
bash scripts/xdna-server-bench-job.sh --profile cpu-throughput
```

Pour réutiliser le contrôle CPU stock, passer `--reference` avec le répertoire `.work/results/xdna-server.*` issu des mêmes réglages. `SERVER_TRACE=1` affiche les découpages mixtes lors du lancement manuel. Le dépaquetage AVX2 expérimental se rejoue avec `bash scripts/xdna-unpack-job.sh`. Le profil serveur ne charge pas ce plugin. [Résultats et périmètre](serveur-xdna2.md)

## Audit matériel et profils énergétiques

Sur l’hôte Krackan, réutiliser l’environnement IRON dans `.work/iron`, HRX et le SDK FastFlow 0.1.0. Le banc requiert un compilateur C, les en-têtes DRM AMD XDNA et l’accès en lecture au périphérique accélérateur. Le banc matériel exécute les opérateurs sur le NPU sans changer le mode énergétique.

```bash
bash scripts/xdna-hardware-audit-job.sh
```

La comparaison des profils réutilise le [profil BF16](#préremplissage-bf16-et-chevauchement-cpunpu) et les images HIGHEST de `.work/native-programs-v2`. Elle requiert une autorisation explicite, l’action Polkit Ubuntu de changement de profil et les droits locaux sur `DRM_AMDXDNA_SET_STATE` pour le mode NPU. Utiliser le compte et la session habilités par l’administrateur. Le banc capture et restaure les modes. Les options `--ubuntu-only` et `--npu-only` isolent les deux séries. Ubuntu doit rester ou revenir en Balanced pour la série NPU.

```bash
bash scripts/xdna-power-job.sh --apply-temporary-profiles
```

[Audit, mesures et procédure de restauration](audit-materiel-xdna2.md)

## Projections FastFlowLM BFP16

Réutiliser le profil BF16 et IRON. Le test FastFlowLM compile une bibliothèque distincte et produit environ 367 Mio de poids auxiliaires dans le dossier du résultat. Le chemin standard conserve les fichiers existants. [Reproduction FastFlowLM](bfp16-fastflowlm.md#reproduction) · [Commandes manuelles SSH et restauration](audit-materiel-xdna2.md#changements-manuels-de-profil-en-ssh)

Le replay à artefacts figés réutilise les dossiers locaux FastFlowLM et MoE. Il vérifie les modes déjà réglés et ne les change pas. [Replay Performance et commandes](performance-krackan.md#reproduction)

Le microbanc INT8 résident et les panneaux de taille Mamba réutilisent IRON et Peano dans le dépôt. [Commandes et budget AIE2P](budget-aie2p-olala.md#reproduction)

## Backend serveur FastFlowLM expérimental

Le backend serveur `flm` réutilise la compilation isolée de `scripts/bf16-boundary-job.sh --build` avec le suffixe de bibliothèque `-m256`. Le bundle sous `.work/results/` doit contenir les deux couples XCLBIN/TXN FastFlowLM standard 256 et 512 et un jeu commun de 29 fichiers de poids BFP16 vérifiés à l’octet près. Les profils historiques restent disponibles dans leur compilation existante.

```bash
BF16_BOUNDARY_LIBRARY_SUFFIX=-m256 bash scripts/bf16-boundary-job.sh --build
bash scripts/xdna-server.sh --build-flm
SERVER_FLM_BUNDLE=/chemin/absolu/vers/le/bundle \
  bash scripts/xdna-server-bench-job.sh --profile cpu-adaptive --profile npu-adaptive --profile flm-adaptive128 --profile flm-adaptive256
```

Le banc démarre le serveur sur la boucle locale et l’arrête après les rafales. FastFlowLM ne requiert aucune installation système supplémentaire.

Le banc `scripts/bf16-boundary-job.sh --export-short` prend le bundle 256/512 partagé et vérifie que l’image dédiée 128 utilise les mêmes poids. Le backend `flm-adaptive128native` requiert ce bundle à trois images. `bash scripts/bf16-mixed-job.sh --head-only` produit le GGUF optionnel à tête Q8_0 et son empreinte. Pour l’évaluer dans le serveur hybride, fournir son chemin absolu dans `SERVER_FLM_MODEL`. Le lanceur vérifie l’empreinte avant le chargement.

## Expériences MoE BF16 et panneaux privés Mamba

Le banc MoE demande la compilation serveur Flm M128 avec les objets de la cible CPU GGML et les métadonnées CMake Makefiles de cette compilation. `scripts/build-moe-locality.py` produit une bibliothèque de préchargement dans `.work/bf16-boundary/`. Le noyau pair utilise AVX-512 BF16 lorsque le compilateur cible un processeur qui fournit ces instructions. Le serveur lit l’énergie depuis `power1_input` du capteur SoC de la Radeon. Vérifier l’ouverture NPU depuis le contexte qui lance les essais. [Commandes et mesures du serveur](serveur-xdna2.md#localité-des-experts-bf16)

Le banc expérimental des panneaux V et SiLU–MIMO utilise le même environnement IRON local, FastFlowLM M128 et la même capture que celui de Q/K. L’option `--prepare-private --export-panels` produit `aie_private.npy`. Le rejeu de couche charge cet artefact par `--private-from-aie`. [Protocole XDNA 2](budget-aie2p-olala.md)

## Serveur BFP16 expérimental

Pour les variantes M64/M128 et la disposition de sortie Mamba N7680, reconstruire le serveur isolé avec `bash scripts/xdna-server.sh --build-flm`. Ce build ajoute une bibliothèque HRX dans `.work/bf16-boundary/`. Il réutilise le bundle FastFlowLM N7680 vérifié et le SDK local. La commande `fastflow powermode` sans argument consulte le mode NPU. Les essais de cette campagne utilisent Ubuntu Balanced et NPU Default. [Variantes et résultats](serveur-xdna2.md#convergence-sur-le-modèle-complet)
