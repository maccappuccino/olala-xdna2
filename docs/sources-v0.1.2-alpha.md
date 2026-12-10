# Sources du lot llama-xdna2 v0.1.2-alpha · Release sources

L’archive contient le code du projet, le catalogue, les sources figées de l’interface HRX, les correctifs appliqués à llama.cpp et les recettes des deux distributions. Elle conserve les documents et exemples scientifiques de la version précédente. L’installateur utilisateur reste fourni avec les lots binaires. Le manifeste interne `SOURCE-SHA256SUMS` couvre tous les fichiers livrés sauf le manifeste lui-même.

The archive contains the project source, catalogue, pinned HRX interface source, llama.cpp patches and both distribution recipes. It retains the previous release’s scientific documentation and examples. End users install from the binary bundles. The internal `SOURCE-SHA256SUMS` covers every shipped file except itself.

## Entrées de construction · Build inputs

| Entrée · Input | Origine · Origin |
|---|---|
| Moteur CLI, serveur et GGML | Fork OVH de llama.cpp, commit `7c8d1e7d9b1fa76ec29b5cbe11db19c360a6007a`. Dépendance amont à obtenir séparément dans `.work/llama.cpp`. [Source épinglée](https://github.com/OVHai-LLM/llama.cpp/tree/7c8d1e7d9b1fa76ec29b5cbe11db19c360a6007a) |
| ABI du greffon HRX | `engine-source/fe7647125773509eaac76941f2f9c5bb85c49624/` et correctifs `scripts/portable-*-hrx.patch`. |
| Outils AMD pour Krackan | FastFlow SDK 0.1.0, IRON, MLIR-AIE et Peano aux révisions du SDK. [Manifeste amont](https://github.com/ROCm/FastFlow-SDK/blob/fastflow-sdk-v0.1.0/manifests/versions.toml) |
| Images AIE et transactions historiques | Lots binaires et recettes historiques, identifiés dans les inventaires [Safe2/HIGHEST](portable-safe2-aie-provenance.json), [Qwen3/Ministral](portable-attention-aie-provenance.json), [MEDIUM](portable-medium-aie-provenance.json) et [résident](portable-resident-aie-provenance.json). |
| Sources Olala incorporées dans l’image du mixer résident | Quatre fichiers figés dans `engine-source/bf16-resident/`, vérifiables avec `project_sources_sha256` dans l’inventaire du mixer. |

Les scripts chargent des entrées préparées dans `.work/`. Pour le lot CPU, préparer la racine Ubuntu 24.04 décrite dans le [rapport générique](validation-cpu-generic-v0.1.2-alpha.md). Pour Krackan, préparer le SDK et les outils locaux selon les [prérequis](../PREREQUISITES.md). Les scripts de conditionnement réutilisent les images, transactions et descriptions de programmes du moteur de recherche. Les placer aux chemins indiqués dans `scripts/build-portable-safe2.sh` et `scripts/stage-portable-resident.py`. Le lot source ne fournit ni ces entrées binaires, ni les outils tiers, ni les GGUF et poids de modèles.

The scripts consume inputs staged under `.work/`. For the generic bundle, prepare the Ubuntu 24.04 userland described in the [generic report](validation-cpu-generic-v0.1.2-alpha.md). For Krackan, prepare the SDK and local build tools using the [prerequisites](../PREREQUISITES.md). The packaging recipes reuse the research engine’s images, transactions and program descriptors. Stage them at the paths specified in `scripts/build-portable-safe2.sh` and `scripts/stage-portable-resident.py`. Obtain those binary inputs and third-party tools separately.

[Notices tierces / Third-party notices](../THIRD_PARTY_NOTICES.md) · [Vérifier le lot / Verify the release](telechargements-v0.1.2-alpha.md)
