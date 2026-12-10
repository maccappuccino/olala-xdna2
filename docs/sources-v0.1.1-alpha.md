# Sources du lot llama-xdna2 v0.1.1-alpha

L’archive des sources contient l’installateur, le gestionnaire GGUF, l’interface, le catalogue, la recette du moteur, les sources figées du greffon HRX et les textes de provenance. Le lot binaire reste la voie d’installation utilisateur. Ce document décrit la préparation du moteur depuis ses sources.

| Entrée de construction | Version ou origine |
|---|---|
| Client, serveur et GGML | Fork OVH de llama.cpp, commit `7c8d1e7d9b1fa76ec29b5cbe11db19c360a6007a`, avec `scripts/portable-safe2-olala.patch` |
| Greffon et ABI Olala | Fichiers `native_hrx.cpp`, `projection_ipc.hpp` et `decode_state_abi.hpp` dans `engine-source/fe7647125773509eaac76941f2f9c5bb85c49624/` |
| Compilateur hôte | GCC 15.2, CMake 4.2.3, cible Zen 5 documentée |
| Outils AMD de construction | FastFlow SDK 0.1.0, IRON, MLIR-AIE, Peano et HRX aux versions épinglées |
| Entrées Safe2 | Trois paires XCLBIN/transaction identifiées dans `docs/portable-safe2-aie-provenance.json` |

Les dépendances amont sont acquises séparément depuis leurs éditeurs. Pour utiliser la recette, placer le fork épinglé dans `.work/llama.cpp` et préparer le SDK, CMake et les chemins de notices selon les [prérequis](../PREREQUISITES.md) et le [rapport du moteur portable](moteur-portable-v0.1.1-alpha.md). Les six fichiers `mamba-fused-{128,256,512}.{xclbin,txn}` du lot binaire qualifié se placent dans `.work/native-programs-v2/`. La recette vérifie leurs SHA-256 avant conditionnement. Leur origine et leur génération avec `scripts/export-projections.py` sont décrites dans le rapport. [Fork OVH épinglé](https://github.com/OVHai-LLM/llama.cpp/tree/7c8d1e7d9b1fa76ec29b5cbe11db19c360a6007a) · [SDK AMD 0.1.0](https://github.com/ROCm/FastFlow-SDK/releases/tag/fastflow-sdk-v0.1.0)

```bash
bash scripts/build-portable-safe2.sh .work/portable-0.1.1-alpha
bash scripts/package-llama-xdna2-models.sh .work/ui-v0.1.1-alpha --ui
```

Le manifeste interne de l’archive source, `SOURCE-SHA256SUMS`, couvre ses fichiers. Le manifeste du lot couvre l’archive source elle-même, l’archive binaire et l’installateur. Les binaires, poids, traces privées, caches et clés sont conservés hors de l’archive source. Les références aux journaux locaux dans les notes historiques restent des références de provenance. Les archives ont été assemblées et inspectées pour l’arbitrage. Le binaire candidat est repris octet pour octet de l’étape 6.
