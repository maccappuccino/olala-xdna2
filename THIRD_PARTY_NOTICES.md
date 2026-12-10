# Provenance et licences / Third-party notices

Pour le lot binaire v0.1.1-alpha, les textes de licence livrés se trouvent dans `share/olala/licenses/`. Le [rapport du moteur portable](docs/moteur-portable-v0.1.1-alpha.md#origine-et-droits-des-programmes-safe2) identifie les composants et les objets incorporés. Le code du projet reste sous licence MIT. Les conditions de redistribution des poids figurent dans les fiches du catalogue et chez leurs éditeurs.

The v0.1.1-alpha binary bundle carries license texts in `share/olala/licenses/`. The [portable engine report](docs/moteur-portable-v0.1.1-alpha.md#origine-et-droits-des-programmes-safe2) identifies the embedded objects and their provenance. The project code remains MIT-licensed. Model licensing is documented in the catalog and by the original publishers.

## Contexte du lot v0.1.0-alpha · v0.1.0-alpha context

Le [code de ce dépôt](LICENSE) est sous licence MIT. La proposition v0.1.0-alpha distribue les sources du projet et la documentation. Les dépendances et entrées ci-dessous sont fournies par leurs éditeurs ou régénérées localement. Les modèles, activations, corpus, PDI et bibliothèques compilées restent hors du paquet proposé.

The proposed release contains project source and documentation. Dependencies, model inputs and generated outputs keep their original provenance and terms.

| Composant / Component | Usage et licence / Use and license |
|---|---|
| Fork OVH de llama.cpp `7c8d1e7d9b1fa76ec29b5cbe11db19c360a6007a` | Dépendance externe MIT. Utilisé pour l’inférence témoin et la capture d’activations. Les programmes de patch livrés sont les scripts locaux, le fork reste téléchargé séparément. [Source](https://github.com/OVHai-LLM/llama.cpp) |
| AMD FastFlow SDK 0.1.0 | Dépendance externe. Le SDK publie des notices par composant dans ses paquets. SDK et AIE API sous MIT, IRON et Peano sous Apache-2.0 avec LLVM exceptions. Pour HRX, aie-runtime, bootgen et les autres composants, consulter les fichiers `licenses/` et `THIRD_PARTY_NOTICES.md` fournis dans la distribution exacte. [SDK AMD](https://github.com/ROCm/FastFlow-SDK) |
| Olala mini 7A1B GGUF | Poids Apache-2.0 distribués par OVHaiLLM. Les notices amont incluent l’attribution du tokenizer Qwen. La quantification B INT8 et la capture A de ce projet sont générées depuis des entrées locales. [Carte et licence](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF) |
| Qwen3-1.7B Q8_0 GGUF | Poids Apache-2.0, témoin CPU. [Licence de la révision mesurée](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/blob/90862c4b9d2787eaed51d12237eafdfe7c5f6077/LICENSE) |
| Qwen3-1.7B Q4_1 GGUF Unsloth | Poids Apache-2.0, témoin CPU des projections Q4_1. Révision `d7f544eead698dbd1f15126ef60b45a1e1933222`. [Carte et licence](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF) |
| FastFlowLM 1.0.14 et Qwen3-1.7B-NPU2 | Dépendances facultatives pour le témoin Qwen3 NPU. Runtime MIT, paquet modèle Apache-2.0. Les XCLBIN et bibliothèques moteur précompilés du runtime ont une licence distincte permettant leur redistribution inchangée avec la notice. Runtime, paquets de poids et précompilés sont acquis séparément. [Runtime et licences](https://github.com/ROCm/FastFlowLM#license) · [Paquet NPU2](https://huggingface.co/FastFlowLM/Qwen3-1.7B-NPU2) |
| Salesforce WikiText-2 raw | Corpus dérivé de Wikipédia, dont l’attribution et les conditions sont détaillées dans la fiche amont. Utilisé localement pour une capture d’activation de référence. [Fiche du corpus](https://huggingface.co/datasets/Salesforce/wikitext) |

Le protocole de paquets TileControl suit la documentation AMD et l’exemple de retour de compteurs décrit par ROCm. Le dépôt fournit son propre petit encodeur et les sondes du projet. [AM027](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AIE-ML-v2-Events) · [ROCm HRX](https://github.com/ROCm/hrx-system/blob/main/docs/reference/amd/xdna/observability.md#returning-counters-through-array-streams)

L’export public proposé doit passer une dernière revue des contributions, notices et fichiers inclus à partir de la révision soumise à arbitrage. Cette revue portera aussi sur les liens d’archives locales utilisés dans les notes historiques.
