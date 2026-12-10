# État de la recherche / Research status

## Distribution v0.1.2-alpha

La préversion fournit deux lots Linux x86-64, un générique CPU et un lot CPU/NPU pour Krackan. Le générique est vérifié sous Ubuntu 24.04 isolé. Le lot Krackan qualifie six profils NPU sous Ubuntu 26.04, dont les trois variantes BF16 Olala, Qwen3 1.7B Q8_0 et Ministral 3 8B Q8_0. Le [rapport de validation finale](docs/validation-finale-v0.1.2-alpha.md) détaille les essais et les limites. [Préversion signée](https://github.com/maccappuccino/olala-xdna2/releases/tag/v0.1.2-alpha) · [Téléchargements et vérification](docs/telechargements-v0.1.2-alpha.md)

## Résultats de recherche historiques

Olala mini 7A1B reste la cible principale sur AMD XDNA 2 sous Linux. La plateforme validée est le Sapphire Edge IA avec Ryzen AI 5 340 Krackan. Les témoins Qwen3, Falcon H1R et Ministral 3 évaluent la portée du backend hybride llama.cpp.

- Le profil Olala Safe2 CPU/NPU est stable dans son périmètre validé. Le protocole HTTP 512 + 32 mesure 206,01 t/s mixtes et 8,23 tokens/J SoC. [Comparaison](docs/comparaison-olala-qwen3-krackan.md)
- BF16 FastFlowLM MEDIUM atteint 343,51 t/s en préremplissage. Le mixer résident 8/24 atteint 9,97 tokens/J SoC à 16,73 W. Le décodage reste sur CPU dans ces configurations. [Profils](README.fr.md)
- Wi INT8 atteint 30,102 TOPS utiles en lot de vingt projections indépendantes. La référence isolée est de 25,433 TOPS à 454,174 µs HRX. [Mesures et protocole](docs/v0.1.0-alpha.md)
- Les sources TileControl couvrent l’encodage, la lecture par les flux de l’array, l’étalonnage et les stagnations. [Instrumentation autonome](docs/tilecontrol-aie2p.md)
- Le préremplissage hybride Q8_0 est expérimental sur Qwen3 et Ministral 3. Le chemin Q/O Falcon H1R testé ralentit le mixte et réduit l’efficacité. [Qwen3](docs/qwen3-hybride-xdna2.md) · [Falcon et Ministral](docs/falcon-ministral-krackan.md)

Les prochaines pistes figurent dans les [README français](README.fr.md) et [anglais](README.en.md). Le [dossier v0.1.0-alpha](docs/publication-v0.1.0-alpha.md) décrit le périmètre et les contrôles de reproduction.
