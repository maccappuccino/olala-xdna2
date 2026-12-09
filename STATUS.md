# État de la recherche / Research status

Olala mini 7A1B reste la cible principale sur AMD XDNA 2 sous Linux. La plateforme validée est le Sapphire Edge IA avec Ryzen AI 5 340 Krackan. Les témoins Qwen3, Falcon H1R et Ministral 3 évaluent la portée du backend hybride llama.cpp.

- Le profil Olala Safe2 CPU/NPU est stable dans son périmètre validé. Le protocole HTTP 512 + 32 mesure 206,01 t/s mixtes et 8,23 tokens/J SoC. [Comparaison](docs/comparaison-olala-qwen3-krackan.md)
- BF16 FastFlowLM MEDIUM atteint 343,51 t/s en préremplissage. Le mixer résident 8/24 atteint 9,97 tokens/J SoC à 16,73 W. Le décodage reste sur CPU dans ces configurations. [Profils](README.fr.md)
- Wi INT8 atteint 30,102 TOPS utiles en lot de vingt projections indépendantes. La référence isolée est de 25,433 TOPS à 454,174 µs HRX. [Mesures et protocole](docs/v0.1.0-alpha.md)
- Les sources TileControl couvrent l’encodage, la lecture par les flux de l’array, l’étalonnage et les stagnations. [Instrumentation autonome](docs/tilecontrol-aie2p.md)
- Le préremplissage hybride Q8_0 est expérimental sur Qwen3 et Ministral 3. Le chemin Q/O Falcon H1R testé ralentit le mixte et réduit l’efficacité. [Qwen3](docs/qwen3-hybride-xdna2.md) · [Falcon et Ministral](docs/falcon-ministral-krackan.md)

Les prochaines pistes figurent dans les [README français](README.fr.md) et [anglais](README.md). Le [dossier v0.1.0-alpha](docs/publication-v0.1.0-alpha.md) décrit le périmètre et les contrôles de reproduction.
