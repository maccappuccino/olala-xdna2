llama-xdna2 v0.1.2-alpha — linux-x86_64-generic

FR — Distribution CPU pour Linux x86-64, glibc 2.39 ou plus récente,
Python 3.12 vérifié, /proc, libstdc++.so.6 (GLIBCXX_3.4.32),
libgcc_s.so.1 et libgomp.so.1.
GGML choisit le module CPU au démarrage selon les capacités détectées.
Conserver ensemble bin/, lib/, share/ et les liens symboliques relatifs.
Ce paquet fournit le backend CPU. Les profils XDNA2 utilisent le paquet Krackan.

EN — CPU bundle for Linux x86-64, glibc 2.39 or newer, Python 3.12 tested,
/proc, libstdc++.so.6 (GLIBCXX_3.4.32), libgcc_s.so.1 and libgomp.so.1.
GGML selects a CPU module at startup based on detected CPU features.
Keep bin/, lib/, share/ and relative symlinks together.
This bundle provides the CPU backend. XDNA2 profiles use the Krackan bundle.

    llama-xdna2 doctor
    llama-xdna2 run --model /path/to/model.gguf --backend cpu

Licences / Licenses: share/olala/licenses/
