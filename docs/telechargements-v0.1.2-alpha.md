# Télécharger et vérifier llama-xdna2 v0.1.2-alpha · Download and verify

[Guide français](../README.md) · [English guide](../README.en.md) · [v0.1.1-alpha publiée · Published v0.1.1-alpha](https://github.com/maccappuccino/olala-xdna2/releases/tag/v0.1.1-alpha)

[Préversion · Pre-release v0.1.2-alpha](https://github.com/maccappuccino/olala-xdna2/releases/tag/v0.1.2-alpha)

## Fichiers · Assets

| Fichier · File | Usage |
|---|---|
| [`llama-xdna2-v0.1.2-alpha-ui-linux-x86_64-generic.tar.gz`](https://github.com/maccappuccino/olala-xdna2/releases/download/v0.1.2-alpha/llama-xdna2-v0.1.2-alpha-ui-linux-x86_64-generic.tar.gz) | Binaire CPU générique / Generic CPU binary |
| [`llama-xdna2-v0.1.2-alpha-ui-linux-x86_64-krackan.tar.gz`](https://github.com/maccappuccino/olala-xdna2/releases/download/v0.1.2-alpha/llama-xdna2-v0.1.2-alpha-ui-linux-x86_64-krackan.tar.gz) | Binaire Krackan CPU/NPU / Krackan CPU/NPU binary |
| [`llama-xdna2-v0.1.2-alpha-source.tar.gz`](https://github.com/maccappuccino/olala-xdna2/releases/download/v0.1.2-alpha/llama-xdna2-v0.1.2-alpha-source.tar.gz) | Archive source / Source archive |
| [`install-llama-xdna2.py`](https://github.com/maccappuccino/olala-xdna2/releases/download/v0.1.2-alpha/install-llama-xdna2.py) | Installateur commun / Shared installer |
| [`SHA256SUMS`](https://github.com/maccappuccino/olala-xdna2/releases/download/v0.1.2-alpha/SHA256SUMS) | Manifeste SHA-256 / SHA-256 manifest |
| [`SHA256SUMS.sig`](https://github.com/maccappuccino/olala-xdna2/releases/download/v0.1.2-alpha/SHA256SUMS.sig) | Signature RSA/SHA-256 du manifeste / Manifest signature |
| [`llama-xdna2-release-public.pem`](https://github.com/maccappuccino/olala-xdna2/releases/download/v0.1.2-alpha/llama-xdna2-release-public.pem) | Clé publique / Public key |

## Vérification de la publication · Release verification

L’empreinte SHA-256 SPKI de la clé de publication durable établie pour v0.1.1-alpha est `ea494f3394a15759830da4d1880eb14c935418aff78317c3eef2b7b5628b1e41`. Vérifier cette empreinte via un canal déjà authentifié, puis vérifier la signature du manifeste, les empreintes de l’installateur et du binaire choisi avant toute exécution. Le manifeste signé contient les deux archives binaires. Le guide vérifie uniquement les fichiers nécessaires à l’installation choisie, même si les autres archives n’ont pas été téléchargées. Pour vérifier le manifeste complet, télécharger les quatre fichiers qu’il couvre et utiliser `sha256sum --strict -c SHA256SUMS` après validation de la signature.

The durable release key established for v0.1.1-alpha has SPKI SHA-256 fingerprint `ea494f3394a15759830da4d1880eb14c935418aff78317c3eef2b7b5628b1e41`. Confirm this fingerprint through a previously authenticated channel, then verify the manifest signature and the checksums of the installer and the selected binary before running either. The signed manifest covers both binary archives. The guide checks the files needed for the chosen installation even when the other archives have been omitted. To check the entire manifest, obtain all four covered files and run `sha256sum --strict -c SHA256SUMS` after verifying the signature.

[Installation française](../README.md#vérifier-et-installer) · [English installation](../README.en.md#verify-and-install) · [Empreinte publiée · Published fingerprint](telechargements-v0.1.1-alpha.md) · [OpenSSL signature verification](https://docs.openssl.org/3.5/man1/openssl-dgst/)

[Rapport de validation / Validation report](validation-finale-v0.1.2-alpha.md) · [Sources](sources-v0.1.2-alpha.md)

Le gestionnaire télécharge les GGUF directement depuis les URL Hugging Face épinglées du catalogue après confirmation. Il permet aussi l’import local. Les deux distributions utilisent le même magasin de modèles. Aucun GGUF, poids dérivé ou cache de téléchargement ne fait partie des archives ou des fichiers à publier sur GitHub.

The manager downloads GGUF files directly from the catalog’s pinned Hugging Face URLs after confirmation. It also supports local imports. Both distributions use the same model store. GGUF files, derived weights and download caches are excluded from the archives and GitHub release assets.
