# llama-xdna2 v0.1.1-alpha · Téléchargements / Downloads

[Français](../README.fr.md) · [English](../README.md) · [Préversion GitHub / GitHub prerelease](https://github.com/maccappuccino/olala-xdna2/releases/tag/v0.1.1-alpha)

| Fichier / File | Usage |
|---|---|
| [Archive binaire Linux x86_64 Krackan](https://github.com/maccappuccino/olala-xdna2/releases/download/v0.1.1-alpha/llama-xdna2-v0.1.1-alpha-ui-linux-x86_64-krackan.tar.gz) | Moteur prêt à installer / Ready-to-install engine |
| [Archive source](https://github.com/maccappuccino/olala-xdna2/releases/download/v0.1.1-alpha/llama-xdna2-v0.1.1-alpha-source.tar.gz) | Sources et recette / Source and build recipe |
| [Installateur](https://github.com/maccappuccino/olala-xdna2/releases/download/v0.1.1-alpha/install-llama-xdna2.py) | Installation sans sudo / Unprivileged installation |
| [SHA256SUMS](https://github.com/maccappuccino/olala-xdna2/releases/download/v0.1.1-alpha/SHA256SUMS) | Empreintes des archives et de l’installateur / Checksums of both archives and the installer |
| [SHA256SUMS.sig](https://github.com/maccappuccino/olala-xdna2/releases/download/v0.1.1-alpha/SHA256SUMS.sig) | Signature détachée / Detached signature |
| [Clé publique / Public key](https://github.com/maccappuccino/olala-xdna2/releases/download/v0.1.1-alpha/llama-xdna2-release-public.pem) | Vérification de la signature / Signature verification |

Vérifiez l’empreinte de la clé publique par le canal de confiance indiqué par le mainteneur avant d’exécuter l’installateur. Verify the public key fingerprint through the maintainer’s independent trusted channel before running the installer.

```bash
openssl dgst -sha256 -verify llama-xdna2-release-public.pem \
  -signature SHA256SUMS.sig SHA256SUMS &&
  sha256sum --strict -c SHA256SUMS
```

[Procédure de signature / Signing procedure](signature-v0.1.1-alpha.md) · [Construction depuis les sources / Building from source](sources-v0.1.1-alpha.md) · [Validation indépendante / Independent validation](validation-finale-v0.1.1-alpha.md)
