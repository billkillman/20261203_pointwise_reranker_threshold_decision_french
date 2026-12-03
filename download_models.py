"""Télécharge les poids des modèles de l'expérience, aux révisions exactes utilisées pour les résultats publiés.

À lancer sur un poste connecté à Internet ; copier ensuite le dossier dans l'environnement cible et le désigner par
LOCAL_MODELS_DIR : le notebook charge alors les modèles sans aucun accès réseau.

Usage :
    pip install huggingface_hub
    python download_models.py DOSSIER [--scale reduced|full]
"""
import argparse
from pathlib import Path

# Modèles chargés à chaque échelle (SCALE dans le notebook).
MODELS = {'reduced': ['BAAI/bge-reranker-v2-m3', 'Qwen/Qwen3-Reranker-0.6B', 'srpone/zoowork-instinct-reranker-0.8b'], 'full': ['BAAI/bge-reranker-v2-m3', 'Qwen/Qwen3-Reranker-0.6B', 'srpone/zoowork-instinct-reranker-0.8b', 'srpone/zoowork-instinct-reranker-2b']}
# Révision (commit Hugging Face) de chaque modèle : les mêmes poids que pour les résultats publiés.
REVISIONS = {'BAAI/bge-reranker-v2-m3': '953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e', 'Qwen/Qwen3-Reranker-0.6B': 'e61197ed45024b0ed8a2d74b80b4d909f1255473', 'srpone/zoowork-instinct-reranker-0.8b': 'ca19763f16090ee680b66c0964e18c1bbed3659a', 'srpone/zoowork-instinct-reranker-2b': '37e8252adbae8b5c3cf41d8195a031f5d2da0398'}


def main() -> None:
    """Télécharge chaque modèle de l'échelle demandée dans DOSSIER/org--nom."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", help="dossier de destination")
    parser.add_argument("--scale", choices=sorted(MODELS), default="full", help="échelle (défaut : full)")
    args = parser.parse_args()
    from huggingface_hub import snapshot_download
    for model_id in MODELS[args.scale]:
        target = Path(args.folder) / model_id.replace("/", "--")
        snapshot_download(model_id, revision=REVISIONS.get(model_id), local_dir=target)
        print(f"{model_id} -> {target}")


if __name__ == "__main__":
    main()
