"""Configure MLflow tracking to DagHub. Import and call setup() before any mlflow call.

Authentication: set DAGSHUB_USER_TOKEN env var, or run:
    dvc remote modify origin --local password <your-dagshub-token>
"""
OWNER = "rohxn08"
REPO  = "FLAME"


def setup() -> bool:
    """Point MLflow at DagHub. Returns True if setup succeeded, False if dagshub not installed."""
    try:
        import dagshub
        dagshub.init(repo_owner=OWNER, repo_name=REPO, mlflow=True)
        return True
    except ImportError:
        return False
