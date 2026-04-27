import os
import json
from datetime import datetime

# Root directory (current project root)
ROOT_DIR = os.getcwd()

# New workspace folder
WORKSPACE = os.path.join(ROOT_DIR, "workspace_pipeline")

# Folder structure
folders = [
    "input/pdf",
    "extracted/text_chunks",
    "extracted/images",
    "extracted/captions",
    "extracted/embeddings",
    "output/vectorstore",
    "output/logs"
]

def create_structure():
    print("Creating workspace folders...\n")

    for folder in folders:
        path = os.path.join(WORKSPACE, folder)
        os.makedirs(path, exist_ok=True)
        print(f"Created: {path}")

    # Create pipeline info file
    info_file = os.path.join(WORKSPACE, "pipeline_info.json")

    if not os.path.exists(info_file):
        info = {
            "pipeline_name": "workspace_pipeline",
            "created_at": datetime.now().isoformat(),
            "description": "Isolated pipeline workspace"
        }

        with open(info_file, "w") as f:
            json.dump(info, f, indent=4)

        print("\nCreated pipeline_info.json")

    print("\nWorkspace ready.")

if __name__ == "__main__":
    create_structure()
