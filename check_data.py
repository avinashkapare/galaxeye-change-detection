from pathlib import Path
import yaml

with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

DATA_DIR = Path(config["data_dir"])

for split in ["train", "val", "test"]:
    print("\n", split.upper())
    for folder in ["pre-event", "post-event", "target"]:
        files = list((DATA_DIR / split / folder).glob("*.tif"))
        print(folder, ":", len(files))
        if files:
            print("sample:", files[0])
