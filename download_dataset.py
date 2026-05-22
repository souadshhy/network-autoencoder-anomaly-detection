import os
import requests

DATA_DIR = "data"

FILES = {
    "KDDTrain_20Percent.txt": "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTrain%2B_20Percent.txt",
    "KDDTest.txt": "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTest%2B.txt",
}


def download_file(url, output_path):
    print(f"Downloading {output_path} ...")
    response = requests.get(url, timeout=60)
    response.raise_for_status()

    with open(output_path, "wb") as file:
        file.write(response.content)

    print(f"Saved: {output_path}")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    for filename, url in FILES.items():
        output_path = os.path.join(DATA_DIR, filename)

        if os.path.exists(output_path):
            print(f"Already exists: {output_path}")
            continue

        download_file(url, output_path)

    print("Dataset download finished.")


if __name__ == "__main__":
    main()
