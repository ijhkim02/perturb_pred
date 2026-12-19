"""Download the Kang et al. (2018) IFN-beta PBMC data (GEO GSE96583, batch 2)."""
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

SERIES = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96583/suppl/"
SAMPLE = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2560nnn/{gsm}/suppl/"

FILES = [
    SERIES + "GSE96583_batch2.genes.tsv.gz",
    SERIES + "GSE96583_batch2.total.tsne.df.tsv.gz",
    SAMPLE.format(gsm="GSM2560248") + "GSM2560248_2.1.mtx.gz",       # control
    SAMPLE.format(gsm="GSM2560248") + "GSM2560248_barcodes.tsv.gz",
    SAMPLE.format(gsm="GSM2560249") + "GSM2560249_2.2.mtx.gz",       # IFN-beta stimulated
    SAMPLE.format(gsm="GSM2560249") + "GSM2560249_barcodes.tsv.gz",
]


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for url in FILES:
        dest = RAW / url.rsplit("/", 1)[1]
        if dest.exists():
            print(f"skip  {dest.name}")
            continue
        print(f"get   {dest.name}")
        urllib.request.urlretrieve(url, dest)
    for f in sorted(RAW.iterdir()):
        print(f"{f.stat().st_size / 1e6:8.1f} MB  {f.name}")


if __name__ == "__main__":
    main()
