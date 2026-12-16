"""Download the Variant-5 (IT Helpdesk & Incident Resolution) source PDFs into raw_pdfs/.

Usage:  python scripts/download_pdfs.py
Idempotent: skips files that already exist.
"""
from pathlib import Path
import urllib.request

RHEL = "https://docs.redhat.com/en/documentation/red_hat_enterprise_linux/9/pdf"

SOURCES = {
    # Red Hat Enterprise Linux 9 system administration guides
    "rhel9_configuring_basic_system_settings.pdf":
        f"{RHEL}/configuring_basic_system_settings/Red_Hat_Enterprise_Linux-9-Configuring_basic_system_settings-en-US.pdf",
    "rhel9_managing_storage_devices.pdf":
        f"{RHEL}/managing_storage_devices/Red_Hat_Enterprise_Linux-9-Managing_storage_devices-en-US.pdf",
    "rhel9_configuring_and_managing_networking.pdf":
        f"{RHEL}/configuring_and_managing_networking/Red_Hat_Enterprise_Linux-9-Configuring_and_managing_networking-en-US.pdf",
    "rhel9_security_hardening.pdf":
        f"{RHEL}/security_hardening/Red_Hat_Enterprise_Linux-9-Security_hardening-en-US.pdf",
    # Ubuntu Server documentation (full server administration guide)
    "ubuntu_server_guide.pdf":
        "https://documentation.ubuntu.com/server/_/downloads/en/latest/pdf/",
    # ITSM / incident-process side (public-domain NIST guides; ITIL practice guides are paywalled)
    "nist_sp800-61r2_incident_handling.pdf":
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-61r2.pdf",
    "nist_sp800-40r4_patch_management.pdf":
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-40r4.pdf",
}


def main(out_dir: str = "raw_pdfs") -> None:
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    for name, url in SOURCES.items():
        dest = out / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"skip  {name}")
            continue
        print(f"fetch {name}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as r, open(dest, "wb") as f:
            f.write(r.read())
    write_manifest(out)


def write_manifest(out: Path, manifest: str = "reports/sources.csv") -> None:
    """Record URL, sha256, size, page count and file date for reproducibility."""
    import csv, datetime, hashlib
    import fitz
    Path(manifest).parent.mkdir(exist_ok=True)
    with open(manifest, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "url", "pages", "bytes", "sha256", "downloaded"])
        for name, url in SOURCES.items():
            p = out / name
            with fitz.open(p) as pdf:
                pages = len(pdf)
            w.writerow([name, url, pages, p.stat().st_size,
                        hashlib.sha256(p.read_bytes()).hexdigest(),
                        datetime.date.fromtimestamp(p.stat().st_mtime).isoformat()])
    print(f"manifest -> {manifest}")


if __name__ == "__main__":
    main()
