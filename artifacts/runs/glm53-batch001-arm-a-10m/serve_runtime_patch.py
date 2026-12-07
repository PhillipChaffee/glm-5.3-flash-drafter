"""Update only the approved setuptools wheel in the historical serving image."""


def patch_setuptools(url,wheel_sha,metadata_sha):
    import hashlib
    import importlib.metadata as md
    import shutil
    import subprocess
    import sys
    import tempfile
    import urllib.request
    from pathlib import Path

    if md.version("setuptools")!="80.10.2":
        raise ValueError("Unexpected original serving build dependency")
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/url.rsplit("/",1)[1]
        with urllib.request.urlopen(url,timeout=40) as source,path.open("wb") as out:
            shutil.copyfileobj(source,out)
        with path.open("rb") as source:
            if hashlib.file_digest(source,"sha256").hexdigest()!=wheel_sha:
                raise ValueError("Serving wheel differs from approved lock")
        subprocess.run([sys.executable,"-m","pip","--isolated","install","--disable-pip-version-check","--no-cache-dir","--no-index",
                        "--no-deps","--no-compile","--force-reinstall",str(path)],check=True)
    dist=md.distribution("setuptools")
    if dist.version!="84.1.0" or hashlib.sha256(dist.read_text("METADATA").encode()).hexdigest()!=metadata_sha:
        raise ValueError("Serving image did not install the approved setuptools wheel")


def read_serving_runtime():
    import hashlib
    from importlib import metadata as md
    from packaging.utils import canonicalize_name
    import modal
    import torch
    import vllm
    ds={}
    for dist in md.distributions():
        if dist.metadata.get("Name"):
            ds[canonicalize_name(dist.metadata["Name"])]=[dist.version,hashlib.sha256((dist.read_text("METADATA") or "").encode()).hexdigest()]
    return {"call_id":modal.current_function_call_id(),"torch":str(torch.__version__),"vllm":vllm.__version__,"packages":ds}
