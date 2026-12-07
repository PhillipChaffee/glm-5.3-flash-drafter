"""Install the hash-locked Linux trainer in a Python environment separate from Modal."""


def build_locked_runtime(lock_sha256, site_sha256):
    import hashlib
    import json
    import os
    import shutil
    import subprocess
    import tempfile
    import urllib.request
    import zipfile
    from pathlib import Path

    lock=Path("/opt/glm-lock/arm-a-trainer/pylock.toml")
    if hashlib.sha256(lock.read_bytes()).hexdigest()!=lock_sha256:
        raise ValueError("Changed build lock")
    python="/usr/local/bin/python3.12"
    if subprocess.check_output([python,"-I","-B","-c","import platform;print(platform.python_version())"],text=True).strip()!="3.12.1":
        raise ValueError("Base interpreter is not the audited CPython 3.12.1")
    with tempfile.TemporaryDirectory(prefix="arm-a-wheel-build-") as td:
        tmp=Path(td)
        wheel=tmp/"uv.whl"
        url="https://files.pythonhosted.org/packages/4e/be/7c66d350f833eb437f9aa0875655cc05e07b441e3f4a770f8bced56133f7/uv-0.11.3-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
        with urllib.request.urlopen(url,timeout=50) as source, wheel.open("wb") as out:
            shutil.copyfileobj(source,out)
        with wheel.open("rb") as handle:
            if hashlib.file_digest(handle,"sha256").hexdigest()!="0fde893b5ab9f6997fe357138e794bac09d144328052519fbbe2e6f72145e457":
                raise ValueError("uv bootstrap wheel digest differs")
        uv=tmp/"uv"
        with zipfile.ZipFile(wheel) as arch:
            entry,=[n for n in arch.namelist() if n.rsplit("/",1)[-1]=="uv"]
            with arch.open(entry) as src, uv.open("wb") as out:
                shutil.copyfileobj(src,out)
        uv.chmod(0o755)
        subprocess.run([python,"-I","-B","-m","venv","--without-pip","/opt/arm-a-trainer"],check=True)
        env={"PATH":"/usr/local/bin:/usr/bin:/bin","HOME":str(tmp),"UV_CACHE_DIR":str(tmp/"cache"),"UV_CONCURRENT_DOWNLOADS":"4",
             "UV_PYTHON_DOWNLOADS":"never","PYTHONDONTWRITEBYTECODE":"1"}
        subprocess.run([str(uv),"--no-config","pip","sync","--python","/opt/arm-a-trainer/bin/python","--link-mode","copy",
                        "--only-binary",":all:","--require-hashes","--strict",str(lock)],env=env,timeout=1100,check=True)
    result=json.loads(subprocess.check_output(["/opt/arm-a-trainer/bin/python","-I","-B","/opt/glm-lock/check_trainer_lock.py","--runtime"],
                       env={"PATH":"/usr/local/bin:/usr/bin:/bin","HOME":"/tmp"},text=True,timeout=240))
    if result["site_packages_sha256"]!=site_sha256 or result["lock_sha256"]!=lock_sha256:
        raise ValueError("Installed runtime failed its independent file check")
    Path("/opt/glm-runtime-build.json").write_text(json.dumps(result,sort_keys=True)+"\n")
    print("Locked runtime built: "+json.dumps(result,sort_keys=True),flush=True)


def inspect_built_runtime():
    import json
    import subprocess
    from pathlib import Path
    import modal

    result=json.loads(subprocess.check_output(["/opt/arm-a-trainer/bin/python","-I","-B","/opt/glm-lock/check_trainer_lock.py","--runtime"],
                       env={"PATH":"/usr/local/bin:/usr/bin:/bin","HOME":"/tmp"},text=True,timeout=360))
    if result!=json.loads(Path("/opt/glm-runtime-build.json").read_bytes()):
        raise ValueError("New process did not reproduce the build receipt")
    return {"call_id":modal.current_function_call_id(),"attestation":result}
