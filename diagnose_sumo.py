import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent
sumo_exe = Path(sys.executable).parent / "sumo.exe"


def check(label, arguments, cwd):
    print(f"\n=== {label} ===", flush=True)

    try:
        result = subprocess.run(
            [str(sumo_exe), *arguments],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        print("TIMEOUT: SUMO не завершився за 30 секунд.", flush=True)
        return 124

    print("STDOUT:\n", result.stdout or "(empty)", flush=True)
    print("STDERR:\n", result.stderr or "(empty)", flush=True)
    print("SUMO exit code:", result.returncode, flush=True)
    return result.returncode


with tempfile.TemporaryDirectory(prefix="dtcalib_probe_") as folder:
    probe = Path(folder)
    os.environ["SUMO_HOME"] = str(probe)
    print("Test SUMO_HOME:", os.environ["SUMO_HOME"], flush=True)
    print("Temporary directory:", probe, flush=True)

    if not str(probe).isascii():
        raise RuntimeError(
            "Шлях тимчасової папки теж містить символи поза ASCII. "
            "Надішли цей вивід."
        )

    code = check("1. SUMO VERSION", ["--version"], probe)

    if code == 0:
        shutil.copytree(root / "scenario", probe / "scenario")

        arguments = [
            "-n", "scenario/network/corridor.net.xml",
            "-r", "scenario/routes/routes.rou.xml",
            "-a", ",".join([
                "scenario/routes/vtypes.add.xml",
                "scenario/detectors/detectors.add.xml",
            ]),
            "--begin", "19800",
            "--end", "19801",
            "--no-step-log", "true",
            "--verbose", "true",
            "--xml-validation", "never",
            "--xml-validation.net", "never",
            "--xml-validation.routes", "never",
        ]

        code = check(
            "2. NETWORK ONLY, VERBOSE",
            arguments,
            probe,
        )

raise SystemExit(code)