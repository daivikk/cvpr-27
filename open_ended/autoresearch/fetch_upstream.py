"""Clone karpathy/autoresearch at the commit the paper used into ./upstream."""
import subprocess
from pathlib import Path

URL = "https://github.com/karpathy/autoresearch"
COMMIT = "228791fb499afffb54b46200aca536f79142f117"

dest = Path(__file__).resolve().parent / "upstream"
if not dest.exists():
    subprocess.run(["git", "clone", "--quiet", URL, str(dest)], check=True)
subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", COMMIT], check=True)
print(f"{dest} at {COMMIT[:7]}")
