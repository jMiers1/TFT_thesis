# compare_env_to_requirements.py
import sys
from pathlib import Path
from importlib.metadata import distributions
from packaging.requirements import Requirement


def check_torch_cuda(expect_gpu: bool = False):
    issues = []
    details = {}

    try:
        import torch
    except Exception as exc:
        print("Torch/CUDA runtime check")
        print(f"  - torch import failed: {exc}")
        return 1

    cuda_available = torch.cuda.is_available()
    details["torch_version"] = torch.__version__
    details["torch_cuda_runtime"] = torch.version.cuda
    details["cuda_available"] = cuda_available
    details["gpu_count"] = torch.cuda.device_count() if cuda_available else 0
    details["gpu_name"] = torch.cuda.get_device_name(0) if cuda_available else "N/A"

    print("Torch/CUDA runtime check")
    print(f"  - PyTorch version: {details['torch_version']}")
    print(f"  - CUDA runtime in torch: {details['torch_cuda_runtime']}")
    print(f"  - CUDA available: {details['cuda_available']}")
    print(f"  - GPU count: {details['gpu_count']}")
    print(f"  - GPU name: {details['gpu_name']}")

    if expect_gpu and not cuda_available:
        issues.append("Expected GPU, but torch.cuda.is_available() is False")

    if cuda_available and details["gpu_count"] < 1:
        issues.append("CUDA is reported available, but GPU count is zero")

    if issues:
        print("  - Runtime issues:")
        for issue in issues:
            print(f"    * {issue}")
        print()
        return 1

    print("  - Runtime check passed")
    print()
    return 0

def norm(name: str) -> str:
    return name.lower().replace("_", "-")

def load_installed():
    installed = {}
    for d in distributions():
        name = d.metadata.get("Name")
        if name:
            installed[norm(name)] = d.version
    return installed

def compare(requirements_path: str):
    installed = load_installed()

    missing = []
    mismatched = []
    parse_errors = []

    with open(requirements_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue

            try:
                req = Requirement(line)
            except Exception:
                parse_errors.append(line)
                continue

            pkg = norm(req.name)
            got = installed.get(pkg)

            if got is None:
                missing.append(req.name)
                continue

            if req.specifier and not req.specifier.contains(got, prereleases=True):
                mismatched.append((req.name, str(req.specifier), got))

    print(f"Checked: {requirements_path}")
    print(f"Missing: {len(missing)}")
    print(f"Mismatched: {len(mismatched)}")
    print(f"Parse errors: {len(parse_errors)}")
    print()

    if missing:
        print("Missing packages:")
        for p in missing:
            print(f"  - {p}")
        print()

    if mismatched:
        print("Version mismatches:")
        for name, expected, got in mismatched:
            print(f"  - {name}: expected {expected}, installed {got}")
        print()

    if parse_errors:
        print("Unparsed requirement lines:")
        for line in parse_errors:
            print(f"  - {line}")
        print()

    # Exit non-zero if not clean (useful in CI/job scripts)
    return 1 if (missing or mismatched or parse_errors) else 0

if __name__ == "__main__":
    # req_file = sys.argv[1] if len(sys.argv) > 1 else "requirements-tft.txt"
    # raise SystemExit(compare(req_file))

    req_file = None
    expect_gpu = False

    # Optional args:
    #   python validate_tft_env.py
    #   python validate_tft_env.py requirements-tft.txt
    #   python validate_tft_env.py requirements-tft.txt --expect-gpu
    for arg in sys.argv[1:]:
        if arg == "--expect-gpu":
            expect_gpu = True
        else:
            # Some schedulers/platforms inject script paths as args.
            # Only treat requirement-like files as requirement input.
            lower = arg.lower()
            if lower.endswith(".txt") or lower.endswith(".in"):
                req_file = arg

    if req_file is None:
        candidates = [
            Path("requirements-tft.txt"),
            Path("requirements-clean.txt"),
            Path("requirements.txt"),
        ]
        for candidate in candidates:
            if candidate.exists():
                req_file = str(candidate)
                break

    if req_file is None:
        print("No requirements file found. Provide one explicitly, e.g.:")
        print("  python validate_tft_env.py requirements-tft.txt --expect-gpu")
        raise SystemExit(2)

    req_exit = compare(req_file)
    runtime_exit = check_torch_cuda(expect_gpu=expect_gpu)
    raise SystemExit(1 if (req_exit or runtime_exit) else 0)