import sys

import torch

# Upstream supermimic decorates several CPU-compatible helpers with torch.compile,
# whose Inductor backend requires an MSVC C++ compiler on Windows. Fall back to
# eager execution on Windows CPU so local tests run cleanly without cl.exe.
if sys.platform == "win32" and not torch.cuda.is_available():
    torch._dynamo.config.disable = True


def pytest_addoption(parser):
    parser.addoption(
        "--reference",
        action="store_true",
        help="Use official SuperMimic instead of student code",
    )
