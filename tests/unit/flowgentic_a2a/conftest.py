import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))  # _loopback, the helpers beside the tests
sys.path.insert(0, str(here.parent / "scale"))  # _basics: scripted models, until
