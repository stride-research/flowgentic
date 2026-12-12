import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))  # _engines, the helpers beside the tests
sys.path.insert(0, str(here.parent / "scale"))  # _basics: until, FAST
