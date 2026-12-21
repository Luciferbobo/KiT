"""pytest root conftest: put the repo root on sys.path so kit_v1 can be imported."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
