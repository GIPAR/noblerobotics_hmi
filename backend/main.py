"""Compatibility import. Use python -m backend.app to start the complete gateway."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'nara-sim/src/smartwheelchair/scripts'))
from nara_web_server import app
