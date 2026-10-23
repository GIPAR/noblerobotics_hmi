"""Unified entry point: ROS adapter + cognitive gateway + incumbent React HMI."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'nara-sim/src/smartwheelchair/scripts'))
from nara_agent_node import main
if __name__=='__main__':main()
