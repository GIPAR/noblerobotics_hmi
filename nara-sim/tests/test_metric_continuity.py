import copy,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nav_msgs.msg import OccupancyGrid
from nara_metric_continuity import fingerprint,can_resume
import pytest


def message():
    msg=OccupancyGrid();msg.header.frame_id='robot/map';msg.header.stamp.sec=12
    msg.info.width=10;msg.info.height=10;msg.info.resolution=.1;msg.info.origin.orientation.w=1.
    msg.data=[0]*100
    return msg


def test_identical_grid_from_same_live_writer_can_resume_saved_localized_session():
    msg=message();saved={**fingerprint(msg,'writer-a'),'localized':True}
    msg.header.stamp.sec=13
    assert can_resume(saved,fingerprint(msg,'writer-a'))


@pytest.mark.parametrize('fault',['new_writer','rewind','cell','origin','resolution','frame','unlocalized','pose_graph','unknown'])
def test_ambiguous_or_changed_map_does_not_promote_saved_semantic_coordinates(fault):
    msg=message();saved={**fingerprint(msg,'writer-a'),'localized':True};writer='writer-a'
    if fault=='new_writer':writer='writer-b'
    elif fault=='rewind':msg.header.stamp.sec=11
    elif fault=='cell':msg.data[10]=100
    elif fault=='origin':msg.info.origin.position.x=.01
    elif fault=='resolution':msg.info.resolution=.05
    elif fault=='frame':msg.header.frame_id='other/map'
    elif fault=='unlocalized':saved['localized']=False
    elif fault=='unknown':msg.data=[-1]*100
    assert not can_resume(saved,fingerprint(msg,writer),pose_graph_present=fault=='pose_graph')


def test_invalid_grid_never_has_a_continuity_fingerprint():
    msg=message();msg.data=[0]
    assert fingerprint(msg,'writer-a')=={}
    msg=message();msg.info.resolution=float('nan')
    assert fingerprint(msg,'writer-a')=={}
    assert fingerprint(message(),'')=={}
