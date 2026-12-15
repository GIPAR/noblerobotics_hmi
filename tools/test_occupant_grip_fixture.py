"""The mechanical test must approach a handle on the chair's side of glass."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


def test_rig_handle_and_chair_are_on_same_side_and_contact_pad_frames_match(tmp_path):
    tools=Path(__file__).resolve().parent
    sys.path.insert(0,str(tools))
    from verify_occupant_grip_gazebo import fixture
    path=tmp_path/'rig.world';fixture(path)
    world=ET.parse(path).getroot().find('world')
    chair=world.find("model[@name='occupied_nara_bench']")
    door=world.find("model[@name='gallery_glass']")
    leaf=door.find("link[@name='leaf']");glass=leaf.find("collision[@name='glass_collision']")
    handle=leaf.find("collision[@name='pull_handle_back_collision']")
    door_y=float(door.find('pose').text.split()[1])
    glass_y=door_y+float(glass.find('pose').text.split()[1])
    handle_y=door_y+float(handle.find('pose').text.split()[1])
    chair_y=0.
    assert (chair_y-glass_y)*(handle_y-glass_y)>0, 'A hand must not cross the glass to reach its handle'
    assert chair.find("joint[@name='bench_travel']/child").text=='robot_footprint'
    assert chair.find("plugin[@name='gz::sim::systems::DiffDrive']") is None
    for name in ('front','back'):
        link=chair.find(f"link[@name='occupant_{name}_finger']")
        contact=link.find("sensor[@type='contact']/contact")
        assert link.find(f"collision[@name='{contact.find('collision').text}']") is not None
        assert contact.find('topic') is not None


def test_wheeled_rig_uses_actual_diff_drive_and_floor_without_world_anchor(tmp_path):
    from verify_occupant_grip_gazebo import fixture
    path=tmp_path/'wheeled.world';fixture(path,wheeled=True)
    world=ET.parse(path).getroot().find('world')
    model=world.find("model[@name='occupied_nara_bench']")
    assert world.find("model[@name='floor']/link/collision") is not None
    assert model.find("plugin[@name='gz::sim::systems::DiffDrive']") is not None
    assert model.find("joint[@name='bench_travel']") is None
    assert not any(j.findtext('parent')=='world' for j in model.findall('joint'))
    assert world.find("model[@name='gallery_glass']/plugin[@name='gz::sim::systems::JointPositionController']") is None
