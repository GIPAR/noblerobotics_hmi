"""Open-door fixture; arrangement is test data, never navigation input."""
import math
import os
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'nara-sim/tools'))
from generate_door_lab import add,box,doorway,door


def generate(output):
    tree=ET.parse(ROOT/'nara-sim/src/smartwheelchair/worlds/nara_door_lab.world')
    world=tree.getroot().find('world');world.set('name','open_door_navigation_validation')
    furnished = os.getenv('NARA_DOOR_TRIAL_FURNISHED') == '1'
    furniture = [model for model in world.findall('model')
                 if model.get('name') in {'accessible_social_table','social_chair_0','social_chair_1'}]
    table_source = next((model for model in furniture if model.get('name') == 'accessible_social_table'), None)
    table_pose = list(map(float, table_source.find('pose').text.split())) if table_source is not None else [0., 0.]
    for model in list(world.findall('model')):
        if model.get('name')!='floor':world.remove(model)
    layout=os.getenv('NARA_DOOR_TRIAL_LAYOUT')
    lateral=layout=='lateral'
    if lateral:
        for side in (-1,1):doorway(world,'test_frame_'+str(side),3.,side*2.,gap=1.8)
    else:
        doorway(world,'test_open_frame',3.,0.,yaw=math.pi/2,gap=1.6)
        if layout=='automatic':
            door(world,'fixture_access',3.,0.,'automatic')
            leaf=world.find("model[@name='fixture_access']")
            leaf.find('pose').text='3.3 0 .04 0 0 1.5707963267948966'
        if layout=='hinged':
            door(world,'fixture_swing',3.,0.,'hinged')
            leaf=world.find("model[@name='fixture_swing']")
            # Hinge at (3.20, +0.78) with yaw=-pi/2 spans Y in [-0.78, +0.78] when
            # closed and swings cleanly into +X across the full 1.55 rad stroke.
            leaf.find('pose').text=f'3.2 .78 .04 0 0 {-math.pi/2}'
        if layout == 'glass':
            # Recreate a stationary leaf at a measured opening for this
            # sensor/SLAM trial. Pose and joint state are fixture inputs only.
            opening = float(os.environ['NARA_DOOR_TRIAL_GLASS_OPENING_M'])
            if not 0. <= opening <= 1.75:
                raise ValueError('Glass opening outside the fixture travel')
            door(world, 'fixture_glass', 3., 0., 'glass_sliding')
            model = world.find("model[@name='fixture_glass']")
            model.find('pose').text = f'3.3 0 .04 0 0 {math.pi/2}'
            model.find("link[@name='leaf']/pose").text = f'{opening} 0 1.07 0 0 0'
            joint = model.find("joint[@name='opening']")
            joint.set('type', 'fixed')
            joint.remove(joint.find('axis'))
            for plugin in model.findall('plugin'):
                model.remove(plugin)
    room=add(world,'model',name='validation_room');add(room,'static','true')
    link=add(room,'link',name='walls')
    walls=([('rear',(-3.,0.,1.3),(.15,12.,2.6)),('front',(8.,0.,1.3),(.15,12.,2.6)),
        ('outer_left',(2.5,6.,1.3),(11.,.15,2.6)),('outer_right',(2.5,-6.,1.3),(11.,.15,2.6))]+
        [(f'corridor_{side}_{index}',(x,side*2.,1.3),(length,.15,2.6))
         for side in (-1,1) for index,x,length in [(0,-.5,5.),(1,6.,4.)]] if lateral else
        [('rear',(-3.,0.,1.3),(.15,8.,2.6)),('front',(7.,0.,1.3),(.15,8.,2.6)),
        ('left',(2.,4.,1.3),(10.,.15,2.6)),('right',(2.,-4.,1.3),(10.,.15,2.6)),
        ('jamb_left',(3.,2.4,1.3),(.15,3.2,2.6)),('jamb_right',(3.,-2.4,1.3),(.15,3.2,2.6))])
    for name,position,size in walls:
        box(link,name,(*position,0,0,0),size,'.58 .62 .65 1')
    if furnished:
        if layout not in {'glass', 'automatic', 'hinged'}:
            raise ValueError('The furnished layout requires a frontal door fixture')
        dx, dy = 5.4 - table_pose[0], -2.2 - table_pose[1]
        for model in furniture:
            pose = model.find('pose')
            x,y,z,roll,pitch,yaw = map(float,pose.text.split())
            pose.text = f'{x+dx} {y+dy} {z} {roll} {pitch} {yaw}'
            world.append(model)
    if os.getenv('NARA_DOOR_TRIAL_OBSTRUCTION')=='offcentre':
        # Evaluation only: one side of the opening is partially occupied.
        # The executor receives RGB-D/SLAM, never these coordinates or labels.
        assert not lateral,'Use the frontal fixture for this obstruction case'
        box(link,'offset_obstruction',(3.,.48,.5,0,0,0),(.2,.22,1.),'.4 .4 .4 1')
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    ET.indent(tree);tree.write(output,encoding='utf-8',xml_declaration=True)


if __name__=='__main__':generate(sys.argv[1])
