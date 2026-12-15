"""Isolated evaluation fixture; poses below are never autonomy inputs.

Retains the production floor/rendering plugins and the study table/chairs,
rearranged so a sensor/navigation trial can run without the operator's world.
"""
import copy
import math
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'nara-sim/tools'))
from generate_door_lab import add,box


def generate(output):
    layout = os.getenv('NARA_TABLE_TRIAL_LAYOUT', 'front-free')
    if layout not in {'front-free', 'side-free'}:
        raise ValueError('Unknown table fixture layout')
    source=ROOT/'nara-sim/src/smartwheelchair/worlds/nara_door_lab.world'
    tree=ET.parse(source);world=tree.getroot().find('world')
    world.set('name','table_navigation_validation')
    models=list(world.findall('model'))
    for model in models:
        if model.get('name')!='floor':world.remove(model)
    table=next(m for m in models if m.get('name')=='accessible_social_table')
    table_pose=list(map(float,table.find('pose').text.split()))
    table_x,table_y=table_pose[0],table_pose[1]
    world.append(copy.deepcopy(table));world[-1].find('pose').text='3.6 0 .01 0 0 -1.5707963267948966'
    # The original south bay becomes the west bay, facing the initial camera.
    # Ground truth selects only fixture arrangement, never a destination pose.
    chairs=[m for m in models if m.get('name','').startswith('social_chair_')]
    if len(chairs)!=4:raise ValueError('Expected the four production study chairs')
    for chair in chairs:
        chair=copy.deepcopy(chair);pose=list(map(float,chair.find('pose').text.split()))
        x,y=pose[0]-table_x,pose[1]-table_y
        pose[0],pose[1]=3.6+y,-x;pose[5]-=math.pi/2
        if layout == 'side-free' and chair.get('name') == 'social_chair_3':
            # Block the original front bay with the same chair facing inward (+X)
            # and leave the neighbouring side free. No pose is exported to autonomy.
            pose[0], pose[1], pose[5] = 2.55, 0., -math.pi/2
        chair.find('pose').text=' '.join(map(str,pose));world.append(chair)
    room=add(world,'model',name='validation_room');add(room,'static','true');link=add(room,'link',name='walls')
    for name,position,size in [('rear',(-3.,0.,1.3),(.15,8.,2.6)),('front',(7.,0.,1.3),(.15,8.,2.6)),
                               ('left',(2.,4.,1.3),(10.,.15,2.6)),('right',(2.,-4.,1.3),(10.,.15,2.6))]:
        box(link,name,(*position,0,0,0),size,'.58 .62 .65 1')
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    ET.indent(tree);tree.write(output,encoding='utf-8',xml_declaration=True)


if __name__=='__main__':generate(sys.argv[1])
