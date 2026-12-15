"""Closed-handle sensor/navigation fixture; arrangement is not autonomy input."""
import copy,math,sys
from pathlib import Path
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'nara-sim/tools'))
from generate_door_lab import add,box,doorway


def generate(output):
    tree=ET.parse(ROOT/'nara-sim/src/smartwheelchair/worlds/nara_door_lab.world')
    world=tree.getroot().find('world');world.set('name','handle_navigation_validation')
    models=list(world.findall('model'))
    for model in models:
        if model.get('name')!='floor':world.remove(model)
    doorway(world,'test_glass_frame',3.,0.,yaw=math.pi/2,gap=1.6)
    glass=copy.deepcopy(next(m for m in models if m.get('name')=='gallery_glass'))
    # Match the 0.30 m sliding setback behind the X=3.0 frame/jambs so the leaf
    # and pull handles clear both jambs across the entire 1.75 m stroke.
    glass.find('pose').text=f'3.3 0 .04 0 0 {math.pi/2}'
    world.append(glass)
    room=add(world,'model',name='validation_room');add(room,'static','true');link=add(room,'link',name='walls')
    for name,position,size in [('rear',(-3.,0.,1.3),(.15,8.,2.6)),('front',(7.,0.,1.3),(.15,8.,2.6)),
        ('left',(2.,4.,1.3),(10.,.15,2.6)),('right',(2.,-4.,1.3),(10.,.15,2.6)),
        ('jamb_left',(3.,2.4,1.3),(.15,3.2,2.6)),('jamb_right',(3.,-2.4,1.3),(.15,3.2,2.6))]:
        box(link,name,(*position,0,0,0),size,'.58 .62 .65 1')
    Path(output).parent.mkdir(parents=True,exist_ok=True);ET.indent(tree);tree.write(output,encoding='utf-8',xml_declaration=True)


if __name__=='__main__':generate(sys.argv[1])
