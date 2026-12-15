#!/usr/bin/env python3
"""Door-study variant. Simulator fixtures are not a semantic-map data source.

Preserves the original world and its map identity. Physical door leaves have
collisions and joints; joint targets belong to the simulation fixture controller.
Visual upgrade: OGRE2 PBR materials (anodised frames, oak hinged leaf, tinted
glass with manifestation bands, sliding-track hardware). Every added part is
visual-only (collision=False); collision boxes, joints and topics are unchanged.
"""
import importlib.util,json,math
from pathlib import Path
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]/'src/smartwheelchair'
_spec=importlib.util.spec_from_file_location('nara_research_world_materials',Path(__file__).resolve().parent/'generate_research_world.py')
_research=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_research)
FRAME=_research.FRAME
ALU='.72 .75 .77 1'

def add(parent,tag,text=None,**attrs):
 e=ET.SubElement(parent,tag,**attrs)
 if text is not None:e.text=str(text)
 return e

def box(link,name,pose,size,color,collision=True,mat=None,**override):
 for kind in ('visual','collision') if collision else ('visual',):
  part=add(link,kind,name=name+'_'+kind);add(part,'pose',' '.join(map(str,pose)))
  add(add(add(part,'geometry'),'box'),'size',' '.join(map(str,size)))
  if kind=='visual':
   if mat:_research.material(part,color,mat,**override)
   else:material=add(part,'material');add(material,'ambient',color);add(material,'diffuse',color)
   if color.split()[-1]!='1':add(part,'transparency',.55)

def inertial(link,mass,size):
 x,y,z=size;i=add(link,'inertial');add(i,'mass',mass);tensor=add(i,'inertia')
 for name,value in [('ixx',mass*(y*y+z*z)/12),('iyy',mass*(x*x+z*z)/12),('izz',mass*(x*x+y*y)/12),('ixy',0),('ixz',0),('iyz',0)]:add(tensor,name,value)

def doorway(world,name,x,y,yaw=0,gap=1.6):
 model=add(world,'model',name=name);add(model,'static','true');add(model,'pose',f'{x} {y} .01 0 0 {yaw}')
 link=add(model,'link',name='frame')
 # Dark anodised aluminium against warm off-white plaster: genuine jamb contrast
 # (classic material, see JAMB_PBR in generate_research_world.py).
 for side in (-1,1):box(link,'jamb_'+str(side),(side*(gap/2+.09),0,1.1,0,0,0),(.16,.30,2.2),FRAME,mat=_research.JAMB_PBR)
 box(link,'lintel',(0,0,2.3,0,0,0),(gap+.34,.30,.2),FRAME,mat=_research.JAMB_PBR)

def door(world,identifier,x,y,kind):
 # Sliding hardware runs BEHIND the frame. The pull handle projects 10 cm
 # toward the corridor: keep it clear of the 15 cm-deep existing jambs.
 # This is fixture mechanics only, never perception/navigation knowledge.
 setback=.30 if kind in ('automatic','glass_sliding') else .20
 model=add(world,'model',name=identifier);add(model,'pose',f'{x} {y+setback} .04 0 0 0')
 fixture=add(model,'link',name='fixture');inertial(fixture,1,(.02,.02,.02))
 anchor=add(model,'joint',name='world_anchor',type='fixed');add(anchor,'parent','world');add(anchor,'child','fixture')
 leaf=add(model,'link',name='leaf');width=1.56;height=2.14
 hinged=kind=='hinged';offset=width/2 if hinged else 0
 add(leaf,'pose',f'{offset} 0 {height/2} 0 0 0');inertial(leaf,18 if kind=='glass_sliding' else 25,(width,.045,height))
 if kind=='glass_sliding':
  box(leaf,'glass',(0,0,0,0,0,0),(width,.035,height),'.55 .78 .85 .45',mat='glass')
  for sign in (-1,1):
   box(leaf,'rail_'+str(sign),(sign*(width/2-.025),0,0,0,0,0),(.05,.06,height),'.28 .32 .35 1',mat='alu')
   box(leaf,'bar_'+str(sign),(0,0,sign*(height/2-.025),0,0,0),(width,.06,.05),'.28 .32 .35 1',mat='alu')
  # Leave 47.5 mm behind the handle for fingers; the previous 12.5 mm gap
  # made an actual hand approach collide with glass before acquiring grip.
  box(leaf,'pull_handle',(-width/2+.16,-.10,-.1,0,0,0),(.045,.07,.35),ALU,mat='alu')
  box(leaf,'pull_handle_back',(-width/2+.16,.10,-.1,0,0,0),(.045,.07,.35),ALU,mat='alu')
  # Visible mounting hardware: floating bars looked like objects behind glass.
  # These small decorative parts do not alter the validated collision/grip rig.
  for side in (-1,1):
   for z in (-.22,.02):
    box(leaf,f'handle_mount_{side}_{z}',(-width/2+.16,side*.04125,z,0,0,0),(.035,.0475,.028),ALU,False,mat='alu')
   box(leaf,f'frosted_safety_band_{side}',(0,side*.0185,.18,0,0,0),(width-.12,.001,.08),'.85 .89 .90 1',False,mat='frost')
   # Manifestation bands at ~0.95 m and ~1.50 m (accessibility glazing practice).
   for tag,z in (('lower',-.17),('upper',.40)):
    box(leaf,f'manifestation_{tag}_{side}',(0,side*.0185,z,0,0,0),(width-.12,.001,.045),'.85 .89 .90 1',False,mat='frost')
 else:
  box(leaf,'panel',(0,0,0,0,0,0),(width,.045,height),'.62 .43 .27 1' if hinged else '.45 .55 .64 1',mat='wood' if hinged else 'laminate')
  for side in (-1,1):
   box(leaf,f'kick_plate_{side}',(0,side*.0235,-height/2+.135,0,0,0),(width-.06,.002,.25),ALU,False,mat='alu')
  if hinged:
   box(leaf,'handle',(width/2-.14,-.08,-.1,0,0,0),(.18,.035,.035),ALU,mat='alu')
   box(leaf,'handle_back',(width/2-.14,.08,-.1,0,0,0),(.18,.035,.035),ALU,mat='alu')
   for side in (-1,1):
    box(leaf,f'handle_mount_{side}',(width/2-.06,side*.0425,-.1,0,0,0),(.035,.04,.035),ALU,False,mat='alu')
   # Hinge knuckles centred on the hinge axis: they rotate in place.
   for k,z in enumerate((-.80,0.,.80)):
    box(leaf,f'hinge_{k}',(-width/2-.006,0,z,0,0,0),(.014,.05,.11),ALU,False,mat='alu')
  else:
   for side in (-1,1):
    box(leaf,f'vision_panel_{side}',(.42,side*.0240,.12,0,0,0),(.16,.003,1.0),'.10 .14 .18 1',False,mat='screen')
 if kind in ('automatic','glass_sliding'):
  # Static overhead track (twin rails) above the full sliding stroke, behind
  # the lintel (world y > 2.15) and 2 cm above the leaf top: visual only.
  span_lo,span_hi=-width/2-.07,width/2+1.75+.07
  centre,length=(span_lo+span_hi)/2,span_hi-span_lo
  box(fixture,'track_header',(centre,-.08,height+.11,0,0,0),(length,.12,.18),'.80 .82 .84 1',False,mat='alu')
  box(fixture,'track_rail',(centre,.03,height+.05,0,0,0),(length,.06,.06),'.28 .32 .35 1',False,mat='alu')
  if kind=='automatic':
   box(fixture,'operator_sensor',(0,.075,height+.045,0,0,0),(.22,.03,.05),'.08 .09 .10 1',False,mat='screen')
 joint=add(model,'joint',name='opening',type='revolute' if hinged else 'prismatic')
 add(joint,'parent','fixture');add(joint,'child','leaf')
 # Joint pose is expressed in the child leaf frame; hinge at its left edge.
 add(joint,'pose',f'{-width/2 if hinged else 0} 0 0 0 0 0')
 axis=add(joint,'axis');add(axis,'xyz','0 0 1' if hinged else '1 0 0')
 limit=add(axis,'limit');add(limit,'lower',0);add(limit,'upper',1.55 if hinged else 1.75);add(limit,'effort',200);add(limit,'velocity',.2)
 dynamics=add(axis,'dynamics');add(dynamics,'damping',5);add(dynamics,'friction',.1)
 # Manual leaves are passive: a position servo holding zero would oppose
 # the occupant's hand and make a physical grip/pull experiment meaningless.
 motorized=kind=='automatic'
 open_pos=1.55 if hinged else 1.75
 if motorized:
  plugin=add(model,'plugin',filename='gz-sim-joint-position-controller-system',name='gz::sim::systems::JointPositionController')
  for k,v in [('joint_name','opening'),('topic',f'/nara_door_lab/{identifier}/target'),('p_gain',100),('d_gain',10),('cmd_max',100),('cmd_min',-100),('initial_position',0)]:add(plugin,k,v)
 publisher=add(model,'plugin',filename='gz-sim-joint-state-publisher-system',name='gz::sim::systems::JointStatePublisher');add(publisher,'joint_name','opening')
 return {'id':identifier,'kind':kind,'joint':'opening',
         'joints':[{'name':'opening','closed':0,'open':open_pos}],
         'motorized':motorized,
         'target_topic':f'/nara_door_lab/{identifier}/target' if motorized else None,
         'closed':0,'open':open_pos,'requires_password':motorized,
         'requires_user_assistance':not motorized,'position':[x,y],
         'purpose':'simulation_fixture_only_not_perception','glass_sensor_model':'opaque collision proxy; not a validated optical glass model' if kind=='glass_sliding' else None}

def articulated(world,identifier,pose,leaves,motor_topic=None):
 """Generic jointed fixture: fixed 'fixture' link + one link/joint per leaf.
 Passive unless motor_topic is given (one JointPositionController per joint,
 all listening to the same target topic)."""
 model=add(world,'model',name=identifier);add(model,'pose',_research._fmt(pose))
 fixture=add(model,'link',name='fixture');inertial(fixture,1,(.02,.02,.02))
 anchor=add(model,'joint',name='world_anchor',type='fixed');add(anchor,'parent','world');add(anchor,'child','fixture')
 for leaf in leaves:
  link=add(model,'link',name=leaf['link']);add(link,'pose',_research._fmt(leaf['pose']))
  inertial(link,leaf.get('mass',25),leaf['size']);_research.emit_parts(link,leaf['parts'])
  joint=add(model,'joint',name=leaf['joint'],type=leaf['type']);add(joint,'parent','fixture');add(joint,'child',leaf['link'])
  add(joint,'pose',_research._fmt(leaf['joint_pose']))
  axis=add(joint,'axis');add(axis,'xyz',leaf['axis'])
  limit=add(axis,'limit');add(limit,'lower',round(leaf['lower'],4));add(limit,'upper',round(leaf['upper'],4));add(limit,'effort',200);add(limit,'velocity',leaf.get('velocity',.2))
  dynamics=add(axis,'dynamics');add(dynamics,'damping',5);add(dynamics,'friction',.1)
 if motor_topic:
  for leaf in leaves:
   plugin=add(model,'plugin',filename='gz-sim-joint-position-controller-system',name='gz::sim::systems::JointPositionController')
   for k,v in [('joint_name',leaf['joint']),('topic',motor_topic),('p_gain',100),('d_gain',10),('cmd_max',100),('cmd_min',-100),('initial_position',0)]:add(plugin,k,v)
 publisher=add(model,'plugin',filename='gz-sim-joint-state-publisher-system',name='gz::sim::systems::JointStatePublisher')
 for leaf in leaves:add(publisher,'joint_name',leaf['joint'])
 return model

def double_leaf_parts(width):
 """Interior wood + glass leaf (leaf-centre frame, hinge at -width/2)."""
 B=_research.B;t,h=.045,2.10;wood='.62 .50 .42 1'
 parts=[B((0,0,0),(width,t,h),'1 1 1 1',col=True,vis=False,n='panel'),
        B((0,0,-.55),(width,t,1.0),'1 1 1 1','wood',diffuse=wood,n='lower_panel'),
        B((0,0,.99),(width-.24,t,.12),'1 1 1 1','wood',diffuse=wood,n='top_rail'),
        B((0,0,.48),(width-.24,.012,.90),'.70 .82 .88 1','glass',alpha=.55,n='glass')]
 for s in (-1,1):
  parts.append(B((s*(width/2-.06),0,.50),(.12,t,1.10),'1 1 1 1','wood',diffuse=wood,n=f'stile_{s}'))
  parts.append(_research.tube((width/2-.10,s*.06,-.30),(width/2-.10,s*.06,.20),.014,_research.INOX,'alu',col=True,n='handle' if s>0 else 'handle_back'))
  for k,z in enumerate((-.25,.15)):parts.append(B((width/2-.10,s*.04,z),(.02,.04,.02),_research.INOX,'alu',n=f'standoff_{s}_{k}'))
 for k,z in enumerate((-.8,0.,.8)):parts.append(B((-width/2-.006,0,z),(.014,.05,.11),_research.INOX,'alu',n=f'hinge_{k}'))
 return parts

def everyday_doors(world):
 """Four more real-world door types in the same world (anchor doors untouched)."""
 R=_research;fixtures=[]
 def entry(identifier,kind,joint_specs,position,width,*,motorized=False,**extra):
  same_closed=len({spec['closed'] for spec in joint_specs})==1
  same_open=len({spec['open'] for spec in joint_specs})==1
  closed_val=joint_specs[0]['closed'] if same_closed else {spec['name']:spec['closed'] for spec in joint_specs}
  open_val=joint_specs[0]['open'] if same_open else {spec['name']:spec['open'] for spec in joint_specs}
  return {'id':identifier,'kind':kind,'joint':joint_specs[0]['name'],
          'joints':joint_specs,'motorized':motorized,
          'target_topic':f'/nara_door_lab/{identifier}/target' if motorized else None,
          'closed':closed_val,'open':open_val,'requires_password':False,
          'requires_user_assistance':not motorized,'position':position,
          'clear_width_m':width,'purpose':'simulation_fixture_only_not_perception','glass_sensor_model':None,**extra}
 # 1) Narrow everyday restroom door in the existing 0.70 m doorway, swings into the room.
 w,h=R.RESTROOM_LEAF['width'],R.RESTROOM_LEAF['height']
 articulated(world,'restroom_swing',(24-w/2,-2.2,.02,0.,0.,0.),[dict(link='leaf',joint='opening',type='revolute',
             pose=(w/2,0.,h/2,0.,0.,0.),size=(w,.04,h),mass=18,parts=R.restroom_leaf_parts(),joint_pose=(-w/2,0.,0.,0.,0.,0.),
             axis='0 0 -1',lower=0.,upper=1.55)])
 fixtures.append(entry('restroom_swing','hinged_narrow',[{'name':'opening','closed':0,'open':1.55}],[24,-2],.70))
 # 2) Panic-bar fire door at the west corridor end, opens outward onto the stair landing.
 w,h=R.EXIT_LEAF['width'],R.EXIT_LEAF['height']
 articulated(world,'emergency_exit_door',(-6.13,-.57,.02,0.,0.,math.pi/2),[dict(link='leaf',joint='opening',type='revolute',
             pose=(w/2,0.,h/2,0.,0.,0.),size=(w,.05,h),mass=35,parts=R.exit_leaf_parts(),joint_pose=(-w/2,0.,0.,0.,0.,0.),
             axis='0 0 1',lower=0.,upper=1.5)])
 fixtures.append(entry('emergency_exit_door','hinged_panic_bar',[{'name':'opening','closed':0,'open':1.5}],[-6,0],1.10))
 # 3) Bi-parting elevator landing doors (motorised fixture, no vertical travel).
 h=R.ELEVATOR_LEAF['height']
 articulated(world,'corridor_elevator',(30.13,0.,.02,0.,0.,0.),[dict(link=f'{tag}_leaf',joint=f'{tag}_opening',type='prismatic',
             pose=(0.,s*.303,h/2,0.,0.,0.),size=(.04,.60,h),mass=20,parts=R.elevator_leaf_parts(s),joint_pose=(0.,0.,0.,0.,0.,0.),
             axis=f'0 {s} 0',lower=0.,upper=.60,velocity=.3) for tag,s in (('left',1),('right',-1))],
             motor_topic='/nara_door_lab/corridor_elevator/target')
 fixtures.append(entry('corridor_elevator','elevator_biparting',
                       [{'name':'left_opening','closed':0,'open':.60},{'name':'right_opening','closed':0,'open':.60}],
                       [29.9,0],1.20,motorized=True))
 # 4) Interior double door between kitchen and lab (18, 8); leaf_a left ajar.
 w,ajar=.779,.45;ya=math.pi/2-ajar;open_a=round(1.45-ajar,4)
 leaves=[dict(link='leaf_a',joint='opening_a',type='revolute',pose=(w/2*math.cos(ya),-.78+w/2*math.sin(ya),1.05,0.,0.,ya),
              size=(w,.045,2.1),mass=22,parts=double_leaf_parts(w),joint_pose=(-w/2,0.,0.,0.,0.,0.),axis='0 0 -1',lower=-ajar,upper=open_a),
         dict(link='leaf_b',joint='opening_b',type='revolute',pose=(0.,.78-w/2,1.05,0.,0.,-math.pi/2),
              size=(w,.045,2.1),mass=22,parts=double_leaf_parts(w),joint_pose=(-w/2,0.,0.,0.,0.,0.),axis='0 0 1',lower=0.,upper=1.45)]
 articulated(world,'kitchen_interior_double',(18.2,8.,.02,0.,0.,0.),leaves)
 fixtures.append(entry('kitchen_interior_double','double_hinged',
                       [{'name':'opening_a','closed':-ajar,'open':open_a},{'name':'opening_b','closed':0,'open':1.45}],
                       [18,8],1.56,initial_state='opening_a (leaf_a) ajar 0.45 rad, opening_b (leaf_b) closed'))
 return fixtures

def _shift_model_x(world,name,dx):
 model=world.find(f"model[@name='{name}']")
 if model is None:return
 pose_el=model.find('pose')
 if pose_el is None or not pose_el.text:return
 parts=list(map(float,pose_el.text.split()))
 parts[0]=round(parts[0]+dx,6)
 pose_el.text=' '.join(f'{v:g}' for v in parts)

def generate():
 sdf=ET.parse(ROOT/'worlds/nara_research.world');world=sdf.getroot().find('world');world.set('name','nara_door_lab')
 # Static closed placeholders of the research world become articulated fixtures here.
 for model in list(world.findall('model')):
  if model.get('name') in ('elevator_doors','emergency_exit_closed'):world.remove(model)
 # Center the Room 105 gentle_ramp + raised_platform + ramp_handrails assembly
 # between interior_frame_6_-8 (x=6.15) and interior_frame_18_-8 (x=17.85) so
 # BOTH inter-room doorways retain >= 1.85 m wheelchair turning clearance (>= 1.50 m NBR 9050).
 for model_name in ('gentle_ramp','raised_platform','ramp_handrails'):
  _shift_model_x(world,model_name,-1.0)
 if world.find("plugin[@name='gz::sim::systems::Contact']") is None:
  add(world,'plugin',filename='gz-sim-contact-system',name='gz::sim::systems::Contact')
 fixtures=[]
 # Frames on the four inter-room passages, previously without jambs.
 for x in (6,18):
  for y in (-8,8):doorway(world,f'interior_frame_{x}_{y}',x,y,math.pi/2)
 fixtures.append(door(world,'laboratory_access',24,2,'automatic'))
 fixtures.append(door(world,'gallery_glass',12,2,'glass_sliding'))
 # Offset hinge model so the closed panel spans the existing 1.6m aperture.
 fixtures.append(door(world,'classroom_swing',-.78,2,'hinged'))
 # Access panel is a physical fixture, not a password embedded in perception.
 # Mounted flush against the corridor wall (Y=1.90) clear of door_post_24_2_1 (X<=24.97).
 panel=add(world,'model',name='laboratory_keypad');add(panel,'static','true');add(panel,'pose','25.10 1.865 1.05 0 0 0')
 link=add(panel,'link',name='keypad')
 box(link,'case',(0,0,0,0,0,0),(.22,.07,.3),'.12 .17 .19 1',mat='satin_metal')
 for row in range(4):
  for col in range(3):box(link,f'key_{row}_{col}',((col-1)*.055,-.045,.09-row*.055,0,0,0),(.04,.025,.04),'.75 .78 .8 1',False,mat='polymer')
 box(link,'display',(0,-.037,.127,0,0,0),(.13,.003,.03),'.10 .16 .14 1',False,mat='display',emissive='.20 .55 .40 1')
 box(link,'status_led',(.085,-.037,-.125,0,0,0),(.016,.003,.016),'.30 .05 .05 1',False,mat='display',emissive='.90 .18 .12 1')
 # Dedicated social table in the directly reachable Descanso room (via open 1.60 m
 # doorway at (0, -2)); chairs face inward on north/west/east, leaving south bay empty.
 tx,ty=2.9,-5.0
 model=add(world,'model',name='accessible_social_table');add(model,'static','true');add(model,'pose',f'{tx} {ty} .01 0 0 0')
 link=add(model,'link',name='table')
 box(link,'top',(0,0,.79,0,0,0),(2.4,1.2,.08),'.64 .43 .25 1',mat='wood')
 for x in (-1.05,1.05):
  for y in (-.45,.45):box(link,f'leg_{x}_{y}',(x,y,.375,0,0,0),(.075,.075,.75),'.22 .25 .29 1',mat='steel')
 # Chair backrests sit at local y=-0.21 so each chair faces local +Y = (-sin(yaw), cos(yaw)).
 for i,(dx,dy,yaw) in enumerate(((-.7,1.05,math.pi),(.7,1.05,math.pi),(-1.7,0.,-math.pi/2),(1.7,0.,math.pi/2))):
  m=add(world,'model',name=f'social_chair_{i}');add(m,'static','true');add(m,'pose',f'{tx+dx} {ty+dy} .01 0 0 {yaw}');l=add(m,'link',name='chair')
  box(l,'seat',(0,0,.46,0,0,0),(.48,.46,.07),'.16 .40 .67 1',mat='polymer')
  box(l,'back',(0,-.21,.75,0,0,0),(.48,.065,.48),'.16 .40 .67 1',mat='polymer')
  for lx in (-.19,.19):
   for ly in (-.18,.18):box(l,f'leg_{lx}_{ly}',(lx,ly,.22,0,0,0),(.035,.035,.44),'.22 .25 .29 1',mat='steel')
 fixtures+=everyday_doors(world)
 path=ROOT/'worlds/nara_door_lab.world';_research.compact_indent(sdf.getroot());sdf.getroot().tail='\n';sdf.write(path,encoding='utf-8',xml_declaration=True)
 manifest={'id':'nara_door_lab','purpose':'simulation_fixture_only_not_perception','base_world':'nara_research.world',
           'fixtures':fixtures,'table_fixture':{'id':'accessible_social_table','position':[tx,ty],'empty_side':'south','purpose':'evaluation_only_not_navigation_coordinates'},
           'limitations':['No validated human contact/hand-force model yet','Opening and wheelchair crossing are separate consent/measurement steps','Glass optical response not calibrated',
                          'Elevator is a landing door + static cab: no vertical travel','Stationary people are static avatars (no motion or gaze)'],
           'scenario_requirements':['automatic access with password','closed sliding glass door and reachable pull handle','hinged manual door','empty table approach bay','seated petite female occupant',
                                    'narrow 0.70 m everyday restroom door','bi-parting elevator landing doors','panic-bar emergency exit door','interior double door with one leaf ajar',
                                    'everyday furnished rooms with stationary people']}
 (ROOT/'worlds/nara_door_lab.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
 print(path)
if __name__=='__main__':generate()
