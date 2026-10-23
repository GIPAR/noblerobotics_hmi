#!/usr/bin/env python3
"""Mundo determinístico, sem downloads; anotações são verdade de referência."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1] / "src/smartwheelchair"


def generate():
    sdf = ET.Element("sdf", version="1.9")
    world = ET.SubElement(sdf, "world", name="nara_research")
    def text(parent, tag, value):
        ET.SubElement(parent, tag).text = str(value)
    text(world, "gravity", "0 0 -9.81")
    physics = ET.SubElement(world, "physics", name="research_physics", type="ignored")
    text(physics, "max_step_size", .002)
    text(physics, "real_time_factor", 1)
    scene = ET.SubElement(world, "scene")
    text(scene, "ambient", ".55 .55 .55 1")
    text(scene, "background", ".72 .80 .87 1")
    text(scene, "shadows", "false")
    text(scene, "grid", "false")
    for name in ("Physics", "UserCommands", "SceneBroadcaster", "Sensors"):
        file = {"Physics":"physics", "UserCommands":"user-commands",
                "SceneBroadcaster":"scene-broadcaster", "Sensors":"sensors"}[name]
        plugin = ET.SubElement(world, "plugin", filename=f"gz-sim-{file}-system", name=f"gz::sim::systems::{name}")
        if name == "Sensors":
            text(plugin, "render_engine", "ogre2")
    light = ET.SubElement(world, "light", name="sun", type="directional")
    text(light, "pose", "0 0 20 0 0 0")
    text(light, "diffuse", ".9 .9 .9 1")
    text(light, "specular", ".1 .1 .1 1")
    text(light, "direction", "-.3 .2 -1")
    text(light, "cast_shadows", "false")
    # Texture coordinates on boxes wrap one texture over each face. No external assets.
    from PIL import Image, ImageDraw, ImageFont
    textures=ROOT/'materials/textures';textures.mkdir(parents=True,exist_ok=True)
    floor=Image.new('RGB',(1536,1152),(177,184,185));draw=ImageDraw.Draw(floor)
    import random
    rng=random.Random(7)
    for y in range(0,1152,32):
        for x in range(0,1536,32):
            tone=rng.randint(-9,9)
            draw.rectangle((x+1,y+1,x+31,y+31),fill=(177+tone,184+tone,185+tone))
    floor.save(textures/'campus_floor.png')
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',44)
    for title,filename in [('NARA / SALA DE AULA','classroom'),('GIPAR / ARTEFATOS ESPACIAIS','space'),
                           ('LABORATORIO / ROBOTICA','lab'),('DESCANSO / ACESSO','rest')]:
        image=Image.new('RGB',(1024,512),(23,45,64));d=ImageDraw.Draw(image)
        d.text((35,35),title,font=font,fill=(230,242,248))
        for i in range(20):
            x=rng.randrange(30,994);y=rng.randrange(150,480);r=rng.randrange(5,30)
            d.ellipse((x-r,y-r,x+r,y+r),fill=(rng.randrange(80,220),160,190))
        image.save(textures/(filename+'.png'))
    objects = []
    def shape(name, xyz, size, color, kind="box", rpy=(0,0,0), label=None, texture=None, collision=True):
        if name != "floor":
            xyz=(xyz[0],xyz[1],xyz[2]+.01)
        model = ET.SubElement(world, "model", name=name)
        text(model, "static", "true")
        text(model, "pose", " ".join(map(str, (*xyz, *rpy))))
        link = ET.SubElement(model, "link", name="link")
        for tag in (("collision", "visual") if collision else ("visual",)):
            part = ET.SubElement(link, tag, name=tag)
            geometry = ET.SubElement(part, "geometry")
            geo = ET.SubElement(geometry, kind)
            if kind == "box":
                text(geo, "size", " ".join(map(str, size)))
            elif kind == "cylinder":
                text(geo, "radius", size[0]); text(geo, "length", size[2])
            else:
                text(geo, "radius", size[0])
            if tag == "visual":
                material = ET.SubElement(part, "material")
                text(material, "ambient", color); text(material, "diffuse", color)
                if texture:
                    metal=ET.SubElement(ET.SubElement(material,"pbr"),"metal")
                    text(metal,"albedo_map", "file:///workspace/nara-sim/src/smartwheelchair/materials/textures/"+texture)
                    text(metal,"roughness",.9)
        objects.append({"id": name, "position": list(xyz), "size": list(size),
                        "rpy": list(rpy), "geometry": kind, "color": color,
                        "label": label or name, "ground_truth": True})
    def assembly(name, xyz, size, parts, label):
        """Peças locais compartilhadas entre SDF e visualizador; colisões reais."""
        if name != "floor":
            xyz=(xyz[0],xyz[1],xyz[2]+.01)
        model = ET.SubElement(world, "model", name=name)
        text(model, "static", "true")
        text(model, "pose", " ".join(map(str, (*xyz, 0, 0, 0))))
        link = ET.SubElement(model, "link", name="furniture")
        for i, (position, dimensions, color) in enumerate(parts):
            for tag in ("collision", "visual"):
                element = ET.SubElement(link, tag, name=f"{tag}_{i}")
                text(element, "pose", " ".join(map(str, (*position, 0, 0, 0))))
                text(ET.SubElement(ET.SubElement(element, "geometry"), "box"), "size", " ".join(map(str, dimensions)))
                if tag == "visual":
                    material = ET.SubElement(element, "material")
                    text(material, "ambient", color); text(material, "diffuse", color)
        objects.append({"id":name, "position":list(xyz), "size":list(size), "rpy":[0,0,0],
                        "geometry":"compound", "label":label, "ground_truth":True,
                        "parts":[{"position":list(p),"size":list(s),"color":c} for p,s,c in parts]})
    metal = ".22 .25 .29 1"
    def table(name, x, y, width=2, depth=1, label="mesa de sala de aula"):
        parts = [((0,0,.78),(width,depth,.08),".64 .43 .25 1")]
        parts += [((dx,dy,.37),(.065,.065,.74),metal)
                  for dx in (-width/2+.12,width/2-.12) for dy in (-depth/2+.12,depth/2-.12)]
        assembly(name,(x,y,0),(width,depth,.82),parts,label)
    def chair(name, x, y):
        parts = [((0,0,.46),(.48,.46,.07),".16 .40 .67 1"),
                 ((0,-.21,.75),(.48,.065,.48),".16 .40 .67 1")]
        parts += [((dx,dy,.22),(.035,.035,.44),metal) for dx in (-.19,.19) for dy in (-.18,.18)]
        assembly(name,(x,y,0),(.48,.49,.99),parts,"cadeira escolar com encosto")
    wall = ".72 .76 .79 1"
    shape("floor", (12,0,-.09), (36,28,.2), "1 1 1 1", texture="campus_floor.png")
    # Top at +0.01 m: separates the physical floor from the editor's z=0 grid.
    # All furniture and obstacles use the same 1 cm elevation.

    shape("wall_north", (12,14,1.4), (36,.2,2.8), wall)
    shape("wall_south", (12,-14,1.4), (36,.2,2.8), wall)
    for x in (-6,30):
        shape(f"wall_end_{x}", (x,0,1.4), (.2,28,2.8), wall)
    # Aberturas entre corredor e salas; a porta estreita é obstáculo experimental.
    for y in (-2,2):
        for cell, center in enumerate((0,12,24)):
            gap = .70 if y == -2 and cell == 2 else 1.60
            start, end = center-6, center+6
            for index, (a,b) in enumerate(((start,center-gap/2),(center+gap/2,end))):
                shape(f"corridor_wall_{y}_{cell}_{index}", ((a+b)/2,y,1.4), (b-a,.2,2.8), wall)
    # Passagens alternativas entre salas: loop para comparar planejamento.
    for x in (6,18):
        for sign in (-1,1):
            for i,(a,b) in enumerate(((2,7.2),(8.8,14))):
                shape(f"room_partition_{x}_{sign}_{i}", (x,sign*(a+b)/2,1.4), (.2,b-a,2.8), wall)
    for i,(x,y) in enumerate(((-3,6),(1,6),(-3,10),(1,10))):
        table(f"class_table_{i}", x,y)
        for j,(dx,dy) in enumerate(((-.7,-.7),(.7,-.7))):
            chair(f"class_chair_{i}_{j}", x+dx,y+dy)
    shape("classroom_board",(0,13.82,1.65),(4,.055,1.6),"1 1 1 1",texture="classroom.png")
    shape("space_poster",(12,13.82,1.65),(4,.055,1.6),"1 1 1 1",texture="space.png")
    shape("lab_board",(24,13.82,1.65),(4,.055,1.6),"1 1 1 1",texture="lab.png")
    shape("rest_sign",(0,-13.82,1.65),(4,.055,1.6),"1 1 1 1",texture="rest.png")
    shape("rocket_plinth", (11,10,.4), (2,2,.8), ".25 .30 .35 1", label="base da exposição")
    shape("rocket_body", (11,10,1.8), (.4,.4,2), ".9 .91 .94 1", "cylinder", label="foguete de exposição")
    shape("rocket_tip", (11,10,2.8), (.4,.4,.4), ".8 .2 .12 1", "sphere", label="ponta do foguete")
    for x in (14,16):
        shape(f"exhibit_panel_{x}", (x,12,1.35), (1.5,.15,2), ".15 .30 .58 1", label="painel espacial")
    for i,(x,y) in enumerate(((22,6),(26,10))):
        table(f"lab_bench_{i}", x,y,3,1.3,"bancada de laboratório")
    for i,x in enumerate((-3,1)):
        assembly(f"rest_bench_{i}",(x,-9,0),(3,.8,1.05),[
            ((0,0,.47),(3,.70,.12),".19 .48 .32 1"),
            ((0,-.32,.81),(3,.08,.48),".19 .48 .32 1"),
            ((-1.15,0,.22),(.12,.6,.44),metal),((1.15,0,.22),(.12,.6,.44),metal)],"banco de descanso com encosto")
    # Door posts, lintels, skirting and tactile thresholds: distinct features for RGB-D.
    for y in (-2,2):
        for x in (0,12,24):
            gap=.70 if y==-2 and x==24 else 1.60
            for side in (-1,1):
                shape(f"door_post_{x}_{y}_{side}",(x+side*(gap/2+.09),y,1.1),(.16,.30,2.2),".21 .34 .42 1")
            shape(f"door_lintel_{x}_{y}",(x,y,2.3),(gap+.34,.30,.2),".21 .34 .42 1")
    for i,(x,y) in enumerate(((22,6),(26,10))):
        assembly(f"lab_monitor_{i}",(x,y,0),(.65,.20,1.25),[
            ((0,0,.91),(.10,.10,.23),metal),((0,0,1.15),(.65,.08,.36),".12 .18 .25 1")],"monitor sobre bancada")
    assembly("satellite_display",(15,7,0),(3,1.2,1.6),[
        ((0,0,.5),(.8,.8,1),metal),((0,0,1.2),(.6,.6,.5),".85 .73 .31 1"),
        ((-1,0,1.2),(1.2,.8,.06),".10 .22 .53 1"),((1,0,1.2),(1.2,.8,.06),".10 .22 .53 1")],"satélite com painéis solares")
    shape("plant_pot", (3,-12,.3), (.35,.35,.6), ".6 .3 .16 1", "cylinder", label="vaso")
    shape("plant_crown", (3,-12,1), (.65,.65,.65), ".16 .5 .20 1", "sphere", label="planta")
    # Superfície superior da rampa suave: ~0,02 m na entrada e ~0,30 m
    # na saída; plataforma alinhada para não criar um degrau adicional.
    shape("gentle_ramp", (11,-8,.06), (4,2,.2), ".34 .52 .62 1", rpy=(0,-.07,0), label="rampa suave")
    shape("raised_platform", (15,-8,.15), (4,2,.30), ".34 .52 .62 1", label="plataforma")
    shape("steep_ramp", (11,-12,.235), (3,1.2,.2), ".65 .3 .18 1", rpy=(0,-.21,0), label="rampa íngreme")
    for i in range(5):
        height = (i+1)*.12
        shape(f"step_{i}", (23+i*.4,-10,height/2), (.4,2,height), ".65 .3 .18 1", label="degrau")
    shape("floor_brush", (4,4,.06), (.3,.09,.12), ".95 .65 .1 1", label="objeto pequeno no piso")
    shape("corridor_box", (17,1.2,.4), (1,1,.8), ".70 .45 .2 1", label="caixa obstruindo corredor")
    shape("occlusion_screen", (20,9,1), (.2,3,2), ".25 .35 .4 1", label="divisória de oclusão")
    shape("storage_box", (28,-8,.5), (1.5,1.5,1), ".7 .5 .3 1", label="caixa de depósito")
    path = ROOT / "worlds/nara_research.world"
    ET.indent(sdf)
    ET.ElementTree(sdf).write(path, encoding="utf-8", xml_declaration=True)
    manifest = {"id":"nara_research", "name":"Campus NARA — laboratório de navegação",
                "extent_m":[36,28], "area_m2":1008, "spawn":[0,0,.1], "seed":0,
                "purpose":"ground_truth_only_not_perception", "objects":objects,
                "rooms":[{"name":name,"center":[x,y]} for name,x,y in
                         (("Sala de aula",0,8),("Galeria espacial",12,8),("Laboratório",24,8),
                          ("Descanso",0,-8),("Rampas",12,-8),("Depósito",24,-8))],
                "challenges":["porta de 0,70 m", "portas de 1,60 m", "rotas alternativas",
                              "rampas de 4 e 12 graus", "degraus", "oclusão", "objeto pequeno no piso"]}
    (ROOT / "worlds/nara_research.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Gerados {len(objects)} modelos estáticos em {path}")


if __name__ == "__main__":
    generate()
