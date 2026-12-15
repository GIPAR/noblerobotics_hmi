"""Read-only visual contract. Coordinates are image fractions, never map goals."""
import re
import unicodedata
from typing import Annotated,Literal
from pydantic import AfterValidator,BaseModel,ConfigDict,Field,StringConstraints,field_validator,model_validator


def normalize_room_type(value):
    text=unicodedata.normalize('NFKD',value.casefold())
    text=''.join(c for c in text if not unicodedata.combining(c))
    result=re.sub(r'[^\w]+','_',text,flags=re.UNICODE).strip('_')
    if not result:raise ValueError('A descriptive room category is required')
    return result


# Open semantic vocabulary, bounded transport. Categories remain revisable
# hypotheses; they never imply accessibility, location or actuator authority.
RoomType=Annotated[str,StringConstraints(strip_whitespace=True,min_length=1,max_length=80),
                   AfterValidator(normalize_room_type)]
MAX_VISUAL_OBJECTS=32

class VisualBox(BaseModel):
    model_config=ConfigDict(extra='forbid')
    bbox:list[float]=Field(min_length=4,max_length=4)
    @field_validator('bbox')
    @classmethod
    def ordered_image_box(cls,value):
        if not all(0<=v<=1 for v in value) or value[0]>=value[2] or value[1]>=value[3]:
            raise ValueError('Bounding box must be an ordered image fraction')
        return value
class VisualObject(VisualBox):
    label:str=Field(min_length=1,max_length=80)
class VisualDoor(VisualBox):
    state:Literal['open','closed','unknown']
    kind:Literal['sliding','hinged','automatic','glass_sliding','solid','unknown']='unknown'
    handle_bbox:list[float]|None=Field(default=None,min_length=4,max_length=4,
        description='Caixa do puxador/maçaneta somente se realmente visível; null caso contrário.')
    @field_validator('handle_bbox')
    @classmethod
    def ordered_handle(cls,value):
        return VisualBox.ordered_image_box(value) if value is not None else None
class VisualObservation(BaseModel):
    model_config=ConfigDict(extra='forbid')
    room_type:RoomType
    description:str=Field(min_length=1,max_length=350)
    objects:list[VisualObject]=Field(max_length=MAX_VISUAL_OBJECTS)
    doors:list[VisualDoor]=Field(max_length=6)


class VisualHandleDetail(BaseModel):
    """A focused visual hypothesis; no door state, distance or robot action."""
    model_config=ConfigDict(extra='forbid')
    candidate:Literal['pull_handle','other','uncertain']
    handle_bbox:list[float]|None=Field(min_length=4,max_length=4)
    description:str=Field(min_length=1,max_length=350)

    @field_validator('handle_bbox')
    @classmethod
    def ordered_handle(cls,value):
        return VisualBox.ordered_image_box(value) if value is not None else None

    @model_validator(mode='after')
    def consistent_candidate(self):
        if (self.candidate=='pull_handle')!=(self.handle_bbox is not None):
            raise ValueError('A handle hypothesis requires its visible box; other/uncertain have no box')
        return self


class VisualDoorRegion(BaseModel):
    """Current crop classification; a prior ROI supplies no positive answer."""
    model_config=ConfigDict(extra='forbid')
    candidate:Literal['door','other','uncertain']
    bbox:list[float]|None=Field(min_length=4,max_length=4)
    handle_bbox:list[float]|None=Field(default=None,min_length=4,max_length=4,
        exclude_if=lambda value: value is None,
        description='Caixa apertada de um puxador visível no recorte, ou null.')
    state:Literal['open','closed','unknown']
    kind:Literal['sliding','hinged','automatic','glass_sliding','solid','unknown']='unknown'
    passage_class:Literal['open_passage','closed_solid','closed_glass','uncertain']|None=Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='Classificação frontal: open_passage (chão e interior da sala claramente livres, sem folha/vidro/puxador), closed_solid (folha sólida fechada/obstruindo), closed_glass (vidro, reflexo, moldura interna, faixa fosca, trilho ou puxador), uncertain (oblíquo, distante ou ambíguo).',
    )
    floor_continues_unbroken:bool|None=Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='True apenas se o piso continua contínuo através da soleira para o ambiente interno sem trilho ou folha bloqueando.',
    )
    glass_cues_visible:bool|None=Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='True se houver qualquer indício de vidro (reflexo, brilho, esquadria/moldura interna, faixa fosca, trilho, travessa ou puxador).',
    )
    interior_clearly_visible:bool|None=Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='True apenas se o espaço interno da sala além do batente estiver claramente visível sem obstrução.',
    )
    description:str=Field(min_length=1,max_length=350)

    @field_validator('bbox','handle_bbox')
    @classmethod
    def ordered_box(cls,value):
        return VisualBox.ordered_image_box(value) if value is not None else None

    @model_validator(mode='after')
    def consistent_candidate(self):
        if (self.candidate=='door')!=(self.bbox is not None):
            raise ValueError('Only a positive visual door observation has a box')
        if self.candidate!='door' and (self.state!='unknown' or self.kind!='unknown'):
            raise ValueError('A negative/uncertain region has no known door state or mechanism')
        if self.candidate!='door' and self.passage_class not in {None,'uncertain'}:
            raise ValueError('A negative/uncertain region cannot classify an open or closed passage')
        if self.handle_bbox is not None:
            if self.candidate!='door' or self.state=='open':
                raise ValueError('A handle reference requires a potentially closed door')
            l,t,r,b=self.bbox
            x0,y0,x1,y1=self.handle_bbox
            if not (l<=(x0+x1)/2<=r and t<=(y0+y1)/2<=b):
                raise ValueError('The handle reference must belong to this door')
        if self.passage_class=='open_passage':
            if (self.candidate!='door' or self.state!='open' or self.handle_bbox is not None
                    or self.kind in {'glass_sliding','solid'} or self.glass_cues_visible is True
                    or self.floor_continues_unbroken is False or self.interior_clearly_visible is False):
                raise ValueError('open_passage requires an unobstructed open doorway without glass, solid leaf, or handle cues')
        elif self.passage_class=='closed_solid':
            if self.state=='open':
                raise ValueError('closed_solid cannot assert state=open')
        elif self.passage_class=='closed_glass':
            if self.state=='open' or self.glass_cues_visible is False:
                raise ValueError('closed_glass cannot assert state=open or glass_cues_visible=False')
        elif self.passage_class=='uncertain' and self.state=='open':
            raise ValueError('An uncertain passage classification cannot assert state=open')
        if self.state=='open':
            if (self.glass_cues_visible is True or self.floor_continues_unbroken is False
                    or self.interior_clearly_visible is False or self.kind in {'glass_sliding','solid'}):
                raise ValueError('An open doorway cannot carry glass/solid leaf cues, broken floor continuity, or obscured interior')
        return self


class VisualFrontalDoorRegion(VisualDoorRegion):
    """Strict frontal inspection schema requiring explicit anti-glass evidence fields."""
    passage_class:Literal['open_passage','closed_solid','closed_glass','uncertain']=Field(
        description='Classificação frontal obrigatória: open_passage, closed_solid, closed_glass ou uncertain.'
    )
    floor_continues_unbroken:bool=Field(
        description='True somente se o chão continua contínuo através da soleira para dentro do outro ambiente.'
    )
    glass_cues_visible:bool=Field(
        description='True se houver qualquer sinal de vidro (reflexo, brilho, esquadria/moldura interna, faixa fosca, trilho, travessa ou puxador).'
    )
    interior_clearly_visible:bool=Field(
        description='True somente se o interior do ambiente além do batente for claramente visível sem folha ou obstrução.'
    )
