"""Observable StateGraphs. Events are emitted by executed node wrappers only."""
import copy
import functools
import threading
import time
import uuid
from collections import deque
from langgraph.graph import StateGraph

class GraphRegistry:
    def __init__(self):
        self.lock=threading.RLock();self.graphs={};self.events=deque(maxlen=250);self.sequence=0

    def register(self,name,graph):
        # Read the exact compiled builder. LangGraph's drawing simulator can
        # write both conditional branches into a dict-root LastValue channel and
        # raise InvalidUpdateError even when the actual execution is sequential.
        builder=graph.builder
        topology={'nodes':[{'id':name} for name in ['__start__',*builder.nodes,'__end__']],
                  'edges':[{'source':a,'target':b,'conditional':False} for a,b in sorted(builder.edges)]}
        for source,branches in builder.branches.items():
            for branch in branches.values():
                for label,target in (branch.ends or {}).items():
                    topology['edges'].append({'source':source,'target':target,'conditional':True,'label':str(label)})
        with self.lock:self.graphs[name]={'name':name,'topology':topology,'nodes':{},'runs':0}

    def wrap(self,graph_name,node_name,fn):
        @functools.wraps(fn)
        def run(state):
            identifier=uuid.uuid4().hex[:10];start=time.monotonic()
            self.record(graph_name,node_name,'running',identifier,state)
            try:
                result=fn(state)
                self.record(graph_name,node_name,'completed',identifier,result,time.monotonic()-start)
                return result
            except Exception as exc:
                self.record(graph_name,node_name,'failed',identifier,{'error':str(exc)[:180]},time.monotonic()-start)
                raise
        return run

    def record(self,graph,node,status,identifier,state,duration=None):
        # No tensors, images, robot references or full conversation in telemetry.
        detail={k:v for k,v in state.items() if isinstance(v,(str,int,float,bool,type(None))) and not k.startswith('_') and k not in {'image','image_b64','user_message','response'}}
        detail={k:(v[:180] if isinstance(v,str) else v) for k,v in detail.items()}
        with self.lock:
            self.sequence+=1
            event={'sequence':self.sequence,'graph':graph,'node':node,'status':status,'execution_id':identifier,
                   'time_s':time.time(),'duration_s':round(duration,3) if duration is not None else None,'detail':detail}
            self.events.append(event)
            if graph in self.graphs:self.graphs[graph]['nodes'][node]=event

    def snapshot(self):
        with self.lock:return {'graphs':copy.deepcopy(list(self.graphs.values())),'events':copy.deepcopy(list(self.events)),
                               'note':'Eventos de nós executados. Controle de colisão e temporizadores ROS permanecem fora dos LLMs.'}

REGISTRY=GraphRegistry()

class TracedStateGraph(StateGraph):
    def __init__(self,schema,name):
        super().__init__(schema);self.trace_name=name
    def add_node(self,node,action=None,**kwargs):
        return super().add_node(node,REGISTRY.wrap(self.trace_name,node,action),**kwargs)
    def compile(self,**kwargs):
        graph=super().compile(**kwargs);REGISTRY.register(self.trace_name,graph);return graph
