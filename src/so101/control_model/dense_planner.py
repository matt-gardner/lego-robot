"""Join externally curated causal wrist-command geometry. An absent/unknown role never becomes a zero box."""
from pathlib import Path
from so101.control_model.command import CommandEntity
from so101.control_model.dense_tape import read,sha


class PlannerCommands:
    def __init__(self, path:Path, digest:str):
        if sha(path)!=digest:raise ValueError('Planner snapshot checksum mismatch')
        doc=read(path)
        if doc.get('schema')!='causal-wrist-commands-v1':raise ValueError('Unknown planner snapshot')
        self.commands={}
        for row in doc['entries']:
            h=row['recording_sha256'];tick=row['tick'];f=row['source_frame'];t=row['latest_observation_tick'];key=(h,tick,f)
            if key in self.commands or len(h)!=64 or any(c not in 'abcdef0123456789' for c in h) or not all(type(v) is int and v>=0 for v in (tick,t,f)) or t>tick:raise ValueError('Invalid or noncausal planner key')
            roles={}
            for e in row['entities']:
                role=e['role'];known=e['geometry_known'];v=e['visible']
                if role in roles or type(known) is not bool or not (type(v) is bool or v is None):raise ValueError('Invalid planner role/visibility')
                proof=e.get('evidence_sha256');box=e.get('full_box_cxcywhr')
                if known:
                    if not isinstance(proof,str) or len(proof)!=64 or any(c not in 'abcdef0123456789' for c in proof):raise ValueError('Missing planner provenance')
                    feats=CommandEntity(e['entity_id'],role,tuple(box)).box_features
                else:
                    if box is not None:raise ValueError('Unknown geometry must not carry a box')
                    feats=None
                roles[role]=(feats,v)
            self.commands[key]=roles

    def get(self,episode,row):
        roles=self.commands.get((episode['recording_sha256'],row['tick'],row['source_frame']),{});required=row['command_roles']
        if any(r not in roles or roles[r][0] is None or roles[r][1] is None for r in required):return None
        return [roles[r][0] for r in required],[float(roles[r][1]) for r in required]
