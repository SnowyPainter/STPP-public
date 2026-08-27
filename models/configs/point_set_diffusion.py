from __future__ import annotations
import dataclasses
from typing import Any,ClassVar,Dict
from .base import BaseModelConfig,ConfigRegistry

@ConfigRegistry.register("psd")
@dataclasses.dataclass
class PointSetDiffusionConfig(BaseModelConfig):
    _SUPPORTED_PROTOCOLS:ClassVar[frozenset]=frozenset({"raw","standard"})
    steps:int=32;components:int=16;layers:int=2;heads:int=4
    time_min:float=0.;time_max:float=1.;loc_min:tuple=(-1.,-1.);loc_max:tuple=(1.,1.);mean_count:float=32.;max_count:int=128
    @classmethod
    def from_dict(cls,d:Dict[str,Any],*,hidden_dim=64,spatial_dim=2,**_):
        if spatial_dim!=2:raise ValueError("PSD supports two spatial dimensions")
        dec=d.get("decoder",{})
        return cls(hidden_dim=hidden_dim,spatial_dim=spatial_dim,steps=int(dec.get("steps",32)),components=int(dec.get("components",16)),
          layers=int(dec.get("layers",2)),heads=int(dec.get("heads",4)),time_min=float(d.get("set_time_min",0)),time_max=float(d.get("set_time_max",1)),
          loc_min=tuple(d.get("set_loc_min",[-1,-1])),loc_max=tuple(d.get("set_loc_max",[1,1])),mean_count=float(d.get("set_mean_count",32)),max_count=int(d.get("set_max_count",128)))
    def build_model(self):
        from models.point_set_diffusion import PointSetDiffusion
        return PointSetDiffusion(hidden_dim=self.hidden_dim,steps=self.steps,components=self.components,layers=self.layers,heads=self.heads,
          time_min=self.time_min,time_max=self.time_max,loc_min=self.loc_min,loc_max=self.loc_max,mean_count=self.mean_count,max_count=self.max_count)
