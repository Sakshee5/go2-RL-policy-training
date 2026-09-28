"""Portable NumPy motion-reference reader and sampler."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

from go2_description import JOINT_NAMES, FOOT_NAMES

def _arr(x, dtype=None):
    a = np.asarray(x, dtype=dtype)
    if not np.all(np.isfinite(a)):
        raise ValueError('reference contains non-finite values')
    return a

def _names(x, expected, label):
    a = np.asarray(x).astype(str).reshape(-1).tolist()
    if len(a) != len(set(a)) or set(a) != set(expected):
        raise ValueError(f'{label} must be the exact unique Go2 name set')
    return tuple(a), np.asarray([a.index(n) for n in expected], dtype=int)

def _slerp(a, b, u):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    d = float(np.dot(a, b))
    if d < 0: b = -b; d = -d
    if d > 1 - 1e-8:
        q = (1-u)*a + u*b
        return q / np.linalg.norm(q)
    th = np.arccos(np.clip(d, -1, 1)); s = np.sin(th)
    return (np.sin((1-u)*th)*a + np.sin(u*th)*b) / s

class MotionReference:
    """Validated reference trajectory with interpolation at actual timestamps."""
    def __init__(self, fields, joint_names=JOINT_NAMES, foot_names=FOOT_NAMES):
        self._f = fields
        self.timestamps = fields['timestamps']; self.joint_names = tuple(joint_names); self.foot_names = tuple(foot_names)
        self.duration = float(self.timestamps[-1])

    @classmethod
    def load(cls, path, joint_names=JOINT_NAMES, foot_names=FOOT_NAMES):
        path = Path(path)
        if path.suffix.lower() == '.json': return cls._from_json(path, joint_names, foot_names)
        try: z = np.load(path, allow_pickle=False)
        except Exception as e: raise ValueError(f'cannot load reference: {e}') from e
        with z:
            required = ('format_version','robot_id','joint_names','foot_names','timestamps','joint_positions','base_positions','base_quaternions_wxyz','grounded','foot_height_errors','contact_satisfied','solver_success')
            if any(k not in z for k in required): raise ValueError('reference is missing required fields')
            if int(np.asarray(z['format_version']).item()) != 1 or str(np.asarray(z['robot_id']).item()) != 'go2': raise ValueError('unsupported reference metadata')
            if 'ground_plane_normal' in z:
                normal = _arr(z['ground_plane_normal'], float).reshape(-1)
                if normal.shape != (3,): raise ValueError('ground_plane_normal must have shape (3,)')
            if 'ground_plane_offset' in z: _arr(z['ground_plane_offset'], float)
            _, jp = _names(z['joint_names'], joint_names, 'joint_names'); _, fp = _names(z['foot_names'], foot_names, 'foot_names')
            t = _arr(z['timestamps'], float).reshape(-1)
            if len(t) < 1 or np.any(np.diff(t) <= 0): raise ValueError('timestamps must be strictly increasing')
            n = len(t)
            def shape(k, s):
                a = _arr(z[k]);
                if a.shape != (n,)+s: raise ValueError(f'{k} has shape {a.shape}, expected {(n,)+s}')
                return a
            q = shape('base_quaternions_wxyz',(4,)); norms=np.linalg.norm(q,axis=1)
            if np.any(np.abs(norms-1)>1e-5): raise ValueError('base quaternions are not normalized')
            f={'timestamps':t,'joint_positions':shape('joint_positions',(12,))[:,jp], 'base_positions':shape('base_positions',(3,)), 'base_quaternions_wxyz':q,
               'grounded':np.asarray(shape('grounded',(4,)),dtype=bool)[:,fp], 'foot_height_errors':shape('foot_height_errors',(4,))[:,fp],
               'contact_satisfied':np.asarray(shape('contact_satisfied',(4,)),dtype=bool)[:,fp], 'solver_success':np.asarray(z['solver_success'],dtype=bool).reshape(-1)}
            if len(f['solver_success']) != n: raise ValueError('solver_success shape mismatch')
            has_p = 'pinned' in z; has_e = 'pin_position_errors' in z
            if has_p != has_e: raise ValueError('pinned and pin_position_errors must be supplied together')
            f['pinned'] = np.asarray(shape('pinned',(4,)),dtype=bool)[:,fp] if has_p else np.zeros((n,4),bool)
            f['pin_position_errors'] = shape('pin_position_errors',(4,))[:,fp] if has_e else np.zeros((n,4),float)
            return cls(f, joint_names, foot_names)

    @classmethod
    def _from_json(cls, path, joint_names, foot_names):
        try: d=json.loads(path.read_text())
        except Exception as e: raise ValueError(f'cannot load reference: {e}') from e
        if d.get('format_version') != 1 or d.get('robot_id') != 'go2': raise ValueError('unsupported reference metadata')
        _, jp = _names(d.get('joint_names'),joint_names,'joint_names'); _, fp = _names(d.get('foot_names'),foot_names,'foot_names')
        keys=d.get('keyframes'); rate=float(d.get('sample_rate_hz',0))
        if not keys or rate<=0: raise ValueError('JSON needs keyframes and positive sample_rate_hz')
        keys=sorted(keys,key=lambda k: float(k['time'])); ts=np.array([float(k['time']) for k in keys]);
        if ts[0] < 0 or np.any(np.diff(ts)<=0): raise ValueError('keyframe times must increase from zero')
        grid=np.arange(0,ts[-1],1/rate); t=np.unique(np.r_[grid,ts[-1],ts]); n=len(t)
        out={k:[] for k in ('joint_positions','base_positions','base_quaternions_wxyz','grounded','foot_height_errors','contact_satisfied','solver_success','pinned','pin_position_errors')}
        for x in t:
            i=min(np.searchsorted(ts,x,side='right')-1,len(keys)-1); exact=i if x==ts[i] else None
            if i==len(keys)-1: j=i; u=0
            else: j=i+1; u=(x-ts[i])/(ts[j]-ts[i]); tr=keys[i].get('transition','linear'); u=3*u*u-2*u*u*u if tr=='smoothstep' else u
            a=keys[i]['pose']; b=keys[j]['pose']; out['joint_positions'].append((1-u)*np.asarray(a['joint_positions'],float)+u*np.asarray(b['joint_positions'],float)); out['base_positions'].append((1-u)*np.asarray(a['base_position'],float)+u*np.asarray(b['base_position'],float)); out['base_quaternions_wxyz'].append(_slerp(np.asarray(a['base_quaternion_wxyz'],float),np.asarray(b['base_quaternion_wxyz'],float),u))
            ga=np.asarray(keys[i].get('grounded',[False]*4),bool); gb=np.asarray(keys[j].get('grounded',ga),bool); out['grounded'].append(ga if exact is not None else ga&gb); out['contact_satisfied'].append(out['grounded'][-1]); out['foot_height_errors'].append(np.zeros(4)); out['solver_success'].append(True)
            pins=keys[i].get('pin_targets',{}) if exact is not None else {}; out['pinned'].append([n in pins for n in foot_names]); out['pin_position_errors'].append(np.zeros(4))
        f={k:np.asarray(v) for k,v in out.items()}; f['timestamps']=t; f['joint_positions']=f['joint_positions'][:,jp]; f['grounded']=f['grounded'][:,fp]; f['contact_satisfied']=f['contact_satisfied'][:,fp]; f['pinned']=f['pinned'][:,fp]; f['pin_position_errors']=f['pin_position_errors'][:,fp]; return cls(f, joint_names, foot_names)

    def sample(self, times):
        scalar=np.ndim(times)==0; x=np.atleast_1d(np.asarray(times,float))
        if not np.all(np.isfinite(x)) or np.any(x<self.timestamps[0]) or np.any(x>self.timestamps[-1]): raise ValueError('sample times outside reference')
        idx=np.searchsorted(self.timestamps,x,side='right').clip(1,len(self.timestamps)-1); l=idx-1; r=idx; exact=np.isin(x,self.timestamps); u=(x-self.timestamps[l])/(self.timestamps[r]-self.timestamps[l]); u[exact]=0
        f=self._f; ret={'timestamps':x,'joint_positions':(1-u[:,None])*f['joint_positions'][l]+u[:,None]*f['joint_positions'][r], 'base_positions':(1-u[:,None])*f['base_positions'][l]+u[:,None]*f['base_positions'][r], 'base_quaternions_wxyz':np.array([_slerp(f['base_quaternions_wxyz'][a],f['base_quaternions_wxyz'][b],v) for a,b,v in zip(l,r,u)]), 'foot_height_errors':(1-u[:,None])*f['foot_height_errors'][l]+u[:,None]*f['foot_height_errors'][r]}
        # Exact samples, including the final endpoint, must return their own
        # authored values rather than the preceding interpolation interval.
        if np.any(exact):
            ei = np.searchsorted(self.timestamps, x[exact])
            ret['joint_positions'][exact] = f['joint_positions'][ei]
            ret['base_positions'][exact] = f['base_positions'][ei]
            ret['base_quaternions_wxyz'][exact] = f['base_quaternions_wxyz'][ei]
            ret['foot_height_errors'][exact] = f['foot_height_errors'][ei]
        for k in ('grounded','contact_satisfied','solver_success'):
            ret[k]=f[k][l].copy(); ret[k][~exact]=f[k][l][~exact] & f[k][r][~exact]
        ret['pinned']=np.zeros((len(x),4),bool); ret['pin_position_errors']=np.zeros((len(x),4));
        for n,xx in enumerate(x):
            if exact[n]: q=np.where(self.timestamps==xx)[0][0]; ret['grounded'][n]=f['grounded'][q]; ret['contact_satisfied'][n]=f['contact_satisfied'][q]; ret['solver_success'][n]=f['solver_success'][q]; ret['pinned'][n]=f['pinned'][q]; ret['pin_position_errors'][n]=f['pin_position_errors'][q]
        if scalar: return {k:v[0] for k,v in ret.items()}
        return ret

    def resample(self, step=0.02): return self.sample(np.r_[np.arange(0,self.duration,step),self.duration])
