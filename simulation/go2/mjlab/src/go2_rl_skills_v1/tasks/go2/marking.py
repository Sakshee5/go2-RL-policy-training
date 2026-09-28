"""Standalone Go2 reference-plus-correction marking task.

The task owns its target generator; it neither loads nor calls a walking policy.
"""
from __future__ import annotations
import copy
import math
from dataclasses import dataclass
from pathlib import Path
from go2_description import marking_reference
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from go2_rl_skills_v1.assets.robots import get_go2_robot_cfg
from go2_rl_skills_v1.marking.abi import ACTION_SCALE, JOINT_LOWER, JOINT_UPPER, STANDING_Q
from go2_rl_skills_v1.marking.reference import MotionReference
from go2_rl_skills_v1.marking.task import MarkingEpisode, MarkingTaskCfg, POLICY_DT
from go2_rl_skills_v1.task_families.locomotion import mdp
from go2_rl_skills_v1.task_families.locomotion.config.go2.rl_cfg import unitree_go2_ppo_runner_cfg

GO2_MARKING_TASK_ID = "Go2RLSkills-Go2-Marking-v1"
_REFERENCE = marking_reference()


def _reference_q(env) -> torch.Tensor:
    return env.action_manager.get_term("correction").reference_q()


def marking_observation(env, component: str) -> torch.Tensor:
    robot = env.scene["robot"].data
    ref = _reference_q(env)
    action = env.action_manager.get_term("correction")
    phase = torch.clamp((env.episode_length_buf * env.step_dt - .5) / 6.45, 0., 1.)
    values = {"gyro": robot.root_link_ang_vel_b, "gravity": robot.projected_gravity_b,
              "q_error": robot.joint_pos_biased[:, action._joint_ids] - ref, "dq": robot.joint_vel[:, action._joint_ids] * .05,
              "previous_action": action.previous_action, "sin_phase": torch.sin(2 * math.pi * phase)[:, None],
              "cos_phase": torch.cos(2 * math.pi * phase)[:, None], "reference_delta": ref - torch.as_tensor(STANDING_Q, device=env.device)}
    return values[component]


class MarkingCorrectionAction(ActionTerm):
    cfg: "MarkingCorrectionActionCfg"
    def __init__(self, cfg, env):
        super().__init__(cfg, env); self.robot = env.scene[cfg.entity_name]
        # Load and name-map once at construction, then index a device resident
        # policy-rate table.  No NPZ I/O or host copies occur in rollout terms.
        episode = MarkingEpisode.load(cfg.reference_path)
        ticks = np.arange(0., episode.cfg.episode_duration_s + POLICY_DT / 2, POLICY_DT)
        table = np.empty((len(ticks), 12), np.float32); grounded = np.zeros((len(ticks), 4), bool)
        heights = np.zeros((len(ticks), 4), np.float32); quats = np.tile(np.array((1.,0.,0.,0.),np.float32),(len(ticks),1))
        for i, elapsed in enumerate(ticks):
            sample = episode.sample(float(elapsed)); table[i] = sample["reference"]["joint_positions"]
            if "grounded" in sample["reference"]:
                grounded[i] = sample["reference"]["grounded"]; heights[i] = sample["reference"].get("foot_height_errors", 0.)
                quats[i] = sample["reference"].get("base_quaternions_wxyz", quats[i])
            else:
                # Standing entry/exit intends all four supports.
                grounded[i] = True
        robot_names = tuple(self.robot.joint_names)
        try: order = np.asarray([robot_names.index(name) for name in episode.reference.joint_names])
        except ValueError as error: raise ValueError("Go2 model lacks a required marking joint name") from error
        self._joint_ids = torch.as_tensor(order, dtype=torch.long, device=env.device)
        foot_ids, foot_names = self.robot.find_sites(("FL", "FR", "RL", "RR"), preserve_order=True)
        if tuple(foot_names) != ("FL", "FR", "RL", "RR"): raise ValueError("Go2 model lacks canonical marking foot sites")
        self._foot_site_ids = torch.as_tensor(foot_ids, dtype=torch.long, device=env.device)
        # The cache stays in frozen canonical ABI order.  Joint IDs are used at
        # the simulator boundary, so model/actuator ordering can never leak into
        # the actor ABI.
        self._reference_table = torch.as_tensor(table, dtype=torch.float32, device=env.device)
        self._grounded_table = torch.as_tensor(grounded, dtype=torch.bool, device=env.device)
        self._height_table = torch.as_tensor(heights, dtype=torch.float32, device=env.device)
        self._quat_table = torch.as_tensor(quats, dtype=torch.float32, device=env.device)
        self._anchor_yaw_quat = torch.tensor((1.,0.,0.,0.), device=env.device).repeat(env.num_envs,1)
        self.anchor_xy = torch.zeros(env.num_envs, 2, device=env.device)
        self._raw = torch.zeros(env.num_envs, 12, device=env.device); self.previous_action = torch.zeros_like(self._raw)
    @property
    def action_dim(self): return 12
    @property
    def raw_action(self): return self._raw
    def reference_q(self):
        index = torch.clamp(self._env.episode_length_buf, 0, self._reference_table.shape[0] - 1)
        return self._reference_table[index]
    def grounded(self):
        index = torch.clamp(self._env.episode_length_buf, 0, self._grounded_table.shape[0] - 1)
        return self._grounded_table[index]
    def foot_heights(self):
        index=torch.clamp(self._env.episode_length_buf,0,self._height_table.shape[0]-1); return self._height_table[index]
    def reference_quat(self):
        index=torch.clamp(self._env.episode_length_buf,0,self._quat_table.shape[0]-1); q=self._quat_table[index]; a=self._anchor_yaw_quat
        aw,ax,ay,az=a.unbind(-1); w,x,y,z=q.unbind(-1)
        return torch.stack((aw*w-ax*x-ay*y-az*z,aw*x+ax*w+ay*z-az*y,aw*y-ax*z+ay*w+az*x,aw*z+ax*y-ay*x+az*w),-1)
    def process_actions(self, actions):
        self.previous_action.copy_(torch.clamp(actions, -1., 1.)); self._raw.copy_(self.previous_action)
    def apply_actions(self):
        target = torch.clamp(self.reference_q() + ACTION_SCALE * self._raw,
                             torch.as_tensor(JOINT_LOWER, device=self.device), torch.as_tensor(JOINT_UPPER, device=self.device))
        self.robot.set_joint_position_target(target, joint_ids=self._joint_ids)
    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._raw[ids] = 0.; self.previous_action[ids] = 0.
        # Reset events write qpos before derived xquat/xpos are refreshed.
        raw=self.robot.data.data.qpos[ids]
        adr=self.robot.data.indexing.free_joint_q_adr
        q=raw[:,adr[3:7]]; w,x,y,z=q.unbind(-1); yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        self._anchor_yaw_quat[ids] = torch.stack((torch.cos(yaw/2),torch.zeros_like(yaw),torch.zeros_like(yaw),torch.sin(yaw/2)),-1)
        self.anchor_xy[ids] = raw[:, adr[:2]]
        return {}

@dataclass(kw_only=True)
class MarkingCorrectionActionCfg(ActionTermCfg):
    entity_name: str = "robot"; reference_path: str = str(_REFERENCE)
    def build(self, env): return MarkingCorrectionAction(self, env)


def reference_joint_reward(env):
    term = env.action_manager.get_term("correction")
    err = env.scene["robot"].data.joint_pos[:, term._joint_ids] - _reference_q(env)
    # Higher weight on rear-left lift joints preserves the authored marking cue.
    weight = torch.ones(12, device=env.device); weight[6:9] = 2.
    return torch.exp(-(err.square() * weight).mean(-1) / .04)

def rl_joint_tracking(env):
    term = env.action_manager.get_term("correction"); q = env.scene["robot"].data.joint_pos[:,term._joint_ids]
    return torch.exp(-((q[:, 6:9] - _reference_q(env)[:, 6:9]).square().mean(-1)) / .04)
def other_joint_tracking(env):
    term = env.action_manager.get_term("correction"); err = env.scene["robot"].data.joint_pos[:,term._joint_ids] - _reference_q(env); return torch.exp(-(torch.cat((err[:,:6],err[:,9:]),-1).square().mean(-1))/.12)
def body_quaternion_tracking(env):
    term=env.action_manager.get_term("correction"); actual=env.scene["robot"].data.root_link_quat_w; target=term.reference_quat()
    # q and -q encode the same orientation.
    return torch.exp(-(1.-torch.abs(torch.sum(actual*target,dim=-1))).square()/.02)
def body_roll_tracking(env):
    term=env.action_manager.get_term("correction"); actual=env.scene["robot"].data.projected_gravity_b
    q=term.reference_quat(); w,x,y,z=q.unbind(-1)
    # inverse(q) * (0,0,-1), WXYZ body gravity target
    target=torch.stack((2*(w*y-x*z),-2*(y*z+w*x),-1+2*(x*x+y*y)),dim=-1)
    return torch.exp(-(actual[:,1]-target[:,1]).square()/.04)
def clearance_tracking(env):
    term=env.action_manager.get_term("correction"); actual=env.scene["robot"].data.site_pos_w[:,term._foot_site_ids,2]-.022
    # Reference contains signed spherical-foot surface height above its plane.
    return torch.exp(-(actual[:,2]-term.foot_heights()[:,2]).square()/.01)
def support_contact_tracking(env, sensor_name: str):
    term=env.action_manager.get_term("correction"); found=mdp.foot_contact(env,sensor_name); mask=term.grounded().float()
    return torch.sum(found*mask,dim=-1)/torch.clamp(mask.sum(-1),min=1.)
def support_slip_cost(env, sensor_name: str):
    term = env.action_manager.get_term("correction")
    velocity = env.scene["robot"].data.site_lin_vel_w[:, term._foot_site_ids, :2]
    return torch.sum(velocity.square().sum(-1) * term.grounded().float(), dim=-1)
def xy_drift_cost(env):
    term=env.action_manager.get_term("correction")
    return torch.sum((env.scene["robot"].data.root_link_pos_w[:,:2]-term.anchor_xy).square(), dim=-1)
def effort_cost(env): return torch.mean(env.scene["robot"].data.actuator_force.square(), dim=-1)
def robust_reset(env, env_ids):
    if env_ids is None: env_ids = slice(None)
    robot = env.scene["robot"]
    robot.data.encoder_bias[env_ids] = torch.empty_like(robot.data.encoder_bias[env_ids]).uniform_(-.005, .005)


def go2_marking_env_cfg(play: bool = False, robust: bool = False) -> ManagerBasedRlEnvCfg:
    robot = copy.deepcopy(get_go2_robot_cfg())
    feet = ContactSensorCfg(name="feet", primary=ContactMatch(mode="geom",pattern=(".*_foot_collision",),entity="robot"), secondary=ContactMatch(mode="body",pattern="terrain"),fields=("found","force"),reduce="netforce",num_slots=1)
    nonfoot = ContactSensorCfg(name="nonfoot", primary=ContactMatch(mode="geom",pattern=r".*_collision\d*$",exclude=(".*_foot_collision",),entity="robot"), secondary=ContactMatch(mode="body",pattern="terrain"),fields=("found","force"),reduce="none",num_slots=1,history_length=4)
    terms = {name: ObservationTermCfg(func=marking_observation, params={"component": name}) for name in
             ("gyro", "gravity", "q_error", "dq", "previous_action", "sin_phase", "cos_phase", "reference_delta")}
    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(terrain=TerrainEntityCfg(terrain_type="plane"), entities={"robot": robot}, sensors=(feet, nonfoot), num_envs=1, extent=2.),
        observations={"actor": ObservationGroupCfg(terms=terms, concatenate_terms=True, enable_corruption=False, history_length=0), "critic": ObservationGroupCfg(terms=terms, concatenate_terms=True, enable_corruption=False, history_length=0)},
        actions={"correction": MarkingCorrectionActionCfg()}, commands={},
        events={"reset_base": EventTermCfg(func=mdp.reset_root_state_uniform, mode="reset", params={"pose_range": {"x":(-.05,.05),"y":(-.05,.05),"z":(0.,0.),"yaw":(-math.pi,math.pi)}, "velocity_range": {}}),
                "reset_joints": EventTermCfg(func=mdp.reset_joints_by_offset, mode="reset", params={"position_range":(-.025,.025),"velocity_range":(0.,0.),"asset_cfg":SceneEntityCfg("robot",joint_names=(".*",))})},
        rewards={"rl_joint_tracking": RewardTermCfg(func=rl_joint_tracking, weight=2.0), "other_joint_tracking": RewardTermCfg(func=other_joint_tracking, weight=.5), "body_roll": RewardTermCfg(func=body_roll_tracking, weight=.5), "body_quaternion": RewardTermCfg(func=body_quaternion_tracking, weight=.25), "clearance": RewardTermCfg(func=clearance_tracking, weight=.5), "support_contact": RewardTermCfg(func=support_contact_tracking, weight=.2, params={"sensor_name":"feet"}), "support_slip": RewardTermCfg(func=support_slip_cost, weight=-.05, params={"sensor_name":"feet"}), "xy_drift": RewardTermCfg(func=xy_drift_cost, weight=-.1), "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-.03), "effort": RewardTermCfg(func=effort_cost, weight=-.0005), "joint_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-.5)},
        terminations={"time_out": TerminationTermCfg(func=mdp.time_out,time_out=True), "fell": TerminationTermCfg(func=mdp.bad_orientation,params={"limit_angle":math.radians(70.)}), "nonfoot_contact": TerminationTermCfg(func=mdp.illegal_contact,params={"sensor_name":"nonfoot","force_threshold":10.})}, metrics={}, curriculum={},
        viewer=ViewerConfig(origin_type=ViewerConfig.OriginType.ASSET_BODY,entity_name="robot",body_name="base_link",distance=1.5),
        # Match the walking flat-training simulation capacity/solver settings.
        sim=SimulationCfg(nconmax=None,njmax=300,mujoco=MujocoCfg(timestep=.005,iterations=10,ls_iterations=20,ccd_iterations=50),contact_sensor_maxmatch=64), decimation=4, episode_length_s=MarkingTaskCfg().episode_duration_s)
    cfg.scene.num_envs = 1 if play else 1024
    if robust:
        cfg.events["robust_foot_friction"] = EventTermCfg(mode="startup", func=dr.geom_friction, params={"asset_cfg":SceneEntityCfg("robot",geom_names=(".*_foot_collision",)),"ranges":(0.35,0.55),"operation":"abs","axes":[0]})
        cfg.events["robust_encoder_bias"] = EventTermCfg(mode="startup", func=dr.encoder_bias, params={"asset_cfg":SceneEntityCfg("robot"),"bias_range":(-.005,.005)})
        cfg.events["robust_base_com"] = EventTermCfg(mode="startup", func=dr.body_com_offset, params={"asset_cfg":SceneEntityCfg("robot",body_names=("base_link",)),"operation":"add","ranges":{0:(-.005,.005),1:(-.005,.005),2:(-.003,.003)}})
        cfg.events["robust_velocity_kick"] = EventTermCfg(mode="interval", interval_range_s=(2.,4.), func=mdp.push_by_setting_velocity, params={"velocity_range":{"x":(-.10,.10),"y":(-.10,.10),"z":(0.,0.),"roll":(0.,0.),"pitch":(0.,0.),"yaw":(0.,0.)}})
        cfg.observations["actor"].enable_corruption = True
        cfg.observations["actor"].terms["gyro"].noise = Unoise(n_min=-.05, n_max=.05)
        cfg.observations["actor"].terms["gravity"].noise = Unoise(n_min=-.01, n_max=.01)
        cfg.observations["actor"].terms["q_error"].noise = Unoise(n_min=-.003, n_max=.003)
        cfg.observations["actor"].terms["dq"].noise = Unoise(n_min=-.005, n_max=.005)
    return cfg


def go2_marking_rl_cfg():
    cfg = unitree_go2_ppo_runner_cfg()
    cfg.experiment_name = "go2_marking_reference_correction"
    cfg.max_iterations = 1500; cfg.save_interval = 100; cfg.clip_actions = 1.0
    cfg.actor.hidden_dims = (256, 128, 128); cfg.actor.activation = "elu"; cfg.actor.obs_normalization = False
    cfg.critic.hidden_dims = (256, 128, 128); cfg.critic.activation = "elu"; cfg.critic.obs_normalization = False
    return cfg
def register_tasks():
    for task_id, robust in ((GO2_MARKING_TASK_ID, False), (GO2_MARKING_TASK_ID + "-Robust", True)):
        try: register_mjlab_task(task_id=task_id, env_cfg=go2_marking_env_cfg(robust=robust), play_env_cfg=go2_marking_env_cfg(play=True, robust=robust), rl_cfg=go2_marking_rl_cfg(), runner_cls=MjlabOnPolicyRunner)
        except ValueError: pass
