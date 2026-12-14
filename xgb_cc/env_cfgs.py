"""XGB flat velocity env, a copy of mjlab's unitree_go1_flat_env_cfg.

Only robot-specific names change (entity, base body, foot geoms/sites,
pose std regexes, action scale). Rewards, observations (actor 48-dim incl.
base_lin_vel), commands, curriculum, events, PPO are mjlab defaults.
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  ObjRef,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from .xgb_constants import (
  BASE_BODY,
  FOOT_GEOMS,
  FOOT_SITES,
  XGB_ACTION_SCALE,
  get_xgb_robot_cfg,
)


def _friction_event(axis: int, ranges, log: bool) -> EventTermCfg:
  params = {
    "asset_cfg": SceneEntityCfg("robot", geom_names=FOOT_GEOMS),
    "operation": "abs",
    "axes": [axis],
    "ranges": ranges,
    "shared_random": True,
  }
  if log:
    params["distribution"] = "log_uniform"
  return EventTermCfg(mode="startup", func=envs_mdp.dr.geom_friction, params=params)


def xgb_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """XGB flat terrain velocity configuration (Go1 flat equivalent)."""
  cfg = make_velocity_env_cfg()

  # Go1 rough sim settings, then Go1 flat overrides.
  cfg.sim.mujoco.impratio = 10
  cfg.sim.mujoco.cone = "elliptic"
  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  cfg.scene.entities = {"robot": get_xgb_robot_cfg()}
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  # Flat: no terrain scan. Foot height scan wired to per-foot sites.
  sensors = [s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"]
  for sensor in sensors:
    if sensor.name == "foot_height_scan":
      assert isinstance(sensor, TerrainHeightSensorCfg)
      sensor.frame = tuple(
        ObjRef(type="site", name=s, entity="robot") for s in FOOT_SITES
      )
      sensor.pattern = RingPatternCfg.single_ring(radius=0.04, num_samples=4)
  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=FOOT_GEOMS, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  cfg.scene.sensors = (*sensors, feet_ground_cfg)
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = XGB_ACTION_SCALE

  cfg.viewer.body_name = BASE_BODY
  cfg.viewer.distance = 1.5
  cfg.viewer.elevation = -10.0
  # Per-axis foot friction randomization for condim 6 (same ranges as Go1).
  del cfg.events["foot_friction"]
  cfg.events["foot_friction_slide"] = _friction_event(0, (0.3, 1.5), False)
  cfg.events["foot_friction_spin"] = _friction_event(1, (1e-4, 2e-2), True)
  cfg.events["foot_friction_roll"] = _friction_event(2, (1e-5, 5e-3), True)
  cfg.events["base_com"].params["asset_cfg"].body_names = (BASE_BODY,)

  # Go1 pose std: hip/thigh -> XGB ABAD/HIP, calf -> XGB KNEE.
  standing = {r".*_(ABAD|HIP)_JOINT": 0.05, r".*_KNEE_JOINT": 0.1}
  moving = {r".*_(ABAD|HIP)_JOINT": 0.3, r".*_KNEE_JOINT": 0.6}
  cfg.rewards["pose"].params["std_standing"] = standing
  cfg.rewards["pose"].params["std_walking"] = dict(moving)
  cfg.rewards["pose"].params["std_running"] = dict(moving)

  cfg.rewards["upright"].params["asset_cfg"].body_names = (BASE_BODY,)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = (BASE_BODY,)
  for reward_name in ("foot_clearance", "foot_slip"):
    cfg.rewards[reward_name].params["asset_cfg"].site_names = FOOT_SITES
  cfg.rewards["body_ang_vel"].weight = 0.0
  cfg.rewards["angular_momentum"].weight = 0.0
  cfg.rewards["air_time"].weight = 0.0

  # Flat terminations/curriculum, as in Go1 flat.
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.terminations["fell_over"] = TerminationTermCfg(
    func=mdp.bad_orientation,
    params={"limit_angle": math.radians(70.0)},
  )
  cfg.curriculum.pop("terrain_levels", None)

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-1.5, 2.0)
    twist_cmd.ranges.ang_vel_z = (-0.7, 0.7)

  return cfg
