"""Generate standalone MuJoCo MJCF (ee_arm7.xml) directly from the Blender-exported
multi-material OBJ meshes and exact tetrahedral inertia JSON (ee_arm7_inertia.json).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INERTIA = json.loads((ROOT / "ee_arm7_inertia.json").read_text(encoding="utf-8"))

MAT_COLORS = {
    "mat_ceramic": "0.90 0.91 0.92 1",
    "mat_charcoal": "0.08 0.09 0.11 1",
    "mat_titanium": "0.62 0.65 0.70 1",
    "mat_dw_blue": "0.141 0.424 0.706 1",
    "mat_silicone": "0.098 0.285 0.490 1",
}
MAT_SPEC = {
    "mat_ceramic": ('0.35', '0.55', '0.0'),
    "mat_charcoal": ('0.45', '0.35', '0.0'),
    "mat_titanium": ('0.85', '0.78', '0.08'),
    "mat_dw_blue": ('0.62', '0.82', '0.45'),
    "mat_silicone": ('0.08', '0.15', '0.0'),
}

def mesh_assets():
    lines = []
    for link_name, info in INERTIA.items():
        for fname in info["meshes"]:
            mname = Path(fname).stem
            lines.append(f'    <mesh name="{mname}" file="meshes/{fname}"/>')
    return "\n".join(lines)

def vis_geoms(link_name):
    lines = []
    for fname in INERTIA[link_name]["meshes"]:
        stem = Path(fname).stem
        mat_key = stem.split("__", 1)[1]
        lines.append(
            f'        <geom name="vis_{stem}" type="mesh" mesh="{stem}" material="{mat_key}" '
            f'contype="0" conaffinity="0" group="2"/>'
        )
    return "\n".join(lines)

def inertial_tag(link_name, indent="      "):
    info = INERTIA[link_name]
    cx, cy, cz = info["com"]
    I = info["inertia_full"]
    return (
        f'{indent}<inertial pos="{cx} {cy} {cz}" mass="{info["mass"]}" '
        f'fullinertia="{I[0]} {I[1]} {I[2]} {I[3]} {I[4]} {I[5]}"/>'
    )

mat_defs = "\n".join(
    f'    <material name="{k}" rgba="{v}" specular="{MAT_SPEC[k][0]}" '
    f'shininess="{MAT_SPEC[k][1]}" emission="{MAT_SPEC[k][2]}"/>'
    for k, v in MAT_COLORS.items()
)

xml = f"""<mujoco model="ee_arm7_real_grasp">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <size memory="64M"/>

  <visual>
    <global offwidth="1280" offheight="720" azimuth="140" elevation="-22"/>
    <headlight ambient="0.32 0.34 0.38" diffuse="0.48 0.48 0.48" specular="0.18 0.18 0.18"/>
    <quality shadowsize="4096"/>
    <map znear="0.01" zfar="20" shadowclip="2.5"/>
  </visual>

  <default>
    <joint damping="2.2" armature="0.08" frictionloss="0.05"/>
    <geom contype="1" conaffinity="1" solref="0.012 1.0" solimp="0.95 0.99 0.001"/>
    <position kp="220" kv="24" forcerange="-87 87"/>
  </default>

  <asset>
    <texture name="sky_tex" type="skybox" builtin="gradient" width="512" height="512"
             rgb1="0.90 0.93 0.96" rgb2="0.77 0.82 0.87"/>
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.80 0.83 0.86" rgb2="0.74 0.78 0.82"/>
    <material name="table_mat" texture="grid_tex" texrepeat="6 6" specular="0.10" shininess="0.22"/>
    <material name="mat_cube" rgba="0.72 0.24 0.12 1" specular="0.22" shininess="0.30"/>
    <material name="mat_zone" rgba="0.141 0.424 0.706 0.34" specular="0.05" shininess="0.1"/>
{mat_defs}
{mesh_assets()}
  </asset>

  <worldbody>
    <light name="key_light" pos="1.2 -1.3 2.0" dir="-0.45 0.48 -0.75"
           diffuse="0.68 0.66 0.63" specular="0.28 0.28 0.28" castshadow="true"/>
    <light name="fill_light" pos="-1.2 -0.8 1.5" dir="0.6 0.35 -0.72"
           diffuse="0.24 0.27 0.32" specular="0.08 0.08 0.10" castshadow="false"/>

    <!-- Supporting tabletop at z = 0 -->
    <geom name="table_top" type="plane" pos="0 0 0" size="2.0 2.0 0.05"
          material="table_mat" friction="0.85 0.02 0.005" condim="4"/>

    <!-- Teal target placement zone marker (visual only, flush on table) -->
    <geom name="target_zone" type="box" pos="0.36 0.22 0.0008" size="0.068 0.068 0.0008"
          material="mat_zone" contype="0" conaffinity="0"/>

    <!-- EE-Arm7: 7-DOF collaborative robot arm (Z-Y-Z-Y-Z-Y-Z) + rail-guided parallel gripper -->
    <body name="link0_base" pos="0 0 0">
{inertial_tag("link0_base")}
{vis_geoms("link0_base")}
      <geom name="col_base" type="cylinder" pos="0 0 0.055" size="0.082 0.055" group="3" rgba="0 0 0 0"/>

      <body name="link1_shoulder" pos="0 0 0.110" gravcomp="1">
        <joint name="j1" type="hinge" axis="0 0 1" range="-2.967 2.967"/>
{inertial_tag("link1_shoulder", "        ")}
{vis_geoms("link1_shoulder")}
        <geom name="col_l1" type="capsule" fromto="0 0 0.02 0 0 0.14" size="0.056" group="3" rgba="0 0 0 0"/>

        <body name="link2_arm_root" pos="0 0 0.150" gravcomp="1">
          <joint name="j2" type="hinge" axis="0 1 0" range="-2.094 2.094"/>
{inertial_tag("link2_arm_root", "          ")}
{vis_geoms("link2_arm_root")}
          <geom name="col_l2" type="capsule" fromto="0 0 0.02 0 0 0.14" size="0.048" group="3" rgba="0 0 0 0"/>

          <body name="link3_upper_arm" pos="0 0 0.160" gravcomp="1">
            <joint name="j3" type="hinge" axis="0 0 1" range="-2.967 2.967"/>
{inertial_tag("link3_upper_arm", "            ")}
{vis_geoms("link3_upper_arm")}
            <geom name="col_l3" type="capsule" fromto="0 0 0.02 0 0 0.17" size="0.046" group="3" rgba="0 0 0 0"/>

            <body name="link4_elbow" pos="0 0 0.180" gravcomp="1">
              <joint name="j4" type="hinge" axis="0 1 0" range="-2.269 2.269"/>
{inertial_tag("link4_elbow", "              ")}
{vis_geoms("link4_elbow")}
              <geom name="col_l4" type="capsule" fromto="0 0 0.02 0 0 0.13" size="0.042" group="3" rgba="0 0 0 0"/>

              <body name="link5_forearm" pos="0 0 0.140" gravcomp="1">
                <joint name="j5" type="hinge" axis="0 0 1" range="-2.967 2.967"/>
{inertial_tag("link5_forearm", "                ")}
{vis_geoms("link5_forearm")}
                <geom name="col_l5" type="capsule" fromto="0 0 0.02 0 0 0.15" size="0.036" group="3" rgba="0 0 0 0"/>

                <body name="link6_wrist" pos="0 0 0.160" gravcomp="1">
                  <joint name="j6" type="hinge" axis="0 1 0" range="-2.182 2.182"/>
{inertial_tag("link6_wrist", "                  ")}
{vis_geoms("link6_wrist")}
                  <geom name="col_l6" type="capsule" fromto="0 0 0.015 0 0 0.07" size="0.033" group="3" rgba="0 0 0 0"/>

                  <body name="link7_flange" pos="0 0 0.080" gravcomp="1">
                    <joint name="j7" type="hinge" axis="0 0 1" range="-3.054 3.054"/>
{inertial_tag("link7_flange", "                    ")}
{vis_geoms("link7_flange")}
                    <geom name="col_gripper_body" type="box" pos="0 0 0.075" size="0.028 0.060 0.031" group="3" rgba="0 0 0 0"/>
                    <!-- Tool Center Point right between the two silicone finger pad centers -->
                    <site name="ee_site" pos="0 0 0.150" size="0.005" rgba="0.04 0.72 0.66 0.0"/>

                    <!-- Left finger: joint position q_l is the displacement from +0.032 m inner pad face.
                         Inner silicone pad face is at y = 0.032 - q_l (so closing increases q_l toward 0.032). -->
                    <body name="left_finger" pos="0 0.032 0.106">
                      <joint name="left_finger_joint" type="slide" axis="0 -1 0" range="-0.014 0.026"
                             damping="8.0" armature="0.01" frictionloss="0.01"/>
{inertial_tag("left_finger", "                      ")}
{vis_geoms("left_finger")}
                      <geom name="left_pad_col" type="box" pos="0 0.006 0.044" size="0.014 0.006 0.026"
                            group="3" rgba="0 0 0 0" friction="1.8 0.03 0.008" condim="4"
                            solref="0.008 1.0" solimp="0.97 0.995 0.0005"/>
                    </body>

                    <!-- Right finger: symmetric mirror -->
                    <body name="right_finger" pos="0 -0.032 0.106">
                      <joint name="right_finger_joint" type="slide" axis="0 1 0" range="-0.014 0.026"
                             damping="8.0" armature="0.01" frictionloss="0.01"/>
{inertial_tag("right_finger", "                      ")}
{vis_geoms("right_finger")}
                      <geom name="right_pad_col" type="box" pos="0 -0.006 0.044" size="0.014 0.006 0.026"
                            group="3" rgba="0 0 0 0" friction="1.8 0.03 0.008" condim="4"
                            solref="0.008 1.0" solimp="0.97 0.995 0.0005"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Free target cube (44 mm side, 0.080 kg, pure physics contact only — NO attach/weld!) -->
    <body name="target_cube" pos="0.39 -0.18 0.022">
      <freejoint name="cube_free"/>
      <geom name="target_cube_geom" type="box" size="0.022 0.022 0.022" mass="0.080"
            material="mat_cube" friction="1.8 0.03 0.008" condim="4"
            solref="0.008 1.0" solimp="0.97 0.995 0.0005"/>
    </body>
  </worldbody>

  <actuator>
    <position name="act_j1" joint="j1" kp="360" kv="36" ctrlrange="-2.967 2.967" forcerange="-87 87"/>
    <position name="act_j2" joint="j2" kp="520" kv="48" ctrlrange="-2.094 2.094" forcerange="-87 87"/>
    <position name="act_j3" joint="j3" kp="320" kv="32" ctrlrange="-2.967 2.967" forcerange="-87 87"/>
    <position name="act_j4" joint="j4" kp="460" kv="44" ctrlrange="-2.269 2.269" forcerange="-87 87"/>
    <position name="act_j5" joint="j5" kp="240" kv="24" ctrlrange="-2.967 2.967" forcerange="-24 24"/>
    <position name="act_j6" joint="j6" kp="280" kv="28" ctrlrange="-2.182 2.182" forcerange="-24 24"/>
    <position name="act_j7" joint="j7" kp="160" kv="18" ctrlrange="-3.054 3.054" forcerange="-24 24"/>
    <!-- High-stiffness position actuators for real clamping force: F_normal ~ kp * penetration -->
    <position name="act_left_finger" joint="left_finger_joint" kp="600" kv="25" ctrlrange="-0.014 0.026" forcerange="-40 40"/>
    <position name="act_right_finger" joint="right_finger_joint" kp="600" kv="25" ctrlrange="-0.014 0.026" forcerange="-40 40"/>
  </actuator>

  <contact>
    <!-- Adjacent-link internal self-collision exclusions (standard for articulated arms) -->
    <exclude body1="link0_base" body2="link1_shoulder"/>
    <exclude body1="link1_shoulder" body2="link2_arm_root"/>
    <exclude body1="link2_arm_root" body2="link3_upper_arm"/>
    <exclude body1="link3_upper_arm" body2="link4_elbow"/>
    <exclude body1="link4_elbow" body2="link5_forearm"/>
    <exclude body1="link5_forearm" body2="link6_wrist"/>
    <exclude body1="link6_wrist" body2="link7_flange"/>
    <exclude body1="link7_flange" body2="left_finger"/>
    <exclude body1="link7_flange" body2="right_finger"/>
  </contact>
</mujoco>
"""

out = ROOT / "ee_arm7.xml"
out.write_text(xml, encoding="utf-8")
print(f"Wrote {out} ({len(xml)} bytes)")
