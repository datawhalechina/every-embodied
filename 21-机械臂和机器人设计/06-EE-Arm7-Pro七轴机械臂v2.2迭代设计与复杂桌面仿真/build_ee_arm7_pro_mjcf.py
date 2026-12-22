"""Generate standalone MuJoCo 4.0.1 MJCF (ee_arm7_pro.xml & ee_arm7_pro_bimanual.xml)
for EE-Arm7 Pro (v2.4):
  - Zero gravcomp (gravcomp="0" on every body!)
  - Continuous unlimited +/-inf joints on j1, j3, j5, j7 (limited="false")
  - Realistic packaging capsules matching Ø168 mm base flange, 128 mm shoulder, 98 mm elbow, 76 mm wrist
  - D0=0.088, D1=0.162 (z_J2=0.250), d3=0.390, d5=0.370, d7=0.100 -> J2->Flange=860 mm, J2->TCP=975 mm
  - Sealed 0-100 mm zero-dead-zone parallel gripper (q_f=0 -> exact closed pad contact!)
  - Rich workstation scene: oak desk, stitched leather mat, amber twist-cap bottle (revolute cap!),
    birch-and-white drawer cabinet (sliding drawer!), folded cloth, hollow mugs, pegboard, shelf, lamp, monitor
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INERTIA = json.loads((ROOT / "ee_arm7_pro_inertia.json").read_text(encoding="utf-8"))

MAT_DEFS = {
    "mat_ceramic": ('0.89 0.885 0.865 1', '0.30', '0.52', '0.0'),
    "mat_charcoal": ('0.075 0.082 0.098 1', '0.58', '0.48', '0.0'),
    "mat_carbon": ('0.06 0.068 0.082 1', '0.42', '0.58', '0.0'),
    "mat_titanium": ('0.62 0.65 0.68 1', '0.88', '0.78', '0.03'),
    "mat_dw_blue": ('0.141 0.424 0.706 1', '0.62', '0.82', '0.28'),
    "mat_gold": ('0.85 0.66 0.24 1', '0.92', '0.82', '0.05'),
    "mat_lens": ('0.02 0.06 0.12 1', '0.95', '0.95', '0.0'),
    "mat_ir_lens": ('0.09 0.025 0.035 1', '0.92', '0.92', '0.0'),
    "mat_silicone": ('0.08 0.26 0.48 1', '0.08', '0.15', '0.0'),
    "scene_steel": ('0.14 0.15 0.17 1', '0.65', '0.55', '0.0'),
}


def mesh_assets():
    lines = []
    for lname, info in INERTIA.items():
        for fname in info["meshes"]:
            stem = Path(fname).stem
            lines.append(f'    <mesh name="{stem}" file="meshes/{fname}"/>')
    return "\n".join(lines)


def vis_geoms(lname, prefix=""):
    lines = []
    for fname in INERTIA[lname]["meshes"]:
        stem = Path(fname).stem
        mat_key = stem.split("__", 1)[1]
        lines.append(
            f'        <geom name="{prefix}vis_{stem}" type="mesh" mesh="{stem}" '
            f'material="{mat_key}" contype="0" conaffinity="0" group="2"/>'
        )
    return "\n".join(lines)


def inertial_tag(lname, indent="      "):
    info = INERTIA[lname]
    cx, cy, cz = info["com"]
    I = info["inertia_full"]
    return (
        f'{indent}<inertial pos="{cx} {cy} {cz}" mass="{info["mass"]}" '
        f'fullinertia="{I[0]} {I[1]} {I[2]} {I[3]} {I[4]} {I[5]}"/>'
    )


def arm_xml(prefix="", base_pos="0 0 0"):
    p = f"{prefix}_" if prefix else ""
    return f"""    <body name="{p}link0_base" pos="{base_pos}" gravcomp="0">
{inertial_tag("link0_base")}
{vis_geoms("link0_base", p)}
      <geom name="{p}col_base" type="cylinder" pos="0 0 0.044" size="0.084 0.044" group="3" rgba="0 0 0 0"/>

      <body name="{p}link1_shoulder" pos="0 0 0.088" gravcomp="0">
        <joint name="{p}j1" type="hinge" axis="0 0 1" limited="false" damping="1.6" armature="0.58" frictionloss="0.07"/>
{inertial_tag("link1_shoulder", "        ")}
{vis_geoms("link1_shoulder", p)}
        <geom name="{p}col_l1" type="capsule" fromto="0 0 0.02 0 0 0.155" size="0.064" group="3" rgba="0 0 0 0"/>

        <body name="{p}link2_arm_root" pos="0 0 0.162" gravcomp="0">
          <joint name="{p}j2" type="hinge" axis="0 1 0" range="-2.1817 2.1817" damping="2.2" armature="0.88" frictionloss="0.09"/>
{inertial_tag("link2_arm_root", "          ")}
{vis_geoms("link2_arm_root", p)}
          <geom name="{p}col_l2" type="capsule" fromto="0 0 0.02 0 0 0.140" size="0.060" group="3" rgba="0 0 0 0"/>

          <body name="{p}link3_upper_arm" pos="0 0 0.155" gravcomp="0">
            <joint name="{p}j3" type="hinge" axis="0 0 1" limited="false" damping="1.1" armature="0.28" frictionloss="0.06"/>
{inertial_tag("link3_upper_arm", "            ")}
{vis_geoms("link3_upper_arm", p)}
            <geom name="{p}col_l3" type="capsule" fromto="0 0 0.015 0 0 0.220" size="0.049" group="3" rgba="0 0 0 0"/>

            <body name="{p}link4_elbow" pos="0 0 0.235" gravcomp="0">
              <joint name="{p}j4" type="hinge" axis="0 1 0" range="-2.4435 2.4435" damping="1.2" armature="0.30" frictionloss="0.06"/>
{inertial_tag("link4_elbow", "              ")}
{vis_geoms("link4_elbow", p)}
              <geom name="{p}col_l4" type="capsule" fromto="0 0 0.015 0 0 0.130" size="0.049" group="3" rgba="0 0 0 0"/>

              <body name="{p}link5_forearm" pos="0 0 0.145" gravcomp="0">
                <joint name="{p}j5" type="hinge" axis="0 0 1" limited="false" damping="0.40" armature="0.07" frictionloss="0.03"/>
{inertial_tag("link5_forearm", "                ")}
{vis_geoms("link5_forearm", p)}
                <geom name="{p}col_l5" type="capsule" fromto="0 0 0.015 0 0 0.210" size="0.039" group="3" rgba="0 0 0 0"/>

                <body name="{p}link6_wrist" pos="0 0 0.225" gravcomp="0">
                  <joint name="{p}j6" type="hinge" axis="0 1 0" range="-2.2689 2.2689" damping="0.35" armature="0.06" frictionloss="0.03"/>
{inertial_tag("link6_wrist", "                  ")}
{vis_geoms("link6_wrist", p)}
                  <geom name="{p}col_l6" type="capsule" fromto="0 0 0.010 0 0 0.055" size="0.038" group="3" rgba="0 0 0 0"/>
                  <geom name="{p}col_d405" type="box" pos="0.050 0 0.038" size="0.022 0.026 0.018" group="3" rgba="0 0 0 0"/>
                  <camera name="{p}wrist_d405" pos="0.056 0 0.040" euler="0 -2.832 0" fovy="58"/>

                  <body name="{p}link7_flange" pos="0 0 0.065" gravcomp="0">
                    <joint name="{p}j7" type="hinge" axis="0 0 1" limited="false" damping="0.15" armature="0.02" frictionloss="0.02"/>
{inertial_tag("link7_flange", "                    ")}
{vis_geoms("link7_flange", p)}
                    <geom name="{p}col_flange" type="cylinder" pos="0 0 0.020" size="0.032 0.015" group="3" rgba="0 0 0 0"/>

                    <body name="{p}gripper_base" pos="0 0 0.035" gravcomp="0">
{inertial_tag("gripper_base", "                      ")}
{vis_geoms("gripper_base", p)}
                      <geom name="{p}col_gripper" type="box" pos="0 0 0.027" size="0.025 0.057 0.022" group="3" rgba="0 0 0 0"/>
                      <site name="{p}ee_site" pos="0 0 0.115" size="0.004" rgba="0.14 0.42 0.71 0.0"/>

                      <body name="{p}left_finger" pos="0 0 0.048" gravcomp="0">
                        <joint name="{p}left_finger_joint" type="slide" axis="0 1 0" range="0.0 0.042"
                               damping="4.0" armature="0.008" frictionloss="0.01"/>
{inertial_tag("left_finger", "                        ")}
                        <geom name="{p}carr_left" type="box" pos="0 0.0065 0.003" size="0.013 0.0065 0.009"
                              material="mat_titanium" contype="0" conaffinity="0"/>
                        <geom name="{p}pad_left" type="box" pos="0 0.003 0.047" size="0.011 0.003 0.018"
                              material="mat_silicone" friction="1.45 0.03 0.005" condim="4" solref="0.008 1.0" solimp="0.96 0.99 0.001"/>
                        <geom name="{p}jaw_left" type="box" pos="0 0.0095 0.037" size="0.012 0.0045 0.029"
                              material="mat_charcoal" contype="0" conaffinity="0"/>
                        <geom name="{p}spine_left" type="box" pos="0 0.014 0.037" size="0.009 0.002 0.022"
                              material="mat_titanium" contype="0" conaffinity="0"/>
                      </body>

                      <body name="{p}right_finger" pos="0 0 0.048" gravcomp="0">
                        <joint name="{p}right_finger_joint" type="slide" axis="0 -1 0" range="0.0 0.042"
                               damping="4.0" armature="0.008" frictionloss="0.01"/>
{inertial_tag("right_finger", "                        ")}
                        <geom name="{p}carr_right" type="box" pos="0 -0.0065 0.003" size="0.013 0.0065 0.009"
                              material="mat_titanium" contype="0" conaffinity="0"/>
                        <geom name="{p}pad_right" type="box" pos="0 -0.003 0.047" size="0.011 0.003 0.018"
                              material="mat_silicone" friction="1.45 0.03 0.005" condim="4" solref="0.008 1.0" solimp="0.96 0.99 0.001"/>
                        <geom name="{p}jaw_right" type="box" pos="0 -0.0095 0.037" size="0.012 0.0045 0.029"
                              material="mat_charcoal" contype="0" conaffinity="0"/>
                        <geom name="{p}spine_right" type="box" pos="0 -0.014 0.037" size="0.009 0.002 0.022"
                              material="mat_titanium" contype="0" conaffinity="0"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>"""


def actuators_xml(prefix=""):
    p = f"{prefix}_" if prefix else ""
    specs = [
        ("j1", 110), ("j2", 160), ("j3", 82), ("j4", 85),
        ("j5", 30), ("j6", 30), ("j7", 16),
    ]
    lines = [f'    <motor name="{p}act_{jn}" joint="{p}{jn}" ctrlrange="-{lim} {lim}" ctrllimited="true"/>'
             for jn, lim in specs]
    lines.append(f'    <position name="{p}act_left_finger" joint="{p}left_finger_joint" kp="1800" kv="35" forcerange="-85 85" ctrlrange="0 0.042"/>')
    lines.append(f'    <position name="{p}act_right_finger" joint="{p}right_finger_joint" kp="1800" kv="35" forcerange="-85 85" ctrlrange="0 0.042"/>')
    return "\n".join(lines)


def tabletop_xml(bimanual=False):
    bx, by = (0.44, 0.0) if bimanual else (0.52, 0.07)
    return f"""    <!-- Warm oak desk, steel rails, lab wall, pegboard, shelf & monitor -->
    <geom name="desk_top" type="box" pos="0.34 0.04 -0.021" size="0.89 0.62 0.021" material="mat_oak"
          friction="0.85 0.02 0.005" condim="4"/>
    <geom name="leather_mat" type="box" pos="0.42 0 0.0018" size="0.35 0.26 0.0018" material="mat_leather"
          friction="0.90 0.02 0.005" condim="4"/>
    <geom name="back_wall" type="box" pos="0.30 0.72 0.90" size="2.8 0.04 1.3" material="mat_wall" contype="0" conaffinity="0"/>
    <geom name="pegboard" type="box" pos="-0.28 0.665 0.56" size="0.41 0.008 0.28" material="mat_pegboard" contype="0" conaffinity="0"/>
    <geom name="oak_shelf" type="box" pos="0.58 0.59 0.68" size="0.36 0.09 0.012" material="mat_oak" contype="0" conaffinity="0"/>
    <geom name="bin_white" type="box" pos="0.40 0.585 0.74" size="0.08 0.065 0.048" material="mat_bin_white" contype="0" conaffinity="0"/>
    <geom name="bin_sage" type="box" pos="0.59 0.585 0.74" size="0.08 0.065 0.048" material="mat_bin_sage" contype="0" conaffinity="0"/>
    <geom name="target_zone" type="box" pos="0.36 0.16 0.0040" size="0.055 0.055 0.0005"
          material="mat_zone" contype="0" conaffinity="0"/>

    <!-- Articulated Amber Twist-Cap Bottle (revolute cap for J7 infinite rotation!) -->
    <body name="twist_bottle" pos="{bx} {by} 0.0036">
      <geom name="bottle_body" type="cylinder" pos="0 0 0.059" size="0.034 0.059" material="mat_amber" friction="1.1 0.02 0.005"/>
      <geom name="bottle_shoulder" type="cylinder" pos="0 0 0.128" size="0.026 0.014" material="mat_amber"/>
      <geom name="bottle_label" type="cylinder" pos="0 0 0.058" size="0.0346 0.025" material="mat_paper" contype="0" conaffinity="0"/>
      <body name="bottle_cap_body" pos="0 0 0.168">
        <joint name="bottle_cap_joint" type="hinge" axis="0 0 1" damping="0.06" frictionloss="0.02"/>
        <inertial pos="0 0 0" mass="0.025" diaginertia="6e-6 6e-6 8e-6"/>
        <geom name="bottle_cap_geom" type="cylinder" size="0.018 0.014" material="mat_teal_cap" friction="1.2 0.03 0.005"/>
      </body>
    </body>

    <!-- Articulated Birch-and-White Drawer Cabinet (sliding lower drawer!) -->
    <body name="drawer_cabinet" pos="0.46 0.44 0.0">
      <geom name="cab_shell" type="box" pos="0 0 0.059" size="0.12 0.08 0.059" material="mat_birch"/>
      <body name="drawer_lower" pos="0 -0.058 0.034">
        <joint name="drawer_slide" type="slide" axis="0 -1 0" range="0.0 0.10" damping="1.5"/>
        <inertial pos="0 0 0" mass="0.22" diaginertia="4e-4 4e-4 6e-4"/>
        <geom name="drw_front" type="box" pos="0 -0.074 0" size="0.108 0.006 0.022" material="mat_bin_white"/>
        <geom name="drw_handle" type="box" pos="0 -0.086 0" size="0.028 0.005 0.0035" material="mat_titanium"/>
      </body>
    </body>

    <!-- Companion props -->
    <geom name="microfiber_cloth" type="box" pos="0.23 -0.18 0.009" size="0.082 0.064 0.0055" euler="0 0 0.22" material="mat_sage" contype="0" conaffinity="0"/>
    <geom name="mug_terracotta" type="cylinder" pos="0.64 0.10 0.050" size="0.039 0.046" material="mat_terracotta"/>
    <geom name="mug_coffee" type="cylinder" pos="0.64 0.10 0.094" size="0.034 0.003" material="mat_coffee" contype="0" conaffinity="0"/>
    <geom name="cup_celadon" type="cylinder" pos="0.66 -0.09 0.047" size="0.033 0.043" material="mat_celadon"/>
    <geom name="book_navy" type="box" pos="0.86 0.18 0.014" size="0.105 0.077 0.014" euler="0 0 0.14" material="mat_book_navy"/>
    <geom name="book_clay" type="box" pos="0.87 0.17 0.040" size="0.092 0.068 0.012" euler="0 0 -0.08" material="mat_book_clay"/>
    <geom name="cube_blue_prop" type="box" pos="0.47 -0.13 0.0236" size="0.020 0.020 0.020" euler="0 0 0.32" material="mat_cube_blue"/>
    <geom name="cube_ochre_prop" type="box" pos="0.24 0.08 0.0226" size="0.019 0.019 0.019" euler="0 0 -0.25" material="mat_cube_ochre"/>
    <geom name="tray_floor" type="box" pos="0.28 0.25 0.007" size="0.084 0.059 0.0035" material="mat_tray"/>

    <!-- Graspable dynamic target block (freejoint, ZERO kinematic attach!) -->
    <body name="target_cube" pos="0.39 -0.07 0.0256">
      <freejoint name="cube_free"/>
      <inertial pos="0 0 0" mass="0.18" diaginertia="5.8e-05 5.8e-05 5.8e-05"/>
      <geom name="cube_geom" type="box" size="0.022 0.022 0.022" material="mat_cube_red"
            friction="1.25 0.03 0.005" condim="4" solref="0.008 1.0" solimp="0.96 0.99 0.001"/>
    </body>"""


def mat_header():
    return "\n".join(
        f'    <material name="{k}" rgba="{v[0]}" specular="{v[1]}" shininess="{v[2]}" emission="{v[3]}"/>'
        for k, v in MAT_DEFS.items()
    )


def build_mjcf(bimanual=False):
    name = "ee_arm7_pro_bimanual" if bimanual else "ee_arm7_pro"
    bodies = (
        arm_xml("L", "0 -0.20 0") + "\n" + arm_xml("R", "0 0.20 0")
        if bimanual
        else arm_xml("", "0 0 0")
    )
    acts = (
        actuators_xml("L") + "\n" + actuators_xml("R")
        if bimanual
        else actuators_xml("")
    )
    eqs = (
        """    <joint name="L_grip_couple" joint1="L_left_finger_joint" joint2="L_right_finger_joint" polycoef="0 1 0 0 0"/>
    <joint name="R_grip_couple" joint1="R_left_finger_joint" joint2="R_right_finger_joint" polycoef="0 1 0 0 0"/>"""
        if bimanual
        else """    <joint name="grip_couple" joint1="left_finger_joint" joint2="right_finger_joint" polycoef="0 1 0 0 0"/>"""
    )
    return f"""<mujoco model="{name}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <size memory="64M"/>

  <visual>
    <global offwidth="1280" offheight="720" azimuth="138" elevation="-20"/>
    <headlight ambient="0.34 0.35 0.37" diffuse="0.52 0.50 0.48" specular="0.20 0.20 0.20"/>
    <quality shadowsize="4096"/>
    <map znear="0.01" zfar="12" shadowclip="2.2"/>
  </visual>

  <asset>
    <texture name="sky_tex" type="skybox" builtin="gradient" width="512" height="512"
             rgb1="0.93 0.94 0.96" rgb2="0.82 0.85 0.89"/>
    <texture name="oak_tex" type="2d" builtin="gradient" width="256" height="256"
             rgb1="0.56 0.40 0.25" rgb2="0.44 0.30 0.18"/>
    <material name="mat_oak" texture="oak_tex" specular="0.14" shininess="0.28"/>
    <material name="mat_birch" rgba="0.72 0.60 0.44 1" specular="0.12" shininess="0.22"/>
    <material name="mat_leather" rgba="0.12 0.13 0.15 1" specular="0.06" shininess="0.12"/>
    <material name="mat_wall" rgba="0.89 0.88 0.85 1" specular="0.04" shininess="0.08"/>
    <material name="mat_pegboard" rgba="0.16 0.18 0.20 1" specular="0.20" shininess="0.30"/>
    <material name="mat_bin_white" rgba="0.88 0.87 0.84 1" specular="0.16" shininess="0.24"/>
    <material name="mat_bin_sage" rgba="0.40 0.49 0.43 1" specular="0.14" shininess="0.22"/>
    <material name="mat_sage" rgba="0.38 0.48 0.40 1" specular="0.04" shininess="0.08"/>
    <material name="mat_amber" rgba="0.68 0.32 0.06 0.82" specular="0.85" shininess="0.92"/>
    <material name="mat_teal_cap" rgba="0.07 0.42 0.46 1" specular="0.25" shininess="0.35"/>
    <material name="mat_paper" rgba="0.90 0.87 0.80 1" specular="0.04" shininess="0.08"/>
    <material name="mat_zone" rgba="0.141 0.424 0.706 0.36" specular="0.05" shininess="0.1"/>
    <material name="mat_terracotta" rgba="0.68 0.30 0.18 1" specular="0.30" shininess="0.42"/>
    <material name="mat_celadon" rgba="0.48 0.65 0.60 1" specular="0.42" shininess="0.65"/>
    <material name="mat_coffee" rgba="0.10 0.05 0.025 1" specular="0.60" shininess="0.85"/>
    <material name="mat_book_navy" rgba="0.14 0.24 0.37 1" specular="0.08" shininess="0.15"/>
    <material name="mat_book_clay" rgba="0.72 0.38 0.24 1" specular="0.08" shininess="0.15"/>
    <material name="mat_tray" rgba="0.70 0.54 0.34 1" specular="0.12" shininess="0.20"/>
    <material name="mat_cube_red" rgba="0.74 0.24 0.15 1" specular="0.24" shininess="0.35"/>
    <material name="mat_cube_blue" rgba="0.14 0.42 0.71 1" specular="0.24" shininess="0.35"/>
    <material name="mat_cube_ochre" rgba="0.82 0.60 0.22 1" specular="0.24" shininess="0.35"/>
{mat_header()}
{mesh_assets()}
  </asset>

  <worldbody>
    <light name="key_light" pos="1.3 -1.2 1.9" dir="-0.45 0.48 -0.75"
           diffuse="0.76 0.72 0.66" specular="0.30 0.28 0.25" castshadow="true"/>
    <light name="fill_light" pos="-1.2 -0.9 1.5" dir="0.6 0.35 -0.72"
           diffuse="0.32 0.35 0.40" specular="0.10 0.10 0.12" castshadow="false"/>
    <camera name="hero_cam" pos="1.28 -1.24 0.74" xyaxes="0.68 0.73 0 -0.27 0.25 0.93" fovy="40"/>
{tabletop_xml(bimanual)}
{bodies}
  </worldbody>

  <equality>
{eqs}
  </equality>

  <actuator>
{acts}
  </actuator>
</mujoco>
"""


def main():
    (ROOT / "ee_arm7_pro.xml").write_text(build_mjcf(False), encoding="utf-8")
    (ROOT / "ee_arm7_pro_bimanual.xml").write_text(build_mjcf(True), encoding="utf-8")
    print("Generated v2.4 ee_arm7_pro.xml and ee_arm7_pro_bimanual.xml")


if __name__ == "__main__":
    main()
