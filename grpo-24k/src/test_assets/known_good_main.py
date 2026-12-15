import bpy
import math
import os

def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)

def create_cylinder(name, radius, depth, location=(0, 0, 0), rotation=(0, 0, 0), vertices=32, parent=None):
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=vertices,
        radius=radius,
        depth=depth,
        location=location,
        rotation=rotation
    )
    obj = bpy.context.active_object
    obj.name = name
    if parent:
        obj.parent = parent
    return obj

def create_cube(name, size, scale=(1, 1, 1), location=(0, 0, 0), rotation=(0, 0, 0), parent=None):
    bpy.ops.mesh.primitive_cube_add(
        size=size,
        location=location,
        rotation=rotation
    )
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    bpy.ops.object.transform_apply(scale=True)
    if parent:
        obj.parent = parent
    return obj

def create_sphere(name, radius, location=(0, 0, 0), segments=32, ring_count=16, scale=(1, 1, 1), parent=None):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=segments,
        ring_count=ring_count,
        radius=radius,
        location=location
    )
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    bpy.ops.object.transform_apply(scale=True)
    if parent:
        obj.parent = parent
    return obj

def build_machine():
    machine_root = bpy.data.objects.new("Machine_Root", None)
    bpy.context.scene.collection.objects.link(machine_root)
    machine_root.location = (0, 0.6, 0)

    # Base Cabinet
    base = create_cube("Machine_Base", 1.0, scale=(1.6, 0.9, 0.85), location=(0, 0.6, 0.425), parent=machine_root)
    base_trim = create_cube("Machine_BaseTrim", 1.0, scale=(1.66, 0.96, 0.08), location=(0, 0.6, 0.04), parent=machine_root)
    
    # Control Console Shelf (slanted desk at front)
    console_desk = create_cube("Machine_ConsoleDesk", 1.0, scale=(1.5, 0.4, 0.12), location=(0, 0.15, 0.9), rotation=(math.radians(20), 0, 0), parent=machine_root)
    
    # Buttons and switches on desk
    # Big Start Button
    btn_housing = create_cylinder("Button_Housing", 0.06, 0.04, location=(0.15, 0.15, 0.93), rotation=(math.radians(20), 0, 0), parent=machine_root)
    btn_cap = create_cylinder("Start_Button", 0.045, 0.03, location=(0.15, 0.15, 0.95), rotation=(math.radians(20), 0, 0), parent=machine_root)
    
    # Sliders and small dials
    for i, x_off in enumerate([-0.5, -0.35, -0.2]):
        create_cylinder(f"Dial_{i}", 0.035, 0.02, location=(x_off, 0.16, 0.93), rotation=(math.radians(20), 0, 0), parent=machine_root)
    
    # A control lever
    lever_base = create_sphere("Lever_Base", 0.035, location=(0.4, 0.15, 0.92), parent=machine_root)
    lever_stick = create_cylinder("Lever_Stick", 0.012, 0.14, location=(0.4, 0.15, 0.99), rotation=(math.radians(10), 0, 0), parent=lever_base)
    lever_knob = create_sphere("Lever_Knob", 0.025, location=(0.4, 0.15, 1.06), parent=lever_base)

    # Upper housing tower
    tower = create_cube("Machine_Tower", 1.0, scale=(1.5, 0.6, 1.0), location=(0, 0.7, 1.35), parent=machine_root)
    tower_top = create_cube("Machine_TowerTop", 1.0, scale=(1.56, 0.66, 0.08), location=(0, 0.7, 1.89), parent=machine_root)
    
    # Machine chamber / cutout window
    chamber_frame = create_cube("Chamber_Frame", 1.0, scale=(0.8, 0.15, 0.65), location=(-0.3, 0.38, 1.38), parent=machine_root)
    
    # Piston mechanism inside or on the front
    piston_housing = create_cylinder("Piston_Housing", 0.09, 0.35, location=(-0.3, 0.38, 1.6), parent=machine_root)
    piston_rod = create_cylinder("Piston_Shaft", 0.04, 0.45, location=(-0.3, 0.38, 1.35), parent=machine_root)
    press_head = create_cube("Press_Head", 1.0, scale=(0.28, 0.22, 0.08), location=(-0.3, 0.38, 1.14), parent=piston_rod)
    anvil = create_cube("Press_Anvil", 1.0, scale=(0.32, 0.24, 0.1), location=(-0.3, 0.38, 1.0), parent=machine_root)

    # Rotating Gears on upper right
    gear1 = create_cylinder("Gear_1", 0.22, 0.06, location=(0.35, 0.38, 1.55), rotation=(math.radians(90), 0, 0), vertices=16, parent=machine_root)
    # Gear teeth simulation with small radial tabs
    for k in range(8):
        ang = k * (math.pi / 4)
        gx = 0.35 + 0.21 * math.cos(ang)
        gz = 1.55 + 0.21 * math.sin(ang)
        create_cube(f"Gear1_Tooth_{k}", 1.0, scale=(0.04, 0.05, 0.06), location=(gx, 0.38, gz), rotation=(0, -ang, 0), parent=gear1)

    gear2 = create_cylinder("Gear_2", 0.14, 0.06, location=(0.35, 0.38, 1.22), rotation=(math.radians(90), 0, 0), vertices=12, parent=machine_root)
    for k in range(6):
        ang = k * (math.pi / 3) + 0.25
        gx = 0.35 + 0.13 * math.cos(ang)
        gz = 1.22 + 0.13 * math.sin(ang)
        create_cube(f"Gear2_Tooth_{k}", 1.0, scale=(0.035, 0.05, 0.05), location=(gx, 0.38, gz), rotation=(0, -ang, 0), parent=gear2)

    # Gauges with animated needles
    gauge_body = create_cylinder("Gauge_Body", 0.12, 0.05, location=(0.4, 0.38, 1.78), rotation=(math.radians(90), 0, 0), parent=machine_root)
    needle = create_cube("Gauge_Needle", 1.0, scale=(0.008, 0.01, 0.09), location=(0.4, 0.35, 1.78), parent=machine_root)

    # Vent grille on left side
    for i in range(5):
        create_cube(f"Vent_{i}", 1.0, scale=(0.02, 0.35, 0.02), location=(-0.78, 0.7, 1.2 + i * 0.08), parent=machine_root)

    # Side industrial pipes
    pipe1 = create_cylinder("Pipe_1", 0.035, 1.2, location=(-0.85, 0.8, 0.7), parent=machine_root)
    pipe2 = create_cylinder("Pipe_2", 0.025, 0.9, location=(-0.85, 0.95, 0.55), parent=machine_root)

    return {
        "root": machine_root,
        "button": btn_cap,
        "lever": lever_base,
        "piston": piston_rod,
        "gear1": gear1,
        "gear2": gear2,
        "needle": needle
    }

def build_man():
    man_root = bpy.data.objects.new("Man_Root", None)
    bpy.context.scene.collection.objects.link(man_root)
    man_root.location = (0.1, -0.45, 0.0)
    man_root.rotation_euler = (0, 0, 0)

    # Feet / Shoes
    left_foot = create_cube("Man_LeftFoot", 1.0, scale=(0.11, 0.24, 0.08), location=(-0.14, -0.42, 0.04), parent=man_root)
    right_foot = create_cube("Man_RightFoot", 1.0, scale=(0.11, 0.24, 0.08), location=(0.14, -0.42, 0.04), parent=man_root)

    # Lower legs (shins)
    left_shin = create_cylinder("Man_LeftShin", 0.055, 0.42, location=(-0.14, -0.45, 0.28), parent=man_root)
    right_shin = create_cylinder("Man_RightShin", 0.055, 0.42, location=(0.14, -0.45, 0.28), parent=man_root)

    # Knees
    left_knee = create_sphere("Man_LeftKnee", 0.06, location=(-0.14, -0.44, 0.49), parent=man_root)
    right_knee = create_sphere("Man_RightKnee", 0.06, location=(0.14, -0.44, 0.49), parent=man_root)

    # Thighs
    left_thigh = create_cylinder("Man_LeftThigh", 0.07, 0.42, location=(-0.13, -0.45, 0.7), parent=man_root)
    right_thigh = create_cylinder("Man_RightThigh", 0.07, 0.42, location=(0.13, -0.45, 0.7), parent=man_root)

    # Hips / Pelvis
    pelvis = create_cube("Man_Pelvis", 1.0, scale=(0.34, 0.22, 0.16), location=(0.0, -0.45, 0.94), parent=man_root)

    # Torso (Chest / Spine) - parent for upper body
    torso = create_cube("Man_Torso", 1.0, scale=(0.38, 0.24, 0.38), location=(0.0, -0.45, 1.18), parent=pelvis)
    
    # Shirt Collar / Shoulders yoke
    shoulders = create_cube("Man_Shoulders", 1.0, scale=(0.44, 0.22, 0.1), location=(0.0, -0.45, 1.38), parent=torso)

    # Neck
    neck = create_cylinder("Man_Neck", 0.05, 0.12, location=(0.0, -0.45, 1.45), parent=torso)

    # Head
    head_pivot = bpy.data.objects.new("Man_HeadPivot", None)
    bpy.context.scene.collection.objects.link(head_pivot)
    head_pivot.location = (0.0, -0.45, 1.5)
    head_pivot.parent = torso

    head = create_sphere("Man_Head", 0.12, location=(0.0, -0.45, 1.6), scale=(0.95, 1.05, 1.15), parent=head_pivot)
    # Nose
    nose = create_cube("Man_Nose", 1.0, scale=(0.025, 0.04, 0.05), location=(0.0, -0.32, 1.6), parent=head)
    # Hair / Cap
    hair = create_sphere("Man_Hair", 0.125, location=(0.0, -0.46, 1.63), scale=(0.98, 1.05, 0.9), parent=head)
    # Cap visor
    visor = create_cube("Man_CapVisor", 1.0, scale=(0.14, 0.08, 0.02), location=(0.0, -0.33, 1.66), rotation=(math.radians(-15), 0, 0), parent=head)
    # Ears
    left_ear = create_cube("Man_LeftEar", 1.0, scale=(0.02, 0.04, 0.06), location=(-0.12, -0.45, 1.6), parent=head)
    right_ear = create_cube("Man_RightEar", 1.0, scale=(0.02, 0.04, 0.06), location=(0.12, -0.45, 1.6), parent=head)

    # Left Arm (hanging naturally at side)
    left_shoulder = create_sphere("Man_LeftShoulder", 0.065, location=(-0.25, -0.45, 1.37), parent=torso)
    left_upper_arm = create_cylinder("Man_LeftUpperArm", 0.05, 0.28, location=(-0.26, -0.45, 1.22), rotation=(math.radians(5), 0, math.radians(-5)), parent=left_shoulder)
    left_elbow = create_sphere("Man_LeftElbow", 0.055, location=(-0.27, -0.44, 1.06), parent=left_upper_arm)
    left_forearm = create_cylinder("Man_LeftForeArm", 0.045, 0.26, location=(-0.27, -0.42, 0.92), rotation=(math.radians(10), 0, 0), parent=left_elbow)
    left_hand = create_sphere("Man_LeftHand", 0.05, location=(-0.27, -0.40, 0.77), scale=(0.8, 1.1, 1.2), parent=left_forearm)

    # Right Arm (animated to reach and press button)
    right_shoulder_pivot = bpy.data.objects.new("Man_RightShoulderPivot", None)
    bpy.context.scene.collection.objects.link(right_shoulder_pivot)
    right_shoulder_pivot.location = (0.24, -0.45, 1.37)
    right_shoulder_pivot.parent = torso

    right_shoulder_mesh = create_sphere("Man_RightShoulder", 0.065, location=(0.24, -0.45, 1.37), parent=right_shoulder_pivot)
    
    right_upper_arm = create_cylinder("Man_RightUpperArm", 0.05, 0.28, location=(0.24, -0.45, 1.22), parent=right_shoulder_pivot)
    
    right_elbow_pivot = bpy.data.objects.new("Man_RightElbowPivot", None)
    bpy.context.scene.collection.objects.link(right_elbow_pivot)
    right_elbow_pivot.location = (0.24, -0.45, 1.07)
    right_elbow_pivot.parent = right_shoulder_pivot

    right_elbow_mesh = create_sphere("Man_RightElbow", 0.055, location=(0.24, -0.45, 1.07), parent=right_elbow_pivot)
    right_forearm = create_cylinder("Man_RightForeArm", 0.045, 0.26, location=(0.24, -0.45, 0.93), parent=right_elbow_pivot)
    
    right_hand = create_cube("Man_RightHand", 1.0, scale=(0.06, 0.09, 0.05), location=(0.24, -0.45, 0.78), parent=right_elbow_pivot)
    # Fingers / Index pointing
    index_finger = create_cylinder("Man_IndexFinger", 0.012, 0.06, location=(0.22, -0.40, 0.78), rotation=(math.radians(90), 0, 0), parent=right_hand)

    return {
        "root": man_root,
        "pelvis": pelvis,
        "torso": torso,
        "head_pivot": head_pivot,
        "right_shoulder": right_shoulder_pivot,
        "right_elbow": right_elbow_pivot,
        "right_hand": right_hand
    }

def build_environment():
    # Floor platform with tiles/slabs
    floor = create_cube("Floor", 1.0, scale=(6.0, 6.0, 0.1), location=(0, 0, -0.05))
    
    # Subtle floor plates / grid lines
    plate1 = create_cube("Floor_Plate_1", 1.0, scale=(2.2, 2.2, 0.01), location=(0, 0.2, 0.005))
    
    # Back wall
    back_wall = create_cube("Back_Wall", 1.0, scale=(6.0, 0.2, 3.5), location=(0, 2.5, 1.75))
    # Wall support pillar
    pillar = create_cube("Wall_Pillar", 1.0, scale=(0.35, 0.3, 3.5), location=(-1.8, 2.3, 1.75))
    pillar2 = create_cube("Wall_Pillar_2", 1.0, scale=(0.35, 0.3, 3.5), location=(1.8, 2.3, 1.75))

def setup_animation(man_parts, machine_parts):
    # Total frames: 144 (6.0 seconds @ 24 fps)
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = 144

    # 1. Idle breathing for Man (Torso slight vertical oscillation & tilt)
    torso = man_parts["torso"]
    head = man_parts["head_pivot"]
    pelvis = man_parts["pelvis"]

    for f in range(1, 145, 12):
        cycle = (f / 36.0) * 2 * math.pi
        torso.location.z = 1.18 + 0.006 * math.sin(cycle)
        torso.rotation_euler.x = math.radians(1.0 * math.sin(cycle))
        head.rotation_euler.x = math.radians(-0.8 * math.sin(cycle) + 3.0)
        
        torso.keyframe_insert(data_path="location", frame=f)
        torso.keyframe_insert(data_path="rotation_euler", frame=f)
        head.keyframe_insert(data_path="rotation_euler", frame=f)

    # 2. Right Arm Motion:
    # Frame 1 - 25: Resting at side
    # Frame 25 - 55: Raises arm towards machine start button
    # Frame 55 - 65: Reaches and depresses the button
    # Frame 65 - 75: Button clicks down
    # Frame 75 - 95: Retracts hand back to relaxed bent/observing pose
    # Frame 95 - 144: Holds pose while observing active machine
    
    shoulder = man_parts["right_shoulder"]
    elbow = man_parts["right_elbow"]

    # Initial resting arm pose
    # Shoulder: slight forward/down
    shoulder.rotation_euler = (0, 0, 0)
    shoulder.keyframe_insert(data_path="rotation_euler", frame=1)
    shoulder.keyframe_insert(data_path="rotation_euler", frame=24)

    elbow.rotation_euler = (0, 0, 0)
    elbow.keyframe_insert(data_path="rotation_euler", frame=1)
    elbow.keyframe_insert(data_path="rotation_euler", frame=24)

    # Reach towards button (button is around x=0.15, y=0.15, z=0.95 relative to machine root at y=0.6 -> world y=0.75)
    # Man shoulder is at world (0.34, -0.45, 1.37)
    # Pitch shoulder forward ~ 60 degrees, swing inward slightly
    shoulder.rotation_euler = (math.radians(-58), math.radians(-10), math.radians(-12))
    shoulder.keyframe_insert(data_path="rotation_euler", frame=50)

    # Bend elbow so hand aligns above button
    elbow.rotation_euler = (math.radians(35), math.radians(-15), 0)
    elbow.keyframe_insert(data_path="rotation_euler", frame=50)

    # Press down onto button at frame 62-66
    shoulder.rotation_euler = (math.radians(-62), math.radians(-8), math.radians(-10))
    shoulder.keyframe_insert(data_path="rotation_euler", frame=62)
    shoulder.keyframe_insert(data_path="rotation_euler", frame=66)

    elbow.rotation_euler = (math.radians(40), math.radians(-12), 0)
    elbow.keyframe_insert(data_path="rotation_euler", frame=62)
    elbow.keyframe_insert(data_path="rotation_euler", frame=66)

    # Retract hand to attentive resting pose (hand near waist/hip, frame 90-144)
    shoulder.rotation_euler = (math.radians(-25), math.radians(-5), math.radians(-8))
    shoulder.keyframe_insert(data_path="rotation_euler", frame=90)
    shoulder.keyframe_insert(data_path="rotation_euler", frame=144)

    elbow.rotation_euler = (math.radians(45), math.radians(0), 0)
    elbow.keyframe_insert(data_path="rotation_euler", frame=90)
    elbow.keyframe_insert(data_path="rotation_euler", frame=144)

    # Head tracking: looks at button when reaching, then looks up at gears/press after activation
    head.rotation_euler = (math.radians(8), math.radians(4), math.radians(-6))
    head.keyframe_insert(data_path="rotation_euler", frame=55)
    
    head.rotation_euler = (math.radians(-8), math.radians(-5), math.radians(10))
    head.keyframe_insert(data_path="rotation_euler", frame=85)
    head.keyframe_insert(data_path="rotation_euler", frame=144)

    # 3. Machine animation:
    # Button press reaction
    btn = machine_parts["button"]
    btn.location = (0.15, 0.15, 0.95)
    btn.keyframe_insert(data_path="location", frame=1)
    btn.keyframe_insert(data_path="location", frame=61)
    btn.location = (0.15, 0.14, 0.93)
    btn.keyframe_insert(data_path="location", frame=64)
    btn.location = (0.15, 0.15, 0.945)
    btn.keyframe_insert(data_path="location", frame=70)
    btn.keyframe_insert(data_path="location", frame=144)

    # Gears rotate: idle/still before frame 64, then accelerate and spin continuously
    gear1 = machine_parts["gear1"]
    gear2 = machine_parts["gear2"]
    
    gear1.rotation_euler = (math.radians(90), 0, 0)
    gear2.rotation_euler = (math.radians(90), 0, 0)
    gear1.keyframe_insert(data_path="rotation_euler", frame=1)
    gear1.keyframe_insert(data_path="rotation_euler", frame=64)
    gear2.keyframe_insert(data_path="rotation_euler", frame=1)
    gear2.keyframe_insert(data_path="rotation_euler", frame=64)

    # By frame 144, gear1 rotates 4 full turns (8*pi), gear2 rotates faster inversely (ratio 22/14 approx -12.5*pi)
    gear1.rotation_euler = (math.radians(90), 0, 8 * math.pi)
    gear1.keyframe_insert(data_path="rotation_euler", frame=144)

    gear2.rotation_euler = (math.radians(90), 0, -12.5 * math.pi)
    gear2.keyframe_insert(data_path="rotation_euler", frame=144)

    # Piston: static at top before frame 68, then cycles down and up 3 times
    piston = machine_parts["piston"]
    base_piston_z = 1.35
    piston.location.z = base_piston_z
    piston.keyframe_insert(data_path="location", frame=1)
    piston.keyframe_insert(data_path="location", frame=68)

    cycle_length = 24
    for f in range(69, 145):
        prog = (f - 68) / cycle_length
        # Smooth cyclical plunge
        offset = -0.16 * 0.5 * (1 - math.cos(prog * 2 * math.pi))
        piston.location.z = base_piston_z + offset
        piston.keyframe_insert(data_path="location", frame=f)

    # Gauge needle: activates at frame 65, deflects up and vibrates slightly
    needle = machine_parts["needle"]
    needle.rotation_euler = (0, 0, 0)
    needle.keyframe_insert(data_path="rotation_euler", frame=1)
    needle.keyframe_insert(data_path="rotation_euler", frame=64)

    for f in range(65, 145, 4):
        # ramp up deflection, add jitter
        progress = min(1.0, (f - 64) / 20.0)
        jitter = 0.08 * math.sin(f * 1.5)
        needle.rotation_euler = (0, -(progress * 1.2 + jitter), 0)
        needle.keyframe_insert(data_path="rotation_euler", frame=f)

    # Linear / smooth interpolation for spinning gears
    for g in [gear1, gear2]:
        if g.animation_data and g.animation_data.action:
            for fcurve in g.animation_data.action.fcurves:
                for kf in fcurve.keyframe_points:
                    kf.interpolation = 'BEZIER'

def setup_camera():
    cam_data = bpy.data.cameras.new("MainCamera")
    cam_data.lens = 42
    cam_obj = bpy.data.objects.new("MainCamera", cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    # Position camera to give a clear, dynamic 3/4 view of both man and machine
    cam_obj.location = (2.2, -2.1, 1.6)
    
    # Camera constraint to track target or set rotation directly
    # Point towards center of action (around x=0.05, y=0.1, z=1.15)
    cam_target = bpy.data.objects.new("CamTarget", None)
    bpy.context.scene.collection.objects.link(cam_target)
    cam_target.location = (0.05, 0.1, 1.15)

    constraint = cam_obj.constraints.new(type='TRACK_TO')
    constraint.target = cam_target
    constraint.track_axis = 'TRACK_NEGATIVE_Z'
    constraint.up_axis = 'UP_Y'

    # Gentle camera push-in / orbit over the clip
    cam_obj.location = (2.3, -2.2, 1.65)
    cam_obj.keyframe_insert(data_path="location", frame=1)
    cam_obj.location = (2.05, -1.95, 1.55)
    cam_obj.keyframe_insert(data_path="location", frame=144)

def configure_render():
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.display.shading.light = 'STUDIO'
    scene.display.shading.color_type = 'SINGLE'
    scene.display.shading.single_color = (0.8, 0.8, 0.8)
    scene.display.shading.show_shadows = True
    scene.display.shading.show_cavity = True
    scene.display.shading.cavity_type = 'WORLD'

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.render.fps = 24

    scene.render.image_settings.file_format = 'FFMPEG'
    scene.render.ffmpeg.format = 'MPEG4'
    scene.render.ffmpeg.codec = 'H264'
    scene.render.filepath = os.path.join(os.getcwd(), 'output.mp4')

def main():
    clear_scene()
    machine_parts = build_machine()
    man_parts = build_man()
    build_environment()
    setup_animation(man_parts, machine_parts)
    setup_camera()
    configure_render()
    bpy.ops.render.render(animation=True)

if __name__ == "__main__":
    main()