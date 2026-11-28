"""Optional, deterministic prop dressing for Switchback Works.

Use the same ordinary color/mesh materials as the rest of the world. None of
the names, object poses or region masks are published to the matching system.
The important details sit low: the rover's optical center is just 10 cm high.
"""
import math

CREAM, INK = (.89,.85,.70,1), (.10,.13,.16,1)
TEAL, BRASS, RED = (.06,.39,.38,1), (.73,.48,.18,1), (.63,.20,.10,1)
BLUE, SAGE = (.12,.29,.49,1), (.36,.46,.28,1)
OCHRE = (.72,.35,.08,1)
PAPER = (.77,.70,.51,1)
ALUMINUM = (.52,.57,.60,1)


def _reading(r, m):
    # A low oak returns table, with books laid flat at different angles,
    # in front of the vertical shelving. Colored dust jackets and offset pages
    # read differently from the otherwise repetitive book-spine silhouettes.
    x, y = -.46, -.52
    r.box(m,"returns_table_top",(x,y,.26),(.73,.43,.048),mat="wood",radius=.012)
    for i,dx in enumerate((-.28,.28)):
        r.box(m,f"returns_table_side_{i}",(x+dx,y,.12),(.044,.36,.24),mat="wood")
    for name,dx,dy,z,w,depth,thickness,yaw,color in [
        ("atlas",-.06,-.01,.315,.32,.24,.057,-.13,BLUE),
        ("journal",-.014,.01,.368,.27,.18,.040,.18,RED),
        ("pamphlet",.17,-.055,.30,.19,.15,.025,-.28,TEAL),
    ]:
        for part,dz,sz,shrink,pigment in [
            ("paper",0,thickness-.012,.014,PAPER),("back",-.5*thickness+.003,.006,0,color),
            ("cover",.5*thickness-.003,.006,0,color)
        ]:
            r.box(m,name+"_"+part,(x+dx,y+dy,z+dz),(w-shrink,depth-shrink,sz),pigment,
                  rpy=(0,0,yaw),radius=.002,collide=False)
    # Bent brass arm, conical enamel shade and contrasting underside.
    r.cylinder(m,"lamp_foot",(.19,-.36,.034),.097,.068,INK)
    r.beam(m,"lamp_lower_arm",(.19,-.36,.065),(.25,-.35,.43),.020,BRASS,collide=False)
    r.beam(m,"lamp_elbow",(.25,-.35,.43),(.39,-.34,.51),.019,BRASS,collide=False)
    r.vessel(m,"lamp_shade",(.40,-.34,.37),[(.132,0),(.134,.019),(.067,.14),(.042,.15)],TEAL)
    r.cylinder(m,"lamp_lining",(.40,-.34,.372),.124,.011,CREAM,collide=False)


def _workshop(r, m):
    # Toolbox with an off-center latch/carry grip, a flanged electric motor
    # and the knurled handwheel on its return line. Keep varied outlines,
    # depth, and contrast; a flat printed warning label isn't the landmark.
    x, y = -.57, -.53
    r.box(m,"tool_chest",(x,y,.142),(.49,.27,.284),OCHRE,radius=.022)
    r.box(m,"chest_lid",(x,y,.292),(.50,.278,.036),INK,radius=.012)
    for i,dx in enumerate((-.16,.11)):
        r.box(m,f"chest_latch_{i}",(x+dx,y-.145,.25),(.044,.022,.085),ALUMINUM,collide=False)
    for i,dx in enumerate((-.105,.105)):
        r.box(m,f"chest_grip_post_{i}",(x+dx,y,.345),(.023,.028,.07),ALUMINUM,collide=False)
    r.box(m,"chest_carry_grip",(x,y,.382),(.235,.043,.037),RED,collide=False)
    r.box(m,"motor_feet",(.58,-.52,.065),(.49,.30,.13),INK)
    r.cylinder(m,"motor_housing",(.58,-.51,.224),.15,.28,BLUE,
               rpy=(math.pi/2,0,0),collide=False)
    r.cylinder(m,"motor_flange",(.58,-.66,.224),.162,.034,ALUMINUM,
               rpy=(math.pi/2,0,0),collide=False)
    r.cylinder(m,"drive_hub",(.58,-.693,.224),.083,.052,INK,rpy=(math.pi/2,0,0),collide=False)
    for i,(dx,dz) in enumerate(((-.096,.061),(.103,.057),(.04,-.104),(-.08,-.075))):
        r.box(m,f"flange_bolt_{i}",(.58+dx,-.682,.224+dz),(.025,.019,.025),BRASS,collide=False)
    # Open wheel: the wall color and gear behind it are visible through its rim.
    center=(.07,-.42,.50)
    r.cylinder(m,"valve_stem",(.07,-.34,.50),.024,.18,BRASS,rpy=(math.pi/2,0,0),collide=False)
    rim=[(center[0]+.131*math.cos(i*math.tau/9),center[1],
          center[2]+.131*math.sin(i*math.tau/9)) for i in range(9)]
    for i,pt in enumerate(rim):
        r.beam(m,f"wheel_rim_{i}",pt,rim[(i+1)%9],.014,RED,collide=False)
        if i%3==0:
            r.beam(m,f"wheel_spoke_{i}",center,pt,.010,RED,collide=False)


def _garden(r, m):
    # Potting crate and terracotta stacks on one side; a watering can with
    # a visible spout, rose and loop handle on the other. Their projections
    # straddle the center of the much more planar tile wall.
    x,y=-.52,-.47
    r.box(m,"potting_crate_bottom",(x,y,.049),(.61,.37,.098),mat="wood")
    for i,dx in enumerate((-.273,.273)):
        r.box(m,f"crate_end_{i}",(x+dx,y,.186),(.064,.37,.27),mat="wood")
    for i,z in enumerate((.128,.233)):
        r.box(m,f"crate_slat_{i}",(x,y-.17,z),(.50,.033,.066),mat="wood")
    for i,(xx,yy,radius,height,color) in enumerate((
        (-.70,-.46,.091,.24,RED),(-.51,-.42,.083,.29,OCHRE),(-.34,-.48,.075,.19,CREAM))):
        profile=[(radius*.72,0),(radius,.88*height),(radius*1.07,.88*height),
                 (radius*1.07,height),(radius*.88,height),(radius*.83,.92*height)]
        r.vessel(m,f"terracotta_{i}",(xx,yy,.098),profile,color)
    can=(.41,-.47)
    r.vessel(m,"watering_can",(can[0],can[1],.01),
             [(.12,0),(.16,.029),(.167,.19),(.131,.265),(.102,.26)],SAGE)
    r.beam(m,"can_spout",(.29,-.49,.105),(.15,-.54,.32),.027,SAGE,collide=False)
    r.cylinder(m,"watering_rose",(.14,-.545,.326),.059,.031,BRASS,rpy=(0,-.54,0),collide=False)
    for i,(a,b) in enumerate(zip(
            ((.50,-.47,.21),(.59,-.47,.39),(.69,-.47,.35),(.70,-.47,.21)),
            ((.59,-.47,.39),(.69,-.47,.35),(.70,-.47,.21),(.55,-.47,.112)))):
        r.beam(m,f"can_handle_{i}",a,b,.018,TEAL,collide=False)


def dress_galleries(room, reading, pump, atrium):
    _reading(room, reading)
    _workshop(room, pump)
    _garden(room, atrium)
