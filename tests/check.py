# SPDX-License-Identifier: GPL-3.0-or-later
"""Run only in a disposable Blender process. See TESTING.md."""
import sys, tempfile, traceback, zipfile
from pathlib import Path
import bpy, bmesh, addon_utils
from mathutils import Matrix
from bpy_extras.view3d_utils import location_3d_to_region_2d

archive=Path(sys.argv[sys.argv.index('--')+1]).resolve()
scratch=tempfile.TemporaryDirectory()
with zipfile.ZipFile(archive) as z:
    assert sorted(z.namelist())==['move2grab/LICENSE','move2grab/__init__.py']
    assert z.testzip() is None
    z.extractall(scratch.name)
sys.path.insert(0,scratch.name)
C=bpy.context
def check(ok,label):
    if not ok:
        raise AssertionError(label)
    print("PASS",label,flush=True)

def enable():
    m=addon_utils.enable("move2grab",default_set=True)
    check(m is not None and Path(m.__file__).resolve().parent.parent==Path(scratch.name).resolve(),"load ZIP source")
    check(tuple(m.bl_info["version"])==(3,6,0) and hasattr(C.scene,"grab_brush_props"),"register 3.6.0")
    return m

def disable(m):
    addon_utils.disable("move2grab",default_set=True)
    check(not hasattr(C.scene,"grab_brush_props") and not m.addon_keymaps and not m._grab_brush_running,"unregister and cleanup")

def basic():
    m=enable()
    bm=bmesh.new()
    vs=[bm.verts.new((i,0,0)) for i in range(6)]
    for i in range(4):
        bm.edges.new((vs[i],vs[i+1]))
    bm.verts.index_update()
    bm.verts.ensure_lookup_table()
    mask=[1.,0.,0.,0.,0.,0.]
    a=m._grow_blur_selection(bm,mask,2)
    check(a[0]==1 and a[1]>0 and a[-1]==0 and mask[1]==0,"grow bounded by connectivity")
    a=m._surface_blur_selection(bm,mask,2.5,Matrix.Identity(4))
    check(a[0]>=a[1]>a[2]>0 and a[3]==a[5]==0,"surface feather and isolated vertex")
    vs[1].hide_set(True)
    check(m._surface_blur_selection(bm,mask,3,Matrix.Identity(4))[2]==0,"hidden path blocked")
    bm.free()
    p=C.scene.grab_brush_props
    p.mode='GRAB_2D'
    p.radius=95
    p.mode='RELAX'
    p.radius=44
    p.mode='GRAB_2D'
    check(p.radius==95,"mode profile")
    disable(m)
    disable(enable())
    print("BASIC PASS",flush=True)

def interaction():
    m=enable()
    check(len(m.addon_keymaps)==4,"four shortcuts")
    w=C.window_manager.windows[0]
    area=next(a for a in w.screen.areas if a.type=='VIEW_3D')
    reg=next(r for r in area.regions if r.type=='WINDOW')
    def ctx():
        return C.temp_override(window=w,area=area,region=reg)
    with ctx():
        bpy.ops.object.select_all(action='SELECT')
        bpy.ops.object.delete()
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=20,y_subdivisions=20,size=4)
        obj=C.object
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_mode(type='VERT')
        bpy.ops.mesh.select_all(action='DESELECT')
        rv=area.spaces.active.region_3d
        rv.view_rotation=(1,0,0,0)
        rv.view_perspective='ORTHO'
        rv.view_distance=6
        rv.update()
    yield .5
    pt=location_3d_to_region_2d(reg,rv,(0,0,0))
    x,y=reg.x+round(pt.x),reg.y+round(pt.y)
    def event(key,value='PRESS',dx=0,**kw):
        w.event_simulate(type=key,value=value,x=x+dx,y=y,**kw)
    def key(k,**kw):
        event(k,**kw)
        event(k,'RELEASE',**kw)
    def coords():
        return [v.co.copy() for v in bmesh.from_edit_mesh(obj.data).verts]
    def changed(a,b):
        return [i for i,(u,v) in enumerate(zip(a,b)) if (u-v).length>1e-5]
    event('MOUSEMOVE','NOTHING')
    yield .3
    with ctx(): print('POLL',bpy.ops.object.grab_brush_unselected_g.poll(),x,y,flush=True)
    event('G')
    yield .3
    event('G','RELEASE')
    yield .4
    check(m._grab_brush_running,"tap G enters brush")
    for k,mode in zip(('ONE','THREE','FOUR','TWO'),('GRAB','PROJECT','RELAX','GRAB_2D')):
        key(k)
        yield .2
        check(C.scene.grab_brush_props.mode==mode,mode)
    def stroke():
        event('MOUSEMOVE','NOTHING')
        yield .15
        event('LEFTMOUSE')
        yield .15
        for dx in (10,22,36):
            event('MOUSEMOVE','NOTHING',dx)
            yield .12
        event('LEFTMOUSE','RELEASE',36)
        yield .3
    before=coords()
    yield from stroke()
    after=coords()
    check(0<len(changed(before,after))<len(before),"Grab 2D moved %d vertices"%len(changed(before,after)))
    key('Z',ctrl=True)
    yield .3
    check(not changed(before,coords()),"stroke undo")
    key('Z',ctrl=True,shift=True)
    yield .3
    check(not changed(after,coords()),"stroke redo")
    key('ESC')
    yield .3
    check(not m._grab_brush_running,"escape exits")
    bm=bmesh.from_edit_mesh(obj.data)
    v=min(bm.verts,key=lambda v:v.co.length)
    v.select_set(True)
    target=v.index
    bmesh.update_edit_mesh(obj.data)
    with ctx():
        check(not bpy.ops.object.grab_brush_unselected_g.poll(),"selected geometry leaves G available")
    key('G',ctrl=True,shift=True)
    yield .3
    check(m._grab_brush_running and C.scene.grab_brush_props.selected_only,"selected shortcut")
    before=coords()
    yield from stroke()
    check(changed(before,coords())==[target],"only selected vertex moved")
    key('ESC')
    yield .3
    with ctx():
        bpy.ops.object.mode_set(mode='OBJECT')
        disable(m)
    yield 1.0
    print('VIEWPORT PASS',flush=True)

C.preferences.view.show_splash=False
print(bpy.app.version_string,flush=True)
if bpy.app.background:
    basic()
else:
    steps=interaction()
    def tick():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception:
            traceback.print_exc()
            print("VIEWPORT FAILED",flush=True)
        bpy.ops.wm.quit_blender()
    bpy.app.timers.register(tick,first_interval=1.0)


