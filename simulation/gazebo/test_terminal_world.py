import math
from pathlib import Path
import tempfile
import unittest
from urllib.parse import unquote, urlparse
import xml.etree.ElementTree as ET

from terminal_world import MEETINGS, populate
from test_maze_world import pose, samples


class TransferHallTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assets = tempfile.TemporaryDirectory()
        cls.addClassCleanup(assets.cleanup)
        cls.assets = assets.name
        cls.world = ET.Element('world')
        cls.sites = populate(cls.world, cls.assets)

    def test_reproducible_with_offline_materials(self):
        world = ET.Element('world')
        self.assertEqual(self.sites, populate(world, self.assets))
        self.assertEqual(ET.tostring(world), ET.tostring(self.world))
        for field in ('uri','albedo_map','normal_map','roughness_map'):
            paths = {e.text for e in world.iter(field)}
            self.assertTrue(paths)
            for uri in paths:
                path = urlparse(uri)
                self.assertEqual(path.scheme, 'file')
                self.assertTrue(Path(unquote(path.path)).is_file())
        models = world.findall('model')
        self.assertEqual(len(models), len({m.get('name') for m in models}))
        for m in models:
            self.assertEqual(m.findtext('static'), 'true')
            for tag in ('visual','collision'):
                elements = m.findall('link/'+tag)
                self.assertEqual(len(elements), len({e.get('name') for e in elements}))

    def test_same_geometry_control_and_separate_meetings(self):
        self.assertEqual([s['id'] for s in self.sites], list(range(24)))
        self.assertEqual(tuple(s['kind'] for s in self.sites[::4]), MEETINGS)
        self.assertEqual(len(set(MEETINGS)),6)
        def ticket(i):
            return self.world.find(f"model[@name='ticket_{i}']/link")
        self.assertEqual(ET.tostring(ticket(1)), ET.tostring(ticket(13)))
        self.assertNotEqual(ET.tostring(ticket(1)), ET.tostring(ticket(5)))
        for a,b in zip(self.sites[1]['poses'],self.sites[13]['poses']):
            self.assertAlmostEqual(b[0]-a[0],66.)
            self.assertEqual(a[1:],b[1:])
        xy = [s['poses'][0][:2] for s in self.sites]
        self.assertGreater(min(math.dist(a,b) for i,a in enumerate(xy) for b in xy[:i]),12.)

    def test_yawed_sweeps_clear_with_xy_jitter(self):
        # Test in each collision's local coordinates, including rotated islands.
        obstacles = []
        for model in self.world.findall('model'):
            ox,oy,_,_,_,yaw = pose(model)
            c,s = math.cos(yaw),math.sin(yaw)
            for col in model.findall('link/collision'):
                x,y,z,roll,pitch,angle = pose(col)
                self.assertEqual(pitch,0.)
                shape = col.find('geometry')[0]
                if shape.tag == 'box':
                    dx,dy,dz = map(float,shape.findtext('size').split())
                    dy,dz = (dy*abs(math.cos(roll))+dz*abs(math.sin(roll)),
                             dz*abs(math.cos(roll))+dy*abs(math.sin(roll)))
                    radius = 0.
                else:
                    self.assertEqual(roll,0.)
                    dx = dy = 0.
                    radius = float(shape.findtext('radius'))
                    dz = float(shape.findtext('length'))
                if z-dz/2 < .42 and z+dz/2 > 0:
                    obstacles.append((ox+c*x-s*y,oy+s*x+c*y,math.cos(yaw+angle),
                                      math.sin(yaw+angle),dx/2,dy/2,radius))
        def distance(x,y):
            for u,v,c,s,hx,hy,r in obstacles:
                du = max(0.,abs((x-u)*c+(y-v)*s)-hx)
                dv = max(0.,abs((y-v)*c-(x-u)*s)-hy)
                yield math.hypot(du,dv)-r
        for site in self.sites:
            path = site['poses']
            self.assertEqual(len(path),4)
            for a,b in zip(path,path[1:]):
                for x,y in samples(a[:2],b[:2],step=.12):
                    self.assertLess(abs(x),62.)
                    self.assertLess(abs(y),27.)
                    nearest = min(distance(x,y))
                    self.assertGreater(nearest,.4+math.sqrt(2)*.12)


if __name__ == '__main__':
    unittest.main()
