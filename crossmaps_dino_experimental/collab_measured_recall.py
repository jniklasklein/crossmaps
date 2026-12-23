"""Re-observe an already certified local surface without requiring its neighbor.

The immutable two-view pair evidence authorizes recognition, never prediction.
Only today's independently segmented, measured silhouette can be emitted.
No new entity is born here, no alias is equated, and missing evidence never
refreshes the lifetime of the two-view certificate.
"""
import numpy as np


class MeasuredRecall:
    MAX_CERTIFICATES = 32
    HORIZON_NS = 45_000_000_000

    def __init__(self):
        self.certificates = {}

    def clear(self):
        self.certificates.clear()

    @staticmethod
    def _project(region, pose, K, step, depth):
        """Historical points are only queries into *current* depth/silhouette."""
        p = (region.points - pose[:3, 3]) @ pose[:3, :3]
        p = p[p[:, 2] > .18]
        if not len(p):
            return None
        x = np.rint((K[0,0]*p[:,0]/p[:,2] + K[0,2])/step).astype(int)
        y = np.rint((K[1,1]*p[:,1]/p[:,2] + K[1,2])/step).astype(int)
        h,w = depth.shape
        valid = (x>=0)&(y>=0)&(x<w)&(y<h)
        x,y,z = x[valid],y[valid],p[valid,2]
        if len(x)<8:
            return None
        znow = depth[y,x]
        known = np.isfinite(znow)&(znow>.18)
        # A foreground occluder is not evidence the old surface vanished.
        clears = known & (znow > z + .08 + .012*z)
        agrees = known & (np.abs(znow-z)<.026+.008*z)
        return x,y,agrees,clears

    def observe(self, rows, certified, tracks, stamp, pose, K, step, depth, score, budget):
        """Return {current row: (already-certified source id, match quality)}."""
        bank = self.certificates
        for key in list(bank):
            if stamp-bank[key][2]>self.HORIZON_NS:
                del bank[key]
        # Store only real two-view certificates, not earlier weak solo matches.
        for i,k in certified.items():
            # Repeated pair sightings may update the last endpoint; the first is immutable.
            bank[k] = (tracks[k].anchor, rows[i][-1], stamp)
        while len(bank)>self.MAX_CERTIFICATES:
            del bank[min(bank,key=lambda k:(bank[k][2],k))]
        used=set(certified.values())
        keys=[]; projections={}
        for k,(first,last,_) in list(bank.items()):
            if k in used:
                continue
            proj=self._project(last,pose,K,step,depth)
            if proj is None:continue
            x,y,agrees,clears=proj
            if clears.sum()>=max(12,.65*len(last.points)):
                # Positive range measurement THROUGH the former object. Never
                # resurrect an ID solely from similar appearance at that spot.
                del bank[k]
                continue
            if agrees.sum()>=8:
                keys.append(k);projections[k]=(x[agrees],y[agrees])
        if not keys or budget<=0 or not rows:return {}
        scores=np.zeros((len(rows), len(keys)))
        for i,row in enumerate(rows):
            r=row[-1]; pix=row[1]
            for j,k in enumerate(keys):
                first,last,_=bank[k]
                x,y=projections[k]
                if pix[y,x].sum()<max(8,.50*len(last.points)):continue
                a=score(r,first)
                if a<.72:continue
                scores[i,j]=min(a,score(r,last))
        out={}
        for i,row in enumerate(rows):
            j=int(np.argmax(scores[i])); best=scores[i,j]
            if best<.82 or i in certified:continue
            rival=max(0.,max(np.delete(scores[i],j),default=0.),max(np.delete(scores[:,j],i),default=0.))
            if best-rival>=.09:
                out[i]=(keys[j],float(best))
        return dict(sorted(out.items(),key=lambda x:-x[1][1])[:budget])
