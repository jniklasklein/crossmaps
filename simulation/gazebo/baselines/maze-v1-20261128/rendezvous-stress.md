# Independent registration stress checks

The question here is narrower than the [paired map/identity experiment](rendezvous-registration-v1.md): should an existing but graph-conflicting RGB-D measurement be trusted as an extra graph factor? We never send Gazebo pose or target identities to that decision. Five saved drives had both complete scored captures and their original evidence stores available. We changed nothing on disk in any recording.

| Original measurements | Graph-conflicting loops in checkpoint | Passed corroboration + final scene checks | Largest direct measurement error among passes |
| --- | ---: | ---: | --- |
| Nov 28 21:18 | 5 | 4 | 0.4 cm, 0.11° |
| Nov 28 20:16 | 23 | 0 | — |
| Nov 28 17:02 | 7 | 0 | — |
| Nov 28 16:54 | 7 | 0 | — |
| Nov 27 14:03 | 18 | 0 | — |

**Wrong-measurement control.** Conditional on the native verifier having proposed a coherent but wrong family, we deliberately altered the supplied source-to-target measurements while keeping their original strong verification metadata. In separate arms, all such measurements were perturbed by a common optical translation of ±4, ±8 or ±16 cm on each axis, or rotation ±2° or ±4° about each axis. No altered measurement reached the trusted set on any of the five runs (30 distinct perturbed arms per run). This is not loop recall or proof of zero field false positives. The originally valid 17:02 motions also abstained; the guard prioritizes leaving existing graph poses alone if the scene is not sufficiently discriminative.

**How this exposed a bug.** A comparison only against the current graph accepted a coherent **16 cm error** on the real terminal atrium images: the bad transform still looked better than the graph on enough pixels. Testing nearby translations resolved this case but did not reject a **2° optical-axis roll**. The final guard requires a scene-wide bidirectional improvement, agreeing nonplanar depth support, a local color/depth minimum under independent translation and rotation alternatives, and an inferior opposite-drift hypothesis. If incompatible candidate families explain the same neighborhood, neither is admitted.

**Appearance alias control.** An analytic periodic wall with a 16 cm repeat allowed a +8 cm and a −8 cm correction to explain the same camera observations. Four internally consistent wrong candidates alone were initially enough to get the wrong answer. The final guard abstained even with two distinct depth layers; adding nonrepeating paint to the layered scene made it accept only the true family. On a single flat surface it deliberately abstained even with unique paint. This fixture starts from candidates as if a native verifier had proposed them, rather than claiming native retrieval produces these false positives in practice.

**Independent held-out pair.** On the Nov 28 21:18 run, neither A keyframe `0fb4938ec1d4900e1f66` nor B keyframe `c50c8351f3ddb1c0b58c` participated in any of the four trusted loop measurements. Directly propagating the local correction and then testing it on both held-out camera images gave **12.47 cm / 1.36° → 1.52 cm / 0.15°** relative camera error. This single-pair diagnostic is not the all-80-pair pose graph RMSE in the main report.

From the workspace root (project Python, no simulator needed):

```sh
python simulation/gazebo/probes/stress_rendezvous_field.py --all-axes \
  simulation/gazebo/.runtime/20261128-211856-88832 \
  simulation/gazebo/.runtime/20261128-201629-80828 \
  simulation/gazebo/.runtime/20261128-170245-54430 \
  simulation/gazebo/.runtime/20261128-165411-52512 \
  simulation/gazebo/.runtime/20261127-140316-40803
```
