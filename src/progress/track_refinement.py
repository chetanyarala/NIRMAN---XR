"""NIRMAN Track Refinement and BIM/SfM Registration Preparation.

Version: NIRMAN-REFINE-1.1

This module consumes the NIRMAN-TRACKS-2.0 output and prepares conservative
BIM/SfM registration. It never treats raw BIM/SfM proximity as a true match
and never marks a BIM object installed automatically.
"""
from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict, Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROGRESS = PROJECT_ROOT / "data" / "processed" / "progress"
TRACKS_PATH = PROGRESS / "landmark_tracks.json"
SFM_PATH = PROGRESS / "sfm_reconstruction.json"
IFC_PATH = PROGRESS / "ifc_geometry.json"
OUTPUT_PATH = PROGRESS / "track_refinement.json"

VERSION = "NIRMAN-REFINE-1.1"
MIN_TRACK_QUALITY = 0.25
MIN_MULTI_VIEW_IMAGES = 2
MAX_TRACK_RADIUS = 0.12
MAX_PAIRWISE_DISTANCE = 0.25
BIM_SEARCH_RADIUS = 0.50
MAX_BIM_CANDIDATES = 10
MIN_TRANSFORM_POINTS = 3
ROBUST_MIN_POINTS = 4
INLIER_THRESHOLD = 0.20
EPS = 1e-12


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def vec(value: Any, n: int = 3) -> Optional[np.ndarray]:
    try:
        a = np.asarray(value, dtype=float).reshape(-1)
    except Exception:
        return None
    if a.size != n or not np.all(np.isfinite(a)):
        return None
    return a


def scalar(value: Any, default: float = 0.0) -> float:
    try:
        x = float(value)
        return x if math.isfinite(x) else default
    except Exception:
        return default


def dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def load(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required input not found:\n{path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return data


def save(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ----------------------------------------------------------------------
# Track refinement
# ----------------------------------------------------------------------

def quality(track: Dict[str, Any]) -> float:
    q = track.get("quality", {})
    if isinstance(q, dict):
        q = q.get("score", 0.0)
    return float(np.clip(scalar(q), 0.0, 1.0))


def images(track: Dict[str, Any]) -> List[str]:
    if isinstance(track.get("images"), list):
        return sorted({str(x) for x in track["images"] if x is not None})
    out = set()
    for o in track.get("observations", []):
        if isinstance(o, dict):
            for k in ("image_a", "image_b"):
                if o.get(k): out.add(str(o[k]))
    return sorted(out)


def points(track: Dict[str, Any]) -> List[np.ndarray]:
    out = []
    for o in track.get("observations", []):
        if isinstance(o, dict):
            p = vec(o.get("xyz"))
            if p is not None: out.append(p)
    return out


def refine_track(track: Dict[str, Any]) -> Dict[str, Any]:
    ps = points(track)
    ims = images(track)
    q = quality(track)
    reasons: List[str] = []
    r = {
        "track_id": str(track.get("track_id", "")),
        "component_id": str(track.get("component_id", "UNKNOWN")),
        "observation_count": len(track.get("observations", [])) if isinstance(track.get("observations", []), list) else 0,
        "image_count": len(ims), "images": ims, "quality_score": q,
        "centroid": None, "radius": None, "pairwise_max_distance": None,
        "classification": "INVALID", "usable_for_registration": False,
        "rejection_reasons": reasons,
    }
    if not ps:
        reasons.append("no_valid_3d_points")
        return r
    X = np.vstack(ps)
    c = X.mean(axis=0)
    radii = np.linalg.norm(X-c, axis=1)
    max_radius = float(radii.max())
    max_pair = 0.0
    for i in range(len(X)):
        for j in range(i+1, len(X)):
            max_pair = max(max_pair, dist(X[i], X[j]))
    r["centroid"] = c.tolist()
    r["radius"] = max_radius
    r["pairwise_max_distance"] = max_pair
    if max_radius > MAX_TRACK_RADIUS: reasons.append("large_track_radius")
    if max_pair > MAX_PAIRWISE_DISTANCE: reasons.append("large_pairwise_spread")
    if q < MIN_TRACK_QUALITY: reasons.append("low_quality")
    if len(ims) < MIN_MULTI_VIEW_IMAGES: reasons.append("single_image_track")
    if r["observation_count"] < 2: reasons.append("single_observation_track")
    if not reasons:
        r["classification"] = "STRONG_MULTI_VIEW" if len(ims) >= 3 else "MULTI_VIEW"
        r["usable_for_registration"] = True
    else:
        r["classification"] = "WEAK_OR_INCONSISTENT" if len(ims) >= 2 and q >= MIN_TRACK_QUALITY else "INVALID"
    return r


def refine_tracks(tracks: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    out, stats = [], Counter()
    for t in tracks:
        if not isinstance(t, dict):
            stats["INVALID"] += 1
            continue
        x = refine_track(t); out.append(x); stats["tracks_seen"] += 1
        stats[x["classification"]] += 1
        stats["usable_for_registration"] += int(x["usable_for_registration"])
    return out, dict(stats)


# ----------------------------------------------------------------------
# SfM camera validation
# ----------------------------------------------------------------------

def iter_cameras(sfm: Dict[str, Any]) -> Iterable[Tuple[str, Dict[str, Any], str]]:
    for c in sfm.get("components", []):
        if not isinstance(c, dict): continue
        cid = str(c.get("component_id", "UNKNOWN"))
        cams = c.get("cameras", {})
        if not isinstance(cams, dict): continue
        for name, cam in cams.items():
            if isinstance(cam, dict): yield str(name), cam, cid


def extract_cameras(sfm: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out = {}
    for name, cam, cid in iter_cameras(sfm):
        R = None
        try: R = np.asarray(cam.get("rotation"), dtype=float).reshape(3,3)
        except Exception: pass
        C, t = vec(cam.get("camera_center")), vec(cam.get("translation"))
        out[name] = {"image": name, "component_id": cid,
                     "camera_center": C.tolist() if C is not None else None,
                     "rotation": R.tolist() if R is not None and np.all(np.isfinite(R)) else None,
                     "translation": t.tolist() if t is not None else None}
    return out


def validate_cameras(cams: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    good = bad = 0
    for c in cams.values():
        C, R, t = vec(c.get("camera_center")), c.get("rotation"), vec(c.get("translation"))
        try: R = np.asarray(R, dtype=float).reshape(3,3)
        except Exception: R = None
        if C is None or t is None or R is None or not np.all(np.isfinite(R)):
            bad += 1; continue
        if np.linalg.norm(R.T@R-np.eye(3)) > 1e-2 or not math.isfinite(float(np.linalg.det(R))):
            bad += 1
        else: good += 1
    return {"camera_count": len(cams), "valid_cameras": good, "invalid_cameras": bad, "all_valid": bad == 0}


# ----------------------------------------------------------------------
# IFC parser — supports the geometry extractor's common layouts
# ----------------------------------------------------------------------

def iter_ifc_objects(ifc: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    for key in ("objects", "geometry", "elements", "ifc_objects"):
        v = ifc.get(key)
        if isinstance(v, list):
            yield from (x for x in v if isinstance(x, dict))
            return


def object_center(o: Dict[str, Any]) -> Optional[np.ndarray]:
    """
    Extract the BIM object's world-coordinate centroid.

    The IFC geometry extractor stores spatial information inside:

        object["geometry"]["centroid"]

    Older/alternate layouts may store centroid/center/bbox directly on
    the object, so those layouts are supported as fallbacks.
    """

    # ------------------------------------------------------------
    # Preferred NIRMAN IFC geometry schema
    # ------------------------------------------------------------

    geometry = o.get("geometry")

    if isinstance(geometry, dict):

        for key in ("centroid", "center"):
            p = vec(geometry.get(key))

            if p is not None:
                return p

        bbox = geometry.get("bbox")

        if isinstance(bbox, dict):

            p = vec(bbox.get("center"))

            if p is not None:
                return p

            lo = vec(bbox.get("min"))
            hi = vec(bbox.get("max"))

            if lo is not None and hi is not None:
                return (lo + hi) / 2.0

    # ------------------------------------------------------------
    # Direct object-level fallback
    # ------------------------------------------------------------

    for key in ("centroid", "center"):
        p = vec(o.get(key))

        if p is not None:
            return p

    bbox = o.get("bbox")

    if isinstance(bbox, dict):

        p = vec(bbox.get("center"))

        if p is not None:
            return p

        lo = vec(bbox.get("min"))
        hi = vec(bbox.get("max"))

        if lo is not None and hi is not None:
            return (lo + hi) / 2.0

    return None


def normalize_ifc(ifc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Normalize NIRMAN IFC geometry objects into spatial BIM records.

    Each accepted object contains:
      - global_id
      - IFC class
      - storey
      - discipline
      - world-coordinate centroid
      - dimensions
      - bounding box

    No BIM/SfM match is inferred here.
    """

    out = []

    for i, o in enumerate(iter_ifc_objects(ifc)):

        if not isinstance(o, dict):
            continue

        p = object_center(o)

        if p is None:
            continue

        geometry = o.get("geometry")

        if not isinstance(geometry, dict):
            geometry = {}

        gid = str(
            o.get(
                "global_id",
                o.get(
                    "GlobalId",
                    f"IFC_OBJECT_{i:07d}",
                ),
            )
        )

        dimensions = vec(
            geometry.get("dimensions")
        )

        bbox = geometry.get("bbox")

        bbox_normalized = None

        if isinstance(bbox, dict):

            bbox_min = vec(bbox.get("min"))
            bbox_max = vec(bbox.get("max"))
            bbox_center = vec(bbox.get("center"))

            if (
                bbox_min is not None
                and bbox_max is not None
            ):

                bbox_normalized = {
                    "min": bbox_min.tolist(),
                    "max": bbox_max.tolist(),
                    "center": (
                        bbox_center.tolist()
                        if bbox_center is not None
                        else (
                            (bbox_min + bbox_max) / 2.0
                        ).tolist()
                    ),
                }

        out.append(
            {
                "global_id": gid,

                "semantic_id":
                    o.get("semantic_id"),

                "asset_id":
                    o.get("asset_id"),

                "name":
                    o.get("name"),

                "ifc_class":
                    o.get(
                        "ifc_class",
                        o.get(
                            "source_ifc_class",
                            o.get(
                                "type",
                                "UNKNOWN",
                            ),
                        ),
                    ),

                "object_type":
                    o.get("object_type"),

                "storey":
                    o.get("storey"),

                "original_storey":
                    o.get("original_storey"),

                "discipline":
                    o.get("discipline"),

                "storey_confidence":
                    scalar(
                        o.get(
                            "storey_confidence",
                            0.0,
                        )
                    ),

                # IFC WORLD coordinates.
                "centroid":
                    p.tolist(),

                "dimensions":
                    dimensions.tolist()
                    if dimensions is not None
                    else None,

                "bbox":
                    bbox_normalized,

                "coordinate_system":
                    "IFC_WORLD_COORDINATES",
            }
        )

    return out

def cell(
    p: Any,
    size: float,
) -> Tuple[int, int, int]:
    """
    Convert a 3D coordinate into a spatial-grid cell.

    Accepts Python lists, tuples, and NumPy arrays. IFC JSON data is
    serialized with lists, so numerical conversion happens here.
    """
    point = vec(p)

    if point is None:
        raise ValueError(
            f"Invalid 3D point supplied to cell(): {p!r}"
        )

    size_value = float(size)

    if not math.isfinite(size_value) or size_value <= 0.0:
        raise ValueError(
            f"Invalid spatial cell size: {size!r}"
        )

    return tuple(
        np.floor(point / size_value).astype(int)
    )

def neighbours(c: Tuple[int,int,int]) -> Iterable[Tuple[int,int,int]]:
    x,y,z = c
    for dx in (-1,0,1):
        for dy in (-1,0,1):
            for dz in (-1,0,1): yield x+dx,y+dy,z+dz


def bim_candidates(
    refined: Sequence[Dict[str, Any]],
    objects: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Generate conservative numeric BIM/SfM spatial candidates.

    These are NOT true correspondences. BIM and SfM initially use
    independent coordinate frames, so proximity is only a candidate
    signal until a verified coordinate transformation exists.
    """
    if not objects:
        return []

    grid = defaultdict(list)

    for i, obj in enumerate(objects):
        if not isinstance(obj, dict):
            continue

        bim_point = vec(obj.get("centroid"))

        if bim_point is None:
            continue

        grid[
            cell(
                bim_point,
                BIM_SEARCH_RADIUS,
            )
        ].append(i)

    out: List[Dict[str, Any]] = []

    for track in refined:
        if not isinstance(track, dict):
            continue

        if not track.get(
            "usable_for_registration",
            False,
        ):
            continue

        track_point = vec(track.get("centroid"))

        if track_point is None:
            continue

        local: List[Tuple[float, int]] = []

        for grid_cell in neighbours(
            cell(
                track_point,
                BIM_SEARCH_RADIUS,
            )
        ):
            for object_index in grid.get(
                grid_cell,
                [],
            ):
                obj = objects[object_index]

                bim_point = vec(
                    obj.get("centroid")
                )

                if bim_point is None:
                    continue

                distance = dist(
                    track_point,
                    bim_point,
                )

                if distance <= BIM_SEARCH_RADIUS:
                    local.append(
                        (
                            distance,
                            object_index,
                        )
                    )

        local.sort(
            key=lambda item: item[0]
        )

        for distance, object_index in local[
            :MAX_BIM_CANDIDATES
        ]:
            obj = objects[object_index]

            out.append(
                {
                    "track_id":
                        track.get(
                            "track_id",
                            "",
                        ),
                    "bim_global_id":
                        obj.get(
                            "global_id",
                            "",
                        ),
                    "distance_in_unregistered_numeric_frames":
                        float(distance),
                    "candidate_status":
                        "UNREGISTERED_SPATIAL_CANDIDATE",
                    "true_match":
                        False,
                }
            )

    return out


# ----------------------------------------------------------------------
# Verified control points and 3-D similarity transform
# ----------------------------------------------------------------------

def verified_correspondences(data: Dict[str, Any]) -> Tuple[np.ndarray,np.ndarray,List[Dict[str,Any]]]:
    rows=data.get("verified_correspondences",[])
    if not isinstance(rows,list): rows=[]
    src,dst,accepted=[],[],[]
    for r in rows:
        if not isinstance(r,dict): continue
        a,b=vec(r.get("sfm_xyz")),vec(r.get("bim_xyz"))
        if a is None or b is None: continue
        src.append(a); dst.append(b); accepted.append(r)
    if not src: return np.empty((0,3)),np.empty((0,3)),[]
    return np.vstack(src),np.vstack(dst),accepted


def similarity(src: np.ndarray, dst: np.ndarray) -> Optional[Dict[str,Any]]:
    if src.ndim!=2 or dst.shape!=src.shape or src.shape[1]!=3 or len(src)<MIN_TRANSFORM_POINTS: return None
    a,b=src.mean(0),dst.mean(0); X,Y=src-a,dst-b
    H=(Y.T@X)/len(src)
    try: U,S,Vt=np.linalg.svd(H)
    except np.linalg.LinAlgError: return None
    D=np.eye(3)
    if np.linalg.det(U@Vt)<0: D[-1,-1]=-1
    R=U@D@Vt; var=float(np.sum(X*X)/len(src))
    if var<=EPS: return None
    scale=float(np.sum(S*np.diag(D))/var)
    if not math.isfinite(scale) or scale<=EPS: return None
    t=b-scale*(R@a)
    pred=(scale*(R@src.T)).T+t; e=np.linalg.norm(pred-dst,axis=1)
    return {"scale":scale,"rotation":R.tolist(),"translation":t.tolist(),
            "rmse":float(np.sqrt(np.mean(e*e))),"max_error":float(e.max()),"residuals":e.tolist(),"correspondence_count":len(src)}


def robust_similarity(src: np.ndarray,dst: np.ndarray)->Dict[str,Any]:
    n=len(src)
    if n<ROBUST_MIN_POINTS: return {"status":"INSUFFICIENT_CORRESPONDENCES","correspondence_count":n}
    best=None; limit=min(n,25); combos=[]
    for i in range(limit):
        for j in range(i+1,limit):
            for k in range(j+1,limit):
                combos.append((i,j,k))
                if len(combos)>=300: break
            if len(combos)>=300: break
        if len(combos)>=300: break
    for ids in combos:
        m=similarity(src[list(ids)],dst[list(ids)])
        if m is None: continue
        R=np.asarray(m["rotation"]); t=np.asarray(m["translation"]); s=m["scale"]
        e=np.linalg.norm(((s*(R@src.T)).T+t)-dst,axis=1); mask=e<=INLIER_THRESHOLD
        score=(int(mask.sum()),-float(np.sqrt(np.mean(e[mask]**2))) if mask.any() else -float("inf"))
        if best is None or score>best["score"]: best={"score":score,"mask":mask,"errors":e}
    if best is None or int(best["mask"].sum())<ROBUST_MIN_POINTS:
        return {"status":"NO_ROBUST_MODEL","correspondence_count":n}
    mask=best["mask"]; m=similarity(src[mask],dst[mask])
    if m is None: return {"status":"FINAL_MODEL_FAILED","correspondence_count":n,"inlier_count":int(mask.sum())}
    m.update({"status":"ROBUST_MODEL_ESTIMATED","input_correspondences":n,
              "inlier_count":int(mask.sum()),"inlier_ratio":float(mask.mean()),
              "outlier_indices":np.where(~mask)[0].tolist()})
    return m


# ----------------------------------------------------------------------
# Tests / report / pipeline
# ----------------------------------------------------------------------

def run_tests() -> None:
    print("Running track refinement tests...")
    s=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
    d=2*s+np.array([5,6,7])
    m=similarity(s,d)
    assert m is not None and abs(m["scale"]-2)<1e-8 and m["rmse"]<1e-8
    r=robust_similarity(s,d)
    assert r["status"]=="ROBUST_MODEL_ESTIMATED" and r["inlier_count"]==4
    t={"track_id":"T1","component_id":"C1","images":["1.jpg","2.jpg","3.jpg"],
       "quality":{"score":.9},"observations":[{"xyz":[1,2,3]},{"xyz":[1.01,2.01,3.01]}]}
    x = refine_track(t)

    assert x["usable_for_registration"]
    assert x["image_count"] == 3

    # Regression test: JSON-loaded IFC coordinates are Python lists.
    grid_cell = cell(
        [55.9266, -56.9498, 3.0737],
        0.50,
    )

    assert isinstance(grid_cell, tuple)
    assert len(grid_cell) == 3

    # Regression test: candidate generation accepts list centroids.
    candidate_objects = [
        {
            "global_id": "BIM_TEST_001",
            "centroid": [0.05, 0.05, 0.05],
        }
    ]

    candidate_tracks = [
        {
            "track_id": "TRACK_TEST_001",
            "centroid": [0.0, 0.0, 0.0],
            "usable_for_registration": True,
        }
    ]

    test_candidates = bim_candidates(
        candidate_tracks,
        candidate_objects,
    )

    assert len(test_candidates) == 1
    assert test_candidates[0]["true_match"] is False

    print("✓ Track refinement tests passed")


def report(result: Dict[str,Any]) -> None:
    s=result["summary"]; q=result["track_refinement_summary"]; c=result["camera_validation"]; r=result["registration"]
    print("\n"+"="*70); print("NIRMAN TRACK REFINEMENT / REGISTRATION PREPARATION"); print("="*70)
    print("\nVERSION\n  "+result["nirman_version"])
    print("\nINPUT\n  Persistent tracks:",s["input_tracks"],"\n  SfM cameras:",s["sfm_cameras"],"\n  IFC objects:",s["ifc_objects"])
    print("\nTRACK REFINEMENT\n  Usable tracks:",q.get("usable_for_registration",0),"\n  Strong multi-view:",q.get("STRONG_MULTI_VIEW",0),"\n  Multi-view:",q.get("MULTI_VIEW",0),"\n  Weak/inconsistent:",q.get("WEAK_OR_INCONSISTENT",0),"\n  Invalid:",q.get("INVALID",0))
    print("\nCAMERA VALIDATION\n  Valid cameras:",c["valid_cameras"],"\n  Invalid cameras:",c["invalid_cameras"])
    print("\nBIM CANDIDATES\n  Numeric spatial candidates:",s["bim_candidate_count"],"\n  TRUE BIM matches: 0\n  Registration status: UNREGISTERED")
    print("\nREGISTRATION\n  Verified correspondences:",r.get("correspondence_count",0),"\n  Status:",r.get("status"))
    if r.get("status")=="ROBUST_MODEL_ESTIMATED": print("  Scale:",r["scale"],"\n  RMSE:",r["rmse"],"\n  Inlier ratio:",r["inlier_ratio"])
    print("\nIMPORTANT INTERPRETATION")
    for x in ["SfM remains a relative-monocular coordinate system.","Track refinement does not create absolute coordinates.","Raw BIM/SfM proximity is not a true match.","A transform is estimated only from explicit verified correspondences.","No BIM object is marked installed by this module."]: print("  • "+x)
    print("\nNEXT STAGE\n  BIM_SFM_COORDINATE_REGISTRATION")
    print("\nOUTPUT\n  "+str(OUTPUT_PATH)); print("="*70)


def run() -> Dict[str,Any]:
    print("="*70); print("NIRMAN TRACK REFINEMENT / REGISTRATION PREPARATION"); print("="*70)
    run_tests()
    print("\nLoading landmark tracks..."); td=load(TRACKS_PATH); tracks=td.get("tracks",[]); print("✓ Tracks loaded:",len(tracks))
    print("\nLoading SfM reconstruction..."); sfm=load(SFM_PATH); cams=extract_cameras(sfm); cs=validate_cameras(cams); print("✓ Cameras loaded:",len(cams))
    print("\nLoading IFC geometry..."); ifc=load(IFC_PATH); objects=normalize_ifc(ifc); print("✓ BIM objects loaded:",len(objects))
    print("\nRefining persistent tracks..."); refined,rs=refine_tracks(tracks); print("✓ Usable tracks:",rs.get("usable_for_registration",0))
    print("\nGenerating unregistered BIM spatial candidates..."); candidates=bim_candidates(refined,objects); print("✓ Candidate pairs:",len(candidates))
    src,dst,verified=verified_correspondences(td)
    if len(src)>=ROBUST_MIN_POINTS: reg=robust_similarity(src,dst)
    elif len(src)>=MIN_TRANSFORM_POINTS:
        m=similarity(src,dst); reg=m if m is not None else {"status":"MODEL_FAILED","correspondence_count":len(src)}
    else: reg={"status":"WAITING_FOR_VERIFIED_CORRESPONDENCES","correspondence_count":len(src),"required_minimum":MIN_TRANSFORM_POINTS,"recommended_minimum":ROBUST_MIN_POINTS}
    result={"nirman_version":VERSION,"generated_at":now_iso(),"purpose":"Refine persistent SfM tracks and prepare conservative BIM/SfM registration.",
            "inputs":{"landmark_tracks":str(TRACKS_PATH),"sfm_reconstruction":str(SFM_PATH),"ifc_geometry":str(IFC_PATH)},
            "coordinate_systems":{"sfm":"RELATIVE_MONOCULAR_SFM","bim":"IFC_WORLD_COORDINATES","registered":reg.get("status")=="ROBUST_MODEL_ESTIMATED"},
            "summary":{"input_tracks":len(tracks),"sfm_cameras":len(cams),"ifc_objects":len(objects),"refined_tracks":len(refined),"bim_candidate_count":len(candidates),"true_bim_matches":0},
            "track_refinement_summary":rs,"camera_validation":cs,"registration":reg,"verified_correspondences":verified,
            "refined_tracks":refined,"bim_spatial_candidates":candidates,
            "spatial_status":{"image_geometry":True,"relative_camera_pose":bool(cams),"relative_3d_structure":bool(tracks),"persistent_landmark_tracks":bool(refined),"ifc_world_geometry":bool(objects),"bim_sfm_registration":reg.get("status")=="ROBUST_MODEL_ESTIMATED","absolute_scale":reg.get("status")=="ROBUST_MODEL_ESTIMATED","gps_coordinates":False,"true_bim_spatial_matches":0},
            "limitations":["Monocular SfM is relative and scale ambiguous.","BIM and SfM frames are initially independent.","BIM candidate proximity does not establish correspondence.","Automatic BIM installation decisions are disabled.","Verified control points are required for reliable registration."],
            "next_stage":{"name":"BIM_SFM_COORDINATE_REGISTRATION","required_inputs":["IFC world-coordinate geometry","relative SfM cameras","persistent refined tracks","verified SfM ↔ BIM control points"],"goal":"Estimate and validate a robust similarity transformation from relative SfM coordinates into BIM world coordinates."}}
    save(OUTPUT_PATH,result); print("\n✓ Output written"); report(result); return result

if __name__=="__main__": run()
