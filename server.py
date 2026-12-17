import json
import os
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
PROTO = ROOT.parent / "ProtoMotions"
directories = os.getenv("MOTION_DIRS", "Embody3d_part:amassx:omomo_correct_v2_contact_retarget_arms_v3/motions/by_subject").split(os.pathsep)
sources = [
    path
    for directory in directories if directory
    for path in sorted((PROTO / "data" / directory).glob("*.pt"))
    if path.is_file()
]
MODEL = PROTO / "protomotions/data/assets/mjcf/smplx_humanoid.xml"
bodies = list(ET.parse(MODEL).iter("body"))
parents = {child: i for i, body in enumerate(bodies) for child in body.findall("body")}
app = FastAPI()
app.mount("/vendor", StaticFiles(directory=ROOT / "vendor"))


@app.get("/")
def index():
    return FileResponse(ROOT / "index.html")


@app.get("/viewer.js")
def script():
    return FileResponse(ROOT / "viewer.js", media_type="text/javascript")


@lru_cache(maxsize=1)
def dataset(source: int):
    """Map the selected motion archive without loading all poses into RAM."""
    if not 0 <= source < len(sources):
        raise HTTPException(404, "Unknown dataset")
    data = torch.load(sources[source], mmap=True, weights_only=True, map_location="cpu")
    keys = {"gts", "grs", "motion_files", "length_starts", "motion_num_frames", "motion_dt"}
    if not isinstance(data, dict) or not keys.issubset(data):
        raise HTTPException(422, "Expected a packed ProtoMotions archive")
    if data["gts"].shape[1:] != (len(bodies), 3) or data["grs"].shape != (*data["gts"].shape[:2], 4):
        raise HTTPException(422, "Expected 52 SMPL-X bodies with XYZ and XYZW")
    return data


def interaction_root(path: Path):
    if path.parent.name == "by_subject" and path.parent.parent.name == "motions":
        root = path.parents[2]
        if (root / "object_references").is_dir():
            return root
    return None


@lru_cache(maxsize=2)
def manifest(root: Path):
    with (root / "manifest.json").open() as stream:
        return {entry["clip_name"]: entry for entry in json.load(stream)["clips"]}


def interaction(source, path):
    root = interaction_root(sources[source])
    if root is None:
        return None
    entry = manifest(root).get(Path(path).stem)
    if entry is None:
        raise HTTPException(422, "Missing interaction metadata")
    return entry


@lru_cache(maxsize=16)
def mesh_bytes(path: Path):
    import trimesh

    mesh = trimesh.load_mesh(path, process=False)
    return mesh.triangles.astype("<f4").tobytes()


@app.get("/mesh/{i}")
def mesh(i: int, source: int):
    data = dataset(source)
    if not 0 <= i < len(data["motion_files"]):
        raise HTTPException(404)
    entry = interaction(source, data["motion_files"][i])
    if not entry:
        raise HTTPException(404)
    name = entry["object"]
    root = interaction_root(sources[source])
    path = root / "objects" / name / f"{name}.obj"
    if not path.is_file() or not path.resolve().is_relative_to((root / "objects").resolve()):
        raise HTTPException(404, "Missing object mesh")
    return Response(mesh_bytes(path), media_type="application/octet-stream")


@app.get("/sources")
def source_list():
    return {
        "bodies": [
            dict(parent=parents.get(body, -1), geoms=[g.attrib for g in body.findall("geom")])
            for body in bodies
        ],
        "sources": [f"OMOMO/{path.name}" if interaction_root(path) else f"{path.parent.name}/{path.name}" for path in sources],
    }


@app.get("/catalog")
def catalog(source: int = 0):
    data = dataset(source)
    return {
        "clips": [
            dict(object=(interaction(source, path) or {}).get("object"),
                 name="/".join(Path(path).parts[-3:]), frames=int(data["motion_num_frames"][i]),
                 dt=float(data["motion_dt"][i]), hands=bool(data["hand_valid"][i]) if "hand_valid" in data else None)
            for i, path in enumerate(data["motion_files"])
        ],
    }


@app.get("/clip/{i}")
def clip(i: int, source: int = 0):
    """Return frame-major float32 XYZ and XYZW for each body."""
    data = dataset(source)
    if not 0 <= i < len(data["motion_files"]):
        raise HTTPException(404)
    start = int(data["length_starts"][i])
    frames = slice(start, start + int(data["motion_num_frames"][i]))
    pose = torch.cat([data[k][frames] for k in ("gts", "grs")], dim=-1)
    entry = interaction(source, data["motion_files"][i])
    if entry:
        root = interaction_root(sources[source])
        path = (root / entry["object_reference_file"]).resolve()
        if not path.is_relative_to((root / "object_references").resolve()) or not path.is_file():
            raise HTTPException(404, "Missing object trajectory")
        ref = torch.load(path, weights_only=True, map_location="cpu")
        if (ref["translation"].shape != (len(pose), 3)
                or ref["rotation"].shape != (len(pose), 4)
                or abs(float(ref["fps"]) * float(data["motion_dt"][i]) - 1) > 1e-5):
            raise HTTPException(422, "Object and human timing mismatch")
        obj = torch.cat([ref["translation"], ref["rotation"]], dim=-1)
        pose = torch.cat([pose, obj[:, None]], dim=1)
    return Response(pose.numpy().astype("<f4", copy=False).tobytes(), media_type="application/octet-stream")


if __name__ == "__main__":
    torch.set_num_threads(2)
    uvicorn.run(app, host="127.0.0.1", port=8765)
