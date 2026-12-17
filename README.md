# ProtoMotionsViewer

Run from this directory with the sibling ProtoMotions environment (PyTorch, NumPy, FastAPI and Uvicorn).

    ../ProtoMotions/IsaacLab/.venv/bin/python server.py

Open http://127.0.0.1:8765 in a WebGL browser. Use the dataset selector to switch archives. At startup the server discovers
*.pt files directly under ProtoMotions/data/{Embody3d_part,amassx}. Override
these locations with colon-separated absolute paths or paths relative to ProtoMotions/data.

    MOTION_DIRS=amassx:/path/to/motions ../ProtoMotions/IsaacLab/.venv/bin/python server.py

Use packed ProtoMotions archives with gts, grs, motion_files, length_starts,
motion_num_frames and motion_dt. hand_valid is optional. The selected archive
is memory-mapped and the browser receives one motion at a time.
Physics uses the SMPL-X MJCF collision shapes, Skeleton uses joint positions.
The viewer assumes the 52-body MJCF order, Z up and XYZW global rotations.
Three.js r160 and OrbitControls are bundled under vendor with their MIT license.

## OMOMO

Select OMOMO/sub1.pt through OMOMO/sub17.pt. The default interaction directory
is data/omomo_correct_v2_contact_retarget_arms_v3/motions/by_subject under ProtoMotions.
Keep manifest.json, objects/ and object_references/ at the dataset root.
Mesh loading uses trimesh in the same Python environment. The server matches
motion filenames to manifest clip names and appends the object's XYZ and XYZW
after the 52 bodies in each frame. Mesh vertices stay in the original local frame.
