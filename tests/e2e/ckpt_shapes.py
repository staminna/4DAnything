"""List every 5-D (sparse conv) weight in the checkpoints and check it has the shim's [out, k, k, k, in] shape
with the kernel axes in the middle. Weights with in != out pin down which end is which."""
import sys

import torch

paths = sys.argv[1:] or ["checkpoints/4danything/ss.pt", "checkpoints/4danything/slat.pt",
                         "checkpoints/4danything/decoder.pt", "checkpoints/sam3d/slat_generator.ckpt",
                         "checkpoints/sam3d/slat_decoder_gs.ckpt"]
bad = 0
for p in paths:
    try:
        st = torch.load(p, map_location="cpu", weights_only=False)
    except FileNotFoundError:
        print(f"{p}: missing"); continue
    for key in ("model", "state_dict"):
        if isinstance(st, dict) and key in st and isinstance(st[key], dict):
            st = st[key]
    w5 = {k: tuple(v.shape) for k, v in st.items() if torch.is_tensor(v) and v.ndim == 5}
    asym = sum(1 for s in w5.values() if s[0] != s[4])
    ok = all(s[1] == s[2] == s[3] for s in w5.values())
    bad += not ok
    print(f"{p}: {len(w5)} 5-D weights ({asym} with in != out), kernel axes in the middle: {ok}")
    for k, s in list(w5.items())[:3]:
        print(f"    {k} {s}")
sys.exit(1 if bad else 0)
