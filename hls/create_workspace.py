# Tworzy workspace Vitis IDE (hls/vitis_ws) z komponentami conv_v0, conv_v1 i conv_v2.
# Uruchomienie z katalogu hls:  vitis -s create_workspace.py
import os

import vitis

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.join(HERE, "vitis_ws")

client = vitis.create_client()
client.set_workspace(WS)
for v in ("v0", "v1", "v2"):
    name = "conv_" + v
    if os.path.isdir(os.path.join(WS, name)):
        print(name, "juz istnieje")
        continue
    client.create_hls_component(name=name, cfg_file=os.path.join(HERE, v, "hls_config.cfg"))
vitis.dispose()
