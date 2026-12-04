import glob

import numpy as np

U_kln = []
frames_disc = 100
step = 1
for i in range(100):
    out = f"OUTPUT_{i}"
    try:
        f = glob.glob(out + "/*npy")[0]
    except IndexError:  # no output for this window: stop
        break
    U_kln.append(np.load(f)[:, frames_disc::step])

U_kln = np.asarray(U_kln)
print(U_kln.shape)
np.save("U_kln_agg.npy", U_kln)
