import numpy as np

seed = 0
rng = np.random.default_rng(seed = seed)

def dist(x1, x2):
    dim = len(x1)
    sum = 0
    for i in range(dim):
        sum += abs(x1[i]-x2[i])**2
    return sum**(1./2)

a = np.array([0, -3.333])
b = np.array([-10, 2.23])
print(dist(a, b))

n = 1000
dim = 2
k = 10


x = rng.random(size = (n, dim))
l = np.zeros(n, dtype=np.int16)
c = rng.random(size = (k, dim))

move_c = 0
iter = 0
history = (c.copy()).reshape(1, c.shape[0], c.shape[1])

while ((move_c > 0.0001 and iter<100) or iter==0):
    print(move_c)
    print(iter)

    iter += 1
    for i in range(n):
        l[i] = np.argmin( [dist(x[i, :], c[it, :]) for it in range(k)] ) 

    sum = np.zeros(k*dim).reshape(k, dim)
    count = np.zeros(k)
    for i in range(n):
        sum[l[i], :] += x[i, :]
        count[l[i]] += 1

    move_c = 0
    for i in range(k):
        if count[i] > 0:
            tmp = sum[i, :]/count[i]
            if dist(tmp, c[i, :]) > move_c:
                move_c = dist(tmp, c[i, :])
            c[i, :] = tmp
    history = np.concat((history, c.reshape(1, c.shape[0], c.shape[1])), axis = 0)


print(l)
print()
print(x)
print()
print(c)
print()
print(history)
print(iter)

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# history: (T, K, D), x: (N, D). We’ll visualize first two dims.
H = np.asarray(history)
X = np.asarray(x)
T, K, D = H.shape
X2 = X[:, :2]
H2 = H[:, :, :2]

# Figure & artists
fig, ax = plt.subplots(figsize=(5, 5))
ax.set_aspect("equal", adjustable="box")
# nice bounds with a margin
mn = X2.min(axis=0); mx = X2.max(axis=0); pad = 0.1 * (mx - mn + 1e-9)
ax.set_xlim(mn[0] - pad[0], mx[0] + pad[0])
ax.set_ylim(mn[1] - pad[1], mx[1] + pad[1])

# points colored by current nearest centroid
pts = ax.scatter(X2[:, 0], X2[:, 1], c=np.zeros(len(X2)), s=20,
                 cmap="tab10", vmin=0, vmax=max(1, K-1))
# centroids (big X markers)
cent = ax.scatter(H2[0, :, 0], H2[0, :, 1], marker="X", s=120,
                  c=np.arange(K), cmap="tab10", vmin=0, vmax=max(1, K-1),
                  edgecolor="black", linewidths=1.0)
# trajectory lines (one per centroid)
traj = [ax.plot([], [])[0] for _ in range(K)]

def frame(t):
    Ct = H2[t]  # (K,2)
    # recolor points by current centroids
    d2 = np.sum((X2[:, None, :] - Ct[None, :, :])**2, axis=2)
    lab = np.argmin(d2, axis=1)
    pts.set_array(lab.astype(float))
    # move centroids
    cent.set_offsets(Ct)
    # extend trajectories
    for j in range(K):
        path = H2[:t+1, j, :]
        traj[j].set_data(path[:, 0], path[:, 1])
    ax.set_title(f"k-means (iter {t}/{T-1})")
    return [pts, cent, *traj]

ani = FuncAnimation(fig, frame, frames=T, interval=500, blit=True)
plt.show()