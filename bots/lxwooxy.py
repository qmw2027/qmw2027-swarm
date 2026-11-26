# Kai's nanobot  (bug: typo in a dictionary key)
def step(me, neighbors, target):
    vx = me["vx"] + 0.1 * (target["x"] - me["x"])
    vy = me["vy"] + 0.1 * (target["y"] - me["yy"])
    return vx, vy
