# Example bot. Copy this into a new file named bots/<your-github-username>.py
NAME = "Example"   # how your bot is labeled on the projector

def step(me, neighbors, target):
    vx, vy = me["vx"], me["vy"]
    if target is not None:
        dx = target["x"] - me["x"]
        dy = target["y"] - me["y"]
        distance = (dx**2 + dy**2) ** 0.5
        if distance > 0:
            vx = vx + 0.3 * dx / distance
            vy = vy + 0.3 * dy / distance
    return vx, vy
