NAME = "Georgina (test)"
def step(me, neighbors, target):
    vx, vy = me["vx"], me["vy"]
    if len(neighbors) > 0:
        avg_vx = sum(n["vx"] for n in neighbors) / len(neighbors)
        avg_vy = sum(n["vy"] for n in neighbors) / len(neighbors)
        avg_x = sum(n["x"] for n in neighbors) / len(neighbors)
        avg_y = sum(n["y"] for n in neighbors) / len(neighbors)
        vx += 0.3 * (avg_vx - vx) + 0.01 * (avg_x - me["x"])
        vy += 0.3 * (avg_vy - vy) + 0.01 * (avg_y - me["y"])
        for n in neighbors:
            if n["dist"] < 3:
                vx += 0.1 * (me["x"] - n["x"]); vy += 0.1 * (me["y"] - n["y"])
    speed = (vx ** 2 + vy ** 2) ** 0.5 + 0.001
    return 1.5 * vx / speed, 1.5 * vy / speed      # keep moving at a steady speed
