"""
QMW Nanobot Swarm harness.

Every student writes one function:

    def step(me, neighbors, target):
        ...
        return vx, vy

  me        : dict  {"name", "x", "y", "vx", "vy"}
  neighbors : list of dicts, one per nearby bot, each with
              {"name", "x", "y", "vx", "vy", "dist"}  (only bots within SENSE_RADIUS)
  target    : dict  {"x", "y"}  or None if the mission has no target

  me also has:
    me["memory"]    a dict that KEEPS its contents between steps (yours to use)
    me["scent"]     smell strength at your position (food / hills missions; else 0)
    me["waypoints"] list of {"x", "y"} to visit in order (path mission; else [])
  and each neighbor has n["scent"] too.
  GRABBING: return a 4th value, True to grab the nearest crate or bot within reach,
  False to let go (live mode). me["holding"] is the name of what you hold (or None);
  me["cargo"] lists crates: {"name","x","y","weight","holders","dist","delivered"}.
  A crate only moves when at least `weight` bots hold it.
  SHARING: put a small value or dict in me["memory"]["share"] and your neighbors see
  it next step as n["share"] (numbers/strings only). Relay it and news spreads.
  returns   : a pair of numbers (vx, vy) = the velocity you WANT
              or three values (vx, vy, signal): signal is 0-4 (0 = off,
              1 red, 2 blue, 3 green, 4 yellow). Neighbors see your signal as
              n["signal"], and you hear a tone when you change it. What the
              colors MEAN is up to the class.

CHALLENGE: write  def step(me, neighbors, target, obstacles):  with a 4th
argument and you'll also get a list of obstacle dicts {"x", "y", "r", "dist"}
("dist" = distance from you to the obstacle's edge).

The harness runs every student's bot together, enforces the rules
(speed limit, time limit, valid output), and logs everything.
"""

import glob
import math
import time
import os
import random
import signal
import traceback

import numpy as np
import pandas as pd

# ----------------------------------------------------------------- world rules
WORLD = 100.0          # world is WORLD x WORLD, walls wrap? no -> walls bounce
MAX_SPEED = 2.0        # bots can't go faster than this
SENSE_RADIUS = 15.0    # bots only see neighbors this close
TIME_LIMIT = 0.05      # seconds a single step() call may take
JIGGLE = 0.08          # random bump each step, so bots on the exact same spot can separate
MAX_ERRORS = 3         # a bot that errors this many times is switched off
SIGNALS = {0: "off", 1: "red", 2: "blue", 3: "green", 4: "yellow"}
SIGNAL_COLORS = {0: "#ffffff", 1: "#e63946", 2: "#1d6fd6", 3: "#2a9d4b", 4: "#f2c230"}


# ----------------------------------------------------------------- missions
MISSIONS = {
    "free": dict(target=None, obstacles=[], flow=(0.0, 0.0),
                 desc="No target. Just flock."),
    "gather": dict(target=(80.0, 80.0), obstacles=[], flow=(0.0, 0.0),
                   desc="Everyone reach the target."),
    "avoid": dict(target=(85.0, 50.0), obstacles=[(50.0, 50.0, 12.0)], flow=(0.0, 0.0),
                  desc="Reach the target without hitting the cell in the way."),
    "deliver": dict(target=(88.0, 50.0), obstacles=[(50.0, 30.0, 8.0), (55.0, 70.0, 8.0)],
                    flow=(-0.6, 0.0),
                    desc="Deliver the drug to the tumor cell, against blood flow."),
    # --- missions that need memory -------------------------------------------------
    "path": dict(target=None, obstacles=[], flow=(0.0, 0.0),
                 waypoints=[(30, 82), (72, 86), (88, 45), (55, 15), (20, 40)],
                 desc="Visit the waypoints in order (me['waypoints']). Remember which one is next!"),
    # scent peaks: (x, y, height, width). me["scent"] = how strong the smell is where you are.
    "food": dict(target=None, obstacles=[], flow=(0.0, 0.0),
                 scent=[(75, 62, 1.0, 22)],
                 desc="Find the food by smell. You only know how strong the smell is right here."),
    "hills": dict(target=None, obstacles=[], flow=(0.0, 0.0),
                  scent=[(80, 60, 1.0, 13), (26, 74, 0.55, 12), (45, 22, 0.65, 10)],
                  desc="Find the BEST food. Some smaller piles are traps (local maxima)."),
    # the open-world agility course (live mode, key `o`): see swarm_live.COURSE
    "course": dict(target=None,
                   obstacles=[(56.06, 58.5, 1.8), (53.5, 61.06, 1.8), (50.0, 62.0, 1.8), (46.5, 61.06, 1.8), (43.94, 58.5, 1.8), (43.0, 55.0, 1.8), (43.94, 51.5, 1.8), (46.5, 48.94, 1.8), (50.0, 48.0, 1.8), (53.5, 48.94, 1.8), (56.06, 51.5, 1.8)] + [(42.5, 22.5, 2.5), (57.5, 22.5, 2.5), (72.5, 22.5, 2.5)],
                   flow=(0.0, 0.0),
                   waypoints=[(35, 15), (50, 30), (65, 15), (80, 30)],
                   scent=[(82, 80, 1.0, 11), (30, 55, 0.6, 9)],
                   desc="Open world: earn badges at the stations (me['course'], me['badges'])."),
}


def _share_of(bot):
    """What a bot broadcasts: whatever it put in me["memory"]["share"] (numbers/strings only)."""
    v = bot.memory.get("share") if isinstance(bot.memory, dict) else None
    def ok(x):
        return isinstance(x, (int, float, bool)) or (isinstance(x, str) and len(x) <= 100)
    if isinstance(v, dict):
        return {k: x for k, x in list(v.items())[:20] if isinstance(k, str) and ok(x)}
    return v if ok(v) else None


def scent_at(mission, x, y):
    """How strong the smell is at (x, y): a sum of Gaussian bumps."""
    total = 0.0
    for (px, py, h, w) in MISSIONS[mission].get("scent", []):
        total += h * math.exp(-((x - px) ** 2 + (y - py) ** 2) / (2 * w * w))
    return total


def best_peak(mission):
    peaks = MISSIONS[mission].get("scent", [])
    return max(peaks, key=lambda p: p[2]) if peaks else None


# ----------------------------------------------------------------- loading bots
class Bot:
    def __init__(self, name, func, color=None):
        self.name = name
        self.func = func
        self.color = color
        self.errors = 0
        self.alive = True
        self.last_error = ""
        self.x = self.y = self.vx = self.vy = 0.0
        self.signal = 0
        self.memory = {}
        self.wp = 0
        self.reached = None  # time step when it reached the target
        try:
            import inspect
            self.wants_obstacles = len(inspect.signature(func).parameters) >= 4
        except Exception:
            self.wants_obstacles = False


ALLOWED_IMPORTS = {"math", "random"}
BLOCKED_NAMES = {"open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "globals",
                 "locals", "vars", "getattr", "setattr", "delattr", "exit", "quit", "help", "memoryview",
                 "type", "object", "super", "iter", "next", "id", "dir", "hasattr", "classmethod",
                 "staticmethod", "property", "BaseException", "SystemExit", "KeyboardInterrupt"}

# ---- the sandbox --------------------------------------------------------------------------
# Student code runs on the instructor's laptop. It gets: a short list of builtins, its OWN copies
# of math and random, and only plain-data attributes (list/dict/str methods, math/random functions).
# Anything that could reach Python's internals (frames, modules, dunders, private names), change
# shared objects (attribute assignment), or run uninterruptible C code (huge ranges, huge powers,
# huge repetitions) is refused before it runs.
_MATH_SKIP = {"factorial", "comb", "perm"}          # C-level, can't be interrupted with huge inputs
_RANDOM_FUNCS = ["random", "uniform", "randint", "randrange", "choice", "choices", "shuffle", "sample",
                 "gauss", "normalvariate", "triangular", "expovariate", "betavariate", "seed"]
SAFE_ATTRS = ({n for n in dir(math) if not n.startswith("_")} - _MATH_SKIP) | set(_RANDOM_FUNCS) | {
    # list / dict / set / str methods students actually use
    "append", "extend", "insert", "remove", "pop", "clear", "index", "count", "sort", "reverse",
    "copy", "get", "keys", "values", "items", "update", "setdefault", "popitem", "add", "discard",
    "union", "intersection", "difference", "lower", "upper", "strip", "split", "join",
    "startswith", "endswith", "replace", "find", "real", "imag", "is_integer"}
MAX_RANGE = 1_000_000
MAX_REPEAT = 100_000


def _guard_range(*a):
    r = range(*a)
    if len(r) > MAX_RANGE:
        raise ValueError(f"range() with {len(r):,} numbers is too big for a bot (max {MAX_RANGE:,})")
    return r


def _guard_pow(x, y, *mod):
    if isinstance(x, int) and isinstance(y, int) and not mod and (y > 2000 or (abs(x) > 2 and y > 600)):
        raise ValueError("that power is too big for a bot")
    return pow(x, y, *mod)


def _guard_mul(x, y):
    if isinstance(x, int) and isinstance(y, int) and x.bit_length() + y.bit_length() > 20000:
        raise ValueError("that number is too big for a bot")
    for seq, n in ((x, y), (y, x)):
        if isinstance(seq, (str, list, tuple, bytes)) and isinstance(n, int) and len(seq) * n > MAX_REPEAT:
            raise ValueError("that repetition makes something too big for a bot")
    return x * y


MAX_SIZE = 1_000_000       # biggest string / list a single operation may build


def _size(x):
    return len(x) if isinstance(x, (str, list, tuple, bytes)) else 0


def _guard_add(x, y):
    if _size(x) + _size(y) > MAX_SIZE:
        raise ValueError("that + makes something too big for a bot")
    return x + y


def _guard_mod(x, y):
    if isinstance(x, (str, bytes)):
        raise ValueError("%-formatting isn't allowed in a bot; use an f-string like f\"{x:.2f}\"")
    return x % y


def _guard_method(obj, name, *args):
    """str.join / str.replace can build huge strings in one uninterruptible step."""
    if name == "join" and isinstance(obj, str) and args:
        items = list(args[0])
        if sum(_size(i) for i in items) + len(obj) * len(items) > MAX_SIZE:
            raise ValueError("that join makes something too big for a bot")
        return obj.join(items)
    if name == "replace" and isinstance(obj, str) and len(args) >= 2:
        old, new = args[0], args[1]
        n = obj.count(old) if old else len(obj) + 1
        if len(obj) + n * max(_size(new) - _size(old), 0) > MAX_SIZE:
            raise ValueError("that replace makes something too big for a bot")
    return getattr(obj, name)(*args)


def _guard_lshift(x, y):
    if isinstance(y, int) and y > 2000:
        raise ValueError("that shift is too big for a bot")
    return x << y


class _Namespace:
    """A read-only bag of functions (students can't assign attributes anyway)."""
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _fresh_modules():
    rng = random.Random()
    return {"math": _Namespace(**{n: getattr(math, n) for n in dir(math)
                                  if not n.startswith("_") and n not in _MATH_SKIP}),
            "random": _Namespace(**{n: getattr(rng, n) for n in _RANDOM_FUNCS})}


def _safe_builtins(mods):
    import builtins as B
    names = ["abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "int",
             "isinstance", "len", "list", "map", "max", "min", "print", "reversed", "round", "set",
             "sorted", "str", "sum", "tuple", "zip", "Exception", "ValueError", "ZeroDivisionError",
             "KeyError", "IndexError", "TypeError", "ArithmeticError", "True", "False", "None"]
    sb = {n: getattr(B, n) for n in names}
    sb["range"] = _guard_range
    sb["pow"] = _guard_pow

    def _import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in mods:
            return mods[name]
        raise ImportError(f"import {name} isn't allowed in a bot (only math and random)")
    sb["__import__"] = _import
    return sb


def _rewrite_tree(tree):
    """x ** y -> _guard_pow(x, y), x * y -> _guard_mul(x, y), x << y -> _guard_lshift(x, y),
    including augmented assignments (x *= y)."""
    import ast
    fn = {ast.Pow: "_guard_pow", ast.Mult: "_guard_mul", ast.LShift: "_guard_lshift",
          ast.Add: "_guard_add", ast.Mod: "_guard_mod"}

    class R(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            f = node.func
            if isinstance(f, ast.Attribute) and f.attr in ("join", "replace") and not node.keywords:
                return ast.copy_location(ast.Call(ast.Name("_guard_method", ast.Load()),
                                                  [f.value, ast.Constant(f.attr)] + node.args, []), node)
            return node

        def visit_BinOp(self, node):
            self.generic_visit(node)
            f = fn.get(type(node.op))
            if f is None:
                return node
            return ast.copy_location(ast.Call(ast.Name(f, ast.Load()), [node.left, node.right], []), node)

        def visit_AugAssign(self, node):
            self.generic_visit(node)
            f = fn.get(type(node.op))
            if f is None:
                return node
            import copy as _c
            load = _c.deepcopy(node.target)
            for n in ast.walk(load):
                if hasattr(n, "ctx"):
                    n.ctx = ast.Load()
            call = ast.Call(ast.Name(f, ast.Load()), [load, node.value], [])
            return ast.copy_location(ast.Assign([node.target], call), node)
    tree = R().visit(tree)
    ast.fix_missing_locations(tree)
    return tree


def code_problems(code):
    """Refuse anything beyond plain Python math before it runs. Returns a list of problems; [] = OK."""
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error on line {e.lineno}: {e.msg}"]
    problems = []
    for node in ast.walk(tree):
        ln = getattr(node, "lineno", "?")
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name not in ALLOWED_IMPORTS or (a.asname or "").startswith("_"):
                    problems.append(f"line {ln}: `import {a.name}` isn't allowed (only math and random)")
        elif isinstance(node, ast.ImportFrom):
            if node.module not in ALLOWED_IMPORTS or node.level:
                problems.append(f"line {ln}: `from {node.module} import ...` isn't allowed (only math and random)")
            for a in node.names:
                if a.name == "*" or a.name not in SAFE_ATTRS:
                    problems.append(f"line {ln}: `from {node.module} import {a.name}` isn't allowed")
        elif isinstance(node, ast.Name) and (node.id in BLOCKED_NAMES or (node.id.startswith("_") and node.id != "_")):
            problems.append(f"line {ln}: `{node.id}` isn't allowed in a bot")
        elif isinstance(node, ast.Attribute):
            if not isinstance(node.ctx, ast.Load):
                problems.append(f"line {ln}: bots can't change `.{node.attr}` (use a dictionary instead)")
            elif node.attr not in SAFE_ATTRS:
                problems.append(f"line {ln}: `.{node.attr}` isn't allowed in a bot")
        elif isinstance(node, ast.ExceptHandler) and node.type is None:
            problems.append(f"line {ln}: a bare `except:` isn't allowed; name the error, e.g. `except ZeroDivisionError:`")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("_"):
            problems.append(f"line {ln}: function names can't start with _ (`{node.name}`)")
        elif isinstance(node, ast.arg) and node.arg.startswith("_") and node.arg != "_":
            problems.append(f"line {ln}: names starting with _ aren't allowed (`{node.arg}`)")
        elif isinstance(node, ast.keyword) and (node.arg or "").startswith("_"):
            problems.append(f"line {ln}: names starting with _ aren't allowed (`{node.arg}`)")
        elif isinstance(node, ast.FormattedValue) and node.format_spec is not None:
            spec = node.format_spec
            parts = spec.values if isinstance(spec, ast.JoinedStr) else [spec]
            text = "".join(str(p.value) for p in parts if isinstance(p, ast.Constant))
            import re as _re
            if any(not isinstance(p, ast.Constant) for p in parts) or any(len(d) > 2 for d in _re.findall(r"\d+", text)):
                problems.append(f"line {ln}: that f-string format is too fancy for a bot (keep it like {{x:.2f}})")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            problems.append(f"line {ln}: `{type(node).__name__.lower()}` isn't allowed in a bot (use me['memory'])")
        elif isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.Await, ast.With, ast.AsyncWith)):
            problems.append(f"line {ln}: `{type(node).__name__}` isn't allowed in a bot")
    for node in tree.body:          # top level: only imports, functions, simple constants
        if not isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.Assign, ast.AnnAssign, ast.Expr)):
            problems.append(f"line {node.lineno}: only functions, imports and constants can be at the top of a bot file")
        elif isinstance(node, ast.Expr) and not isinstance(node.value, ast.Constant):
            problems.append(f"line {node.lineno}: only functions, imports and constants can be at the top of a bot file")
    return problems


def sandbox_exec(code, filename="<bot>"):
    """Check, rewrite and run student code in its own sandbox namespace (with a time limit).
    Returns the namespace. Raises ValueError with the first problem if the code isn't allowed."""
    import ast
    problems = code_problems(code)
    if problems:
        raise ValueError(problems[0])
    tree = _rewrite_tree(ast.parse(code))
    mods = _fresh_modules()
    ns = {"__builtins__": _safe_builtins(mods), "__name__": "bot",
          "_guard_pow": _guard_pow, "_guard_mul": _guard_mul, "_guard_lshift": _guard_lshift,
          "_guard_add": _guard_add, "_guard_mod": _guard_mod, "_guard_method": _guard_method}
    with _time_limit(0.5):
        exec(compile(tree, filename, "exec"), ns)
    return ns


def load_bot_file(path):
    """Load one student's .py file in the sandbox. Returns a Bot or None (with a message)."""
    import types
    name = os.path.splitext(os.path.basename(path))[0]
    try:
        with open(path) as f:
            code = f.read()
        ns = sandbox_exec(code, path)
    except _Timeout:
        print(f"  [skip] {name}: the file takes too long to load (a loop outside step()?)")
        return None
    except Exception as e:
        print(f"  [skip] {name}: {e if isinstance(e, ValueError) else friendly_error(e)}")
        return None
    if not isinstance(ns.get("step"), types.FunctionType):
        print(f"  [skip] {name}: no step() function found")
        return None
    shown = ns.get("NAME", name)
    if not isinstance(shown, str) or not shown.strip() or shown.strip().upper() == "VIRUS":
        shown = name
    color = ns.get("COLOR")
    bot = Bot(shown.strip()[:30], ns["step"], color if isinstance(color, str) else None)
    bot.source = code
    bot.file_key = name
    return bot


def load_bots(folder):
    """Load every .py file in a folder (e.g. a shared Google Drive folder)."""
    bots = []
    for path in sorted(glob.glob(os.path.join(folder, "*.py"))):
        if os.path.basename(path).startswith("_"):
            continue  # e.g. _example.py
        b = load_bot_file(path)
        if b is not None:
            bots.append(b)
    seen = {}                    # NAME can't be used to take over someone else's bot
    for b in bots:
        if b.name in seen:
            b.name = f"{b.name} ({getattr(b, 'file_key', '?')})"[:40]
        seen[b.name] = b
    print(f"Loaded {len(bots)} bots from {folder}")
    return bots


def load_bots_from_table(df, name_col="Name", code_col="Code"):
    """Load bots from a table, e.g. Google Form responses (one row per submission).
    If a student submits several times, their LATEST submission is used."""
    import tempfile
    latest = {}
    for _, row in df.iterrows():
        name = str(row[name_col]).strip().replace(" ", "_")
        latest[name] = str(row[code_col])
    folder = tempfile.mkdtemp()
    for name, code in latest.items():
        with open(os.path.join(folder, f"{name}.py"), "w") as f:
            f.write(code)
    return load_bots(folder)


# ----------------------------------------------------------------- safety
class _Timeout(BaseException):       # BaseException: a student's `except Exception:` can't swallow it
    pass


def _alarm(signum, frame):
    raise _Timeout()


class _time_limit:
    """Raise _Timeout after `seconds`, and keep raising it every `seconds` until the block ends,
    so code that catches it (or loops again in a `finally:`) still gets stopped."""
    def __init__(self, seconds):
        self.seconds = seconds

    def __enter__(self):
        self.on = _can_use_alarm()
        if self.on:
            self.old = signal.signal(signal.SIGALRM, _alarm)
            signal.setitimer(signal.ITIMER_REAL, self.seconds, self.seconds)

    def __exit__(self, *exc):
        if self.on:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, self.old)
        return False


def _can_use_alarm():
    try:
        return hasattr(signal, "setitimer") and signal.getsignal(signal.SIGALRM) is not None
    except Exception:
        return False


def memory_size(obj, limit=200_000):
    """How much a bot keeps in me['memory']: items + characters (stops counting past `limit`)."""
    total, stack, seen = 0, [obj], 0
    while stack and total <= limit and seen <= 50_000:
        x = stack.pop()
        seen += 1
        if isinstance(x, (str, bytes)):
            total += len(x)
        elif isinstance(x, dict):
            total += len(x)
            stack.extend(x.keys()); stack.extend(x.values())
        elif isinstance(x, (list, tuple, set)):
            total += len(x)
            stack.extend(x)
    return total


def _too_big(obj, limit=200_000):
    """Roughly how much a bot keeps in memory: count items and characters, stopping early."""
    total, stack, seen = 0, [obj], 0
    while stack:
        x = stack.pop()
        seen += 1
        if seen > 50_000:
            return True
        if isinstance(x, (str, bytes)):
            total += len(x)
        elif isinstance(x, dict):
            total += len(x)
            stack.extend(x.keys()); stack.extend(x.values())
        elif isinstance(x, (list, tuple, set)):
            total += len(x)
            stack.extend(x)
        if total > limit:
            return True
    return False


def _safe_call(bot, me, neighbors, target, obstacles=()):
    """Call a student's step() with a time limit; check the answer."""
    with _time_limit(TIME_LIMIT):
        args = [dict(me), [dict(n) for n in neighbors],
                None if target is None else dict(target)]
        if bot.wants_obstacles:
            args.append([{"x": ox, "y": oy, "r": r,
                          "dist": math.hypot(me["x"] - ox, me["y"] - oy) - r}
                         for (ox, oy, r) in obstacles])
        t0 = time.perf_counter()
        out = bot.func(*args)
        dt = time.perf_counter() - t0
    bot.cpu = dt if getattr(bot, "cpu", None) is None else 0.9 * bot.cpu + 0.1 * dt   # LeetCode-style runtime
    if isinstance(getattr(bot, "memory", None), dict):
        bot.mem = memory_size(bot.memory)
    if isinstance(getattr(bot, "memory", None), dict) and _too_big(bot.memory):
        bot.memory.clear()
        raise ValueError("me['memory'] got too big, so it was emptied (keep it to a few numbers or short lists)")
    if out is None:
        raise ValueError("step() returned None. Did you forget `return vx, vy, color`? "
                         "(Or is your return indented inside a loop or an if, so it's skipped?)")
    sig = None
    grab = None
    try:
        if len(out) == 4:
            vx, vy, sig, grab = out
        elif len(out) == 3:
            vx, vy, sig = out
        else:
            vx, vy = out
        vx, vy = float(vx), float(vy)
    except Exception:
        raise ValueError(f"step() must return (vx, vy), (vx, vy, color) or (vx, vy, color, grab), got {out!r}")
    if grab is not None and not isinstance(grab, bool):
        raise ValueError(f"grab (the 4th value) must be True or False, got {grab!r}")
    bot.last_grab = grab
    if math.isnan(vx) or math.isnan(vy):
        raise ValueError("step() returned NaN (did you divide by zero?)")
    if math.isinf(vx) or math.isinf(vy):
        raise ValueError("step() returned an infinite speed (did you divide by something tiny?)")
    if sig is not None and sig not in SIGNALS:
        raise ValueError(f"color (the 3rd value) must be a number 0-4 "
                         f"(0 off, 1 red, 2 blue, 3 green, 4 yellow), got {sig!r}")
    return vx, vy, sig


def friendly_error(e):
    """Turn a student's exception into a short message a beginner can act on (with the line number)."""
    import traceback
    line = ""
    for fr in reversed(traceback.extract_tb(e.__traceback__)):
        if not fr.filename.endswith(("swarm_harness.py", "swarm_live.py")):
            line = f" (line {fr.lineno})" if fr.filename.startswith("<") or fr.filename.endswith(".py") else ""
            break
    if isinstance(e, KeyError):
        return (f"KeyError {e}{line}: there's no {e} in that dictionary. "
                "me and each neighbor have: name, x, y, vx, vy (neighbors also: dist, signal). Check the spelling.")
    if isinstance(e, UnboundLocalError):
        return (f"{e}{line}. A variable was used before it got a value: "
                "does every if / elif / else branch set it?")
    if isinstance(e, ZeroDivisionError):
        return f"ZeroDivisionError{line}: you divided by zero (by len() of an empty list?)"
    return f"{type(e).__name__}{line}: {e}"


def package_source(func, entry="step"):
    """The code to submit for `func`: `import math, random`, any helper functions and simple
    constants it uses from the notebook, then the function itself (renamed to `entry` if needed)."""
    import inspect, types
    def names_in(code):
        out = set(code.co_names)
        for c in code.co_consts:
            if isinstance(c, types.CodeType):
                out |= names_in(c)
        return out
    helpers, consts, seen = [], [], {func.__name__}
    def visit(f):
        g = f.__globals__
        for n in sorted(names_in(f.__code__)):
            if n in seen or n not in g or n.startswith("_"):
                continue
            v = g[n]
            if isinstance(v, types.FunctionType) and v.__module__ == func.__module__:
                seen.add(n)
                visit(v)
                helpers.append(inspect.getsource(v))
            elif isinstance(v, (int, float, str, bool, tuple, list, dict)) and n not in ("MY_NAME", "SUBMIT_FOLDER"):
                seen.add(n)
                consts.append(f"{n} = {v!r}")
    visit(func)
    src = inspect.getsource(func)
    parts = ["import math, random"] + consts + helpers + [src]
    if func.__name__ != entry:
        parts.append(f"{entry} = {func.__name__}")
    return "\n\n".join(p.strip("\n") for p in parts) + "\n"


# What a bot can read in the open-world course: me["course"]  (the summit is NOT on the map: follow the smell)
COURSE_MAP = {"star": {"x": 30.0, "y": 85.0},
              "cones": [{"x": 35.0, "y": 15.0}, {"x": 50.0, "y": 30.0}, {"x": 65.0, "y": 15.0}, {"x": 80.0, "y": 30.0}],
              "keyhole": {"x": 50.0, "y": 55.0, "door": {"x": 60.0, "y": 55.0}},
              "drop_zone": {"x": 90.0, "y": 50.0}}
COURSE_BADGES = ["rainbow", "star", "slalom", "keyhole", "summit", "teamwork", "hunter"]

_EXTRA = {"memory": {}, "scent": 0.3, "holding": None, "badges": [], "course": COURSE_MAP,
          "cargo": [{"name": "crate_1", "x": 55.0, "y": 50.0, "weight": 2, "holders": 1,
                     "dist": 4.0, "delivered": False}],
          "waypoints": [{"x": 30.0, "y": 80.0}, {"x": 70.0, "y": 80.0}, {"x": 85.0, "y": 40.0}]}


def check_bot(func, verbose=True, with_target_only=False):
    """Run a bot through a few test situations before it joins the swarm.
    Students can call this on their own step() function."""
    tests = {
        "alone, no target": ({"name": "me", "x": 50, "y": 50, "vx": 0, "vy": 0, "status": "ok", "signal": 0, **_EXTRA}, [], None),
        "alone, with target": ({"name": "me", "x": 50, "y": 50, "vx": 1, "vy": 0, "status": "ok", "signal": 0, **_EXTRA}, [], {"x": 80, "y": 80}),
        "one neighbor on top of me": ({"name": "me", "x": 50, "y": 50, "vx": 0, "vy": 0, "status": "ok", "signal": 0, **_EXTRA},
                                      [{"name": "n", "x": 50, "y": 50, "vx": 0, "vy": 0, "dist": 0.0, "status": "ok", "signal": 1, "scent": 0.2, "share": None}],
                                      {"x": 80, "y": 80}),
        "crowd": ({"name": "me", "x": 50, "y": 50, "vx": 0.5, "vy": 0.5, "status": "ok", "signal": 2, **_EXTRA},
                  [{"name": f"n{i}", "x": 50 + math.cos(i), "y": 50 + math.sin(i),
                    "vx": 1, "vy": 0, "dist": 1.0, "status": ["ok", "frozen", "slowed"][i % 3],
                    "signal": i % 5, "scent": 0.1 * i,
                    "share": {"x": 40.0, "y": 40.0, "scent": 0.5} if i % 2 else None}
                   for i in range(8)] + [{"name": "VIRUS", "x": 53, "y": 50, "vx": 1, "vy": 0,
                                          "dist": 3.0, "status": "ok", "signal": 0, "scent": 0.0, "share": None}],
                  {"x": 10, "y": 10}),
    }
    bot = Bot("test", func)
    ok = True
    for label, (me, nb, tg) in tests.items():
        if with_target_only and tg is None:
            continue
        try:
            vx, vy, sig = _safe_call(bot, me, nb, tg)
            speed = math.hypot(vx, vy)
            note = "" if speed <= MAX_SPEED else f"  (will be slowed to {MAX_SPEED})"
            if verbose:
                sig_txt = "" if sig is None else f"  color={sig} ({SIGNALS[sig]})"
                print(f"  PASS  {label:28s} -> ({vx:.2f}, {vy:.2f}){sig_txt}{note}")
        except _Timeout:
            ok = False
            if verbose:
                print(f"  FAIL  {label:28s} -> took too long (infinite loop?)")
        except Exception as e:
            ok = False
            if verbose:
                print(f"  FAIL  {label:28s} -> {type(e).__name__}: {e}")
    if verbose:
        print("Ready to join the swarm!" if ok else "Fix the FAILs before submitting.")
    return ok


# ----------------------------------------------------------------- simulation
def _clamp(vx, vy, limit):
    s = math.hypot(vx, vy)
    if s > limit:
        return vx / s * limit, vy / s * limit
    return vx, vy


def run(bots, mission="free", steps=300, seed=0, start="left", verbose=True):
    """Run all bots together. Returns a pandas DataFrame log (one row per bot per step)."""
    rng = random.Random(seed)
    m = MISSIONS[mission]
    target = None if m["target"] is None else {"x": m["target"][0], "y": m["target"][1]}
    obstacles = m["obstacles"]
    fx, fy = m["flow"]

    waypoints = [{"x": float(x), "y": float(y)} for (x, y) in m.get("waypoints", [])]
    peak = best_peak(mission)
    for b in bots:
        b.errors, b.alive, b.last_error, b.reached = 0, True, "", None
        b.memory, b.wp, b.signal = {}, 0, 0
        if start == "left":
            b.x, b.y = rng.uniform(3, 25), rng.uniform(15, 85)
        else:
            b.x, b.y = rng.uniform(5, 95), rng.uniform(5, 95)
        ang = rng.uniform(0, 2 * math.pi)
        b.vx, b.vy = math.cos(ang), math.sin(ang)

    rows = []
    for t in range(steps):
        snapshot = [(b.name, b.x, b.y, b.vx, b.vy, b.signal) for b in bots]
        smell = {b.name: scent_at(mission, b.x, b.y) for b in bots}
        shared = {b.name: _share_of(b) for b in bots}
        desired = []
        for b in bots:
            if not b.alive:
                desired.append((b.vx * 0.9, b.vy * 0.9))  # switched-off bots drift
                continue
            me = {"name": b.name, "x": b.x, "y": b.y, "vx": b.vx, "vy": b.vy, "status": "ok",
                  "signal": b.signal, "memory": b.memory, "scent": smell[b.name],
                  "holding": None, "cargo": [],
                  "waypoints": [dict(w) for w in waypoints]}
            nbrs = []
            for (n, x, y, vx, vy, sg) in snapshot:
                if n == b.name:
                    continue
                d = math.hypot(x - b.x, y - b.y)
                if d <= SENSE_RADIUS:
                    nbrs.append({"name": n, "x": x, "y": y, "vx": vx, "vy": vy, "dist": d, "status": "ok",
                                 "signal": sg, "scent": smell[n], "share": shared[n]})
            try:
                vx_, vy_, sig = _safe_call(b, me, nbrs, target, obstacles)
                if sig is not None:
                    b.signal = sig
                desired.append((vx_, vy_))
            except _Timeout:
                b.errors += 1
                b.last_error = "took too long (infinite loop?)"
                desired.append((b.vx, b.vy))
            except Exception as e:
                b.errors += 1
                b.last_error = friendly_error(e)
                desired.append((b.vx, b.vy))
            if b.alive and b.errors >= MAX_ERRORS:
                b.alive = False
                if verbose:
                    print(f"  t={t:3d}  {b.name} switched off after {MAX_ERRORS} errors: {b.last_error}")

        for b, (vx, vy) in zip(bots, desired):
            vx, vy = _clamp(vx, vy, MAX_SPEED)
            b.vx, b.vy = vx, vy
            nx = b.x + vx + fx + rng.gauss(0, JIGGLE)    # tiny Brownian jiggle
            ny = b.y + vy + fy + rng.gauss(0, JIGGLE)
            # walls bounce
            if nx < 0 or nx > WORLD:
                b.vx = -b.vx
                nx = min(max(nx, 0), WORLD)
            if ny < 0 or ny > WORLD:
                b.vy = -b.vy
                ny = min(max(ny, 0), WORLD)
            # obstacles push you back out to their surface
            hit = False
            for (ox, oy, r) in obstacles:
                d = math.hypot(nx - ox, ny - oy)
                if d < r:
                    hit = True
                    if d == 0:
                        nx, ny = ox + r, oy
                    else:
                        nx, ny = ox + (nx - ox) / d * r, oy + (ny - oy) / d * r
            b.x, b.y = nx, ny
            at_target = False
            if target is not None and math.hypot(b.x - target["x"], b.y - target["y"]) < 5:
                at_target = True
            if waypoints:
                if b.wp < len(waypoints) and math.hypot(b.x - waypoints[b.wp]["x"], b.y - waypoints[b.wp]["y"]) < 4:
                    b.wp += 1
                at_target = b.wp >= len(waypoints)
            if peak is not None and math.hypot(b.x - peak[0], b.y - peak[1]) < 6:
                at_target = True
            if at_target and b.reached is None:
                b.reached = t
            rows.append(dict(t=t, name=b.name, x=b.x, y=b.y, vx=b.vx, vy=b.vy, signal=b.signal,
                             scent=scent_at(mission, b.x, b.y), waypoint=b.wp,
                             alive=b.alive, hit_obstacle=hit, at_target=at_target))
    log = pd.DataFrame(rows)
    log.attrs["mission"] = mission
    if verbose:
        print(scoreboard(bots, log).to_string(index=False))
    return log


def scoreboard(bots, log):
    """One row per bot: did it reach the target, how fast, errors, obstacle hits."""
    hits = log.groupby("name")["hit_obstacle"].sum()
    out = []
    for b in bots:
        out.append(dict(bot=b.name,
                        status="ok" if b.alive else "OFF",
                        reached_target_at=b.reached if b.reached is not None else "-",
                        obstacle_hits=int(hits.get(b.name, 0)),
                        last_error=b.last_error[:60]))
    df = pd.DataFrame(out)
    return df


def peak_summary(log):
    """Hills/food: which scent peak each bot ended up nearest to (and how many got the best one)."""
    mission = log.attrs.get("mission")
    peaks = MISSIONS[mission].get("scent", [])
    last = log[log.t == log.t.max()]
    def nearest(r):
        i = min(range(len(peaks)), key=lambda k: math.hypot(r.x - peaks[k][0], r.y - peaks[k][1]))
        d = math.hypot(r.x - peaks[i][0], r.y - peaks[i][1])
        return f"peak {i} (height {peaks[i][2]})" if d < 2 * peaks[i][3] else "wandering"
    return last.apply(nearest, axis=1).value_counts()


def alignment(log):
    """Per time step: 1 = everyone moving the same direction, 0 = chaos."""
    def _a(g):
        s = np.hypot(g.vx, g.vy).replace(0, np.nan)
        ux, uy = (g.vx / s).mean(), (g.vy / s).mean()
        return math.hypot(ux, uy)
    return log.groupby("t").apply(_a, include_groups=False)


# ----------------------------------------------------------------- drawing
def animate(bots, log, path=None, every=2, fps=20, trail=8):
    """Make an animation. In Colab: `from IPython.display import HTML; HTML(anim.to_jshtml())`
    or pass path='swarm.mp4' to save a video."""
    import matplotlib.pyplot as plt
    from matplotlib import animation
    from matplotlib.patches import Circle

    m = MISSIONS[log.attrs.get("mission", "free")]
    names = [b.name for b in bots]
    cmap = plt.get_cmap("tab20")
    colors = {b.name: (b.color or cmap(i % 20)) for i, b in enumerate(bots)}
    T = log.t.max() + 1
    X = log.pivot(index="t", columns="name", values="x")[names].values
    Y = log.pivot(index="t", columns="name", values="y")[names].values
    A = log.pivot(index="t", columns="name", values="alive")[names].values

    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=100)
    ax.set_xlim(0, WORLD); ax.set_ylim(0, WORLD); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor("#fbeff0" if log.attrs.get("mission") == "deliver" else "#f4f6fa")
    if m.get("scent"):
        gx, gy = np.meshgrid(np.linspace(0, WORLD, 120), np.linspace(0, WORLD, 120))
        gz = np.vectorize(lambda x, y: scent_at(log.attrs.get("mission"), x, y))(gx, gy)
        ax.contourf(gx, gy, gz, levels=12, cmap="YlOrBr", alpha=0.55, zorder=0)
        ax.contour(gx, gy, gz, levels=12, colors="#b08850", linewidths=0.4, alpha=0.6, zorder=0)
    for i, (wx, wy) in enumerate(m.get("waypoints", [])):
        ax.add_patch(Circle((wx, wy), 4, fill=False, ec="#2a6f97", lw=1.5, zorder=1))
        ax.text(wx, wy, str(i + 1), ha="center", va="center", color="#2a6f97", fontsize=10, weight="bold", zorder=1)
    for (ox, oy, r) in m["obstacles"]:
        ax.add_patch(Circle((ox, oy), r, color="#b9c2d0", zorder=1))
    if m["target"] is not None:
        ax.add_patch(Circle(m["target"], 5, color="#e4572e", alpha=0.35, zorder=1))
        ax.plot(*m["target"], marker="*", color="#e4572e", ms=16, zorder=2)
    if m["flow"] != (0.0, 0.0):
        for yy in (12, 50, 88):
            ax.annotate("", xy=(8, yy), xytext=(20, yy),
                        arrowprops=dict(arrowstyle="->", color="#c9a0a6", lw=1.5))
        ax.text(14, 94, "blood flow", ha="center", color="#a0757b", fontsize=9)

    trails = [ax.plot([], [], "-", lw=1, color=colors[n], alpha=0.5, zorder=2)[0] for n in names]
    dots = ax.scatter(X[0], Y[0], s=60, c=[colors[n] for n in names], edgecolors="k", lw=0.5, zorder=3)
    labels = [ax.text(0, 0, n, fontsize=6.5, zorder=4) for n in names]
    title = ax.set_title("")

    frames = range(0, T, every)

    def update(t):
        for i, n in enumerate(names):
            lo = max(0, t - trail * every)
            trails[i].set_data(X[lo:t + 1, i], Y[lo:t + 1, i])
            labels[i].set_position((X[t, i] + 1.2, Y[t, i] + 1.2))
        dots.set_offsets(np.c_[X[t], Y[t]])
        dots.set_facecolors([colors[n] if A[t, i] else "#9a9a9a" for i, n in enumerate(names)])
        title.set_text(f"Mission: {log.attrs.get('mission')}   t = {t}")
        return trails + [dots, title] + labels

    fig.tight_layout()
    anim = animation.FuncAnimation(fig, update, frames=frames, interval=1000 / fps, blit=False)
    if path:
        anim.save(path, fps=fps, dpi=100)
        plt.close(fig)
    return anim


# ------------------------------------------------------------------ results, LeetCode-style
def show_results(folder, my_name):
    """Print MY rank, speed, steadiness, runtime and memory for every task so far
    (from the files the instructor's laptop writes into the class folder)."""
    import pandas as pd
    folder = os.path.expanduser(folder)
    frames = []
    for f in ("_results.csv", "_detector_results.csv"):
        p = os.path.join(folder, f)
        if os.path.exists(p):
            try:
                frames.append(pd.read_csv(p))
            except Exception:
                pass
    if not frames:
        print("No results yet: they appear once your bot has been on the projector for a bit.")
        return
    df = pd.concat(frames, ignore_index=True)
    me = df[df.name.astype(str).str.strip().str.lower() == my_name.strip().lower()]
    if me.empty:
        print(f"No results for '{my_name}' yet. Is MY_NAME exactly what you submitted with?")
        return
    print(f"Results for {my_name}\n")
    for task, g in df.groupby("task", sort=False):
        mine = me[me.task == task]
        if mine.empty:
            continue
        r = mine.iloc[0]
        ranked = g[g["rank"].notna()]
        n = len(ranked)
        print(f"■ {task}")
        if "error" in r and isinstance(r.get("error"), str):
            print(f"    needs fixing: {r['error']}")
        elif pd.isna(r["rank"]):
            print(f"    not passing yet ({n} classmates have)")
        else:
            bits = [f"rank {int(r['rank'])} / {n}"]
            if pd.notna(r.get("seconds")) and task != "virus detector":
                bits.append(f"solved in {r['seconds']:.1f} s")
            if pd.notna(r.get("steady_pct")):
                bits.append(f"steady {int(r['steady_pct'])}%")
            if pd.notna(r.get("badges")):
                bits.append(f"{int(r['badges'])}/7 badges")
            if pd.notna(r.get("score")):
                bits.append(f"score {r['score']:.2f} (recall {int(r['recall_pct'])}%, precision {int(r['precision_pct'])}%)")
            print("    " + "   ".join(bits))
            extra = []
            if pd.notna(r.get("runtime_us")):
                b = r.get("runtime_beats_pct")
                extra.append(f"runtime {r['runtime_us']:.1f} µs" + (f" (beats {int(b)}%)" if pd.notna(b) else ""))
            if pd.notna(r.get("memory")) and task.startswith("challenge"):
                b = r.get("memory_beats_pct")
                extra.append(f"memory {int(r['memory'])} items" + (f" (beats {int(b)}%)" if pd.notna(b) else ""))
            if extra:
                print("    " + "   ".join(extra))
        top = ranked.sort_values("rank").head(3).name.tolist()
        if top:
            print("    top 3: " + ", ".join(map(str, top)))
    print("\n(beats X% = faster / smaller than X% of classmates who passed. Runtime is per call of your function.)")
