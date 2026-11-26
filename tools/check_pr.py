"""Run by GitHub Actions on every pull request (and runnable by hand).

Checks that:
  1. the PR only changes your own files: bots/<your GitHub username>.py,
     analysis/<username>/..., or class_strategies.md (merge-conflict exercise)
  2. that file loads and has a step() function
  3. step() passes every check_bot test

Usage: python tools/check_pr.py <github-username> <changed file> [<changed file> ...]
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import swarm_harness as sh

def main():
    author, files = sys.argv[1].lower(), [f for f in sys.argv[2:] if f.strip()]
    bot_file = f"bots/{author}.py"
    allowed = lambda f: (f.lower() == bot_file
                         or f.lower().startswith(f"analysis/{author}/")
                         or f == "class_strategies.md")
    bad = [f for f in files if not allowed(f)]
    if bad:
        print("❌ This PR changes files you shouldn't touch:")
        for f in bad:
            print(f"     {f}")
        print(f"   You can change: {bot_file}, anything in analysis/{author}/, and class_strategies.md")
        sys.exit(1)
    mine = [f for f in files if f.lower() == bot_file]
    if not mine:
        if any(f.startswith("bots/") for f in files) or not files:
            print(f"❌ Your bot file must be named exactly after your GitHub username: {bot_file}")
            sys.exit(1)
        print("✅ No bot changes in this PR; nothing to test.")
        sys.exit(0)
    path = mine[0]
    if not os.path.exists(path):
        print(f"ℹ️  {path} was deleted in this PR. Your bot will leave the swarm.")
        sys.exit(0)
    problems = sh.code_problems(open(path).read())
    if problems:
        print("❌ Your bot uses something that isn't allowed:")
        for pr in problems:
            print("     " + pr)
        sys.exit(1)
    bot = sh.load_bot_file(path)
    if bot is None:
        print(f"❌ {path} couldn't be loaded (see the error above).")
        sys.exit(1)
    print(f"Testing {path} (shows up as '{bot.name}') ...")
    ok = sh.check_bot(bot.func)
    print("✅ All checks passed. Ask your partner for a review!" if ok else "❌ Fix the problems above, commit again, and the checks will re-run.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
