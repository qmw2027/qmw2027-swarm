# QMW Nanobot Swarm: class repo 🦠

This repo **is** the swarm. Every file in `bots/` is one student's nanobot. When your pull request is merged, your bot appears on the projector within about 20 seconds.

You'll do this the way real software teams work: **branch → commit → pull request → automatic checks → code review → merge.** All of it happens in your web browser; no terminal needed.

## Your first pull request (about 15 minutes)

1. **Make a branch.** On this repo's page, click the branch dropdown (it says `main`), type `yourname-bot`, and click **Create branch**.
   *A branch is your own copy to work on, so you don't change `main` (the live swarm) by accident.*
2. **Add your bot.** In the `bots/` folder, click **Add file → Create new file**. Name it **exactly your GitHub username**: `bots/<your-username>.py`. Paste in your `step` function from Colab (start from `bots/_example.py` if you need to). Set `NAME = "..."` to the name you want shown on the projector.
3. **Commit.** Click **Commit changes…**. Write a message that says *what* you did, e.g. `Add separation rule`. Commit to your branch, not to `main`.
4. **Open a pull request.** Click **Compare & pull request**. Fill in the template: what your bot does.
5. **Wait for the robot.** ✅ or ❌ appears next to **Check bot**. Click **Details** to see which `check_bot` test failed. Fix the file on your branch and commit again; the check re-runs on its own.
6. **Ask your partner for a review.** In the right sidebar, under **Reviewers**, add your partner's username.
7. **Review your partner's PR.** Open their PR → **Files changed** → click `+` on a line to comment → **Review changes** → *Approve* or *Request changes*. Leave one kind thing and one suggestion.
8. **Merge!** Once the check is ✅ and your partner has approved, click **Merge pull request**. Watch the projector. 🎉

## Updating your bot later
Same branch, new commit → the check re-runs → get a review → merge. Each merge is a new version of your bot in the live swarm.

## Rules
- Only ever change **your own** file. (The robot check enforces this.)
- Never commit straight to `main`.
- During the **live Virus session**, the instructor may allow "hotfix" merges without a review. Real teams do this in emergencies too, and then review afterward.

## Vocabulary
| word | meaning |
|---|---|
| **commit** | a saved snapshot of your changes, with a message |
| **branch** | a parallel version of the repo you can change safely |
| **pull request (PR)** | "please pull my branch's changes into `main`": a place for checks and discussion |
| **CI / checks** | robots that test every PR automatically (here: `check_bot`) |
| **review** | a teammate reads your code: approve, or request changes |
| **merge** | your changes join `main`, and your bot joins the swarm |
| **merge conflict** | two people changed the same lines; git needs a human to decide |
