"""Draws the Stage 1 pictures.  Run:  python draw.py"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.cm import ScalarMappable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "stage1"))
from gridworld import GRID, GridWorld

GAMMA = 0.95
BG, INK, MUTED, GREY = "#ffffff", "#191919", "#666666", "#c4c4c4"
plt.rcParams.update({"font.family": "sans-serif", "text.color": INK,
                     "figure.facecolor": BG, "axes.facecolor": BG})
BLUES = LinearSegmentedColormap.from_list("b", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("d", ["#dc3c3d", "#efefef", "#257de0"])
env = GridWorld()
nS, nA = env.n_states, env.n_actions


def passes(n):
    """V before any pass, then after each of n passes."""
    out = [np.zeros(nS)]
    for _ in range(n):
        out.append((env.R + GAMMA * env.P @ out[-1]).max(axis=1))
    return out


def boxes(ax, x, y, z, dx, dy, dz, colors, edge="#19191940", lw=0.3):
    """3D boxes whose top keeps the true colour; the sides are darker."""
    faces = []
    for c in colors:
        c = np.array(to_rgb(c))
        faces += [c, c, c * 0.88, c * 0.88, c * 0.72, c * 0.72]
    ax.bar3d(x, y, z, dx, dy, dz, color=faces, shade=False, edgecolor=edge, linewidth=lw)


def scene(fig, rect, elev, azim, size, zoom):
    ax = fig.add_axes(rect, projection="3d")
    ax.patch.set_alpha(0)
    ax.set_proj_type("ortho")
    ax.view_init(elev=elev, azim=azim)
    ax.set(xlim=(0, size[0]), ylim=(0, size[1]), zlim=(0, size[2]))
    ax.set_box_aspect(size, zoom=zoom)
    ax.set_axis_off()
    return ax


def matrices():
    """Pass 2 of value iteration; every number comes from the real code."""
    V = passes(1)[1]
    Q = env.R + GAMMA * env.P @ V
    norm = Normalize(-1, 1)
    fig = plt.figure(figsize=(17, 10))
    fig.text(0.03, 0.945, "Q = R + γ · P @ V,  then  V_new = max of each row", fontsize=22, weight="bold")
    fig.text(0.03, 0.912, "Pass 2 of value iteration. Each row (height) is one of the 21 states; "
             "each column is one of the 4 actions.", fontsize=13, color=MUTED)

    def words(cx, title, shape, note):
        fig.text(cx, 0.855, title, ha="center", fontsize=18, weight="bold")
        fig.text(cx, 0.825, shape, ha="center", fontsize=13, color=MUTED)
        fig.text(cx, 0.119, note, ha="center", va="top", fontsize=12, color=MUTED)

    def sheet(cx, title, shape, M, note, arrows=True):
        M = M.reshape(nS, -1)
        w = M.shape[1]
        ax = scene(fig, [cx - 0.2, 0.13, 0.4, 0.72], 14, -62, (4, 4, 21), 0.98)
        i, j = np.indices(M.shape)
        off = (4 - w) / 2
        boxes(ax, j.ravel() + off, np.zeros(M.size), 20.0 - i.ravel(), .9, .9, .9,
              DIV(norm(M.ravel()))[:, :3])
        if arrows:
            for a in range(nA):
                ax.text(a + 0.45, 0, -0.75, "↑→↓←"[a], ha="center", fontsize=12, color=MUTED)
        words(cx, title, shape, note)

    sheet(0.075, "R", "(21, 4)", env.R, "average reward\nright now")

    ax = scene(fig, [0.13, 0.10, 0.50, 0.76], 14, -62, (26, 21, 21), 0.97)
    s, a, n = np.nonzero(env.P)
    boxes(ax, a * 8.0, n, 20.0 - s, .9, .9, .9, BLUES(env.P[s, a, n])[:, :3])
    for k in range(nA):
        x = k * 8 + 0.45
        ax.plot([x] * 5, [0, 21, 21, 0, 0], [0, 0, 21, 21, 0], color=GREY, lw=1)
        ax.text(x, 0, -1.5, "↑→↓←"[k], ha="center", fontsize=14, color=MUTED)
    words(0.375, "P", "(21, 4, 21)", "4 sheets, one per action. Depth = the 21 possible next states.\n"
          "Coloured cubes are the only non-zero cells: 272 of 1,764")

    sheet(0.665, "V", "(21,)", V, "value of each state\nafter pass 1", arrows=False)
    sheet(0.80, "Q", "(21, 4)", Q, "score of every move\nin every state")
    sheet(0.94, "V_new", "(21,)", Q.max(1), "best score in\neach row of Q", arrows=False)
    for x, txt in [(0.145, "+ γ ·"), (0.61, "@"), (0.735, "="), (0.875, "max →")]:
        fig.text(x, 0.49, txt, fontsize=19, ha="center")
    for rect, cmap, nm, lab in [([0.24, 0.035, 0.27, 0.014], BLUES, Normalize(0, 1), "P: probability"),
                                ([0.62, 0.035, 0.34, 0.014], DIV, norm, "R, V, Q, V_new: red = bad, grey = about 0, blue = good")]:
        cb = fig.colorbar(ScalarMappable(nm, cmap), cax=fig.add_axes(rect), orientation="horizontal")
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=10, labelcolor=MUTED, length=0)
        cb.ax.set_title(lab, fontsize=11, color=MUTED)
    fig.savefig(HERE / "1_matrix_shapes.png", dpi=150)
    plt.close(fig)


def landscape():
    """Height of each square = its value V, after different numbers of passes."""
    hist = passes(26)
    fig = plt.figure(figsize=(16, 11))
    fig.text(0.04, 0.955, "Good news spreads backwards from the goal", fontsize=22, weight="bold")
    fig.text(0.04, 0.925, "Height, colour and number = value V of each square. Values below 0 are drawn flat. "
             "Dark grey squares are walls.", fontsize=13, color=MUTED)
    for k, n in enumerate([0, 1, 2, 4, 8, 26]):
        col, line = k % 3, k // 3
        ax = scene(fig, [-0.02 + 0.33 * col, 0.43 - 0.44 * line, 0.38, 0.47], 58, -78, (5, 5, 1.1), 1.12)
        V = hist[n]
        X, Y, H, C = [], [], [], []
        for r, row in enumerate(GRID):
            for c, ch in enumerate(row):
                X.append(c); Y.append(4 - r)
                if ch == "#":
                    H.append(0.02); C.append("#8a8a8a"); continue
                v = V[env.index[(r, c)]]
                H.append(max(v, 0) + 0.02)
                C.append(GREY if ch in "GX" else BLUES(max(v, 0))[:3])
                text = {"G": "GOAL", "X": "PIT"}.get(ch, f"{v:.2f}")
                if ch == "S":
                    text = "START\n" + text
                ax.text(c + 0.46, 4 - r + (0.72 if ch == "X" else 0.5 if v > 0 else 0.68), H[-1], text, ha="center",
                        va="center", fontsize=11, zorder=100,
                        weight="bold" if ch in "GXS" else "normal",
                        color="white" if v > 0.5 else INK)
        boxes(ax, X, Y, np.zeros(25), .92, .92, H, C, edge="white", lw=0.8)
        title = {0: "Before pass 1: all zeros", 26: "After pass 26: finished"}.get(n, f"After pass {n}")
        fig.text(0.17 + 0.33 * col, 0.875 - 0.44 * line, title, ha="center", fontsize=15, weight="bold")
    fig.savefig(HERE / "2_value_spreading.png", dpi=150)
    plt.close(fig)


def table(ax, M, x0, y0, cmap, norm, fmt="{:.3f}", w=1.0, size=10, bold=None):
    """A matrix as coloured cells with its numbers written inside."""
    for i, row in enumerate(np.atleast_2d(M)):
        for j, v in enumerate(row):
            c = cmap(norm(v))
            ax.add_patch(plt.Rectangle((x0 + j * w, y0 - i - 1), w, 1, facecolor=c,
                                       edgecolor="white", lw=1.5))
            dark = 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2] < 0.55
            ax.text(x0 + (j + 0.5) * w, y0 - i - 0.5, "0" if v == 0 else fmt.format(v),
                    ha="center", va="center", fontsize=size, color="white" if dark else INK,
                    weight="bold" if bold is not None and bold[i, j] else "normal")


def blank(figsize, xlim, ylim):
    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=xlim, ylim=ylim)
    ax.axis("off")
    return fig, ax


def name(s):
    r, c = env.cells[s]
    extra = {"S": " start", "G": " GOAL", "X": " PIT"}.get(GRID[r][c], "")
    return f"{s}{extra}"


ARROW = ["↑ up", "→ right", "↓ down", "← left"]
VALUE = Normalize(-1, 1)


def first_pass_one_state():
    """Pass 1 for the square above the goal: P[16] @ V, then R + gamma * that."""
    s = env.index[(3, 4)]
    V = np.zeros(nS)
    PV = env.P[s] @ V
    Q = env.R[s] + GAMMA * PV
    fig, ax = blank((18, 10.5), (0, 36), (0, 21))
    ax.text(1, 19.9, f"Pass 1 for one square: state {s}, just above the goal", fontsize=22, weight="bold")
    ax.text(1, 19.0, "V starts as all zeros, so P @ V is zero and only the immediate reward is left.",
            fontsize=14, color=MUTED)

    ax.text(1, 17.3, f"Step 1:  P[{s}] @ V", fontsize=16, weight="bold")
    ax.text(18.3, 17.3, "columns = next state s′", fontsize=12, color=MUTED, ha="center")
    x0, w = 3.6, 1.4
    for j in range(nS):
        ax.text(x0 + (j + 0.5) * w, 16.35, str(j), ha="center", fontsize=11, color=MUTED)
    table(ax, env.P[s], x0, 16, BLUES, Normalize(0, 1), w=w, size=11)
    for a in range(nA):
        ax.text(3.4, 15.5 - a, ARROW[a], ha="right", va="center", fontsize=12)
    ax.text(3.4, 10.5, "V", ha="right", va="center", fontsize=15, weight="bold")
    table(ax, V, x0, 11, DIV, VALUE, w=w, size=11)
    ax.text(x0, 11.35, "multiply each column by the V below it, then add along the row",
            fontsize=12, color=MUTED)
    for a in range(nA):
        ax.text(33.35, 15.5 - a, "= 0", va="center", fontsize=14, weight="bold")

    ax.text(1, 8.7, "Step 2:  Q = R + 0.95 × (P @ V)", fontsize=16, weight="bold")
    for x, M, head in [(3.6, env.R[s], "R"), (10.4, PV, "P @ V"), (15.6, Q, "Q")]:
        ax.text(x + 1.1, 7.75, head, ha="center", fontsize=14, weight="bold")
        table(ax, M[:, None], x, 7.5, DIV, VALUE, w=2.2, size=13)
    for a in range(nA):
        ax.text(3.4, 7 - a, ARROW[a], ha="right", va="center", fontsize=12)
        ax.text(8.1, 7 - a, "+ 0.95 ×", ha="center", va="center", fontsize=13)
        ax.text(14.1, 7 - a, "=", ha="center", va="center", fontsize=14)

    ax.text(21, 8.7, "Step 3:  V_new = max of Q", fontsize=16, weight="bold")
    table(ax, np.array([[Q.max()]]), 21, 7.5, DIV, VALUE, w=2.6, size=15)
    ax.text(24, 7, f"best action: {ARROW[Q.argmax()]}", va="center", fontsize=14)
    ax.text(1, 2.1, "Where R comes from, for ↓ down:   −0.01 step cost  +  0.925 chance of entering the goal × 1  =  0.915\n"
            "For the other three moves:   −0.01  +  0.025 chance of slipping into the goal × 1  =  0.015",
            fontsize=14, color=INK, va="center", linespacing=1.8)
    fig.savefig(HERE / "3_first_pass_one_state.png", dpi=140)
    plt.close(fig)


def first_pass_all_states():
    V = np.zeros(nS)
    PV = env.P @ V
    Q = env.R + GAMMA * PV
    fig, ax = blank((17, 14), (0, 34), (0, 28))
    ax.text(1, 26.7, "Pass 1 for all 21 squares", fontsize=22, weight="bold")
    ax.text(1, 25.8, "Q = R + 0.95 × (P @ V), then V_new = the largest number in each row of Q (bold).",
            fontsize=14, color=MUTED)
    top = 22.5
    w = 1.6
    cols = [(1.0 + 2.2, V[:, None], "V", "(21,)  start"), (8.0, env.R, "R", "(21, 4)"),
            (17.0, PV, "P @ V", "(21, 4)"), (25.0, Q, "Q", "(21, 4)"),
            (32.0, Q.max(1)[:, None], "V_new", "(21,)")]
    best = Q == Q.max(1, keepdims=True)
    for x, M, head, shape in cols:
        mid = x + M.shape[1] * w / 2
        ax.text(mid, top + 1.75, head, ha="center", fontsize=16, weight="bold")
        ax.text(mid, top + 1.05, shape, ha="center", fontsize=11, color=MUTED)
        if M.shape[1] == 4:
            for a in range(nA):
                ax.text(x + (a + 0.5) * w, top + 0.25, "↑→↓←"[a], ha="center", fontsize=13, color=MUTED)
        table(ax, M, x, top, DIV, VALUE, w=w, size=10.5, bold=best if head == "Q" else None)
    for s in range(nS):
        ax.text(3.0, top - s - 0.5, name(s), ha="right", va="center", fontsize=11)
    ax.text(3.0, top + 0.25, "state", ha="right", fontsize=11, color=MUTED)
    for x, sym in [(15.7, "+ 0.95 ×"), (24.2, "="), (31.7, "→")]:
        ax.text(x, top - 10.5, sym, ha="center", va="center", fontsize=15)
    fig.savefig(HERE / "4_first_pass_all_states.png", dpi=140)
    plt.close(fig)


matrices()
landscape()
first_pass_one_state()
first_pass_all_states()


def state_map():
    """The maze seen from above, with the number the code gives each square."""
    fig, ax = blank((9, 10.2), (-0.6, 5.2), (-0.75, 5.85))
    ax.text(0, 5.55, "Gridworld: the number of each state", fontsize=20, weight="bold")
    ax.text(0, 5.32, "Numbers go left to right, top to bottom, and skip the walls.",
            fontsize=12.5, color=MUTED)
    style = {"S": ("#cce3fd", "START"), "G": ("#257de0", "GOAL  +1"), "X": ("#dc3c3d", "PIT  −1")}
    for i in range(5):
        ax.text(i + 0.5, 5.06, f"col {i}", ha="center", fontsize=11, color=MUTED)
        ax.text(-0.08, 4.5 - i, f"row {i}", ha="right", va="center", fontsize=11, color=MUTED)
    for r, row in enumerate(GRID):
        for c, ch in enumerate(row):
            y = 4 - r
            face, tag = style.get(ch, ("#8a8a8a" if ch == "#" else "#f3f3f3", ""))
            ax.add_patch(plt.Rectangle((c + 0.02, y + 0.02), 0.96, 0.96, facecolor=face))
            ink = "white" if ch in "GX#" else INK
            if ch == "#":
                ax.text(c + 0.5, y + 0.5, "wall", ha="center", va="center", fontsize=13, color=ink)
                continue
            ax.text(c + 0.5, y + 0.54, str(env.index[(r, c)]), ha="center", va="center",
                    fontsize=27, weight="bold", color=ink)
            ax.text(c + 0.5, y + 0.17, tag, ha="center", va="center", fontsize=11,
                    weight="bold", color=ink)
    ax.text(0, -0.35, "25 squares − 4 walls = 21 states (0 to 20)", fontsize=13)
    fig.savefig(HERE / "5_state_numbers.png", dpi=140)
    plt.close(fig)


state_map()


def second_pass_one_state():
    """Pass 2 for state 15 (left of 16): the first time P @ V is not zero."""
    s = env.index[(3, 3)]
    V = passes(1)[1]
    PV = env.P[s] @ V
    Q = env.R[s] + GAMMA * PV
    fig, ax = blank((18.6, 10.5), (0, 37.2), (0, 21))
    ax.text(1, 19.9, f"Pass 2 for one square: state {s}, two steps from the goal", fontsize=22, weight="bold")
    ax.text(1, 19.0, "V now holds the results of pass 1. State 16 is worth 0.915, so P @ V is no longer zero.",
            fontsize=14, color=MUTED)

    ax.text(1, 17.3, f"Step 1:  P[{s}] @ V", fontsize=16, weight="bold")
    ax.text(18.3, 17.3, "columns = next state s′", fontsize=12, color=MUTED, ha="center")
    x0, w = 3.6, 1.4
    for j in range(nS):
        ax.text(x0 + (j + 0.5) * w, 16.35, str(j), ha="center", fontsize=11, color=MUTED)
    table(ax, env.P[s], x0, 16, BLUES, Normalize(0, 1), w=w, size=11)
    for a in range(nA):
        ax.text(3.4, 15.5 - a, ARROW[a], ha="right", va="center", fontsize=12)
        ax.text(33.35, 15.5 - a, f"= {PV[a]:.3f}", va="center", fontsize=14, weight="bold")
    ax.text(x0, 11.35, "multiply each column by the V below it, then add along the row",
            fontsize=12, color=MUTED)
    ax.text(3.4, 10.5, "V", ha="right", va="center", fontsize=15, weight="bold")
    table(ax, V, x0, 11, DIV, VALUE, w=w, size=11)

    ax.text(1, 8.7, "Step 2:  Q = R + 0.95 × (P @ V)", fontsize=16, weight="bold")
    for x, M, head in [(3.6, env.R[s], "R"), (10.4, PV, "P @ V"), (15.6, Q, "Q")]:
        ax.text(x + 1.1, 7.75, head, ha="center", fontsize=14, weight="bold")
        table(ax, M[:, None], x, 7.5, DIV, VALUE, w=2.2, size=13)
    for a in range(nA):
        ax.text(3.4, 7 - a, ARROW[a], ha="right", va="center", fontsize=12)
        ax.text(8.1, 7 - a, "+ 0.95 ×", ha="center", va="center", fontsize=13)
        ax.text(14.1, 7 - a, "=", ha="center", va="center", fontsize=14)

    ax.text(21, 8.7, "Step 3:  V_new = max of Q", fontsize=16, weight="bold")
    table(ax, np.array([[Q.max()]]), 21, 7.5, DIV, VALUE, w=2.6, size=15)
    ax.text(24, 7, f"best action: {ARROW[Q.argmax()]}", va="center", fontsize=14)
    ax.text(21, 5.6, f"was {V[s]:.3f} after pass 1", va="center", fontsize=13, color=MUTED)
    up, down, left = (env.P[s, 1, j] for j in (11, 15, 14))
    ax.text(1, 1.9, "The row for → right, written out (all other columns are 0):\n"
            f"{up:.3f} × V[11]  +  {left:.3f} × V[14]  +  {down:.3f} × V[15]  +  {env.P[s, 1, 16]:.3f} × V[16]"
            f"   =   {up:.3f} × {V[11]:.0f}  +  {left:.3f} × ({V[14]:.3f})  +  {down:.3f} × ({V[15]:.3f})"
            f"  +  {env.P[s, 1, 16]:.3f} × {V[16]:.3f}   =   {PV[1]:.3f}",
            fontsize=13.5, va="center", linespacing=1.8)
    fig.savefig(HERE / "6_second_pass_one_state.png", dpi=140)
    plt.close(fig)


def second_pass_all_states():
    V = passes(1)[1]
    PV = env.P @ V
    Q = env.R + GAMMA * PV
    fig, ax = blank((17.6, 14), (0, 35.2), (0, 28))
    ax.text(1, 26.7, "Pass 2 for all 21 squares", fontsize=22, weight="bold")
    ax.text(1, 25.8, "Q = R + 0.95 × (P @ V), then V_new = the largest number in each row of Q (bold). "
            "V is the V_new of pass 1.", fontsize=14, color=MUTED)
    top, w = 22.5, 1.6
    best = np.isclose(Q, Q.max(1, keepdims=True))
    for x, M, head, shape in [(3.2, V[:, None], "V", "from pass 1"), (8.0, env.R, "R", "never changes"),
                              (17.0, PV, "P @ V", "(21, 4)"), (25.0, Q, "Q", "(21, 4)"),
                              (32.8, Q.max(1)[:, None], "V_new", "(21,)")]:
        mid = x + M.shape[1] * w / 2
        ax.text(mid, top + 1.75, head, ha="center", fontsize=16, weight="bold")
        ax.text(mid, top + 1.05, shape, ha="center", fontsize=11, color=MUTED)
        if M.shape[1] == 4:
            for a in range(nA):
                ax.text(x + (a + 0.5) * w, top + 0.25, "↑→↓←"[a], ha="center", fontsize=13, color=MUTED)
        table(ax, M, x, top, DIV, VALUE, w=w, size=10.5, bold=best if head == "Q" else None)
    for s in range(nS):
        ax.text(3.0, top - s - 0.5, name(s), ha="right", va="center", fontsize=11)
    ax.text(3.0, top + 0.25, "state", ha="right", fontsize=11, color=MUTED)
    for x, sym in [(15.7, "+ 0.95 ×"), (24.2, "="), (32.1, "→")]:
        ax.text(x, top - 10.5, sym, ha="center", va="center", fontsize=15)
    fig.savefig(HERE / "7_second_pass_all_states.png", dpi=140)
    plt.close(fig)


second_pass_one_state()
second_pass_all_states()


def q_trace(episodes=5000):
    """The real Q-learning run of stage1.py, recording every update."""
    from stage1 import epsilon_greedy, q_learning
    maze, rng = GridWorld(), np.random.default_rng([0, 1])
    Q, log, snaps = np.zeros((nS, nA)), [], [np.zeros((nS, nA))]
    for ep in range(1, episodes + 1):
        s, done, n = maze.reset(), False, 0
        while not done:
            n += 1
            a = epsilon_greedy(Q, s, 0.1, rng)
            s2, r, end, cut = maze.step(a)
            target = r if end else r + GAMMA * Q[s2].max()
            before = Q.copy() if ep <= 5 else None
            Q[s, a] += 0.1 * (target - Q[s, a])
            if ep <= 5:
                log.append(dict(ep=ep, n=n, s=s, a=a, r=r, s2=s2, end=end, target=target,
                                before=before, new=Q[s, a]))
            s, done = s2, end or cut
        snaps.append(Q.copy())
    assert np.array_equal(Q, q_learning(GridWorld(), GAMMA)[0])   # same run as stage1.py
    return log, snaps


def q_updates(log):
    """Two updates in a row: 15 -> 16, then 16 -> goal."""
    i = next(i for i, u in enumerate(log) if u["ep"] == 5 and u["s2"] == 20)
    fig, ax = blank((18, 12.6), (0, 36), (0, 25.2))
    ax.text(1, 24.0, "Q-learning: two real updates, one after the other", fontsize=22, weight="bold")
    ax.text(1, 23.1, f"Episode 5, steps {log[i-1]['n']} and {log[i]['n']}. One step of experience changes "
            "one number in the table. No P and no R are used.", fontsize=14, color=MUTED)
    for u, top in [(log[i - 1], 21.3), (log[i], 10.3)]:
        s, a, s2, B = u["s"], u["a"], u["s2"], u["before"]
        old = B[s, a]
        ax.text(1, top, f"Step {u['n']}:  in state {s}, chose {ARROW[a]}, got reward {u['r']:.2f}, "
                f"landed in {name(s2)}", fontsize=16, weight="bold")
        for j in range(nA):
            ax.text(5 + (j + 0.5) * 2, top - 1.3, ARROW[j], ha="center", fontsize=12, color=MUTED)
        picked = np.arange(nA)[None] == a
        ax.text(4.8, top - 2.1, f"Q[{s}] before", ha="right", va="center", fontsize=13)
        table(ax, B[s], 5, top - 1.6, DIV, VALUE, w=2, size=12, bold=picked)
        ax.text(4.8, top - 3.5, f"Q[{s2}] next", ha="right", va="center", fontsize=13)
        table(ax, B[s2], 5, top - 3.0, DIV, VALUE, w=2, size=12)
        after = B[s].copy()
        after[a] = u["new"]
        ax.text(4.8, top - 6.5, f"Q[{s}] after", ha="right", va="center", fontsize=13, weight="bold")
        table(ax, after, 5, top - 6.0, DIV, VALUE, fmt="{:.4f}", w=2, size=12, bold=picked)
        ax.add_patch(plt.Rectangle((5 + a * 2, top - 7.0), 2, 1, fill=False, edgecolor=INK, lw=2.2))
        if u["end"]:
            goal = f"r  =  {u['target']:.3f}      (episode over, so no future)"
        else:
            goal = f"r + 0.95 × max Q[{s2}]  =  {u['r']:.2f} + 0.95 × {B[s2].max():.3f}  =  {u['target']:.3f}"
        lines = [("1  target", goal),
                 ("2  error", f"target − old  =  {u['target']:.3f} − {old:.3f}  =  {u['target'] - old:.3f}"),
                 ("3  update", f"old + 0.1 × error  =  {old:.3f} + 0.1 × {u['target'] - old:.3f}"
                               f"  =  {u['new']:.4f}")]
        for k, (head, body) in enumerate(lines):
            ax.text(15, top - 2.1 - k * 2.2, head, fontsize=15, weight="bold", va="center")
            ax.text(18.6, top - 2.1 - k * 2.2, body, fontsize=15, va="center")
    ax.plot([1, 35], [12.1, 12.1], color=GREY, lw=1)
    ax.text(1, 1.3, "The outlined box is the only number that changed. All other entries of Q stay as they were.",
            fontsize=14, color=MUTED)
    fig.savefig(HERE / "8_q_learning_two_updates.png", dpi=140)
    plt.close(fig)


def q_spreading(snaps):
    """max Q per square after some episodes, beside the true V*."""
    fig, axes = plt.subplots(2, 4, figsize=(18, 10.6))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.82, bottom=0.03, wspace=0.08, hspace=0.18)
    fig.text(0.03, 0.945, "Q-learning: what the agent believes after more and more episodes",
             fontsize=22, weight="bold")
    fig.text(0.03, 0.905, "Each square shows its largest Q value. The last map is the correct answer "
             "from value iteration.", fontsize=14, color=MUTED)
    maps = [(f"after {k} episode" + "s" * (k != 1), snaps[k].max(1)) for k in (0, 5, 20, 50, 100, 500, 5000)]
    maps.append(("correct V*", passes(100)[-1]))
    for ax, (title, V) in zip(axes.flat, maps):
        ax.set(xlim=(0, 5), ylim=(0, 5), aspect="equal")
        ax.axis("off")
        ax.set_title(title, fontsize=15, weight="bold")
        for r, row in enumerate(GRID):
            for c, ch in enumerate(row):
                v = V[env.index[(r, c)]] if ch != "#" else 0
                face = {"#": "#8a8a8a", "G": "#0e3d7e", "X": "#dc3c3d"}.get(ch, DIV(VALUE(v)))
                ax.add_patch(plt.Rectangle((c + .02, 4.02 - r), .96, .96, facecolor=face))
                word = {"#": "", "G": "GOAL", "X": "PIT"}.get(ch, f"{v:.2f}".replace("-0.00", "0.00"))
                ax.text(c + .5, 4.5 - r, word, ha="center", va="center", fontsize=12,
                        color="white" if ch in "GX" or v > 0.6 else INK)
    fig.savefig(HERE / "9_q_learning_spreading.png", dpi=140)
    plt.close(fig)


log, snaps = q_trace()
q_updates(log)
q_spreading(snaps)


def q_on_grid(log):
    """Steps 57 and 58 on the maze, beside the equation in words."""
    i = next(i for i, u in enumerate(log) if u["ep"] == 5 and u["s2"] == 20)
    fig, ax = blank((18, 16), (0, 27), (0, 24))
    ax.text(0.8, 23.0, "Where the agent is, and what it learns", fontsize=22, weight="bold")
    ax.text(0.8, 22.3, "Episode 5. Black circle = where the agent stands. Arrow = its move. "
            "Dashed circle = where it lands.", fontsize=14, color=MUTED)
    k = 1.7
    for u, y0 in [(log[i - 1], 11.9), (log[i], 1.4)]:
        s, a, s2, B = u["s"], u["a"], u["s2"], u["before"]
        ax.text(0.8, y0 + 5 * k + 0.35, f"Step {u['n']}:  {s}  {ARROW[a]}  to  {name(s2)}",
                fontsize=17, weight="bold")
        for r, row in enumerate(GRID):
            for c, ch in enumerate(row):
                x, y = 0.8 + c * k, y0 + (4 - r) * k
                face = {"#": "#8a8a8a", "G": "#257de0", "X": "#dc3c3d"}.get(ch, "#f3f3f3")
                ax.add_patch(plt.Rectangle((x + .03, y + .03), k - .06, k - .06, facecolor=face))
                if ch != "#":
                    ax.text(x + .14, y + k - .16, str(env.index[(r, c)]), va="top", fontsize=12,
                            color="white" if ch in "GX" else INK)
                if ch in "GX":
                    ax.text(x + k - .14, y + k - .16, {"G": "GOAL", "X": "PIT"}[ch], va="top",
                            ha="right", fontsize=9.5, color="white", weight="bold")
        mid = lambda q: (0.8 + (env.cells[q][1] + .5) * k, y0 + (4.5 - env.cells[q][0]) * k - .14)
        p, q = mid(s), mid(s2)
        ax.add_patch(plt.Circle(q, .4, fill=False, ls="--", lw=2, ec="white" if s2 == 20 else INK))
        ax.add_patch(plt.Circle(p, .4, color=INK))
        d = np.subtract(q, p) / np.hypot(*np.subtract(q, p))
        ax.annotate("", xy=q - .42 * d, xytext=p + .42 * d,
                    arrowprops=dict(arrowstyle="-|>", lw=3, color=INK, mutation_scale=20))
        x, top = 10.6, y0 + 5 * k
        old, best = B[s, a], B[s2].max()
        r_why = "step cost" if not u["end"] else "goal +1, step cost −0.01"
        future = ("0", "the episode is over, nothing comes after") if u["end"] else (
            f"0.95 × {best:.3f} = {GAMMA * best:.3f}", f"the best number in row Q[{s2}], times gamma")
        rows = [("r", f"{u['r']:.2f}", f"reward the maze just gave ({r_why})"),
                ("future", *future),
                ("target", f"{u['target']:.3f}", "r + future: the new estimate"),
                ("old", f"{old:.3f}", f"what the table said for Q[{s}, {ARROW[a][2:]}]"),
                ("new", f"{old:.3f} + 0.1 × ({u['target']:.3f} − {old:.3f}) = {u['new']:.4f}",
                 "move 10% of the way from old to target")]
        for j, (head, num, why) in enumerate(rows):
            y = top - .75 - j * 1.65
            strong = head in ("target", "new")
            if strong:
                ax.add_patch(plt.Rectangle((x - .3, y - .75), 16, 1.5, facecolor="#e8f1fd"))
            ax.text(x, y, head, fontsize=16, weight="bold", va="center")
            ax.text(x + 2.4, y + .24, num, fontsize=16, va="center", weight="bold" if strong else "normal")
            ax.text(x + 2.4, y - .36, why, fontsize=12.5, va="center", color=MUTED)
    fig.savefig(HERE / "10_q_learning_on_the_grid.png", dpi=130)
    plt.close(fig)


q_on_grid(log)
