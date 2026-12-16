"""Generate all talk figures. Dimensions below use a 100-unit-per-inch drawing grid."""

from itertools import pairwise

from impact import impact
from matplotlib.patches import FancyArrowPatch, Rectangle
from plots import BLUE, INK, RED, depth_plot, grouping, plt, save, scaling, time_to_text

LIGHT, FOCUS, WARM, WHITE = "#F1F4F7", "#DFEEFA", "#FCE9DC", "#FFFFFF"


def canvas(width, height):
    fig = plt.figure(figsize=(width / 100, height / 100))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def text(ax, x, y, t, size=14, color=INK, bold=False, align="center"):
    ax.text(
        x,
        y,
        t,
        fontsize=size,
        ha=align,
        va="center",
        color=color,
        weight="bold" if bold else "regular",
        linespacing=1.2,
    )


def box(ax, x, y, w, h, t="", fc=LIGHT, ec=INK, size=14):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=1.35))
    if t:
        text(ax, x + w / 2, y + h / 2, t, size, ec, True)


def link(ax, *points, color=INK):
    for (x, y), (a, b) in pairwise(points[:-1]):
        ax.plot([x, a], [y, b], color=color, lw=1.45)
    ax.add_patch(
        FancyArrowPatch(
            points[-2],
            points[-1],
            arrowstyle="-|>",
            mutation_scale=14,
            color=color,
            linewidth=1.45,
            shrinkA=0,
            shrinkB=1,
        )
    )


def teamwork():
    """Each implementation could be written independently and tested with the same inputs."""
    fig, ax = canvas(1160, 360)
    text(ax, 119, 21, "Common inputs", 14, INK, True)
    text(ax, 553, 21, "Independent experiments on our own machines", 14, INK, True)
    text(ax, 1019, 21, "Common benchmark", 14, INK, True)
    box(
        ax,
        4,
        153,
        231,
        92,
        "Token vectors,\nexpert IDs and\ncoefficients",
        LIGHT,
        INK,
        15,
    )
    for y, name, question in [
        (91, "Savva", "Can several tokens share one conversion?"),
        (199, "Nadezhda", "Which experts should stay in memory?"),
        (307, "Ivan", "When do extra threads stop helping?"),
    ]:
        link(ax, (235, 199), (265, 199), (265, y), (297, y))
        box(ax, 298, y - 43, 513, 86, fc=FOCUS, ec=BLUE)
        text(ax, 554, y - 17, name, 15, BLUE, True)
        text(ax, 554, y + 15, question, 15)
        ax.plot([811, 844, 844], [y, y, 199], color=INK, lw=1.45)
    link(ax, (844, 199), (878, 199))
    box(
        ax,
        879,
        134,
        276,
        130,
        "Ivan ran all three\nmethods on both CPUs\nwith identical inputs.",
        LIGHT,
        INK,
        14,
    )
    save(fig, "teamwork")


def processors():
    """Conceptual execution resources, not counts for a specific chip."""
    fig, ax = canvas(1140, 378)
    for x, label, mem in [(4, "CPU", "Main memory"), (595, "GPU", "Device memory")]:
        text(ax, x + 270, 20, label, 18, INK, True)
        box(ax, x, 45, 540, 226, fc=WHITE)
        box(ax, x, 323, 540, 49, mem)
        link(ax, (x + 270, 323), (x + 270, 272))
    for j in range(2):
        x = 14 + j * 265
        box(ax, x, 55, 255, 40, f"Core {j + 1} control", LIGHT, INK, 13)
        box(ax, x, 101, 80, 56, "ALU", FOCUS, BLUE, 13)
        box(ax, x + 86, 101, 169, 56, "Vector unit", FOCUS, BLUE, 13)
        box(ax, x, 163, 255, 42, "Private cache", WARM, RED, 13)
    box(ax, 14, 212, 520, 48, "Shared cache", WARM, RED)
    for j in range(2):
        x = 605 + j * 265
        box(ax, x, 55, 255, 40, "Thread scheduler", LIGHT, INK, 13)
        for k in range(8):
            for row in range(2):
                box(ax, x + k * 32, 101 + row * 28, 29, 25, fc=FOCUS, ec=BLUE)
        text(ax, x + 127, 181, "Arithmetic lanes", 14, BLUE, True)
        box(ax, x, 212, 255, 48, "Local cache", WARM, RED, 13)
    save(fig, "processors")


def moe():
    fig, ax = canvas(1140, 423)
    box(ax, 4, 162, 142, 79, "Token\nembedding")
    link(ax, (146, 202), (181, 202))
    box(ax, 182, 162, 141, 79, "Attention")
    ax.plot([323, 365], [202, 202], color=INK, lw=1.45)
    ax.scatter(365, 202, s=32, color=INK)
    link(ax, (365, 202), (365, 47), (567, 47))
    box(ax, 568, 15, 212, 64, "Shared network")
    link(ax, (780, 47), (1063, 47), (1063, 161))
    box(ax, 400, 165, 148, 74, "Router\ntop 8 of 128", WHITE, INK, 13)
    link(ax, (365, 202), (400, 202))
    ax.add_patch(
        Rectangle(
            (571, 103),
            406,
            286,
            edgecolor=BLUE,
            linestyle="--",
            facecolor="#F7FBFF",
            lw=1.8,
        )
    )
    text(ax, 774, 126, "Timed expert branch", 15, BLUE, True)
    for y, expert in [(153, "Expert 7"), (222, "Expert 42"), (314, "Expert 91")]:
        box(ax, 610, y, 125, 49, expert, FOCUS, BLUE)
        link(ax, (589, y + 24), (610, y + 24), color=RED)
        link(ax, (735, y + 24), (770, y + 24), (770, 245), (806, 245), color=BLUE)
    text(ax, 671, 289, "...", 20, BLUE)
    box(ax, 806, 205, 144, 80, "Weighted\nsum", FOCUS, BLUE)
    link(ax, (950, 245), (1006, 245), (1006, 201), (1020, 201))
    box(ax, 1020, 162, 87, 77, "Add")
    link(ax, (1063, 239), (1063, 303))
    text(ax, 1063, 335, "Next layer", 13, INK, True)
    ax.plot([365, 365, 589, 589], [202, 406, 406, 177], color=RED, lw=1.5)
    text(ax, 458, 383, "Token vector", 13, RED, True)
    link(
        ax,
        (474, 239),
        (474, 284),
        (551, 284),
        (551, 396),
        (880, 396),
        (880, 285),
        color=BLUE,
    )
    text(ax, 535, 312, "Gates", 12, BLUE, True, "right")
    link(ax, (475, 165), (475, 126), (570, 126), color=BLUE)
    text(ax, 520, 108, "IDs", 12, BLUE, True)
    text(ax, 163, 300, "Inside one expert", 14, INK, True)
    text(ax, 163, 335, "2,816 → 704 → 2,816", 16, BLUE, True)
    text(ax, 163, 371, "Vector dimensions", 12, INK)
    save(fig, "expert-path")


def grouping_plan():
    fig, ax = canvas(1140, 326)
    for x, t in [
        (141, "Original assignments"),
        (552, "Group by expert"),
        (992, "Return to token order"),
    ]:
        text(ax, x, 24, t, 16, INK, True)
    for y, t, ids in [(90, "A", [2, 7]), (205, "B", [7, 5])]:
        text(ax, 29, y + 31, t, 17, INK, True)
        text(ax, 895, y + 31, t, 17, INK, True)
        for k, e in enumerate(ids):
            fc, ec = (WARM, RED) if e == 7 else (FOCUS, BLUE)
            box(ax, 61 + k * 104, y, 93, 61, f"E{e}", fc, ec, 16)
            box(ax, 926 + k * 105, y, 94, 61, f"{t} · E{e}", fc, ec, 14)
    for y, e, t in [(61, 2, "A"), (148, 5, "B"), (235, 7, "A, B")]:
        fc, ec = (WARM, RED) if e == 7 else (FOCUS, BLUE)
        box(ax, 422, y, 100, 57, f"E{e}", fc, ec, 15)
        box(ax, 522, y, 159, 57, t, WHITE, ec, 15)
    for x, word in [(339, "Sort"), (778, "Scatter")]:
        text(ax, x, 141, word, 13, INK, True)
        link(ax, (x - 52, 175), (x + 52, 175))
    save(fig, "group-example")


def eviction():
    fig, ax = canvas(620, 367)
    text(ax, 10, 26, "Recent requests", 15, INK, True, "left")
    for i, e in enumerate([7, 7, 7, 2, 5]):
        box(
            ax,
            211 + 80 * i,
            2,
            68,
            51,
            f"E{e}",
            WARM if i == 4 else LIGHT,
            RED if i == 4 else INK,
        )
    for x, t in [(248, "Before E5"), (508, "After E5")]:
        text(ax, x, 105, t, 15, INK, True)
    for y, policy, keep in [(145, "Recency", 2), (253, "Frequency", 7)]:
        text(ax, 4, y + 38, policy, 15, INK, True, "left")
        for i, e in enumerate([7, 2]):
            box(
                ax,
                171 + 80 * i,
                y,
                76,
                76,
                f"E{e}",
                FOCUS if e == keep else LIGHT,
                BLUE if e == keep else INK,
                16,
            )
        link(ax, (343, y + 38), (411, y + 38))
        box(ax, 431, y, 76, 76, f"E{keep}", FOCUS, BLUE, 16)
        box(ax, 511, y, 76, 76, "E5", WARM, RED, 16)
    save(fig, "eviction")


def fusion():
    fig, ax = canvas(1120, 256)
    for y, label in [(9, "Full copy"), (144, "Fused loop")]:
        text(ax, 2, y + 50, label, 16, INK, True, "left")
        box(ax, 162, y, 176, 98, "BF16\nweights", LIGHT)
        link(ax, (338, y + 49), (394, y + 49))
    box(ax, 395, 9, 355, 98, "Write an FP32 matrix\n22.7 MiB per expert", WARM, RED, 16)
    link(ax, (750, 58), (814, 58))
    box(ax, 815, 9, 289, 98, "Read the matrix\nand multiply", LIGHT, INK, 15)
    box(ax, 395, 144, 709, 98, fc=FOCUS, ec=BLUE)
    text(ax, 557, 193, "Widen one value", 16, BLUE, True)
    link(ax, (704, 193), (772, 193), color=BLUE)
    text(ax, 936, 193, "Multiply and add", 16, BLUE, True)
    save(fig, "fusion")


def workers():
    fig, ax = canvas(460, 340)
    box(ax, 83, 8, 294, 54, "Group by expert")
    for x, k in [(5, 1), (245, 2)]:
        link(ax, (230, 62), (230, 85), (x + 105, 85), (x + 105, 117))
        box(ax, x, 117, 210, 95, f"Worker {k}\nSlot {k}", FOCUS, BLUE, 16)
        link(ax, (x + 105, 212), (x + 105, 243), (230, 243), (230, 270))
    box(ax, 54, 270, 352, 60, "Wait, then sum by token")
    save(fig, "workers")


if __name__ == "__main__":
    processors()
    teamwork()
    moe()
    grouping_plan()
    eviction()
    fusion()
    workers()
    time_to_text()
    grouping()
    scaling()
    depth_plot()
    impact()
