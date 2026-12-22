from .colour_tile_levels import FLOOR_SENSOR, colour_tile_levels, is_colour_tile_level

level_0 = []
level_1 = [
    "XXXXXXXXXXX",
    "XXP  XXXT X",
    "XXX XXXX XX",
    "X   XXXX XX",
    "X XXXXX  XX",
    "X XXXXX XXX",
    "X        XX",
    "XXXXXXXX XX",
    "XXXXXXXX TX",
    "XXXXXXXXXXX",
]

level_2 = [
    "XXXXXXXXXXXXXXXXX",
    "XP              X",
    "XXX XXXX X XX X X",
    "X X    X X    X X",
    "X XXXXXX XXXXXX X",
    "X        X      X",
    "XXXXXXXXXXX X XXX",
    "X           X   X",
    "X X X X XXX X XXX",
    "X   XXX X X X   X",
    "XX X  X X X XXXXX",
    "X  XX X X X     X",
    "XX    X X   XXX X",
    "X  XXXXXX X X X X",
    "X     X       X X",
    "X XTXXXX XXXX XXX",
    "XXXXXXXXXXXXXXXXX",
]

level_3 = [
    "XXXXXXX XXXXX",
    "XP    X X   X",
    "X     CRE K X",
    "X     X X   X",
    "XK    X X   X",
    "X     L XCXLX",
    "X     X  D   ",
    "XXEXXXX XEXXX",
    "  U     X  KX",
    "XXCXXXX X   X",
    "X     X X   X",
    "X     EAC   L",
    "X     X X   X",
    "XK    X X   X",
    "XXXXLXX XXXXX",
]
level_4 = [
    "XXXXXXXXX",
    "XP      X",
    "X   X   X",
    "X       X",
    "X       X",
    "X   X   X",
    "X   X   X",
    "X       X",
    "XXXXXXXXX",
]
level_5 = [
    "XXXXXXXXXXXXXXXXX",
    "XP    X         X",
    "X     X XXX   X X",
    "X     X       X X",
    "X XX XXX XXXXXX X",
    "X    X          X",
    "X    XXXXX  XXXXX",
    "X  X            X",
    "X  X  X X X   X X",
    "X  X  X XXX     X",
    "XXXX  X   X  XXXX",
    "X  X           TX",
    "X  X XXXXX  X   X",
    "X  X   X    X   X",
    "X      X  XXXXXXX",
    "X      X        X",
    "XXXXXXXXXXXXXXXXX",
]
level_6 = [
    "XXXXXXXXXXXXXXXX",
    "XP             X",
    "X              X",
    "X              X",
    "X              X",
    "X              X",
    "X              X",
    "X              X",
    "X              X",
    "X             EX",
    "XXXXXXXXXXXXXXXX",
]

level_7 = [
    "XXXXXXX",
    "X    TX",
    "XX XXXX",
    "X     X",
    "XX XXXX",
    "XP    X",
    "XXXXXXX",
]

# from openpyxl import load_workbook

# workbook = load_workbook(filename="TMGWR\MAZE_LAYOUT.xlsx")
# workbook2 = load_workbook(filename="TMGWR\MAZE_LAYOUT_A.xlsx")
# workbook3 = load_workbook(filename="TMGWR\MAZE_LAYOUT_KEY_DOOR.xlsx")

# maze = workbook.active
# maze2 = workbook2.active
# maze3 = workbook3.active

level_8 = []
level_9 = []
level_10 = []
level_11 = [
    "XXXXX",
    "X X X",
    "X P X",
    "XXXXX",
]

level_12 = [
    "XXXXXXX",
    "X XXX X",
    "X  P  X",
    "XXXXXXX",
]

level_13 = [
    "XXXXX",
    "X P X",
    "X X X",
    "X   X",
    "XXXXX",
]

level_14 = [
    "XXXXXXX",
    "X X X X",
    "X  P  X",
    "XXXXXXX",
]

level_15 = [
    "XXXXXX",
    "X P XX",
    "X X XX",
    "X X  X",
    "XXXXXX",
]

level_16 = [
    "XXXXXXXXXXXXXXXXXX",
    "XP               X",
    "XXXXXXXXXXXXXXXXXX"
]

level_17 = [
    "XXXXXXXXXX",
    "XP       X",
    "XXXXXXXXXX"
]

level_18 = [
    "XXXXXXXXX",
    "XP      X",
    "XXXXXXXXX"
]

level_19 = [
    "XXXXXXXX",
    "XP     X",
    "XXXXXXXX"
]

level_20 = [
    "XXXXXXX",
    "XP    X",
    "XXXXXXX"
]

level_21 = [
    "XXXXXX",
    "XP   X",
    "XXXXXX"
]

level_22 = [
    "XXXXXX",
    "XP   X",
    "X    X",
    "X    X",
    "XXXXXX"
]

level_23 = [
    "XXXXXXXXXX",
    "XP       X",
    "X        X",
    "X        X",
    "X        X",
    "X        X",
    "XXXXXXXXXX"
]

# for value in maze.iter_rows(
#     min_row=1, max_row=17, min_col=1, max_col=17, values_only=True
# ):
#     level_8.append(value)

# for value in maze2.iter_rows(
#     min_row=1, max_row=10, min_col=1, max_col=10, values_only=True
# ):
#     level_9.append(value)

# for value in maze3.iter_rows(
#     min_row=1, max_row=17, min_col=1, max_col=17, values_only=True
# ):
#     level_10.append(value)
def empty_room(n: int, height: int | None = None) -> list[str]:
    """n (wide) x height (high, default n) open cells inside a one-cell wall border; start marker top-left
    (as level_23, an 8 x 5 empty room)."""
    h = n if height is None else int(height)
    inner = [" " * n for _ in range(h)]
    inner[0] = "P" + " " * (n - 1)
    return ["X" * (n + 2), *(f"X{row}X" for row in inner), "X" * (n + 2)]


EMPTY_ROOM_SIZES = tuple(range(6, 13))
EMPTY_ROOM_FIRST_LEVEL = 26
empty_rooms = [empty_room(n) for n in EMPTY_ROOM_SIZES]


def empty_room_level(n: int) -> int:
    """Level index of the N x N empty room."""
    return EMPTY_ROOM_FIRST_LEVEL + EMPTY_ROOM_SIZES.index(int(n))


# Empty rectangular rooms (width, height), after the square rooms: level 33 = 9 x 5.
RECT_ROOM_SIZES = ((9, 5),)
RECT_ROOM_FIRST_LEVEL = EMPTY_ROOM_FIRST_LEVEL + len(EMPTY_ROOM_SIZES)
rect_rooms = [empty_room(w, h) for w, h in RECT_ROOM_SIZES]


def rect_room_level(width: int, height: int) -> int:
    """Level index of the width x height empty rectangular room."""
    return RECT_ROOM_FIRST_LEVEL + RECT_ROOM_SIZES.index((int(width), int(height)))


levels = [
    level_0,
    level_1,
    level_2,
    level_3,
    level_4,
    level_5,
    level_6,
    level_7,
    level_8,
    level_9,
    level_10,
    level_11,
    level_12,
    level_13,
    level_14,
    level_15,
    level_16,
    level_17,
    level_18,
    level_19,
    level_20,
    level_21,
    level_22,
    level_23,
    # Colour-tile mazes (floor-colour sensor): level 24 = colour level0, 25 = colour level1.
    *colour_tile_levels,
    # Empty square rooms (cardinal-distance sensor): level 26 + (N - 6) = N x N open cells, N = 6 .. 12.
    *empty_rooms,
    # Empty rectangular rooms (cardinal-distance sensor): level 33 = 9 x 5 open cells.
    *rect_rooms,
]


def level_sensor(level_index: int) -> tuple[str, int | None]:
    """Default (sensor, range) the CSCG experiments use for a level."""
    if is_colour_tile_level(levels[int(level_index)]):
        return FLOOR_SENSOR, None
    return "cardinal distance", 1
