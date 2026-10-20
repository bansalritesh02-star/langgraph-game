import random
import uuid
from typing import TypedDict

import pygame
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

SEED = 20
TILE = 18
FPS = 30
STEPS_PER_FRAME = 1
STATUS_BAR_HEIGHT = 40

FLOOR, WALL, GHOST, EXPLORED, ROUTE, EXIT = ".", "#", "g", "e", "r", "x"
COLORS = {
    FLOOR: (14, 17, 25),
    WALL: (46, 57, 84),
    GHOST: (74, 59, 34),
    EXPLORED: (27, 92, 102),
    ROUTE: (242, 169, 59),
    EXIT: (229, 72, 77),
}
BG_COLOR = (14, 17, 25)
GRID_COLOR = (30, 34, 48)
GRID_WIDTH = 1
TEXT_COLOR = (201, 209, 227)


class Maze:
    def __init__(self, width, height, seed):
        self.width, self.height = width, height
        self.cells = width * height
        self.entrance, self.exit = 0, self.cells - 1
        self.passages = {cell: [] for cell in range(self.cells)}
        rng = random.Random(seed)
        stack, seen = [0], {0}
        while stack:
            here = stack[-1]
            fresh = [n for n in self.neighbors(here) if n not in seen]
            if not fresh:
                stack.pop()
                continue
            n = rng.choice(fresh)
            self.passages[here].append(n)
            self.passages[n].append(here)
            seen.add(n)
            stack.append(n)

    def neighbors(self, cell):
        x, y = cell % self.width, cell // self.width
        if x > 0:
            yield cell - 1
        if x < self.width - 1:
            yield cell + 1
        if y > 0:
            yield cell - self.width
        if y < self.height - 1:
            yield cell + self.width


class PygameScreen:
    def __init__(self, maze, tile=TILE):
        self.maze = maze
        self.tile = tile
        self.gw = 2 * maze.width + 1
        self.gh = 2 * maze.height + 1
        self.width_px = self.gw * tile
        self.height_px = self.gh * tile + STATUS_BAR_HEIGHT

        pygame.init()
        self.surface = pygame.display.set_mode((self.width_px, self.height_px))
        pygame.display.set_caption("Maze Runner")
        self.status_font = pygame.font.SysFont("monospace", 16)

        self.base = [WALL] * (self.gw * self.gh)
        for cell in range(maze.cells):
            self.base[self._at(cell)] = FLOOR
            for n in maze.passages[cell]:
                self.base[self._between(cell, n)] = FLOOR
        self.base[self._at(maze.entrance) - 1] = FLOOR
        self.base[self._at(maze.exit) + 1] = FLOOR

    def _at(self, cell):
        x, y = cell % self.maze.width, cell // self.maze.width
        return (2 * y + 1) * self.gw + 2 * x + 1

    def _between(self, a, b):
        return (self._at(a) + self._at(b)) // 2

    def _paint(self, tiles, cells, color, joined=None):
        cells_set = set(cells)
        for cell in cells_set:
            tiles[self._at(cell)] = color
            for n in self.maze.passages[cell]:
                if n in cells_set and (joined is None or (cell, n) in joined):
                    tiles[self._between(cell, n)] = color

    def draw(self, state, status_text):
        tiles = list(self.base)
        tiles[self._at(self.maze.exit)] = EXIT

        visited = state["visited"]
        path = state["path"]
        self._paint(tiles, visited, EXPLORED)
        steps = set(zip(path, path[1:])) | set(zip(path[1:], path))
        self._paint(tiles, path, ROUTE, steps)

        self.surface.fill(BG_COLOR)

        t = self.tile
        g = GRID_WIDTH
        for i, tile_type in enumerate(tiles):
            color = COLORS.get(tile_type, COLORS[FLOOR])
            x = (i % self.gw) * t
            y = (i // self.gw) * t + STATUS_BAR_HEIGHT
            pygame.draw.rect(self.surface, color, (x + g, y + g, t - 2 * g, t - 2 * g))

        robot_idx = self._at(path[-1])
        rx = (robot_idx % self.gw) * t + t // 2
        ry = (robot_idx // self.gw) * t + STATUS_BAR_HEIGHT + t // 2
        pygame.draw.circle(self.surface, (255, 255, 255), (rx, ry), t // 3)

        status_surf = self.status_font.render(status_text, True, TEXT_COLOR)
        self.surface.blit(status_surf, (10, 10))

        pygame.display.flip()


def moves_so_far(state):
    visited, path = len(state["visited"]), len(state["path"])
    return (visited - 1) + (visited - path)


class Robot(TypedDict):
    path: list[int]
    visited: list[int]
    options: list[int]
    heading: int | None


maze = Maze(width=20, height=20, seed=SEED)


def look(state: Robot):
    here = state["path"][-1]
    return {"options": [n for n in maze.passages[here] if n not in state["visited"]]}


def choose(state: Robot):
    here = state["path"][-1]
    coin = random.Random(f"{SEED}-{here}")
    return {"heading": coin.choice(state["options"])}


def move(state: Robot):
    step = state["heading"] if state["heading"] is not None else state["options"][0]
    return {"path": state["path"] + [step], "visited": state["visited"] + [step], "heading": None}


def backtrack(state: Robot):
    return {"path": state["path"][:-1]}


def escape(state: Robot):
    return {}


def route(state: Robot):
    if state["path"][-1] == maze.exit:
        return "escape"
    if not state["options"]:
        return "backtrack"
    if len(state["options"]) == 1:
        return "move"
    return "choose"


def build_graph():
    builder = StateGraph(Robot)
    builder.add_node(look)
    builder.add_node(choose)
    builder.add_node(move)
    builder.add_node(backtrack)
    builder.add_node(escape)
    builder.add_edge(START, "look")
    builder.add_conditional_edges("look", route, ["escape", "backtrack", "move", "choose"])
    builder.add_edge("choose", "move")
    builder.add_edge("move", "look")
    builder.add_edge("backtrack", "look")
    builder.add_edge("escape", END)
    return builder.compile(checkpointer=InMemorySaver()).with_config(recursion_limit=10_000)


def main():
    graph = build_graph()
    screen = PygameScreen(maze)

    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    start = {"path": [maze.entrance], "visited": [maze.entrance], "options": [], "heading": None}

    stream = graph.stream(start, config, stream_mode="updates")
    clock = pygame.time.Clock()
    finished = False

    screen.draw(start, "Starting...")

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q):
                pygame.quit()
                return

        if not finished:
            for _ in range(STEPS_PER_FRAME):
                try:
                    update = next(stream)
                    node_name = list(update.keys())[0]
                    if node_name in ("move", "backtrack", "escape"):
                        state = graph.get_state(config).values
                        m = moves_so_far(state)
                        status = f"moves: {m:>5}   explored: {len(state['visited']):>4} / {maze.cells}"
                        if node_name == "escape":
                            status += "   ESCAPED!"
                            finished = True
                        screen.draw(state, status)
                except StopIteration:
                    finished = True

        clock.tick(FPS)


if __name__ == "__main__":
    main()
