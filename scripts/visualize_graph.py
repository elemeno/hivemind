"""Visualization utilities for Hive board and graph representation."""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import LineCollection
import numpy as np
import networkx as nx
from typing import Dict, List, Set, Optional, Tuple
import argparse

from hive.types import GameState, Board, Color, Piece, Bug
from hive.rules.board import get_occupied_hexes, get_frontier, neighbors
from hive.graph.builder import build_graph

# Color mapping for pieces
PIECE_COLORS = {
    (Color.WHITE, Piece.QUEEN): "#FFD700",  # Gold
    (Color.WHITE, Piece.ANT): "#87CEEB",  # Sky Blue
    (Color.WHITE, Piece.SPIDER): "#DDA0DD",  # Plum
    (Color.WHITE, Piece.BEETLE): "#F0E68C",  # Khaki
    (Color.WHITE, Piece.GRASSHOPPER): "#98FB98",  # Pale Green
    (Color.BLACK, Piece.QUEEN): "#B8860B",  # Dark Gold
    (Color.BLACK, Piece.ANT): "#4682B4",  # Steel Blue
    (Color.BLACK, Piece.SPIDER): "#9932CC",  # Dark Orchid
    (Color.BLACK, Piece.BEETLE): "#BDB76B",  # Dark Khaki
    (Color.BLACK, Piece.GRASSHOPPER): "#6B8E23",  # Olive Drab
}

FRONTIER_COLOR = "#F5F5F5"  # White Smoke
EDGE_COLOR = "#808080"  # Gray


def hex_to_pixel(hex_coord: Tuple[int, int], size: float = 1.0) -> Tuple[float, float]:
    """Convert axial hex coordinate to pixel coordinates."""
    q, r = hex_coord
    x = size * (3 / 2 * q)
    y = size * (np.sqrt(3) / 2 * q + np.sqrt(3) * r)
    return x, y


def draw_hexagon(
    ax,
    center: Tuple[float, float],
    size: float = 1.0,
    facecolor: str = "white",
    edgecolor: str = "black",
    linewidth: float = 1.0,
    alpha: float = 1.0,
) -> patches.RegularPolygon:
    """Draw a hexagon at given center."""
    hex_patch = patches.RegularPolygon(
        center,
        6,
        radius=size,
        orientation=0,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        alpha=alpha,
    )
    ax.add_patch(hex_patch)
    return hex_patch


def visualize_board(
    board: Board,
    title: str = "Hive Board",
    show_coordinates: bool = False,
    show_frontier: bool = True,
    hex_size: float = 1.0,
    figsize: Tuple[int, int] = (12, 8),
) -> plt.Figure:
    """Visualize Hive board state."""

    fig, ax = plt.subplots(figsize=figsize)

    # Get board topology
    occupied = get_occupied_hexes(board)
    frontier = get_frontier(board) if show_frontier else set()
    all_hexes = occupied | frontier

    if not all_hexes:
        # Empty board - show origin
        all_hexes = {(0, 0)}

    # Draw frontier hexes (dashed outline)
    for hex_coord in frontier:
        x, y = hex_to_pixel(hex_coord, hex_size)
        draw_hexagon(
            ax,
            (x, y),
            hex_size,
            facecolor=FRONTIER_COLOR,
            edgecolor=EDGE_COLOR,
            linewidth=1,
            alpha=0.3,
        )

        # Add dashed border for frontier
        hex_patch = patches.RegularPolygon(
            (x, y),
            6,
            radius=hex_size,
            orientation=0,
            facecolor="none",
            edgecolor=EDGE_COLOR,
            linewidth=2,
            linestyle="--",
            alpha=0.7,
        )
        ax.add_patch(hex_patch)

    # Draw occupied hexes
    for hex_coord in occupied:
        x, y = hex_to_pixel(hex_coord, hex_size)
        stack = board[hex_coord]

        if not stack:
            continue

        # Draw base hexagon
        top_bug = stack[-1]
        color_key = (top_bug.color, top_bug.kind)
        hex_color = PIECE_COLORS.get(color_key, "#CCCCCC")

        draw_hexagon(ax, (x, y), hex_size, facecolor=hex_color, edgecolor="black", linewidth=2)

        # Add piece label
        piece_symbols = {
            Piece.QUEEN: "Q",
            Piece.ANT: "A",
            Piece.SPIDER: "S",
            Piece.BEETLE: "B",
            Piece.GRASSHOPPER: "G",
        }

        symbol = piece_symbols[top_bug.kind]
        text_color = "white" if top_bug.color == Color.BLACK else "black"

        ax.text(
            x, y, symbol, ha="center", va="center", fontsize=12, fontweight="bold", color=text_color
        )

        # Show stack height if > 1
        if len(stack) > 1:
            ax.text(
                x + hex_size * 0.7,
                y + hex_size * 0.7,
                str(len(stack)),
                ha="center",
                va="center",
                fontsize=10,
                bbox=dict(boxstyle="circle", facecolor="yellow", alpha=0.8),
            )

        # Show coordinates if requested
        if show_coordinates:
            ax.text(
                x,
                y - hex_size * 1.3,
                f"{hex_coord}",
                ha="center",
                va="center",
                fontsize=8,
                color="gray",
            )

    # Draw adjacency edges
    edge_lines = []
    for hex_coord in occupied:
        x1, y1 = hex_to_pixel(hex_coord, hex_size)
        for neighbor in neighbors(hex_coord):
            if neighbor in all_hexes:
                x2, y2 = hex_to_pixel(neighbor, hex_size)
                edge_lines.append([(x1, y1), (x2, y2)])

    if edge_lines:
        line_collection = LineCollection(edge_lines, colors=EDGE_COLOR, linewidths=1, alpha=0.3)
        ax.add_collection(line_collection)

    # Set equal aspect ratio and limits
    ax.set_aspect("equal")
    if all_hexes:
        xs, ys = zip(*[hex_to_pixel(h, hex_size) for h in all_hexes])
        margin = hex_size * 2
        ax.set_xlim(min(xs) - margin, max(xs) + margin)
        ax.set_ylim(min(ys) - margin, max(ys) + margin)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.axis("off")

    # Add legend
    legend_elements = []
    for color in Color:
        for piece in Piece:
            color_key = (color, piece)
            if color_key in PIECE_COLORS:
                color_name = "White" if color == Color.WHITE else "Black"
                piece_name = piece.name.title()
                symbol = piece_symbols[piece]

                legend_elements.append(
                    patches.Patch(
                        color=PIECE_COLORS[color_key], label=f"{color_name} {piece_name} ({symbol})"
                    )
                )

    ax.legend(handles=legend_elements, loc="upper right", bbox_to_anchor=(1.3, 1))

    plt.tight_layout()
    return fig


def visualize_graph_structure(
    state: GameState,
    show_candidate_edges: bool = False,
    title: str = "Hive Graph Structure",
    figsize: Tuple[int, int] = (14, 10),
) -> plt.Figure:
    """Visualize the graph neural network representation."""

    # Build graph representation
    graph_data = build_graph(state)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Left plot: Board visualization
    visualize_board(state.board, "Board State", ax=ax1)

    # Right plot: Graph structure
    G = nx.Graph()

    # Add nodes
    occupied = get_occupied_hexes(state.board)
    frontier = get_frontier(state.board)

    # Node positions
    pos = {}

    # Board nodes
    for hex_coord in occupied | frontier:
        G.add_node(hex_coord, type="board", is_frontier=(hex_coord in frontier))
        pos[hex_coord] = hex_to_pixel(hex_coord)

    # Bench nodes (arranged separately)
    bench_y_offset = -5
    bench_x_start = -4

    for i, (color, piece) in enumerate([(c, p) for c in Color for p in Piece]):
        node_id = f"bench_{color.name}_{piece.name}"
        G.add_node(node_id, type="bench", color=color, piece=piece)
        x = bench_x_start + (i % 5) * 2
        y = bench_y_offset - (i // 5) * 1.5
        pos[node_id] = (x, y)

    # Add board adjacency edges
    edge_index = graph_data.board_data.edge_index
    hex_nodes = list(occupied | frontier)

    for i in range(edge_index.shape[1]):
        src_idx, dst_idx = edge_index[:, i].tolist()
        if src_idx < len(hex_nodes) and dst_idx < len(hex_nodes):
            src_hex = hex_nodes[src_idx]
            dst_hex = hex_nodes[dst_idx]
            if src_hex in G.nodes and dst_hex in G.nodes:
                G.add_edge(src_hex, dst_hex, type="adjacency")

    # Add candidate edges if requested
    if show_candidate_edges:
        for edge in graph_data.candidate_edges:
            if edge.src_idx < len(hex_nodes):
                src = hex_nodes[edge.src_idx]
                if edge.dst_idx < len(hex_nodes):
                    dst = hex_nodes[edge.dst_idx]
                    G.add_edge(src, dst, type="candidate")

    # Draw graph
    # Board nodes
    board_nodes = [n for n in G.nodes() if G.nodes[n]["type"] == "board"]
    occupied_nodes = [n for n in board_nodes if n in occupied]
    frontier_nodes = [n for n in board_nodes if n in frontier]

    if occupied_nodes:
        nx.draw_networkx_nodes(
            G, pos, nodelist=occupied_nodes, node_color="lightblue", node_size=300, ax=ax2
        )

    if frontier_nodes:
        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=frontier_nodes,
            node_color="lightgray",
            node_size=200,
            alpha=0.5,
            ax=ax2,
        )

    # Bench nodes
    bench_nodes = [n for n in G.nodes() if G.nodes[n]["type"] == "bench"]
    if bench_nodes:
        nx.draw_networkx_nodes(
            G, pos, nodelist=bench_nodes, node_color="orange", node_size=100, ax=ax2
        )

    # Adjacency edges
    adj_edges = [(u, v) for u, v, d in G.edges(data=True) if d["type"] == "adjacency"]
    if adj_edges:
        nx.draw_networkx_edges(G, pos, edgelist=adj_edges, edge_color="gray", alpha=0.5, ax=ax2)

    # Candidate edges
    if show_candidate_edges:
        cand_edges = [(u, v) for u, v, d in G.edges(data=True) if d["type"] == "candidate"]
        if cand_edges:
            nx.draw_networkx_edges(
                G, pos, edgelist=cand_edges, edge_color="red", alpha=0.7, width=2, ax=ax2
            )

    # Labels for board nodes
    board_labels = {}
    for hex_coord in occupied:
        if hex_coord in state.board:
            bug = state.board[hex_coord][-1]
            piece_symbols = {
                Piece.QUEEN: "Q",
                Piece.ANT: "A",
                Piece.SPIDER: "S",
                Piece.BEETLE: "B",
                Piece.GRASSHOPPER: "G",
            }
            symbol = piece_symbols[bug.kind]
            board_labels[hex_coord] = symbol

    if board_labels:
        nx.draw_networkx_labels(G, pos, labels=board_labels, font_size=8, ax=ax2)

    ax2.set_title("Graph Structure")
    ax2.set_aspect("equal")
    ax2.axis("off")

    plt.tight_layout()
    return fig


def main():
    """Command-line interface for visualization."""
    parser = argparse.ArgumentParser(description="Visualize Hive board states")
    parser.add_argument("--board", type=str, help="JSON representation of board state")
    parser.add_argument("--show-graph", action="store_true", help="Show graph structure")
    parser.add_argument("--show-candidates", action="store_true", help="Show candidate move edges")
    parser.add_argument("--output", type=str, help="Save figure to file")

    args = parser.parse_args()

    # Create example state if no board provided
    if args.board:
        # TODO: Parse JSON board representation
        state = GameState.initial()
    else:
        # Create example state
        state = GameState.initial()
        state.board = {
            (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
            (1, 0): [Bug(Color.BLACK, Piece.ANT)],
            (0, 1): [Bug(Color.WHITE, Piece.SPIDER)],
            (-1, 1): [Bug(Color.BLACK, Piece.BEETLE)],
        }
        state.white_queen_placed = True
        state.ply = 4

    # Create visualization
    if args.show_graph:
        fig = visualize_graph_structure(
            state, show_candidate_edges=args.show_candidates, title="Hive Game State Visualization"
        )
    else:
        fig = visualize_board(state.board, title="Hive Board State", show_coordinates=True)

    if args.output:
        fig.savefig(args.output, dpi=300, bbox_inches="tight")
        print(f"Saved visualization to {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
