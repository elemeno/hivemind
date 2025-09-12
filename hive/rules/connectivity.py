"""Connectivity checks for the One Hive rule."""
from typing import Set, Optional
from collections import deque
from hive.types import Board, Hex, Bug
from hive.rules.board import (
    get_occupied_hexes, neighbors, is_occupied,
    top_bug, apply_move_to_board
)

def is_connected(board: Board) -> bool:
    """Check if all occupied hexes form a single connected component.
    
    Uses BFS to traverse the hive. Returns True if all occupied hexes
    are reachable from any starting hex.
    """
    occupied = get_occupied_hexes(board)
    
    if len(occupied) <= 1:
        return True
    
    # Start BFS from any occupied hex
    start = next(iter(occupied))
    visited = {start}
    queue = deque([start])
    
    while queue:
        current = queue.popleft()
        for neighbor in neighbors(current):
            if neighbor in occupied and neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
    
    # Check if we visited all occupied hexes
    return len(visited) == len(occupied)

def would_break_hive(board: Board, src: Hex) -> bool:
    """Check if removing the top bug from src would break the hive.
    
    This is used to check if a piece can legally move - it can't if
    removing it would split the hive into multiple components.
    """
    if src not in board or not board[src]:
        return False
    
    # If there are bugs underneath, the hex remains occupied
    if len(board[src]) > 1:
        # Removing top bug won't remove the hex from the hive
        return False
    
    # Temporarily remove the piece and check connectivity
    temp_board = {hex: stack[:] for hex, stack in board.items() if hex != src}
    return not is_connected(temp_board)

def check_placement_connects(board: Board, placement_hex: Hex) -> bool:
    """Check if a placement maintains hive connectivity.
    
    For the first piece, always returns True.
    For subsequent pieces, checks that the placement is adjacent to the hive.
    """
    if not board:
        return True
    
    # Check if placement hex is adjacent to at least one occupied hex
    for neighbor in neighbors(placement_hex):
        if is_occupied(board, neighbor):
            return True
    
    return False

def find_articulation_points(board: Board) -> Set[Hex]:
    """Find all hexes whose removal would break the hive.
    
    These are critical connection points that cannot be moved without
    breaking the One Hive rule (unless there are pieces underneath).
    """
    articulation_points = set()
    occupied = get_occupied_hexes(board)
    
    for hex in occupied:
        # Only consider hexes with single pieces (no stack)
        if len(board[hex]) == 1:
            if would_break_hive(board, hex):
                articulation_points.add(hex)
    
    return articulation_points

def can_slide_maintain_hive(board: Board, src: Hex, dst: Hex) -> bool:
    """Check if sliding from src to dst maintains hive connectivity.
    
    This checks both:
    1. Removing the piece from src doesn't break the hive
    2. The piece can maintain contact with the hive during the slide
    """
    # First check if we can remove the piece
    if would_break_hive(board, src):
        return False
    
    # If the piece is on top of a stack (not at ground level),
    # it doesn't need to maintain contact since the piece underneath does
    from hive.rules.board import stack_height
    if stack_height(board, src) > 1:
        return True
    
    # For ground-level pieces, the destination must be adjacent to at least
    # one occupied hex (other than src) to maintain hive contact
    for neighbor in neighbors(dst):
        if neighbor != src and is_occupied(board, neighbor):
            return True
    
    return False

def find_connected_component(board: Board, start: Hex) -> Set[Hex]:
    """Find all hexes in the connected component containing start."""
    if not is_occupied(board, start):
        return set()
    
    visited = {start}
    queue = deque([start])
    
    while queue:
        current = queue.popleft()
        for neighbor in neighbors(current):
            if is_occupied(board, neighbor) and neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
    
    return visited

def count_components(board: Board) -> int:
    """Count the number of connected components in the hive."""
    occupied = get_occupied_hexes(board)
    visited = set()
    components = 0
    
    for hex in occupied:
        if hex not in visited:
            component = find_connected_component(board, hex)
            visited.update(component)
            components += 1
    
    return components