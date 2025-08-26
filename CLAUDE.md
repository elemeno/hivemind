# CLAUDE.md

> Implement a self-play, AlphaZero-style **Hive** AI in PyTorch with a graph representation, MCTS, and a variable-action policy head.

## Principles

- **Do not hallucinate rules.** Implement _base Hive only_ (Queen, Ant, Spider, Beetle, Grasshopper). No Mosquito/Ladybug/Pillbug yet.
- **Separate concerns:** Rules engine (truth) ≠ neural net (guidance) ≠ MCTS (search) ≠ training loop (data).
- **Determinism & tests first:** Every rule gets unit/property tests. If a rule is unclear, write a minimal failing test and implement per the spec below.
- **Graph, not planes:** The board is a sparse hex graph (occupied + frontier nodes). Policy scores only **legal** moves as candidate edges.
- **Small, fast model:** Aim for quick iteration; correctness > size. You’ll scale later.

---

## Tech choices

- Python 3.11, Poetry
- PyTorch 2.x (+ PyTorch Geometric preferred; DGL acceptable if needed)
- Typer for CLI, Hydra or OmegaConf for configs
- PyTest + Hypothesis for property tests
- TensorBoard (or WandB behind a flag)

---

## Repo layout (create exactly)

```
HiveMind/      # This is the root directory
    pyproject.toml
    README.md
    CLAUDE.md
    hive/
    init.py
    types.py
        rules/
            board.py
            movegen.py
            connectivity.py
            hashing.py
        graph/
            builder.py
            features.py
        nn/
            model.py
            heads.py
        mcts/
            mcts.py
        train/
            selfplay.py
            dataset.py
            trainer.py
            evaluate.py
            cli.py
        config/
            default.yaml
    tests/
        test_board.py
        test_connectivity.py
        test_slide_rule.py
        test_movegen_basic.py
        test_movegen_ant_spider.py
        test_grasshopper_beetle.py
        test_graph_builder.py
        test_mcts_smoke.py
    scripts/
        visualize_graph.py
```

---

## Game model & data types (hive/types.py)

Provide simple, explicit types.

```python
from enum import IntEnum
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Literal

# Axial hex coordinate
Hex = Tuple[int, int]  # (q, r), with s = -q-r implicit

class Color(IntEnum):
    WHITE = 0
    BLACK = 1

class Piece(IntEnum):
    QUEEN = 0
    ANT = 1
    SPIDER = 2
    BEETLE = 3
    GRASSHOPPER = 4

@dataclass(frozen=True)
class Bug:
    color: Color
    kind: Piece

Stack = List[Bug]  # bottom .. top
Board = Dict[Hex, Stack]

@dataclass
class Reserves:
    counts: Dict[Tuple[Color, Piece], int]

@dataclass
class GameState:
    board: Board
    reserves: Reserves
    to_move: Color
    white_queen_placed: bool
    black_queen_placed: bool
    ply: int

class MoveKind(IntEnum):
    PLACE = 0   # from bench
    STEP = 1    # queen step, ground slide 1
    JUMP = 2    # grasshopper line jump
    CLIMB = 3   # beetle step onto top
    SPIDER3 = 4 # exactly 3-step ground slide

@dataclass(frozen=True)
class Move:
    kind: MoveKind
    src: Optional[Hex]  # None for placements
    dst: Hex
    piece: Piece
    path: Optional[Tuple[Hex, ...]] = None  # use for SPIDER3 if desired
```

---

## Rules engine (hive/rules)

**board.py**

- Helpers: axial neighbors, directions, coordinate transforms (rot/reflection for augmentation).
- Stack ops: top piece, push/pop with safety checks.
- Frontier detection: empty neighbors of any occupied cell.

**connectivity.py**

- **One Hive rule:** After simulating a move, the remaining **top layers** must be a single connected component.

  - If moving off a hex that becomes empty, remove that node; if leaving pieces behind (beetle climbing off), that hex remains occupied.
  - Implement `is_connected(board_after_move) -> bool` using union–find or BFS over occupied hexes (top level).

**movegen.py**

- Global legality filters:

  1. **Queen placement by turn 4.**
  2. **No placement adjacent to opponent piece.**
  3. **One Hive preserved** after move.
  4. **Freedom to Move:** for _ground-level slides_, the gate between src→dst is blocked if **both flanking top hexes** around that edge are occupied at top level. Beetle climbing onto a neighbor ignores gate (it moves to the _top_).

- Per piece:

  - **Queen:** one-step ground slide (obeys gate).
  - **Beetle:** one step; may move onto occupied neighbor (CLIMB). From the top, still one step; moving down onto empty okay.
  - **Grasshopper:** choose a direction, must jump over ≥1 contiguous occupied hexes, land on next empty. No gate checks.
  - **Spider:** exactly 3 ground slides; cannot revisit a hex during the 3-step path; must obey gates each step.
  - **Ant:** any number of ground slides along the hive perimeter; compute via BFS constrained by gate rule.

- **Pass:** legal only if no other move exists.

Return `List[Move]` sorted deterministically for reproducibility.

**hashing.py**

- Zobrist hash including: (q,r, ordered stack contents), reserves, side to move, queen placed flags.

**Acceptance tests**

- `test_slide_rule.py`: property tests around a src–dst edge with all local 2-shoulder patterns; ensure ground slide blocks/unblocks correctly; ensure beetle CLIMB bypasses gate.
- `test_connectivity.py`: moving a piece off a bridge splits hive ⇒ illegal.
- `test_movegen_*`: hand-crafted positions for each piece, asserting expected move counts and example destinations.
- `test_board.py`: frontier set correctness, placement adjacency rule.

---

## Graph representation (hive/graph)

**features.py** — Node feature spec (base Hive):

- `top_one_hot[10]` → 5 piece types × 2 colors; zeros for empty frontier
- `stack_height_bucket[4]` → (0,1,2,3+)
- `is_empty_frontier[1]`
- `top_owner[2]`
- `ring_degree_top[7]` → # occupied neighbors (0..6)
  Total: **24 dims** per node. Keep this configurable.

**builder.py**

- **Nodes = occupied + frontier**. Provide `NodeIndex` mapping hex→node_id and inverse.
- **Board adjacency edges:** undirected between graph-present neighbors.
- **Bench nodes:** add one node per (color, piece) ⇒ 10 nodes with simple features encoding remaining counts + owner color.
- **Candidate move edges (policy action space):** build from legal moves

  - Placements: `bench(color,piece) → dst_hex`
  - Moves: `src_hex → dst_hex` (with small tag id)

- **Edge attrs for candidate edges** _(policy head input)_:

  - `kind one-hot[6]`, direction one-hot\[7] (6 dirs + N/A), distance bucket\[4], climb_flag, bench_flag, path_len bucket\[4]

- Return a bundle:

  - `Data(x, edge_index)` for board adjacency message passing
  - `cand = {src_idx, dst_idx, edge_attr, tag_id, move_meta}`
  - `global_feat` vector with: to_move\[2], queen_placed\[2], reserves\[10], ply_bucket\[3]

**tests**

- `test_graph_builder.py`: frontier nodes not labeled as occupied; adjacency edges only for true neighbors; candidate edges match `Move` list 1:1.

---

## Neural network (hive/nn)

**model.py**

- Backbone: 4–6 GNN layers (GINE/EdgeConv/GraphConv), d=192, residual + LayerNorm.
- Readout: global pooled context `g`.
- Value head: MLP on `[pool(H), g]` → scalar in (−1,1) via `tanh`.
- Policy head: implemented in **heads.py**.

**heads.py**

- **Edge policy scorer**:

  - For each candidate edge i:

    - `h_src = H[src_i]`, `h_dst = H[dst_i]`, concatenate with broadcast `g` and `edge_attr[i]`.
    - Edge-MLP (e.g., 2×256 with GELU) → logit.

  - Output: logits over the **variable** legal set; softmax computed externally.

---

## MCTS (hive/mcts/mcts.py)

- **PUCT:** `Q + c_puct * P * sqrt(total_N) / (1 + N)`
- **Root Dirichlet noise:** α≈0.3 mixed as `0.75*P + 0.25*Dir(α)` (tunable).
- **Expand:** query rules engine for legal moves, build candidate edges, get network priors P and value v.
- **Backup:** from child value with alternating signs.
- **Temperature:** τ=1 for first 20 plies, then τ→0 (argmax).
- **Resign:** allow when running eval only and value < −0.9 for K plies (tunable).
- **State key:** Zobrist. Store prior and Q/N stats per move (use indices into candidate move list).

**tests**

- `test_mcts_smoke.py`: tiny search on a small position; visit distribution sums to 1 over legal edges; best move stable across seeds when τ→0 and no Dir.

---

## Self-play & training (hive/train)

**selfplay.py**

- Loop: From initial state, for each turn:

  - Build graph; run MCTS (N sims, time cap optional).
  - Sample action by temperature schedule; record `(state_key, legal_moves, π, side_to_move)`.
  - Step environment.

- Stop: win/loss/draw or move cap.
- Write trajectories to disk (e.g., Parquet or msgpack).

**dataset.py**

- On load, convert saved examples into training tuples:

  - Node/edge inputs from `graph/builder`.
  - Targets: `π` over candidate edges, `z ∈ {−1,0,1}` outcome from POV of the move’s player.

- **Augmentation:** apply random hex dihedral transform (6 rotations × reflection = 12) to coordinates and rebuild graph. Ensure you transform both state and moves.

**trainer.py**

- AlphaZero loss: `(z − v)^2 − π · log softmax(policy_logits) + λ||θ||^2`
- AdamW, cosine LR, EMA weights (optional).
- Checkpoint every K steps; evaluate vs last best.

**evaluate.py**

- Play matches between checkpoints; compute Elo/Glicko.

**config/default.yaml**

```yaml
env:
  base_ruleset: "hive_base"
mcts:
  sims: 400
  c_puct: 1.5
  root_dirichlet_alpha: 0.3
  root_dirichlet_eps: 0.25
  temp_moves: 20
model:
  hidden_dim: 192
  gnn_layers: 5
train:
  batch_size: 128
  weight_decay: 1e-4
  lr: 3e-4
  ema: true
  buffer_size: 300000
  ckpt_dir: "checkpoints"
selfplay:
  games: 200
  per_move_time_ms: null
  resign_threshold: -0.9
logging:
  tensorboard: true
```

---

## CLI (hive/cli.py, Typer)

- `hive selfplay --games 200 --sims 400`
- `hive train --steps 10000`
- `hive eval --games 200 --a path/to/a.pt --b path/to/b.pt`
- `hive play --model path/to/best.pt` (human vs AI; optional)
- `hive doctor` (runs rule tests, quick slide/connectivity probes)

---

## Visual aide (scripts/visualize_graph.py)

- Render occupied (solid) and frontier (dashed) hexes; draw adjacency; annotate node ids and top piece labels.
- Option: overlay candidate move edges for a given side.

---

## Implementation order (Claude, follow this)

1. **Project bootstrap**

   - Create Poetry project, fill `pyproject.toml` with deps (torch, pyg, typer, pytest, hypothesis, tensorboard, pyyaml/omegaconf).
   - Add pre-commit with `ruff` + `black` (optional).

2. **Core types + board helpers** (`types.py`, `rules/board.py`)
3. **Connectivity & gate tests** (`rules/connectivity.py`) + `tests/test_connectivity.py`
4. **Freedom-to-move gate** + property tests (`tests/test_slide_rule.py`)
5. **Move generator** for Queen/Beetle/Grasshopper; tests
6. Add Spider and Ant; tests for path length and perimeter BFS
7. **Hashing** and deterministic move ordering
8. **Graph builder** + tests (occupied/frontier correctness, candidate edges match moves)
9. **Minimal model** (GNN backbone + edge policy + value) + smoke test forward
10. **MCTS** + smoke test
11. **Self-play** writer + **dataset** loader with augmentation
12. **Trainer** + quick overfit test (learns to prefer legal/obvious moves on a tiny set)
13. **CLI** & `doctor` command
14. **Evaluation** (checkpoint vs checkpoint Elo)

---

## Key algorithms (sketches Claude should follow)

**Freedom-to-move gate (ground slide)**
For moving **on the ground** from `u` to adjacent `v`, get the two “shoulder” hexes that flank the `u→v` edge. If **both** shoulders are occupied at the **top level**, the slide is blocked. Beetle **climb** to `v` ignores this rule (it moves onto the top).

**Ant BFS**
Constrain BFS to ground-level legal slides; do not pass through blocked gates; collect all reachable empties along the hive perimeter.

**Spider path**
Depth-limited DFS of exactly 3 ground slides; no revisits within the 3-step path; obey gates at each step.

**Grasshopper ray**
Choose one of 6 directions; must encounter ≥1 consecutive occupied cells; land on first empty.

**One Hive check**
Temporarily apply move; construct the set of occupied hexes (top present). BFS/UF over axial neighbors; require a single component.

---

## Model specifics Claude should implement by default

- Node dim (board): 24; Bench nodes reuse same dim with a small encoding of remaining counts.
- GNN: 5 layers, hidden 192, residual + LayerNorm.
- Policy edge MLP: `[ (192*2 + G + D_edge) → 256 → 256 → 1 ]` with GELU.
- Value MLP: `[ (pool(H)+G) → 256 → 1 ]` + `tanh`.
- Initialize with Xavier uniform; LayerNorm eps=1e-5.

---

## Data format on disk

Store one JSON/MsgPack per position or Parquet rows:

```
{
  "state_key": "<zobrist>",
  "ply": 17,
  "to_move": 0|1,
  "board": { "(q,r)": [ ["W","Q"], ...top ] , ... },
  "reserves": { "(color,piece)": count, ... },
  "queen_placed": { "W": true, "B": false },
  "legal_moves": [ {"kind":"PLACE","src":null,"dst":[q,r],"piece":"ANT"}, ... ],
  "pi": [v1, v2, ...]  # matches legal_moves order
  "z": -1|0|1          # game result from current player POV
}
```

The training loader rebuilds graphs from this canonical state.

---

## Testing strategy

- **Unit tests** for every rule and generator.
- **Property tests** for slide gates (random local patterns), connectivity (remove bridges).
- **Snapshot tests** for known positions & move counts.
- **Graph tests** verifying 1:1 mapping between legal moves and candidate edges.

---

## Non-goals (for V1)

- No expansions (Mosquito, Ladybug, Pillbug).
- No repetition or 50-move draw rules; allow pass only when no legal move.
- No distributed self-play yet (one machine parallelism only).

---

## Nice-to-haves (later)

- Progressive widening for giant Ant move sets.
- UCI-like protocol for GUI adapters.
- ONNX export for inference.

---

## How to interact with me (Claude Code)

- Work task-by-task, commit early, run tests.
- If a spec looks ambiguous, implement the minimal, tested behavior and leave a `# TODO(spec)` note referencing the test.
- Prefer simple, readable code. Add docstrings with examples.
- Benchmark and print movegen throughput and MCTS sims/sec in `doctor`.

---

## Initial tasks (execute in order)

1. **Bootstrap project**

   - Create Poetry project, dependencies, `pyproject.toml`, `README.md`.
   - Add `hive/types.py`, `hive/rules/board.py` with axial math + frontier detection.
   - Add `tests/test_board.py` with basic frontier and neighbor tests.

2. **Connectivity + gate**

   - Implement `hive/rules/connectivity.py` and `hive/rules/board.py:shoulder_hexes(src,dst)`.
   - Add `tests/test_connectivity.py`, `tests/test_slide_rule.py` with property tests.

3. **Move generator (queen/beetle/grasshopper)**

   - `hive/rules/movegen.py` with global filters + these pieces.
   - `tests/test_movegen_basic.py` (counts + example destinations).

4. **Spider + Ant**

   - Implement spider 3-step paths and ant BFS perimeter.
   - `tests/test_movegen_ant_spider.py`.

5. **Hashing + deterministic ordering**

   - `hive/rules/hashing.py`, sort legal moves for reproducibility.

6. **Graph builder & features**

   - `hive/graph/features.py`, `hive/graph/builder.py`.
   - `tests/test_graph_builder.py`.

7. **Model + heads**

   - `hive/nn/model.py`, `hive/nn/heads.py` with edge-policy/value heads and smoke test.

8. **MCTS**

   - `hive/mcts/mcts.py`, `tests/test_mcts_smoke.py`.

9. **Self-play + dataset + trainer + CLI**

   - `hive/train/*.py`, `hive/cli.py`, config, and a short README “getting started.”

10. **Doctor + visualize script**

- `hive doctor` to run quick checks; `scripts/visualize_graph.py`.

---

## Acceptance criteria (V1)

- `pytest` all green, including property tests.
- `hive selfplay --games 10 --sims 200` produces data files.
- `hive train --steps 2000` runs end-to-end; loss decreases; value head not degenerate.
- `hive eval` shows the latest model beats a random-legal (or simple heuristic) bot by a large margin (>70%).
- `scripts/visualize_graph.py` renders occupied/frontier hexes and adjacency; optional candidate edges overlay.
