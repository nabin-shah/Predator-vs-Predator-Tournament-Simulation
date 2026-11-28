# Predator vs. Predator: Multi-Agent Reinforcement Learning

Two armies of predators, controlled by the **same neural network trained with A3C** (Asynchronous Advantage Actor-Critic), move, fight, eat and reproduce on a 100 × 100 world until one team is wiped out.

**▶ [Watch a live match in your browser](https://nabin-shah.github.io/Predator-vs-Predator-Tournament-Simulation/)** (no install, runs entirely client-side)

<p align="center">
  <img src="images/browser-battle.png" alt="Blue and red armies clashing on four fronts in the browser version" width="560">
</p>

## Highlights

- **Reinforcement learning from scratch:** an actor-critic network trained with A3C in PyTorch, learning a policy for survival, hunting and reproduction from a 245-value observation.
- **Multi-agent simulation:** hundreds to thousands of agents acting on the same policy, with combat, food, energy, health and offspring rules.
- **From research code to a live product:** the trained model was exported and the game re-implemented in JavaScript, so anyone can watch it with one click. The browser network reproduces the PyTorch output to within **1e-16**.
- **Performance and UX:** the simulation runs in a **Web Worker**, so the page stays responsive, and a **Fast match** mode guarantees every match ends in a decisive battle in about 450 rounds.

## How a match works

| Step | What happens |
|---|---|
| **Start** | Each team has 50 predators in opposite corners of a world that wraps around at the edges. |
| **Observe** | Each predator sees an 11 × 11 field around it (teammates and enemies per cell) plus its own health, energy and pregnancy: **245 inputs**. |
| **Act** | The network outputs probabilities for 5 actions (stay, north, east, south, west); the action is **sampled**, so every match is different. |
| **Fight** | When both teams share a field, damage depends on how outnumbered each side is; survivors eat the fallen enemies to regain energy. |
| **Reproduce** | Two teammates who stay together for three rounds have offspring that inherit their parents' health and energy. |
| **Survive** | Moving costs energy, resting recovers it; a predator with no health or energy left dies. |

Both teams use the **identical model**, so chance decides who grows faster, wins the decisive fights and survives.

### Fast match (default in the live demo)

With the original rules the trained policy keeps each army safely in its own corner, populations grow into the thousands and a match can run practically forever. Fast match keeps the learned behaviour but forces a showdown:

1. The model plays alone for the first **150 rounds** while both armies grow; a team stops having offspring at **500 predators**, which keeps each round fast.
2. From round 150 the predators get **restless**: the chance that a predator steps towards the enemy army instead of following the model rises to **50%** by round 250.
3. The armies clash and keep hunting each other until one team is wiped out.

In testing, every Fast match ended in battle (about 450 rounds and over 1,000 predators killed), with wins split evenly between the teams. The original rules are one click away in the demo.

## The model

```
state (245) → 124 → 124 → 64 → 64 → 32 → 32 ─┬→ policy: 5 actions (softmax)
                (ReLU after each hidden layer)  └→ value: 1 (state value)
```

- **Architecture:** shared 6-layer MLP with separate policy and value heads (`a3c.py`), 61,498 parameters, float64.
- **Training:** A3C in PyTorch with parallel worker processes updating one shared model (`train.py`, `--num_processes`); during training the learning team plays against a team acting randomly.
- **Weights:** `models/1` (PyTorch state dict), exported to `docs/model.json` by `export_weights.py` for the browser.

## Original Python version

The original simulation renders the match with pygame:

<p align="center">
  <img src="images/pygame-red-wins.png" alt="pygame window: the red team won with 2020 predators" width="420">
</p>

## Run it

**Browser:** open the [live demo](https://nabin-shah.github.io/Predator-vs-Predator-Tournament-Simulation/), or serve the `docs/` folder locally:

```bash
cd docs
python -m http.server 8000        # then open http://localhost:8000
```

**Python (pygame window):**

```bash
pip install torch pygame
python main.py                    # options: --seed 42 --model_path ./models/
```

## Project structure

```
├── main.py             Runs a match with the trained model (pygame window)
├── train.py            A3C training
├── a3c.py              Actor-critic network
├── party.py            Match loop and rendering
├── world.py            World grid, vision, fighting and reproduction
├── player.py           A team of predators
├── predator.py         A single predator: health, energy, movement
├── behaviour.py        Model-driven and random behaviour, offspring rules
├── utils.py            Weight initialisation
├── models/1            Trained weights
├── export_weights.py   Exports the weights for the browser
├── images/             Screenshots for this README
└── docs/               Browser version (served by GitHub Pages)
    ├── index.html      Page, controls and canvas rendering
    ├── sim.js          JavaScript port of the game rules and the network
    ├── worker.js       Runs the simulation in a Web Worker
    └── model.json      Exported weights
```

## Tech stack

**Machine learning:** Python · PyTorch · A3C / actor-critic · multiprocessing · multi-agent simulation
**Visualisation and web:** pygame · JavaScript · HTML Canvas · Web Workers · GitHub Pages

## Contact

**Nabin Shah** · [Portfolio](https://shahji.tech) · [LinkedIn](https://www.linkedin.com/in/nabin-shah-341304174/) · [GitHub](https://github.com/nabin-shah)
