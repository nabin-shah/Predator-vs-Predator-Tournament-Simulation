/*
 * Predator vs. Predator: browser port of the Python simulation (party.py, world.py,
 * player.py, predator.py, behaviour.py, a3c.py). Same rules, same order of steps,
 * same trained A3C network (weights exported by export_weights.py).
 *
 * Works in the browser (window.PvP) and in Node (module.exports) for testing.
 */
(function (root) {
  'use strict';

  const SIZE = 100;            // world is SIZE x SIZE and wraps around at the edges
  const VIEW = 11;             // each predator sees an 11 x 11 field around itself
  const HALF = 5;
  const BLUE = 1;              // colour codes as in the Python code
  const RED = 0;
  const STATE_SIZE = 3 + VIEW * VIEW * 2;   // health, energy, pregnant + vision = 245

  const wrap = (v) => ((v % SIZE) + SIZE) % SIZE;
  const randInt = (lo, hi) => lo + Math.floor(Math.random() * (hi - lo + 1)); // like random.randint

  // ------------------------------------------------------------------ network (a3c.py)

  function decodeFloat64(b64) {
    const bin = typeof atob === 'function' ? atob(b64) : Buffer.from(b64, 'base64').toString('binary');
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Float64Array(bytes.buffer);
  }

  class ActorCritic {
    constructor(json) {
      const order = ['dense1', 'dense2', 'dense3', 'dense4', 'dense5', 'dense6'];
      this.hidden = order.map((n) => this.#layer(json.layers[n]));
      this.policy = this.#layer(json.layers.policy);
      this.value = this.#layer(json.layers.value);
      const widest = Math.max(...this.hidden.map((l) => l.out));
      this.bufA = new Float64Array(Math.max(widest, STATE_SIZE));
      this.bufB = new Float64Array(Math.max(widest, STATE_SIZE));
    }

    #layer(l) {
      return { in: l.in, out: l.out, w: decodeFloat64(l.weight), b: decodeFloat64(l.bias) };
    }

    static #dense(layer, input, output, relu) {
      const { w, b } = layer;
      for (let o = 0; o < layer.out; o++) {
        let s = b[o];
        const row = o * layer.in;
        for (let i = 0; i < layer.in; i++) s += w[row + i] * input[i];
        output[o] = relu && s < 0 ? 0 : s;
      }
    }

    /** Returns { proba: number[5], value: number } for a state of length 245. */
    forward(state) {
      let a = state;
      let out = this.bufA;
      for (const layer of this.hidden) {
        ActorCritic.#dense(layer, a, out, true);
        a = out;
        out = out === this.bufA ? this.bufB : this.bufA;
      }
      const logits = new Float64Array(this.policy.out);
      ActorCritic.#dense(this.policy, a, logits, false);
      const val = new Float64Array(1);
      ActorCritic.#dense(this.value, a, val, false);
      let max = -Infinity;
      for (const v of logits) max = Math.max(max, v);
      let sum = 0;
      const proba = Array.from(logits, (v) => { const e = Math.exp(v - max); sum += e; return e; });
      for (let i = 0; i < proba.length; i++) proba[i] /= sum;
      return { proba, value: val[0] };
    }
  }

  // ------------------------------------------------------------------ predator (predator.py)

  class Predator {
    constructor(color, id, health = 100.0, energy = 100.0) {
      this.color = color;
      this.id = id;
      this.health = health;
      this.energy = energy;
      this.potentialPartner = new Map();   // partner id -> rounds spent together
      this.pregnant = 0;
      this.partnerDNA = null;
      this.lastAction = null;              // last entry of action_record (5 = attacked)
      this.x = 0;
      this.y = 0;
    }

    /** wander = random step from the fast-match rules: costs only as much energy as staying. */
    move(action, wander = false) {
      if (action === 0) { this.energy -= 1; }                         // stay
      else {
        this.energy -= wander ? 1 : 3;
        if (action === 1) this.y = wrap(this.y - 1);                  // north
        else if (action === 2) this.x = wrap(this.x + 1);             // east
        else if (action === 3) this.y = wrap(this.y + 1);             // south
        else if (action === 4) this.x = wrap(this.x - 1);             // west
        this.potentialPartner = new Map();
      }
      this.lastAction = action;
    }

    eat(food) { this.energy = Math.min(this.energy + food, 100.0); }
    recover(hp) { this.health = Math.min(this.health + hp, 100.0); }

    getAttacked(damage) {
      this.health -= damage;
      this.lastAction = 5;
      this.potentialPartner = new Map();
    }
  }

  // ------------------------------------------------------------------ team (player.py)

  class Team {
    constructor(name, color) {
      this.name = name;
      this.color = color;
      this.predators = [];
      this.nextId = 0;
    }

    startNewParty() {
      this.predators = [];
      this.killed = 0;     // died in a fight (health < 1)
      this.starved = 0;    // ran out of energy
      const [sx, sy] = this.color === BLUE ? [75, 25] : [25, 75];
      for (let i = 0; i < 50; i++) {
        const p = new Predator(this.color, i);
        p.x = sx; p.y = sy;
        this.predators.push(p);
      }
      this.nextId = 50;
    }

    updatePredatorList() {
      this.predators = this.predators.filter((p) => {
        const dead = p.health < 1 || p.energy < 1;
        if (dead) { if (p.health < 1) this.killed++; else this.starved++; }
        return !dead;
      });
    }

    addNewPredator(dna, x, y) {
      const p = new Predator(this.color, this.nextId++, dna[0], dna[1]);
      p.x = x; p.y = y;
      this.predators.push(p);
    }

    recover() {
      for (const p of this.predators) {
        if (p.lastAction !== null && p.lastAction !== 5) { p.recover(2); p.eat(2); }
      }
    }
  }

  // random throw to a neighbouring field (fight and childbirth in the Python code)
  function throwAway(p) {
    const t = randInt(1, 4);
    if (t === 1) p.y = wrap(p.y - 1);
    else if (t === 2) p.x = wrap(p.x + 1);
    else if (t === 3) p.y = wrap(p.y + 1);
    else p.x = wrap(p.x - 1);
  }

  // ------------------------------------------------------------------ simulation (world.py + party.py)

  class Simulation {
    /**
     * @param {ActorCritic} model
     * @param {{names?: {blue: string, red: string}, maxPerTeam?: number}} options
     *   maxPerTeam: no more births once a team has this many predators (0 = unlimited,
     *   as in the Python version). Keeps the browser fast when populations explode.
     */
    constructor(model, { names = { blue: 'Blue Team', red: 'Nabin' }, maxPerTeam = 0, randomMove = 0,
                         rampStart = 0, rampRounds = 0 } = {}) {
      this.model = model;
      this.maxPerTeam = maxPerTeam;
      // Chance that a predator takes a random step instead of the model's action. With a ramp it is
      // 0 until round rampStart, then grows linearly to randomMove over rampRounds rounds.
      this.randomMove = randomMove;
      this.rampStart = rampStart;
      this.rampRounds = rampRounds;
      this.blue = new Team(names.blue, BLUE);
      this.red = new Team(names.red, RED);
      this.state = new Float64Array(STATE_SIZE);
      this.reset();
    }

    reset() {
      this.blue.startNewParty();
      this.red.startNewParty();
      this.round = 0;
      this.result = null;          // null = running, 1 = blue won, 0 = red won, -1 = undecided
      this.peak = { blue: 50, red: 50 };
      this.#updateLists();
      this.#updateGrid();
    }

    /** grid[x * SIZE + y] = predators on that field (blue first, then red, as in Python). */
    #updateGrid() {
      this.grid = Array.from({ length: SIZE * SIZE }, () => []);
      this.counts = [new Uint16Array(SIZE * SIZE), new Uint16Array(SIZE * SIZE)]; // by colour
      for (const team of [this.blue, this.red]) {
        for (const p of team.predators) {
          this.grid[p.x * SIZE + p.y].push(p);
          this.counts[p.color][p.x * SIZE + p.y]++;
        }
      }
    }

    #updateLists() { this.blue.updatePredatorList(); this.red.updatePredatorList(); }

    /** State vector as in behaviour.decideOnAction: [health, energy, pregnant, (own, enemy) x 121]. */
    #observe(p) {
      const s = this.state;
      s[0] = p.health; s[1] = p.energy; s[2] = p.pregnant;
      const own = this.counts[p.color], enemy = this.counts[1 - p.color];
      let k = 3;
      for (let dx = 0; dx < VIEW; dx++) {
        const row = wrap(p.x - HALF + dx) * SIZE;
        for (let dy = 0; dy < VIEW; dy++) {
          const cell = row + wrap(p.y - HALF + dy);
          s[k++] = own[cell] - (dx === HALF && dy === HALF ? 1 : 0); // teammates, not counting itself
          s[k++] = enemy[cell];
        }
      }
      return s;
    }

    #sample(proba) {
      let r = Math.random(), acc = 0;
      for (let i = 0; i < proba.length; i++) { acc += proba[i]; if (r < acc) return i; }
      return proba.length - 1;
    }

    #fight() {
      let stillFighting = true;
      while (stillFighting) {
        stillFighting = false;
        for (const field of this.grid) {
          let nb = 0, nr = 0;
          for (const p of field) { if (p.color === BLUE) nb++; else nr++; }
          if (nb === 0 || nr === 0) continue;
          stillFighting = true;
          for (const p of field) p.getAttacked(p.color === BLUE ? 35 * nr / nb : 35 * nb / nr);
          let deadB = 0, deadR = 0;
          for (const p of field) if (p.health < 1) { if (p.color === BLUE) deadB++; else deadR++; }
          for (const p of field) p.eat(p.color === BLUE ? 70 * deadR / nb : 70 * deadB / nr);
          for (const p of field) throwAway(p);
        }
        this.#updateLists();
        this.#updateGrid();
      }
    }

    #reproduce() {
      const snapshot = this.grid;   // Python iterates the grid as it was when reproduce() started
      for (const field of snapshot) {
        for (const p of field) {
          if (p.pregnant !== 0) p.pregnant += 1;
          if (p.pregnant >= 3) {
            const fatherDNA = [p.health, p.energy];
            const m = p.partnerDNA;
            const childDNA = [Math.min(0.9 * fatherDNA[0] + 0.1 * m[0], 100.0),
                              Math.min(0.9 * fatherDNA[1] + 0.1 * m[1], 100.0)];
            const pos = { x: p.x, y: p.y };
            throwAway(pos);
            const team = p.color === BLUE ? this.blue : this.red;
            if (!this.maxPerTeam || team.predators.length < this.maxPerTeam) team.addNewPredator(childDNA, pos.x, pos.y);
            p.pregnant = 0;
            p.partnerDNA = null;
            this.#updateGrid();
            this.#fight();
            this.#updateLists();
            this.#updateGrid();
          }
        }
        if (field.length === 2) {
          const [a, b] = field;
          if (a.color === b.color) {
            const together = a.potentialPartner.size === 1 && b.potentialPartner.size === 1 &&
              a.potentialPartner.has(b.id) && b.potentialPartner.has(a.id);
            if (together) {
              a.potentialPartner.set(b.id, a.potentialPartner.get(b.id) + 1);
              b.potentialPartner.set(a.id, b.potentialPartner.get(a.id) + 1);
              if (a.potentialPartner.get(b.id) >= 3 && b.potentialPartner.get(a.id) >= 3 &&
                  a.pregnant === 0 && b.pregnant === 0) {
                a.pregnant = 1; b.pregnant = 1;
                a.partnerDNA = [b.health, b.energy];
                b.partnerDNA = [a.health, a.energy];
              }
            } else {
              a.potentialPartner = new Map([[b.id, 1]]);
              b.potentialPartner = new Map([[a.id, 1]]);
            }
            a.recover(Math.min(10 * a.potentialPartner.get(b.id), 30));
            b.recover(Math.min(10 * b.potentialPartner.get(a.id), 30));
          } else {
            a.potentialPartner = new Map();
            b.potentialPartner = new Map();
            this.#updateGrid();
            this.#fight();
            this.#updateLists();
            this.#updateGrid();
          }
        } else {
          for (const p of field) p.potentialPartner = new Map();
        }
      }
    }

    #checkPartyState() {
      const b = this.blue.predators.length, r = this.red.predators.length;
      if (b === 0 && r === 0) return -1;
      if (r === 0) return 1;
      if (b === 0) return 0;
      return null;
    }

    /** Centre of a team on the wrapping world (circular mean), or null if the team is empty. */
    #centre(team) {
      if (!team.predators.length) return null;
      let sx = 0, cx = 0, sy = 0, cy = 0;
      for (const p of team.predators) {
        const ax = (p.x / SIZE) * 2 * Math.PI, ay = (p.y / SIZE) * 2 * Math.PI;
        sx += Math.sin(ax); cx += Math.cos(ax); sy += Math.sin(ay); cy += Math.cos(ay);
      }
      const toCell = (s, c) => wrap(Math.round((Math.atan2(s, c) / (2 * Math.PI)) * SIZE));
      return { x: toCell(sx, cx), y: toCell(sy, cy) };
    }

    /** One step towards the target along the shorter way round; a random step if there is no target. */
    #huntStep(p, target) {
      if (!target) return randInt(1, 4);
      const d = (a, b) => { let v = wrap(b - a); return v > SIZE / 2 ? v - SIZE : v; };
      const dx = d(p.x, target.x), dy = d(p.y, target.y);
      if (dx === 0 && dy === 0) return randInt(1, 4);
      // choose the axis at random, weighted by the remaining distance on it
      if (Math.random() * (Math.abs(dx) + Math.abs(dy)) < Math.abs(dx)) return dx > 0 ? 2 : 4; // east / west
      return dy > 0 ? 3 : 1;                                                                    // south / north
    }

    currentRandomMove() {
      if (!this.randomMove) return 0;
      if (!this.rampRounds) return this.round >= this.rampStart ? this.randomMove : 0;
      const t = (this.round - this.rampStart) / this.rampRounds;
      return this.randomMove * Math.min(1, Math.max(0, t));
    }

    /** One round of party.start(): act, fight, reproduce, recover, check. */
    step() {
      if (this.result !== null) return this.result;
      // Every predator decides from the world as it was after the previous round.
      const decisions = [];
      const chance = this.currentRandomMove();
      const centre = chance > 0 ? { [BLUE]: this.#centre(this.blue), [RED]: this.#centre(this.red) } : null;
      for (const team of [this.blue, this.red]) {
        for (const p of team.predators) {
          const wander = chance > 0 && Math.random() < chance;
          const action = wander
            ? this.#huntStep(p, centre[1 - p.color])                  // restless: step towards the enemy
            : this.#sample(this.model.forward(this.#observe(p)).proba); // the trained model decides
          decisions.push([p, action, wander]);
        }
      }
      for (const [p, action, wander] of decisions) p.move(action, wander);
      this.#updateLists(); this.#updateGrid();

      this.#fight();
      this.#updateLists(); this.#updateGrid();

      this.#reproduce();
      this.#updateLists(); this.#updateGrid();

      this.blue.recover(); this.red.recover();
      this.#updateLists(); this.#updateGrid();

      this.round++;
      this.peak.blue = Math.max(this.peak.blue, this.blue.predators.length);
      this.peak.red = Math.max(this.peak.red, this.red.predators.length);
      this.result = this.#checkPartyState();
      return this.result;
    }
  }

  const api = { ActorCritic, Simulation, SIZE, BLUE, RED, STATE_SIZE };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.PvP = api;
})(typeof window !== 'undefined' ? window : globalThis);
